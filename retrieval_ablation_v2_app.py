"""Retrieval-only ablation, v2: uses the study's exact retrieval code path.

Differences from retrieval_ablation_app.py (which re-implemented retrieval and gave 73.3% where
the study's own cached retrieval gives 71.3%): here the embedder is langchain's
HuggingFaceEmbeddings, the reranker is loaded in FP16, the candidate pool, dedup key, per-document
embedding order and top-k logic are copied from modal_app.py::precompute_retrievals_docfiltered.

Settings
  stored512   the study's own index on the volume (FAISS docstore of 512-token chunks); this must
              reproduce retrievals_v3.jsonl, which is checked question by question
  rebuilt{256,512,1024}   chunks rebuilt from the PDFs with the same splitter (overlap = size/8);
              rebuilt512 shows how much re-chunking alone moves the number

  MODAL_PROFILE=<account> modal run --detach retrieval_ablation_v2_app.py
Output: volume retrieval-ablation-out-v2 : /out/retrieval_ablation_v2.json
"""
import json, os
import modal

app = modal.App("retrieval-ablation-v2")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("langchain>=0.3.0", "langchain-community>=0.3.0", "langchain-core>=0.3.0",
                      "langchain-text-splitters>=0.3.0", "pypdf>=5.0.0", "cryptography>=42.0.0",
                      "tiktoken>=0.7.0", "rank-bm25>=0.2.2", "sentence-transformers>=3.2.0",
                      "faiss-cpu", "numpy", "requests"))
GH = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
EMB = "BAAI/bge-small-en-v1.5"
RER = "BAAI/bge-reranker-v2-m3"
TAU = 0.5
SIZES = (256, 512, 1024)

slm_vol = modal.Volume.from_name("slm-rag-vol-v2")
out_vol = modal.Volume.from_name("retrieval-ablation-out-v2", create_if_missing=True)


@app.function(image=image, gpu="T4", cpu=4, memory=24576, timeout=3 * 60 * 60,
              volumes={"/vol": slm_vol, "/out": out_vol})
def run():
    import re, collections, requests, numpy as np, tiktoken, torch
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_community.retrievers import BM25Retriever
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from sentence_transformers import CrossEncoder

    NUM = re.compile(r"\d[\d,]*\.?\d*")
    WORD = re.compile(r"[A-Za-z]{5,}")
    STOP = set("""which their there these those would could should about after before
    between during other under while where because through against being having
    company companies year years ended total including related""".split())

    def numbers(t):
        out = set()
        for m in NUM.findall(t or ""):
            d = m.replace(",", "").rstrip(".")
            if len(re.sub(r"\D", "", d)) >= 3:
                out.add(d)
        return out

    def words(t):
        return {w.lower() for w in WORD.findall(t or "") if w.lower() not in STOP}

    def span_score(span, text):
        sn, sw = numbers(text), words(text)
        nn, ww = numbers(span), words(span)
        w_ = len(ww & sw) / len(ww) if ww else 0.0
        return len(nn & sn) / len(nn) if len(nn) >= 3 else w_

    qa = [json.loads(l) for l in requests.get(GH + "/data/financebench_open_source.jsonl", timeout=60).text.splitlines() if l.strip()]
    qa = [q for q in qa if q.get("evidence")]
    print("questions", len(qa), flush=True)

    emb = HuggingFaceEmbeddings(model_name=EMB, model_kwargs={"device": "cuda"},
                                encode_kwargs={"normalize_embeddings": True})
    rer = CrossEncoder(RER, device="cuda", automodel_args={"torch_dtype": torch.float16})

    # ---- stored index: the study's own chunks
    dense = FAISS.load_local("/vol/index", emb, allow_dangerous_deserialization=True)
    stored = collections.defaultdict(list)
    for d in dense.docstore._dict.values():
        stored[d.metadata.get("source_file", "?")].append(d)
    print("stored chunks", sum(len(v) for v in stored.values()), "docs", len(stored), flush=True)

    # ---- rebuilt chunks
    os.makedirs("/tmp/pdfs", exist_ok=True)
    docs_needed = sorted({q["doc_name"] for q in qa})
    pages = {}
    for d in docs_needed:
        p = "/tmp/pdfs/%s.pdf" % d
        if not os.path.exists(p):
            r = requests.get("%s/pdfs/%s.pdf" % (GH, d), timeout=120)
            r.raise_for_status()
            open(p, "wb").write(r.content)
        try:
            pgs = PyPDFLoader(p).load()
        except Exception as e:
            print("bad pdf", d, e)
            pgs = []
        for x in pgs:
            x.metadata["source_file"] = d + ".pdf"
        pages[d + ".pdf"] = pgs
    enc = tiktoken.get_encoding("cl100k_base")

    cache_vec = {}

    def doc_vecs(tag, src, pool):
        k = (tag, src)
        if k not in cache_vec:
            cache_vec[k] = np.asarray(emb.embed_documents([c.page_content for c in pool]), dtype=np.float32)
        return cache_vec[k]

    rr_cache = {}

    def retrieve(tag, src, pool, query, method, k):
        n = len(pool)
        bm = BM25Retriever.from_documents(pool)
        bm.k = min(50, n)
        bm_hits = bm.invoke(query)
        qv = np.asarray(emb.embed_query(query), dtype=np.float32)
        order = np.argsort(-(doc_vecs(tag, src, pool) @ qv))[:50]
        dn = [pool[j] for j in order]
        if method == "bm25":
            return bm_hits[:k]
        if method == "dense":
            return dn[:k]
        key = lambda h: (h.metadata.get("source_file"), h.metadata.get("page"), h.page_content[:80])
        if method == "hybrid_rrf":
            sc = collections.defaultdict(float); hm = {}
            for rank, h in enumerate(bm_hits, 1):
                sc[key(h)] += 1.0 / (60 + rank); hm[key(h)] = h
            for rank, h in enumerate(dn, 1):
                sc[key(h)] += 1.0 / (60 + rank); hm[key(h)] = h
            return [hm[x] for x, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]
        ck = (tag, query)
        if ck not in rr_cache:
            seen = {}
            for h in list(bm_hits) + list(dn):
                seen.setdefault(key(h), h)
            cands = list(seen.values())
            s = rer.predict([(query, c.page_content) for c in cands], batch_size=64, show_progress_bar=False)
            rr_cache[ck] = [c for c, _ in sorted(zip(cands, s), key=lambda x: x[1], reverse=True)]
        return rr_cache[ck][:k]

    R = {}
    dump = {}

    def evaluate(tag, pools, size, budgets):
        for method in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
            for bname, k in budgets.items():
                rows = []
                for q in qa:
                    src = q["doc_name"] + ".pdf"
                    pool = pools.get(src, [])
                    if not pool:
                        rows.append(dict(cov=0.0, first=None)); continue
                    hits = retrieve(tag, src, pool, q["question"], method, k)
                    spans = [e["evidence_text"] for e in q["evidence"] if e.get("evidence_text")]
                    served = "\n".join(h.page_content for h in hits)
                    cov = sum(span_score(s, served) for s in spans) / len(spans)
                    per = [sum(span_score(s, h.page_content) for s in spans) / len(spans) for h in hits]
                    first = next((i for i, v in enumerate(per, 1) if v >= TAU), None)
                    rows.append(dict(cov=cov, first=first))
                    if tag == "stored512" and method == "hybrid_rerank" and bname == "top8":
                        dump[q["financebench_id"]] = [h.page_content for h in hits]
                n = len(rows)
                res = dict(n=n, k=k, coverage=100 * sum(r["cov"] for r in rows) / n,
                           served=100 * sum(r["cov"] >= TAU for r in rows) / n,
                           mrr=sum((1 / r["first"]) if r["first"] else 0 for r in rows) / n)
                for kk in (1, 3, 5, 8):
                    res["r@%d" % kk] = 100 * sum(1 for r in rows if r["first"] and r["first"] <= kk) / n
                R["%s|%s|%s" % (tag, method, bname)] = res
                print(tag, method, bname, "served %.1f cov %.1f mrr %.3f" % (res["served"], res["coverage"], res["mrr"]), flush=True)
        json.dump(R, open("/out/retrieval_ablation_v2.json", "w"), indent=1)
        out_vol.commit()

    # 1) stored index, 512, top-8 only; must reproduce the study's cache
    evaluate("stored512", stored, 512, {"top8": 8})
    cache = {}
    for l in open("/vol/retrievals_v3.jsonl"):
        r = json.loads(l)
        cache[r["qid"]] = [c["text"] if isinstance(c, dict) else c for c in r["chunks"]]
    same_order = same_set = missing = 0
    for qid, got in dump.items():
        ref = cache.get(qid)
        if ref is None:
            missing += 1; continue
        same_order += got == ref
        same_set += set(got) == set(ref)
    chk = dict(questions=len(dump), missing_in_cache=missing, identical_ordered=same_order, identical_as_set=same_set)
    print("CACHE CHECK", chk, flush=True)
    R["cache_check"] = chk
    json.dump(R, open("/out/retrieval_ablation_v2.json", "w"), indent=1)
    out_vol.commit()

    # 2) rebuilt chunks at each size
    for size in SIZES:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=size // 8,
            length_function=lambda t: len(enc.encode(t)),
            separators=["\n\n", "\n", ". ", " ", ""])
        pools = {src: (splitter.split_documents(pg) if pg else []) for src, pg in pages.items()}
        R["rebuilt%d|chunks" % size] = sum(len(v) for v in pools.values())
        budgets = {"top8": 8, "equal_context": max(1, int(round(8 * 512 / size)))}
        if size == 512:
            budgets = {"top8": 8}
        evaluate("rebuilt%d" % size, pools, size, budgets)
    return R


@app.local_entrypoint()
def main():
    R = run.remote()
    print("done", list(R)[:3])
