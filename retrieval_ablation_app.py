"""Retrieval-only ablation on FinanceBench (no generation, no judge).

For each of the 150 questions, retrieve top-k chunks from the question's own filing
(as the naive arm does) with
   bm25            BM25 only
   dense           bge-small-en-v1.5 only
   hybrid_rrf      reciprocal-rank fusion of BM25 top-50 and dense top-50, no reranker
   hybrid_rerank   BM25 top-50 + dense top-50 -> bge-reranker-v2-m3 (the study's pipeline)
at chunk sizes 256, 512 (the study's) and 1024 tokens (overlap = size/8), and score the
served text against the gold evidence span with the adopted fact-containment measure.

  MODAL_PROFILE=<account> modal run retrieval_ablation_app.py
Writes analysis/out/retrieval_ablation.json. Cost: a few minutes of one T4.
"""
import json, os
import modal

app = modal.App("retrieval-ablation")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("langchain>=0.3.0", "langchain-community>=0.3.0", "langchain-core>=0.3.0",
                      "langchain-text-splitters>=0.3.0", "pypdf>=5.0.0", "cryptography>=42.0.0",
                      "tiktoken>=0.7.0", "rank-bm25>=0.2.2", "sentence-transformers>=3.2.0",
                      "numpy", "requests"))
GH = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
EMB = "BAAI/bge-small-en-v1.5"
RER = "BAAI/bge-reranker-v2-m3"
SIZES = (1024,)
TAU = 0.5


vol = modal.Volume.from_name("retrieval-ablation-out", create_if_missing=True)


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=3 * 60 * 60,
              volumes={"/out": vol})
def run():
    import re, io, collections, requests, numpy as np, tiktoken
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.retrievers import BM25Retriever
    from sentence_transformers import SentenceTransformer, CrossEncoder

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
    docs_needed = sorted({q["doc_name"] for q in qa})
    print("questions", len(qa), "docs", len(docs_needed))

    os.makedirs("/tmp/pdfs", exist_ok=True)
    pages = {}
    for d in docs_needed:
        p = f"/tmp/pdfs/{d}.pdf"
        if not os.path.exists(p):
            r = requests.get(f"{GH}/pdfs/{d}.pdf", timeout=120)
            r.raise_for_status()
            open(p, "wb").write(r.content)
        try:
            pages[d] = PyPDFLoader(p).load()
        except Exception as e:
            print("bad pdf", d, e)
            pages[d] = []
    print("pdfs parsed", sum(1 for v in pages.values() if v))

    enc = tiktoken.get_encoding("cl100k_base")
    emb = SentenceTransformer(EMB, device="cuda")
    rer = CrossEncoder(RER, device="cuda")

    def embed(texts):
        return np.asarray(emb.encode(texts, batch_size=128, normalize_embeddings=True,
                                     show_progress_bar=False), dtype=np.float32)

    RC = {}

    def retrieve(method, pool, pv, query, k):
        n = len(pool)
        bm = BM25Retriever.from_documents(pool)
        bm.k = min(50, n)
        bm_hits = bm.invoke(query)
        qv = embed([query])[0]
        order = np.argsort(-(pv @ qv))
        dn = [pool[j] for j in order[:50]]
        if method == "bm25":
            return bm.invoke(query)[:k] if False else bm_hits[:k]
        if method == "dense":
            return [pool[j] for j in order[:k]]
        if method == "hybrid_rrf":
            sc = collections.defaultdict(float)
            key = lambda h: (h.metadata.get("page"), h.page_content[:80])
            hm = {}
            for rank, h in enumerate(bm_hits, 1):
                sc[key(h)] += 1.0 / (60 + rank); hm[key(h)] = h
            for rank, h in enumerate(dn, 1):
                sc[key(h)] += 1.0 / (60 + rank); hm[key(h)] = h
            return [hm[x] for x, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]
        seen = {}
        for h in list(bm_hits) + list(dn):
            seen.setdefault((h.metadata.get("page"), h.page_content[:80]), h)
        ck = (query, n)
        if ck not in RC:
            cands = list(seen.values())
            s = rer.predict([(query, c.page_content) for c in cands], batch_size=16, show_progress_bar=False)
            RC[ck] = [c for c, _ in sorted(zip(cands, s), key=lambda x: x[1], reverse=True)]
        return RC[ck][:k]

    R = {}
    if os.path.exists('/out/retrieval_ablation.json'):
        R = json.load(open('/out/retrieval_ablation.json'))
    for size in SIZES:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=size // 8,
            length_function=lambda t: len(enc.encode(t)),
            separators=["\n\n", "\n", ". ", " ", ""])
        pools, vecs = {}, {}
        nchunks = 0
        for d, pg in pages.items():
            ch = splitter.split_documents(pg)
            for c in ch:
                c.metadata["source_file"] = d
            pools[d] = ch
            vecs[d] = embed([c.page_content for c in ch]) if ch else np.zeros((0, 384), np.float32)
            nchunks += len(ch)
        print("chunk size", size, "chunks", nchunks, flush=True)
        budgets = {"top8": 8, "equal_context": max(1, int(round(8 * 512 / size)))}
        for method in ("hybrid_rerank",):
            for bname, k in budgets.items():
                if bname == "equal_context" and size == 512:
                    continue
                rows = []
                for q in qa:
                    pool = pools[q["doc_name"]]
                    if not pool:
                        rows.append(dict(cov=0.0, first=None)); continue
                    hits = retrieve(method, pool, vecs[q["doc_name"]], q["question"], k)
                    spans = [e["evidence_text"] for e in q["evidence"] if e.get("evidence_text")]
                    served = "\n".join(h.page_content for h in hits)
                    cov = sum(span_score(s, served) for s in spans) / len(spans)
                    per = [sum(span_score(s, h.page_content) for s in spans) / len(spans) for h in hits]
                    first = next((i for i, v in enumerate(per, 1) if v >= TAU), None)
                    rows.append(dict(cov=cov, first=first))
                n = len(rows)
                res = dict(n=n, k=k, chunks=None,
                           coverage=100 * sum(r["cov"] for r in rows) / n,
                           served=100 * sum(r["cov"] >= TAU for r in rows) / n,
                           mrr=sum((1 / r["first"]) if r["first"] else 0 for r in rows) / n)
                for kk in (1, 3, 5, 8):
                    res["r@%d" % kk] = 100 * sum(1 for r in rows if r["first"] and r["first"] <= kk) / n
                R["%d|%s|%s" % (size, method, bname)] = res
                print(size, method, bname, "served %.1f cov %.1f mrr %.3f" % (res["served"], res["coverage"], res["mrr"]), flush=True)
        R["%d|chunks" % size] = nchunks
        json.dump(R, open("/out/retrieval_ablation.json", "w"), indent=1)
        vol.commit()
    return R


@app.local_entrypoint()
def main():
    R = run.remote()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis", "out", "retrieval_ablation.json")
    json.dump(R, open(out, "w"), indent=1)
    print("wrote", out)
