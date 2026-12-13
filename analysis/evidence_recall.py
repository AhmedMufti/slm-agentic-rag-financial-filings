# -*- coding: utf-8 -*-
"""Evidence-level retrieval evaluation against FinanceBench's own gold spans.

WHY THIS EXISTS. Until now the paper assessed retrieval only indirectly, through
whether the generated answer happened to match the gold answer, which conflates
retrieval quality with generation quality. FinanceBench ships the supporting
evidence span for every one of its 150 questions (field `evidence_text`, plus
`evidence_page_num`). That lets us ask the retrieval question directly and
without any language model in the loop: was the evidence the question needs
actually placed in front of the generator?

WHAT IS MEASURED
  union recall      fraction of the gold evidence recoverable from the UNION of
                    the chunks served. This is the honest answer to "was the
                    evidence retrieved at all", because a 512-token chunk can
                    hold only part of a 1,271-character span.
  best-chunk recall the same quantity against the single best chunk, which is
                    what matters if the generator attends to one passage.
  first hit rank    1-based rank of the earliest chunk clearing the threshold,
                    and the reciprocal of it, giving MRR.
  page recall       whether any served chunk carries the evidence page marker.
                    Secondary and reported with its own coverage, because the
                    marker is parsed out of the extracted text and is not
                    always present.

MATCHING. Character 5-grams rather than tokens. Financial evidence is dense with
numbers, punctuation and broken line-wrapping from PDF extraction, and token
sets are brittle under all three. Containment (how much of the evidence appears
in the candidate) is the right asymmetric measure here, not Jaccard: a long
chunk that fully contains a short span should score 1.0, not be penalised for
its length.

    python evidence_recall.py [--threshold 0.5]
"""
import io, json, glob, os, re, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
QA = os.path.join(MR, "data", "financebench_open_source.jsonl")
ARMS = {
    "unfiltered agentic + naive": ("results_final", "results_gemma"),
    "doc-filtered agentic": ("results_docfilter",),
}
N = 5  # character n-gram size


def norm(s):
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9.%$()-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grams(s):
    s = norm(s)
    if len(s) < N:
        return set()
    return {s[i:i + N] for i in range(len(s) - N + 1)}


def containment(need, hay_grams):
    """Fraction of `need`'s n-grams present in `hay_grams`."""
    g = grams(need)
    if not g:
        return 0.0
    return len(g & hay_grams) / len(g)


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def load_gold():
    gold = {}
    for line in io.open(QA, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        ev = r.get("evidence") or []
        gold[r["financebench_id"]] = dict(
            texts=[e.get("evidence_text", "") for e in ev if e.get("evidence_text")],
            pages=[e.get("evidence_page_num") for e in ev
                   if e.get("evidence_page_num") is not None],
            qtype=r.get("question_type", "unknown"))
    return gold


PAGE_RE = re.compile(r"page\s+(\d{1,4})\b", re.I)


def pages_in(chunk):
    return {int(m.group(1)) for m in PAGE_RE.finditer(chunk or "")}


def main():
    thr = 0.5
    if "--threshold" in sys.argv:
        thr = float(sys.argv[sys.argv.index("--threshold") + 1])
    gold = load_gold()
    SUMMARY = {}
    print("gold questions with evidence: %d" % sum(1 for g in gold.values() if g["texts"]))
    print("match: character %d-gram containment, hit threshold %.2f\n" % (N, thr))

    for arm, dirs in ARMS.items():
        cells = {}
        for d in dirs:
            for f in glob.glob(os.path.join(MR, d, "*.jsonl")):
                for line in io.open(f, encoding="utf-8"):
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        cells[(r["qid"], r["model"], r["pipeline"])] = r
        if not cells:
            continue
        print("=" * 78)
        print(arm.upper())
        print("=" * 78)

        rows = []
        for (qid, model, pipe), cell in cells.items():
            g = gold.get(qid)
            if not g or not g["texts"]:
                continue
            ctxs = cell.get("contexts") or []
            union_g = set()
            for c in ctxs:
                union_g |= grams(c)
            per_chunk = [set()] * 0
            chunk_grams = [grams(c) for c in ctxs]
            # a question may carry several evidence spans; average over them
            u_rec, b_rec, ranks = [], [], []
            for t in g["texts"]:
                u_rec.append(containment(t, union_g))
                best, rank = 0.0, None
                for i, cg in enumerate(chunk_grams, start=1):
                    c = containment(t, cg)
                    if c > best:
                        best = c
                    if rank is None and c >= thr:
                        rank = i
                b_rec.append(best)
                ranks.append(rank)
            served_pages = set()
            for c in ctxs:
                served_pages |= pages_in(c)
            page_hit = (bool(g["pages"]) and bool(served_pages)
                        and bool(set(g["pages"]) & served_pages))
            first = [r for r in ranks if r]
            rows.append(dict(model=model, pipe=pipe, qtype=g["qtype"],
                             n_ctx=len(ctxs),
                             union=sum(u_rec) / len(u_rec),
                             best=sum(b_rec) / len(b_rec),
                             rank=min(first) if first else None,
                             page_hit=page_hit,
                             page_known=bool(g["pages"]) and bool(served_pages)))

        hdr = ("  %-17s %-8s %5s %9s %9s %9s %8s %8s"
               % ("contestant", "pipe", "n", "union", "best", "hit@thr", "MRR", "page"))
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for model in sorted({r["model"] for r in rows}):
            for pipe in ("naive", "agentic"):
                sel = [r for r in rows if r["model"] == model and r["pipe"] == pipe]
                if not sel:
                    continue
                n = len(sel)
                hit = sum(1 for r in sel if r["union"] >= thr)
                mrr = sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in sel) / n
                pk = [r for r in sel if r["page_known"]]
                pg = (100.0 * sum(1 for r in pk if r["page_hit"]) / len(pk)) if pk else float("nan")
                print("  %-17s %-8s %5d %8.1f%% %8.1f%% %8.1f%% %8.3f %7.0f%%"
                      % (model, pipe, n,
                         100 * sum(r["union"] for r in sel) / n,
                         100 * sum(r["best"] for r in sel) / n,
                         100.0 * hit / n, mrr, pg))
        # the number that matters most for the paper's argument
        for pipe in ("naive", "agentic"):
            sel = [r for r in rows if r["pipe"] == pipe]
            if not sel:
                continue
            empty = sum(1 for r in sel if r["n_ctx"] == 0)
            hit = sum(1 for r in sel if r["union"] >= thr)
            lo, hi = wilson(hit, len(sel))
            print("\n  %-8s pooled: evidence retrieved in %d/%d = %.1f%% "
                  "[%.1f, %.1f]; served no context at all: %d (%.1f%%)"
                  % (pipe, hit, len(sel), 100.0 * hit / len(sel), lo, hi,
                     empty, 100.0 * empty / len(sel)))
            SUMMARY["%s|%s" % (arm, pipe)] = dict(
                n=len(sel), hit=hit, hit_pct=100.0 * hit / len(sel),
                ci=[lo, hi], empty=empty,
                empty_pct=100.0 * empty / len(sel))
        print()

        print("  by question type (union recall, pooled over contestants):")
        for qt in sorted({r["qtype"] for r in rows}):
            for pipe in ("naive", "agentic"):
                sel = [r for r in rows if r["qtype"] == qt and r["pipe"] == pipe]
                if sel:
                    print("    %-20s %-8s n=%4d  union=%5.1f%%  hit@%.2f=%5.1f%%"
                          % (qt, pipe, len(sel),
                             100 * sum(r["union"] for r in sel) / len(sel), thr,
                             100.0 * sum(1 for r in sel if r["union"] >= thr) / len(sel)))
        print()

    # Persist the headline figures so audit_paper_numbers.py can check the
    # manuscript against them instead of against prose that may have drifted.
    if abs(thr - 0.5) < 1e-9:
        p = os.path.join(HERE, "evidence_recall.json")
        json.dump(SUMMARY, io.open(p, "w", encoding="utf-8"), indent=1)
        print("wrote %s" % os.path.basename(p))

    print("Threshold sensitivity matters here; rerun with --threshold 0.3 and 0.8")
    print("before quoting any single number in the paper.")


if __name__ == "__main__":
    main()
