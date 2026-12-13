"""Evidence-level retrieval metrics on the MAIN grid, with the adopted measure.

Per cell, against FinanceBench's own gold evidence spans (no language model):
  coverage      fact containment of the span in ALL served text (core measure)
  hit@union     coverage >= tau  (the 'evidence served' of the paper)
  best chunk    highest per-chunk fact containment
  first-hit     1-based position of the first served chunk whose per-chunk fact
                containment >= tau; Recall@k = share of cells with first-hit <= k;
                MRR = mean of 1/first-hit (0 when there is none)
  page recall   whether a served chunk carries the gold page marker; reported
                with its coverage because the marker is parsed from extracted text
Pipelines: naive (ranked top-8) and controlled ReAct (seed top-8 then follow-ups).
Outputs: out/retrieval_metrics_main.json and out/retrieval_metrics.tex
"""
import io, json, os, re, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
import core
from core import MODELS, NICE, load_arm, load_gold, wilson, _numbers, _words

TAU = 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
QA = os.path.join(os.path.dirname(HERE), "data", "financebench_open_source.jsonl")
PAGE_RE = re.compile(r"page\s+(\d{1,4})\b", re.I)

gold = load_gold()
pages = {}
for l in io.open(QA, encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        pages[r["financebench_id"]] = {e.get("evidence_page_num") for e in (r.get("evidence") or [])
                                       if e.get("evidence_page_num") is not None}


def span_score(span, text):
    sn, sw = _numbers(text), _words(text)
    nn, ww = _numbers(span), _words(span)
    w_ = len(ww & sw) / len(ww) if ww else 0.0
    return len(nn & sn) / len(nn) if len(nn) >= 3 else w_


def metrics(cell):
    g = gold.get(cell["qid"])
    if not g or not g["texts"]:
        return None
    ctx = cell.get("contexts") or []
    served = "\n".join(ctx)
    cov = sum(span_score(t, served) for t in g["texts"]) / len(g["texts"]) if ctx else 0.0
    per = [sum(span_score(t, c) for t in g["texts"]) / len(g["texts"]) for c in ctx]
    first = next((i for i, s in enumerate(per, 1) if s >= TAU), None)
    sp = set()
    for c in ctx:
        sp |= {int(m.group(1)) for m in PAGE_RE.finditer(c)}
    gp = pages.get(cell["qid"]) or set()
    return dict(cov=cov, best=max(per) if per else 0.0, first=first, n=len(ctx),
                page_known=bool(gp) and bool(sp), page_hit=bool(gp & sp))


cells = {}
for arm in ("rc", "ctl"):
    c, _ = load_arm(arm)
    cells[arm] = c
rows = []
for m in MODELS:
    for pipe, arm in (("naive", "rc" if m in ("qwen3_1_7b", "smollm3_3b", "phi4_mini", "llama3_1_8b") else "ctl"),
                      ("agentic", "ctl")):
        for q in sorted({k[2] for k in cells[arm] if k[0] == m and k[1] == pipe}):
            x = metrics(cells[arm][(m, pipe, q)])
            if x:
                x.update(model=m, pipe=pipe)
                rows.append(x)


def agg(sel):
    n = len(sel)
    if not n:
        return None
    pk = [r for r in sel if r["page_known"]]
    d = dict(n=n, coverage=100 * sum(r["cov"] for r in sel) / n,
             hit=100 * sum(r["cov"] >= TAU for r in sel) / n,
             best=100 * sum(r["best"] for r in sel) / n,
             mrr=sum((1 / r["first"]) if r["first"] else 0 for r in sel) / n,
             page=(100 * sum(r["page_hit"] for r in pk) / len(pk)) if pk else float("nan"),
             page_cov=100 * len(pk) / n)
    for k in (1, 3, 5, 8):
        d["r@%d" % k] = 100 * sum(1 for r in sel if r["first"] and r["first"] <= k) / n
    d["hit_ci"] = list(wilson(sum(r["cov"] >= TAU for r in sel), n))
    return d


R = {}
print("%-14s %-8s %4s %8s %8s %8s %6s %6s %6s %6s %6s %6s" % (
    "contestant", "pipe", "n", "cover", "hit", "bestchk", "R@1", "R@3", "R@5", "R@8", "MRR", "page"))
for m in MODELS + ["ALL"]:
    for pipe in ("naive", "agentic"):
        sel = [r for r in rows if r["pipe"] == pipe and (m == "ALL" or r["model"] == m)]
        d = agg(sel)
        if not d:
            continue
        R["%s|%s" % (m, pipe)] = d
        print("%-14s %-8s %4d %7.1f%% %7.1f%% %7.1f%% %5.1f%% %5.1f%% %5.1f%% %5.1f%% %6.3f %5.0f%%" % (
            NICE.get(m, m), pipe, d["n"], d["coverage"], d["hit"], d["best"], d["r@1"], d["r@3"], d["r@5"],
            d["r@8"], d["mrr"], d["page"]))
print("\npage-marker coverage (share of cells where a page marker could be read):",
      {p: round(R["ALL|%s" % p]["page_cov"], 1) for p in ("naive", "agentic")})
print("pooled evidence served: naive %.1f%% %s  agentic %.1f%% %s" % (
    R["ALL|naive"]["hit"], [round(x, 1) for x in R["ALL|naive"]["hit_ci"]],
    R["ALL|agentic"]["hit"], [round(x, 1) for x in R["ALL|agentic"]["hit_ci"]]))
by_q = collections.defaultdict(list)
for r in rows:
    by_q[(r["pipe"], gold[[k for k in gold][0]]["qtype"] if False else None)].append(r)
json.dump(R, io.open(os.path.join(core.OUT, "retrieval_metrics_main.json"), "w", encoding="utf-8"), indent=1)

# LaTeX table (pooled and per contestant), written next to the other generated tables
T = os.path.join(HERE, "out", "retrieval_metrics.tex")
# Naive retrieval is identical for all contestants (same ranked top-8), so it is one row with
# chunk-level metrics. For the controlled arm the context list holds blocks (the seeded set,
# then each search result), not ranked chunks, so only coverage and 'served' are comparable.
d = R["ALL|naive"]
L = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
     r"Naive retrieval (ranked top-8) & Coverage & Served & R@1 & R@3 & R@5 & R@8 & MRR \\", r"\midrule",
     "All questions & %.1f & %.1f & %.1f & %.1f & %.1f & %.1f & %.3f \\\\" % (
         d["coverage"], d["hit"], d["r@1"], d["r@3"], d["r@5"], d["r@8"], d["mrr"]),
     r"\midrule", r"Controlled ReAct (all served blocks) & Coverage & Served & \multicolumn{4}{l}{} & \\", r"\midrule"]
for m in MODELS + ["ALL"]:
    d = R["%s|agentic" % m]
    L.append("%s & %.1f & %.1f & & & & & \\\\" % ("All six" if m == "ALL" else NICE[m], d["coverage"], d["hit"]))
L += [r"\bottomrule", r"\end{tabular}"]
io.open(T, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("wrote", T)
