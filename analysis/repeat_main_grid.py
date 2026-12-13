"""Repeat of the main grid (small models only), primary judge. Original vs repeat.

Original naive@2048: rc arm (four SLMs), ctl arm (Gemma). Original controlled: ctl arm.
Repeat: results_rcrep (naive, four SLMs), results_ctlrep (controlled agentic, five SLMs;
Gemma naive). Same configuration, same retrieval cache, greedy decoding.
The ceiling model's repeat could not be completed (Groq daily caps / revoked keys).
"""
import io, json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import load_arm, is_correct, wilson, exact_mcnemar, paired_diff_ci, MR, _read

sys.stdout.reconfigure(encoding="utf-8")
SLMS = ["qwen3_1_7b", "smollm3_3b", "phi4_mini", "gemma3_4b", "llama3_1_8b"]


def load_rep(rdir, jdir):
    cells, judg = {}, {}
    for f in glob.glob(os.path.join(MR, rdir, "*.jsonl")):
        for r in _read(f):
            cells[(r["model"], r["pipeline"], r["qid"])] = r
    for r in _read(os.path.join(MR, jdir, "judge_llama.jsonl")):
        if not r.get("parse_error"):
            judg[(r["cell_model"], r["cell_pipeline"], r["cell_qid"])] = r
    return cells, judg


rc, rcj = load_arm("rc")
ctl, ctlj = load_arm("ctl")
orig_cells = {}
orig_j = {}
for k, c in rc.items():
    if k[1] == "naive":
        orig_cells[k] = c
        orig_j[k] = rcj["judge_llama"].get(k)
for k, c in ctl.items():
    if k[1] == "agentic" or (k[1] == "naive" and k[0] == "gemma3_4b"):
        orig_cells[k] = c
        orig_j[k] = ctlj["judge_llama"].get(k)
rep_cells, rep_j = {}, {}
for d, j in (("results_rcrep", "judgments_rcrep"), ("results_ctlrep", "judgments_ctlrep")):
    c, jj = load_rep(d, j)
    for k, v in c.items():
        if k[0] in SLMS:
            rep_cells[k] = v
            rep_j[k] = jj.get(k)


def acc(cells, jud, m, p):
    ks = sorted(k for k in cells if k[0] == m and k[1] == p)
    v = {k[2]: is_correct(cells[k], jud.get(k)) for k in ks}
    return v


out = {"cells": {}, "delta": {}}
print("%-12s %-8s %5s | %6s %6s | %5s %5s | %6s | %s" % ("model", "arm", "n", "orig%", "rep%", "o>r", "r>o", "McNem", "same-answer%"))
accs = {}
for m in SLMS:
    for p in ("naive", "agentic"):
        a = acc(orig_cells, orig_j, m, p)
        b = acc(rep_cells, rep_j, m, p)
        qs = sorted(set(a) & set(b))
        if not qs or any(a[q] is None or b[q] is None for q in qs):
            qs = [q for q in qs if a[q] is not None and b[q] is not None]
        if not qs:
            continue
        n = len(qs)
        ka = sum(a[q] for q in qs)
        kb = sum(b[q] for q in qs)
        x = sum(1 for q in qs if a[q] and not b[q])
        y = sum(1 for q in qs if b[q] and not a[q])
        same = sum(1 for q in qs if (orig_cells[(m, p, q)].get("answer") or "").strip() ==
                   (rep_cells[(m, p, q)].get("answer") or "").strip())
        pv = exact_mcnemar(x, y)
        accs[(m, p)] = (a, b, qs)
        out["cells"]["%s|%s" % (m, p)] = dict(n=n, orig=100 * ka / n, rep=100 * kb / n, orig_only=x, rep_only=y,
                                              mcnemar_p=pv, same_answer=100 * same / n,
                                              flip_rate=100 * (x + y) / n)
        print("%-12s %-8s %5d | %6.1f %6.1f | %5d %5d | %6.3f | %5.1f" % (
            m, p, n, 100 * ka / n, 100 * kb / n, x, y, pv, 100 * same / n))

print("\nAgentic minus naive, per model (percentage points), original vs repeat")
for m in SLMS:
    if (m, "naive") in accs and (m, "agentic") in accs:
        row = {}
        for tag, idx in (("orig", 0), ("rep", 1)):
            an = accs[(m, "naive")][idx]
            ag = accs[(m, "agentic")][idx]
            qs = sorted(set(an) & set(ag))
            d = 100 * (sum(ag[q] for q in qs) - sum(an[q] for q in qs)) / len(qs)
            row[tag] = d
        out["delta"][m] = row
        print("%-12s orig %+5.1f   rep %+5.1f" % (m, row["orig"], row["rep"]))
if out["delta"]:
    mo = sum(r["orig"] for r in out["delta"].values()) / len(out["delta"])
    mr = sum(r["rep"] for r in out["delta"].values()) / len(out["delta"])
    out["delta_mean"] = dict(orig=mo, rep=mr)
    print("mean of five small models: orig %+.2f   rep %+.2f" % (mo, mr))
tot = [v for v in out["cells"].values()]
print("mean flip rate across cells %.1f%%; mean same-answer %.1f%%" % (
    sum(v["flip_rate"] for v in tot) / len(tot), sum(v["same_answer"] for v in tot) / len(tot)))
json.dump(out, io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "repeat_main_grid.json"), "w", encoding="utf-8"), indent=1)
