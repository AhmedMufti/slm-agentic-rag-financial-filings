"""Judge repeatability: same primary judge, identical inputs, second run (tag jrep).

Compares the first-run labels (judgments_ctl / judgments_rc) with the second-run labels on
the 300 cells in results_jrep. Cells decided deterministically (L0, no answer) are never sent
to the judge and are reported separately.
"""
import io, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import load_arm, is_correct, wilson, MR, _read, _deterministic_label

sys.stdout.reconfigure(encoding="utf-8")
rc, rcj = load_arm("rc")
ctl, ctlj = load_arm("ctl")
first = {}
first.update({k: v for k, v in rcj["judge_llama"].items()})
first.update({k: v for k, v in ctlj["judge_llama"].items()})
second = {}
for r in _read(os.path.join(MR, "judgments_jrep", "judge_llama.jsonl")):
    if not r.get("parse_error"):
        second[(r["cell_model"], r["cell_pipeline"], r["cell_qid"])] = r
cells = {}
for f in os.listdir(os.path.join(MR, "results_jrep")):
    for r in _read(os.path.join(MR, "results_jrep", f)):
        cells[(r["model"], r["pipeline"], r["qid"])] = r

n_det = n_both = fine_flip = bin_flip = 0
c_to_w = w_to_c = 0
miss = 0
by = collections.defaultdict(lambda: [0, 0])
for k, c in cells.items():
    if _deterministic_label(c, strict=True) is not None:
        n_det += 1
        continue
    a, b = first.get(k), second.get(k)
    if a is None or b is None:
        miss += 1
        continue
    n_both += 1
    fa = a.get("label_fine") or a.get("label")
    fb = b.get("label_fine") or b.get("label")
    ca, cb = is_correct(c, a), is_correct(c, b)
    by[(k[0], k[1])][0] += 1
    if fa != fb:
        fine_flip += 1
    if ca != cb:
        bin_flip += 1
        by[(k[0], k[1])][1] += 1
        if ca and not cb:
            c_to_w += 1
        else:
            w_to_c += 1
lo, hi = wilson(bin_flip, n_both)
print("cells in set %d; deterministic (not judged) %d; judged twice %d; missing %d" % (len(cells), n_det, n_both, miss))
print("fine-label changed:  %d / %d = %.1f%%" % (fine_flip, n_both, 100 * fine_flip / n_both))
print("correctness changed: %d / %d = %.1f%%  (95%% Wilson %.1f to %.1f)  correct->wrong %d, wrong->correct %d" % (
    bin_flip, n_both, 100 * bin_flip / n_both, lo, hi, c_to_w, w_to_c))
for g, (n, f) in sorted(by.items()):
    print("  %-12s %-8s n=%3d flips=%d" % (g[0], g[1], n, f))
json.dump(dict(n_set=len(cells), n_det=n_det, n=n_both, fine_flips=fine_flip, bin_flips=bin_flip,
               c_to_w=c_to_w, w_to_c=w_to_c, wilson=[lo, hi]),
          io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "judge_flips.json"), "w"), indent=1)
