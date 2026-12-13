"""Judge repeatability set: 30 original main-grid cells per (small model, arm), seeded.

Cells are copied unchanged from the original main-grid results (naive@2048: rc arm, and
ctl arm for Gemma; controlled agentic: ctl arm) into results_jrep/<model>.jsonl, so the
judge sees exactly the same inputs as the first time. The primary judge is then run on
tag jrep and its labels compared with the originals (repeat_judge_flips.py).
"""
import io, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import load_arm, MR

SLMS = ["qwen3_1_7b", "smollm3_3b", "phi4_mini", "gemma3_4b", "llama3_1_8b"]
rc, rcj = load_arm("rc")
ctl, ctlj = load_arm("ctl")
pool = {}
for k, c in rc.items():
    if k[1] == "naive" and k[0] in SLMS:
        pool[k] = c
for k, c in ctl.items():
    if k[0] in SLMS and (k[1] == "agentic" or (k[1] == "naive" and k[0] == "gemma3_4b")):
        pool[k] = c
rng = random.Random(20261125)
out = os.path.join(MR, "results_jrep")
os.makedirs(out, exist_ok=True)
sel = {}
for m in SLMS:
    rows = []
    for p in ("naive", "agentic"):
        ks = sorted(k for k in pool if k[0] == m and k[1] == p)
        rows += [pool[k] for k in rng.sample(ks, 30)]
        sel[(m, p)] = 30
    with io.open(os.path.join(out, m + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", sum(sel.values()), "cells to", out)
