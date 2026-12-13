"""For each cell, check whether the gold answer's distinctive tokens
appear in the retrieved context. If yes for most cells, retrieval is not
the bottleneck and the refusal story holds. If no, the story shifts.

Definition: a cell's retrieval is a 'hit' if at least 60% of the
distinctive tokens (4+ chars, lowercased, deduped) in the gold answer
appear in the concatenation of retrieved chunks.
"""

from __future__ import annotations
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent.parent
RES = ROOT / "results_final"


def tokenize_distinctive(s: str) -> set[str]:
    s = (s or "").lower()
    # Keep alpha-numeric tokens of length >= 4 OR any number-looking token
    toks = re.findall(r"[a-z0-9$%.,]+", s)
    distinctive = set()
    for t in toks:
        # Numbers always distinctive
        if re.search(r"\d", t):
            distinctive.add(t)
        elif len(t) >= 4:
            distinctive.add(t)
    return distinctive


def cell_recall(cell: dict) -> tuple[float, int, int]:
    gold = cell.get("ground_truth", "") or ""
    contexts = cell.get("contexts") or []
    if isinstance(contexts, list):
        ctx = " ".join(contexts)
    else:
        ctx = str(contexts)
    gold_toks = tokenize_distinctive(gold)
    if not gold_toks:
        return (1.0, 0, 0)
    ctx_toks = tokenize_distinctive(ctx)
    hits = sum(1 for t in gold_toks if t in ctx_toks)
    return (hits / len(gold_toks), hits, len(gold_toks))


def audit():
    summary: dict = {}
    for f in sorted(RES.glob("*.jsonl")):
        model_pipeline = {}
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    cell = json.loads(line)
                except Exception:
                    continue
                key = (cell["model"], cell["pipeline"])
                model_pipeline.setdefault(key, []).append(cell)
        for (m, p), cells in model_pipeline.items():
            recalls = [cell_recall(c)[0] for c in cells]
            hit60 = sum(1 for r in recalls if r >= 0.60)
            hit50 = sum(1 for r in recalls if r >= 0.50)
            hit40 = sum(1 for r in recalls if r >= 0.40)
            summary[f"{m}__{p}"] = {
                "n": len(cells),
                "mean_recall": round(sum(recalls)/len(recalls), 3),
                "median_recall": round(sorted(recalls)[len(recalls)//2], 3),
                "pct_hit60": round(hit60 / len(cells), 3),
                "pct_hit50": round(hit50 / len(cells), 3),
                "pct_hit40": round(hit40 / len(cells), 3),
            }
    return summary


if __name__ == "__main__":
    s = audit()
    print(f"{'Cell':42s}  {'n':>4s}  {'mean':>6s}  {'med':>6s}  {'>=60%':>7s}  {'>=50%':>7s}  {'>=40%':>7s}")
    for k, v in sorted(s.items()):
        print(f"{k:42s}  {v['n']:4d}  {v['mean_recall']:.3f}  {v['median_recall']:.3f}  "
              f"{v['pct_hit60']:.3f}  {v['pct_hit50']:.3f}  {v['pct_hit40']:.3f}")
    out = Path(__file__).parent / "out" / "retrieval_audit.json"
    out.write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
