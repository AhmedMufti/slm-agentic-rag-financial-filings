"""Wilson 95% confidence intervals for proportion estimates. Used to
report uncertainty around accuracy / failure-mode rates in the paper.

Wilson is preferred over Wald for small or extreme proportions (e.g.,
1/150 = 0.7%) because it has correct coverage even when p is near 0 or 1.
"""

from __future__ import annotations
import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (point, low, high) for the Wilson interval.

    Args:
        k: number of successes
        n: number of trials
        z: standard score for the desired confidence (1.96 = 95%)
    """
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low = (centre - spread) / denom
    high = (centre + spread) / denom
    return (p, max(0.0, low), min(1.0, high))


def fmt(k: int, n: int, pct: bool = True) -> str:
    """Pretty string: '0.7% [0.0, 3.7]' for k/n."""
    p, lo, hi = wilson(k, n)
    if pct:
        return f"{p*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"
    return f"{p:.4f} [{lo:.4f}, {hi:.4f}]"


if __name__ == "__main__":
    import json
    from pathlib import Path
    out = Path(__file__).parent / "out" / "summary.json"
    s = json.loads(out.read_text(encoding="utf-8"))
    print(f"{'Cell':42s} {'n':>4s} {'CORRECT (95% Wilson CI)':>30s}")
    for cell, m in sorted(s.items()):
        n = m["n"]
        k = m["failure_distribution"]["CORRECT"]["count"]
        print(f"{cell:42s} {n:4d}  {fmt(k, n):>30s}")
