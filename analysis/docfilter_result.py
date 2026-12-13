"""The pre-registered doc-filter control analysis.

Tests specified in analysis/PREREGISTRATION_docfilter.md BEFORE these results
were seen. Inclusion rule (>=60% ANSWER-directive rate on the unfiltered run):
phi4_mini, ceiling_gpt_oss, smollm3_3b. Excluded: qwen3_1_7b, llama3_1_8b.

  python analysis/docfilter_result.py <unfiltered_dir> <unfiltered_judg> \
                                                   <filtered_dir> <filtered_judg>
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from modal_app import _deterministic_label  # noqa: E402

INCLUDED = ["phi4_mini", "ceiling_gpt_oss", "smollm3_3b"]
EXCLUDED = ["qwen3_1_7b", "llama3_1_8b"]


def load_cells(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[(r["model"], r["pipeline"], r["qid"])] = r
    return out


def load_judg(p):
    out = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[(r["cell_model"], r["cell_pipeline"], r["cell_qid"])] = r
    return out


def correct(cell, j):
    """Same definition used throughout: a trace-determined no-answer overrides
    the judge, because a generation that never states an answer has not
    answered whatever the judge infers from it."""
    if cell is None:
        return None
    if _deterministic_label(cell) is not None:
        return False
    if j is None or j.get("label") is None:
        return False
    return j["label"] == "CORRECT"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def mcnemar(pairs):
    """pairs of (a_correct, b_correct). Exact two-sided binomial on discordants."""
    b = sum(1 for a, c in pairs if a and not c)
    c = sum(1 for a, c in pairs if c and not a)
    n = b + c
    if n == 0:
        return b, c, 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / (2 ** n)
    return b, c, min(1.0, 2 * tail)


def boot_ci(vals, n_boot=5000, seed=7):
    import random
    rng = random.Random(seed)
    if not vals:
        return (None, None)
    m = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(m)] for _ in range(m)) / m)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def main():
    unf_dir, unf_j, fil_dir, fil_j = sys.argv[1:5]
    unf, fil = load_cells(unf_dir), load_cells(fil_dir)
    ju, jf = load_judg(unf_j), load_judg(fil_j)

    print("PRE-REGISTERED DOC-FILTER CONTROL")
    print("included (>=60%% ANSWER rate): %s" % ", ".join(INCLUDED))
    print("excluded (floor-bound)      : %s" % ", ".join(EXCLUDED))
    print()

    # ---- per-model accuracies -------------------------------------------
    print("ACCURACY, agentic arm, seed 13, primary judge")
    h = "%-18s %10s %10s %10s %9s"
    print(h % ("model", "naive", "agent/unfil", "agent/FILT", "filt-unfil"))
    rows = {}
    for m in INCLUDED:
        qids = sorted({q for (mm, pp, q) in fil if mm == m and pp == "agentic"})
        if not qids:
            continue
        nv = [correct(unf.get((m, "naive", q)), ju.get((m, "naive", q))) for q in qids]
        au = [correct(unf.get((m, "agentic", q)), ju.get((m, "agentic", q))) for q in qids]
        af = [correct(fil.get((m, "agentic", q)), jf.get((m, "agentic", q))) for q in qids]
        n = len(qids)
        rows[m] = (qids, nv, au, af)
        print(h % (m, "%.1f%%" % (100 * sum(nv) / n),
                   "%.1f%%" % (100 * sum(au) / n),
                   "%.1f%%" % (100 * sum(af) / n),
                   "%+.1f" % (100 * (sum(af) - sum(au)) / n)))

    # ---- test 1: retrieval-scope effect ---------------------------------
    print()
    print("TEST 1  filtered vs unfiltered agentic (retrieval-scope effect)")
    print("%-18s %6s %6s %7s %12s" % ("model", "f_only", "u_only", "n_disc", "McNemar p"))
    pooled = []
    for m, (qids, nv, au, af) in rows.items():
        pairs = list(zip(af, au))
        pooled += pairs
        b, c, p = mcnemar(pairs)
        print("%-18s %6d %6d %7d %12s"
              % (m, b, c, b + c, "<0.00001" if p < 1e-5 else "%.4f" % p))
    b, c, p = mcnemar(pooled)
    print("%-18s %6d %6d %7d %12s"
          % ("POOLED", b, c, b + c, "<0.00001" if p < 1e-5 else "%.4f" % p))

    # ---- test 2: residual pipeline effect -------------------------------
    print()
    print("TEST 2  filtered agentic vs naive (ReAct effect, retrieval matched)")
    print("%-18s %6s %6s %7s %12s" % ("model", "n_only", "a_only", "n_disc", "McNemar p"))
    pooled2 = []
    for m, (qids, nv, au, af) in rows.items():
        pairs = list(zip(nv, af))
        pooled2 += pairs
        b, c, p = mcnemar(pairs)
        print("%-18s %6d %6d %7d %12s"
              % (m, b, c, b + c, "<0.00001" if p < 1e-5 else "%.4f" % p))
    b, c, p = mcnemar(pooled2)
    print("%-18s %6d %6d %7d %12s"
          % ("POOLED", b, c, b + c, "<0.00001" if p < 1e-5 else "%.4f" % p))

    # ---- test 3: share of the penalty closed ----------------------------
    print()
    print("TEST 3  share of the agentic penalty attributable to retrieval scope")
    tot_n = sum(len(r[0]) for r in rows.values())
    acc_nv = sum(sum(r[1]) for r in rows.values()) / tot_n
    acc_au = sum(sum(r[2]) for r in rows.values()) / tot_n
    acc_af = sum(sum(r[3]) for r in rows.values()) / tot_n
    pen = acc_nv - acc_au
    closed = acc_af - acc_au
    print("  naive              %.1f%%" % (100 * acc_nv))
    print("  agentic unfiltered %.1f%%" % (100 * acc_au))
    print("  agentic FILTERED   %.1f%%" % (100 * acc_af))
    print("  original penalty   %.1f pp" % (100 * pen))
    print("  closed by filter   %.1f pp" % (100 * closed))
    if abs(pen) > 1e-9:
        share = closed / pen
        per_q = []
        for m, (qids, nv, au, af) in rows.items():
            for i in range(len(qids)):
                per_q.append((af[i] - au[i]) - 0.0)
        lo, hi = boot_ci([float(x) for x in per_q])
        print("  SHARE CLOSED       %.1f%%" % (100 * share))
        print("  (bootstrap 95%% CI on the per-question filtered-minus-unfiltered")
        print("   difference: [%+.3f, %+.3f] in proportion terms)" % (lo, hi))

    print()
    print("POWER NOTE: the pre-registration fixed ~5-6 points as the pooled")
    print("detectable effect at this n. An observed effect smaller than that is")
    print("reported as underpowered, NOT as a null.")


if __name__ == "__main__":
    main()
