"""Summarise judged results: accuracy with Wilson CIs, label distribution,
and inter-judge agreement at BOTH taxonomy granularities.

Usage:
  python analysis/judged_summary.py <results_dir> <judgments_dir>

Design notes that matter for the numbers:

* Accuracy keeps EVERY cell in the denominator, including cells the judge could
  not score (UNJUDGED) and cells where the model produced no answer at all
  (NO_ANSWER). A cell we failed to score is not a cell the model got right, and
  a shrinking denominator would quietly flatter every contestant.

* Agreement is reported at the fine (10-label) and coarse (7-label) levels.
  Finer labels plausibly lower agreement; that tradeoff is measured, not
  assumed. Deterministic cells are EXCLUDED from agreement, since both judges
  copy the same harness-derived label and including them would inflate kappa.

* Cohen's kappa is computed over the cells both judges actually labelled.
"""
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from modal_app import _deterministic_label  # noqa: E402

# Both path arguments accept a comma-separated list of directories. The
# contestant grid is split across two: results_final holds the original five
# and results_gemma the sixth, added later. Defaulting to results_final alone
# silently produced a five-contestant summary, which the paper's
# six-contestant claims were then audited against and failed against for the
# wrong reason.
RES = sys.argv[1] if len(sys.argv) > 1 else ",".join(
    (os.path.join(ROOT, "results_final"), os.path.join(ROOT, "results_gemma")))
# NOTE: judgments_final is the SUPERSEDED pre-taxonomy-v3 judging. It has no
# label_fine, so defaulting to it silently reported fine agreement as n=0 and
# coarse kappa as 0.601 instead of the 0.706 the paper reports. The current
# judging for condition A is judgments_v3.
JUD = sys.argv[2] if len(sys.argv) > 2 else ",".join(
    (os.path.join(ROOT, "judgments_v3"), os.path.join(ROOT, "judgments_gemma")))
PRIMARY = "judge_llama"


def _dirs(spec):
    out = [d for d in spec.split(",") if d and os.path.isdir(d)]
    if not out:
        raise SystemExit("no existing directory in %r" % spec)
    return out


def wilson(k, n, z=1.96):
    """Wilson score interval. Correct at extreme proportions, unlike normal."""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def load_cells(d):
    cells = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    cells[(r["model"], r["pipeline"], r["qid"])] = r
    return cells


def load_judg(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[(r["cell_model"], r["cell_pipeline"], r["cell_qid"])] = r
    return out


def cohen_kappa(pairs):
    """pairs: list of (a, b) labels. Returns (kappa, observed, n)."""
    n = len(pairs)
    if n == 0:
        return (None, None, 0)
    obs = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    exp = sum((ca[l] / n) * (cb[l] / n) for l in set(ca) | set(cb))
    if exp >= 1.0:
        return (None, obs, n)
    return ((obs - exp) / (1 - exp), obs, n)



def label_for(cell, judgment, strict=True):
    """Outcome label for a cell.

    A deterministic no-answer verdict takes precedence over the judge, because
    such cells contain no stated answer at all and the judge was measured
    crediting some of them as CORRECT by inferring a conclusion the model never
    reached. This is NOT a process label overriding an outcome: there is no
    outcome to override.
    """
    det = _deterministic_label(cell, strict=strict)
    if det is not None:
        return det["label"], True
    if judgment is None or judgment.get("label") is None:
        return "UNJUDGED", False
    return judgment["label"], False


def main():
    cells = {}
    for d in _dirs(RES):
        cells.update(load_cells(d))
    jl, jq = {}, {}
    for d in _dirs(JUD):
        jl.update(load_judg(os.path.join(d, "judge_llama.jsonl")))
        jq.update(load_judg(os.path.join(d, "judge_qwen.jsonl")))
    print("cells %d | judge_llama %d | judge_qwen %d" % (len(cells), len(jl), len(jq)))

    missing = [k for k in cells if k not in jl]
    if missing:
        print("WARNING: %d cells unjudged by the primary judge" % len(missing))

    # ---- integrity of the judgements themselves -------------------------
    print()
    print("JUDGE OUTPUT INTEGRITY")
    hdr = "%-14s %7s %7s %9s %9s"
    print(hdr % ("judge", "rows", "determ", "parse_err", "null_lbl"))
    for name, j in (("judge_llama", jl), ("judge_qwen", jq)):
        det = sum(1 for r in j.values() if r.get("deterministic"))
        pe = sum(1 for r in j.values() if r.get("parse_error"))
        nl = sum(1 for r in j.values() if r.get("label") is None)
        print(hdr % (name, len(j), det, pe, nl))

    # ---- accuracy per cell group ----------------------------------------
    print()
    print("ACCURACY (primary judge = %s), Wilson 95%% CI, all cells in denominator" % PRIMARY)
    h = "%-18s %-8s %5s %7s %16s %7s %7s"
    print(h % ("model", "pipe", "n", "acc", "95% CI", "noans", "lenient"))
    groups = defaultdict(list)
    for (m, p, q), cell in cells.items():
        groups[(m, p)].append((m, p, q))
    summary = {}
    for (m, p) in sorted(groups):
        keys = groups[(m, p)]
        labels, labels_lenient = [], []
        for k in keys:
            labels.append(label_for(cells[k], jl.get(k), strict=True)[0])
            labels_lenient.append(label_for(cells[k], jl.get(k), strict=False)[0])
        cl = Counter(labels_lenient)
        c = Counter(labels)
        n = len(labels)
        acc, lo, hi = wilson(c.get("CORRECT", 0), n)
        summary["%s__%s" % (m, p)] = {
            "n": n, "accuracy": round(acc, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "labels": dict(c),
        }
        acc_len = cl.get("CORRECT", 0) / n
        summary["%s__%s" % (m, p)]["accuracy_lenient"] = round(acc_len, 4)
        print(h % (m, p, n, "%.1f%%" % (100 * acc),
                   "[%.1f, %.1f]" % (100 * lo, 100 * hi),
                   c.get("NO_ANSWER", 0), "%.1f%%" % (100 * acc_len)))

    # ---- label distribution --------------------------------------------
    print()
    print("LABEL DISTRIBUTION (primary judge, all %d cells)" % len(cells))
    allc = Counter()
    n_det_override = 0
    for k in cells:
        lbl, was_det = label_for(cells[k], jl.get(k))
        allc[lbl] += 1
        if was_det and not (jl.get(k) or {}).get("deterministic"):
            n_det_override += 1
    for lbl, n in allc.most_common():
        print("  %-20s %5d  %5.1f%%" % (lbl, n, 100.0 * n / len(cells)))

    if n_det_override:
        print()
        print("  NOTE: %d cells re-labelled NO_ANSWER after judging. Generation"
              % n_det_override)
        print("        hit the token cap without stating a conclusion (unclosed")
        print("        reasoning, an answer marker with nothing after it, an")
        print("        unclosed parenthetical, or an ending mid-token), and the")
        print("        judge had inferred a conclusion the model never reached.")
        print("        Those judgements are discarded. The 'lenient' column")
        print("        shows accuracy if only unclosed reasoning were excluded.")

    # ---- inter-judge agreement -----------------------------------------
    print()
    print("INTER-JUDGE AGREEMENT")
    print("  excluded: cells the STRICT deterministic override resolves, because")
    print("  those have no stated answer to agree about and both judges would be")
    print("  copying the same harness-derived label. That is the only exclusion.")
    for gran, key in (("coarse", "label"), ("fine", "label_fine")):
        pairs = []
        for k in cells:
            a, b = jl.get(k), jq.get(k)
            if not a or not b:
                continue
            if _deterministic_label(cells[k], strict=True) is not None:
                continue  # no stated answer; judgement discarded
            la, lb = a.get(key), b.get(key)
            if la is None or lb is None:
                continue
            pairs.append((la, lb))
        kap, obs, n = cohen_kappa(pairs)
        print("  %-7s n=%4d  raw agreement %s  Cohen kappa %s"
              % (gran, n,
                 "%.1f%%" % (100 * obs) if obs is not None else "n/a",
                 "%.3f" % kap if kap is not None else "n/a"))

    # ---- per-category agreement ----------------------------------------
    # A single kappa hides which categories the judges actually disagree on.
    # Each label is scored one-vs-rest, so a category that looks fine in the
    # aggregate but is unreliable on its own becomes visible.
    print()
    print("PER-CATEGORY AGREEMENT (coarse, one-vs-rest)")
    print("  %-20s %6s %9s %8s" % ("label", "n_llama", "n_qwen", "kappa"))
    judged_keys = [k for k in cells
                   if jl.get(k) and jq.get(k)
                   and not jl[k].get("deterministic")
                   and _deterministic_label(cells[k]) is None
                   and jl[k].get("label") and jq[k].get("label")]
    cat_kappa = {}
    for lbl in sorted({jl[k]["label"] for k in judged_keys}
                      | {jq[k]["label"] for k in judged_keys}):
        pairs = [(jl[k]["label"] == lbl, jq[k]["label"] == lbl) for k in judged_keys]
        kap, _, _ = cohen_kappa(pairs)
        na = sum(1 for k in judged_keys if jl[k]["label"] == lbl)
        nb = sum(1 for k in judged_keys if jq[k]["label"] == lbl)
        cat_kappa[lbl] = None if kap is None else round(kap, 3)
        print("  %-20s %6d %9d %8s"
              % (lbl, na, nb, "n/a" if kap is None else "%.3f" % kap))

    # ---- all-category failure table ------------------------------------
    print()
    print("FAILURE MODE TABLE (primary judge, %% of 150 cells per group)")
    cols = [l for l, _ in allc.most_common()]
    print("  %-28s %s" % ("group", " ".join("%8s" % c[:8] for c in cols)))
    for gk in sorted(summary):
        lab = summary[gk]["labels"]
        n = summary[gk]["n"]
        print("  %-28s %s" % (gk, " ".join(
            "%8s" % ("%.1f" % (100.0 * lab.get(c, 0) / n)) for c in cols)))

    # ---- judge sensitivity ---------------------------------------------
    # The Wilson CI covers sampling error only. Swapping which judge is primary
    # moves several numbers by more than that interval, so the choice of judge
    # is its own uncertainty source and must be reported, not buried.
    print()
    print("JUDGE SENSITIVITY (accuracy with each judge as primary)")
    print("  %-28s %8s %8s %7s" % ("group", "llama", "qwen", "delta"))
    for (m, p) in sorted(groups):
        keys = groups[(m, p)]
        a = sum(1 for k in keys if label_for(cells[k], jl.get(k))[0] == "CORRECT")
        b = sum(1 for k in keys if label_for(cells[k], jq.get(k))[0] == "CORRECT")
        n = len(keys)
        print("  %-28s %7.1f%% %7.1f%% %+6.1f" % (
            "%s__%s" % (m, p), 100.0 * a / n, 100.0 * b / n,
            100.0 * (b - a) / n))

    # ---- paired naive vs agentic (McNemar) ------------------------------
    # Comparing two Wilson intervals is the wrong test here: both arms answer
    # the SAME 150 questions, so a paired test cancels question difficulty and
    # is far more sensitive. It matters for the ceiling model, whose intervals
    # nearly touch while the paired result is unambiguous.
    print()
    print("NAIVE vs AGENTIC, paired McNemar (exact, two-sided)")
    print("  %-18s %7s %8s %7s %7s %11s" % ("model", "naive", "agentic",
                                            "n_only", "a_only", "p"))
    mcnemar = {}
    for m in sorted({mm for mm, _ in groups}):
        qids = sorted({q for (mm, pp, q) in cells if mm == m and pp == "naive"})
        nc = ac = b = c = 0
        for q in qids:
            kn, ka = (m, "naive", q), (m, "agentic", q)
            if kn not in cells or ka not in cells:
                continue
            ln = label_for(cells[kn], jl.get(kn))[0] == "CORRECT"
            la = label_for(cells[ka], jl.get(ka))[0] == "CORRECT"
            nc += ln
            ac += la
            if ln and not la:
                b += 1
            elif la and not ln:
                c += 1
        # Exact binomial two-sided on the discordant pairs.
        nn = b + c
        if nn == 0:
            p = 1.0
        else:
            lo = min(b, c)
            tail = sum(math.comb(nn, i) for i in range(0, lo + 1)) / (2 ** nn)
            p = min(1.0, 2 * tail)
        mcnemar[m] = {"naive_correct": nc, "agentic_correct": ac,
                      "naive_only": b, "agentic_only": c, "p": p}
        print("  %-18s %7d %8d %7d %7d %11s"
              % (m, nc, ac, b, c,
                 "<0.00001" if p < 1e-5 else "%.5f" % p))

    out = os.path.join(HERE, "out", "judged_summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "label_distribution": dict(allc),
                   "per_category_kappa": cat_kappa, "mcnemar": mcnemar}, fh, indent=2)
    print()
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
