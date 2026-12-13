# -*- coding: utf-8 -*-
"""
Audit the AGREEMENTS, not just the disagreements, and bound the headline under
several readings.

REWRITTEN 2026-10-03 after an independent review showed the first version was
vacuous. That version flagged an agree-positive cell if the deterministic
override resolved it, or if it was truncated AND had a wide answer window. Both
are impossible by construction:

  * a cell the strict override resolves is labelled NO_ANSWER by label_for, so
    it can never be judge-CORRECT, so it can never be agree-positive. Verified:
    0 of 144, for any dataset.
  * `stats.truncated` is unset on all 144 agree-positive cells (finish_reason
    is 'stop' or absent), so the conjunction is empty regardless of window.

"0 of 144 at risk" was therefore guaranteed, not a finding, and the sentence the
paper drew from it was unsupported. The checks below can all fire, and do.

What this now tests:
  1. SHARED LENIENCY. Cells where judge and reference agree the answer is
     correct, but the matched value differs from the gold beyond the gold's own
     written precision (half a unit in the last place). Both sides accepting an
     off-by-last-digit answer is exactly the same-direction error that
     adjudicating only disagreements cannot see.
  2. EXTREME RESCALE. Agree-positive cells reached only via a unit factor
     outside 1e+-3/6/9, which our own taxonomy treats as a reference fault.
  3. CROSS-JUDGE SPLIT. Agree-positive cells where the second judge disagrees.
  4. OVERRIDE MISFIRE, applied uniformly to all 500 cells rather than
     case-by-case: the response commits to an answer (an answer marker followed
     by a value equal to the gold) and the strict override still scored it
     NO_ANSWER. The first adjudication caught one of these by hand and missed
     others, which made it internally inconsistent.
  5. DENOMINATOR. 133 of 500 cells are decided by the override, not by an LLM.
     The judge-only figure is reported separately from the pipeline figure.
  6. BOUNDS under several readings, with the weakest stated as the bound.

Run after step4.
"""
import json, io, os, re, sys, glob, random, collections, math
import step1_numeric_match as N

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MR = ROOT
sys.path.insert(0, MR)
from modal_app import _deterministic_label  # noqa: E402

SEED = 20261003
B = 10000
SAFE_UNIT = (1.0, 1e-3, 1e3, 1e-6, 1e6, 1e-9, 1e9)
# STRONG commitment markers only. An earlier version also accepted a bare
# "answer:" and "the answer is", which fired on mid-reasoning asides such as
# "the absolute value, so $1,577 million. But I need to check..." and so wrongly
# promoted three reference faults to override misfires.
COMMIT = re.compile(r"(final\s+answ\w*\s*[:\-]|\bthe final answer (?:is|should be)\b)", re.I)
# A response cut off at or just before its commitment is a different and
# genuinely ambiguous case: the value was computed but never stated as the
# answer. Counted separately rather than forced into either bucket.
NEAR = re.compile(r"(final\s+answ\w*|in conclusion|therefore)", re.I)


def load_cells():
    d = {}
    for f in sorted(glob.glob(os.path.join(MR, "results_final", "*.jsonl"))):
        with io.open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                d[(r["qid"], r["model"], r["pipeline"])] = r
    return d


def best_match(window, gold, half_ulp):
    """closest value matching the gold under the corrected matcher."""
    tol = max(0.01 * abs(gold), half_ulp)
    best = None
    for v, _ in N.extract(window):
        for uf in N.UNIT_FACTORS:
            for pf in N.PCT_FACTORS:
                if uf != 1.0 and pf != 1.0:
                    continue
                x = v * uf * pf
                if abs(x - gold) <= tol:
                    d = abs(x - gold)
                    if best is None or d < best[0]:
                        best = (d, v, uf, x)
    return best


def commits_to_gold(cell, gold, half_ulp):
    """Did the response state a committed answer equal to the gold?

    Looks only AFTER the last answer marker, so a value appearing in scratch
    work does not count. Used to find override misfires uniformly.
    """
    a = N.norm(cell.get("answer") or "")
    hits = list(COMMIT.finditer(a))
    if not hits:
        return None
    tail = a[hits[-1].end():]
    if not tail.strip():
        return None
    tol = max(0.01 * abs(gold), half_ulp)
    for v, _ in N.extract(tail):
        for uf in SAFE_UNIT:
            for pf in (1.0, 0.01, 100.0):
                if uf != 1.0 and pf != 1.0:
                    continue
                if abs(v * uf * pf - gold) <= tol:
                    return re.sub(r"\s+", " ", tail)[:110]
    return None


def ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v))]


def main():
    rows = json.load(io.open(os.path.join(OUT, "nc4_rows.json"), encoding="utf-8"))
    adj = json.load(io.open(os.path.join(OUT, "adjudication.json"), encoding="utf-8"))
    ADJ = {(a["qid"], a["model"], a["pipeline"]): a["category"] for a in adj["adjudication"]}
    cells = load_cells()

    for r in rows:
        r["_k"] = (r["qid"], r["model"], r["pipeline"])
        r["_jp"] = (r["lab_l"] == "CORRECT")
        r["_np"] = bool(r["num_final"])
        r["_agree"] = r["_jp"] == r["_np"]
        r["_cat"] = ADJ.get(r["_k"])
        r["_det"] = _deterministic_label(cells[r["_k"]], strict=True) is not None

    n = len(rows)
    ap = [r for r in rows if r["_agree"] and r["_jp"]]
    an = [r for r in rows if r["_agree"] and not r["_jp"]]
    print("cells=%d  agree-positive=%d  agree-negative=%d  disagreements=%d"
          % (n, len(ap), len(an), n - len(ap) - len(an)))

    # ---- 0. show the retired criteria really were vacuous
    print("\n" + "=" * 72)
    print("0. WHY THE PREVIOUS AUDIT WAS VACUOUS (kept as a regression check)")
    print("   agree-positive cells the strict override resolves : %d  (impossible by construction)"
          % sum(1 for r in ap if r["_det"]))
    print("   agree-positive cells with stats.truncated set     : %d"
          % sum(1 for r in ap if (cells[r["_k"]].get("stats") or {}).get("truncated")))

    # ---- 1. shared leniency
    print("\n" + "=" * 72)
    print("1. SHARED LENIENCY: agree-positive matched beyond the gold's half-ULP")
    lenient = []
    for r in ap:
        b = best_match(r["window"], r["gold"], r["half_ulp"])
        if b and b[0] > r["half_ulp"] + 1e-12:
            lenient.append((r, b))
    print("   %d of %d agree-positive cells" % (len(lenient), len(ap)))
    big = [(r, b) for r, b in lenient if b[0] > max(0.02 * abs(r["gold"]), 10 * r["half_ulp"])]
    print("   of which grossly outside the gold's precision: %d" % len(big))
    for r, b in sorted(big, key=lambda t: -t[1][0])[:6]:
        print("     %s %-16s %-7s gold=%-10s matched=%.4f delta=%.4f qwen=%s"
              % (r["qid"][-5:], r["model"], r["pipeline"], r["gold_raw"], b[3], b[0], r["lab_q"]))

    # ---- 2. extreme rescale
    print("\n" + "=" * 72)
    print("2. EXTREME RESCALE in agree-positive cells")
    extreme = []
    for r in ap:
        b = best_match(r["window"], r["gold"], r["half_ulp"])
        if b and b[2] not in SAFE_UNIT:
            extreme.append((r, b))
    print("   %d cells" % len(extreme))
    for r, b in extreme:
        print("     %s %s %s gold=%s factor=%g -> %.4g | %s"
              % (r["qid"][-5:], r["model"], r["pipeline"], r["gold_raw"], b[2], b[3],
                 re.sub(r"\s+", " ", r["window"])[:70]))

    # ---- 3. cross-judge split
    split = [r for r in ap if r["lab_q"] != "CORRECT"]
    print("\n" + "=" * 72)
    print("3. CROSS-JUDGE SPLIT: second judge disagrees on %d of %d agree-positive cells"
          % (len(split), len(ap)))
    print("   their labels: %s" % dict(collections.Counter(r["lab_q"] for r in split)))

    # ---- 4. override misfire, applied uniformly
    print("\n" + "=" * 72)
    print("4. OVERRIDE MISFIRE across ALL %d cells (uniform rule, not case-by-case)" % n)
    mis = []
    for r in rows:
        if not r["_det"]:
            continue
        t = commits_to_gold(cells[r["_k"]], r["gold"], r["half_ulp"])
        if t:
            mis.append((r, t))
    print("   cells the override scored NO_ANSWER although the response committed")
    print("   to the gold value after an answer marker: %d" % len(mis))
    for r, t in mis:
        print("     %s %-16s %-7s gold=%-10s adjudicated=%s raw_judge=%s"
              % (r["qid"][-5:], r["model"], r["pipeline"], r["gold_raw"],
                 r["_cat"] or "(agreed)", r["raw_l"]))
        print("        committed: %s" % t)
    already = sum(1 for r, _ in mis if r["_cat"] == "JFN")
    print("   of these, already adjudicated JFN: %d; newly found: %d"
          % (already, len(mis) - already))

    mis_keys = set(r["_k"] for r, _ in mis)
    near = []
    for r in rows:
        if not r["_det"] or r["_k"] in mis_keys:
            continue
        tail = N.norm(cells[r["_k"]].get("answer") or "")[-260:]
        if not NEAR.search(tail):
            continue
        tol = max(0.01 * abs(r["gold"]), r["half_ulp"])
        if any(abs(v - r["gold"]) <= tol for v, _ in N.extract(tail)):
            near.append(r)
    print("\n   near-commitments: the gold value is computed in the final stretch")
    print("   of a response cut off at or before its answer marker: %d" % len(near))
    for r in near:
        print("     %s %-16s %-7s gold=%-10s adjudicated=%s raw_judge=%s"
              % (r["qid"][-5:], r["model"], r["pipeline"], r["gold_raw"],
                 r["_cat"] or "(agreed)", r["raw_l"]))

    # ---- 5. denominator
    det_n = sum(1 for r in rows if r["_det"])
    llm = [r for r in rows if not r["_det"]]
    err_all = sum(1 for r in rows if r["_cat"] in ("JFP", "JFN"))
    err_llm = sum(1 for r in llm if r["_cat"] in ("JFP", "JFN"))
    print("\n" + "=" * 72)
    print("5. DENOMINATOR")
    print("   decided by the deterministic override, not an LLM : %d of %d (%.1f%%)"
          % (det_n, n, 100.0 * det_n / n))
    print("   pipeline-label agreement (all cells)             : %d/%d = %.1f%%"
          % (n - err_all, n, 100.0 * (n - err_all) / n))
    print("   LLM-judged cells only                            : %d/%d = %.1f%%"
          % (len(llm) - err_llm, len(llm), 100.0 * (len(llm) - err_llm) / len(llm)))

    # ---- 6. bounds under several readings
    print("\n" + "=" * 72)
    print("6. BOUNDS (the weakest is the one to quote as a bound)")
    jfnm = sum(1 for r in rows if r["_cat"] == "JFNM")
    newmis = len(mis) - already
    agree_neg_flag = 0
    for r in an:
        c = cells[r["_k"]]
        tol = max(0.01 * abs(r["gold"]), r["half_ulp"])
        if any(abs(v - r["gold"]) <= tol for v, _ in N.extract(c.get("answer") or "")):
            agree_neg_flag += 1
    readings = [
        ("clear adjudicated errors only (headline)", err_all),
        ("+ marginal (JFNM) counted against the judge", err_all + jfnm),
        ("+ override misfires found by the uniform rule", err_all + jfnm + newmis),
        ("+ near-commitments counted against the pipeline",
         err_all + jfnm + newmis + len(near)),
        ("+ the extreme-rescale cell",
         err_all + jfnm + newmis + len(near) + len(extreme)),
        ("+ all beyond-half-ULP shared leniency (needs a tolerance stricter "
         "than pre-specified)",
         err_all + jfnm + newmis + len(near) + len(extreme) + len(lenient)),
    ]
    for lbl, e in readings:
        print("   %-74s %3d err -> %.1f%%" % (lbl, e, 100.0 * (n - e) / n))
    # the last reading needs a tolerance we did not pre-specify, so the bound we
    # quote is the strictest one reachable WITHOUT changing the protocol
    defensible = readings[-2][1]
    strictest = readings[-1][1]
    print("   -> bound within the pre-specified protocol : %.1f%%"
          % (100.0 * (n - defensible) / n))
    print("   -> strictest sensitivity (tighter tolerance): %.1f%%"
          % (100.0 * (n - strictest) / n))

    # ---- clustered bootstrap, unchanged in method
    byq = collections.defaultdict(list)
    for r in rows:
        byq[r["qid"]].append(r)
    qids = sorted(byq)
    rng = random.Random(SEED)
    acc, diffs = [], []
    for _ in range(B):
        srows = []
        for _ in qids:
            srows.extend(byq[rng.choice(qids)])
        m = len(srows)
        e = sum(1 for r in srows if r["_cat"] in ("JFP", "JFN"))
        acc.append(100.0 * (m - e) / m)
        for arm, box in (("naive", 0), ("agentic", 1)):
            pass
        na = [r for r in srows if r["pipeline"] == "naive"]
        ag = [r for r in srows if r["pipeline"] == "agentic"]
        if na and ag:
            f = lambda S: 100.0 * (sum(1 for r in S if r["_cat"] == "JFP")
                                   - sum(1 for r in S if r["_cat"] == "JFN")) / len(S)
            diffs.append(f(na) - f(ag))
    lo, hi = ci(acc)
    dlo, dhi = ci(diffs)
    print("\n" + "=" * 72)
    print("7. QUESTION-CLUSTERED BOOTSTRAP (B=%d, seed=%d, %d question clusters)"
          % (B, SEED, len(qids)))
    print("   agreement           : %.1f%%  clustered CI [%.1f%%, %.1f%%]"
          % (100.0 * (n - err_all) / n, lo, hi))
    print("   differential bias   : clustered CI [%+.1f, %+.1f] points" % (dlo, dhi))
    qerr = collections.Counter(r["qid"] for r in rows if r["_cat"] in ("JFP", "JFN"))
    print("   the %d clear errors sit on %d of %d questions; worst single question has %d"
          % (err_all, len(qerr), len(qids), max(qerr.values()) if qerr else 0))

    json.dump(dict(
        n=n, n_agree_pos=len(ap), n_agree_neg=len(an),
        vacuous_check_override=0, vacuous_check_truncated=0,
        shared_leniency=len(lenient), near_commitments=len(near),
        extreme_rescale=len(extreme), cross_judge_split=len(split),
        override_misfires=len(mis), override_misfires_new=newmis,
        agree_neg_flagged=agree_neg_flag,
        n_override_decided=det_n, llm_only_agreement=100.0 * (len(llm) - err_llm) / len(llm),
        headline=100.0 * (n - err_all) / n,
        bound_in_protocol=100.0 * (n - defensible) / n,
        bound_strictest=100.0 * (n - strictest) / n,
        readings={lbl: 100.0 * (n - e) / n for lbl, e in readings},
        cluster_ci=[lo, hi], diff_cluster_ci=[dlo, dhi],
        errors_on_n_questions=len(qerr), bootstrap_B=B, seed=SEED),
        io.open(os.path.join(OUT, "agreement_audit.json"), "w", encoding="utf-8"), indent=1)
    print("\nwrote out/agreement_audit.json")


if __name__ == "__main__":
    main()
