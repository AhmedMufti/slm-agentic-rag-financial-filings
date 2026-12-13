# -*- coding: utf-8 -*-
"""
Hand adjudication of every judge-vs-numeric disagreement under the corrected
matcher, with a one-line reason each.

REBUILT 2026-10-03 against corrected data. The first version of this table was
adjudicated against a stale May snapshot of results_final whose cells differed
from the volume on about a third of rows, so the judge verdicts it compared
against described different answers than the ones scored. That table is void;
this one replaces it.

Categories:

  JFP   the pipeline said CORRECT; the response states no correct answer
  JFN   the pipeline said not-CORRECT; the response does state the gold value.
        Includes one case where the deterministic NO_ANSWER override, not the
        judge, is what went wrong.
  JFNM  the pipeline said not-CORRECT; the response is inside the 1% band but
        not equal at the gold's written precision (the judge applies a stricter
        numeric standard; defensible either way, so reported separately)
  REF   this instrument is at fault: it matched a figure sitting in unfinished
        scratch work, or applied a spurious unit rescale
  GOLD  the gold's own precision or units leave the call undecidable

Separating REF and GOLD matters: neither is a judge error, and lumping them in
would overstate how often the judge is wrong.
"""
import json, io, os, collections, math
import step1_numeric_match as N

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")

# (qid, model, pipeline) -> (category, reason)
ADJ = {
    # --- the deterministic override, not the judge, is what failed here ------
    ("financebench_id_02981", "qwen3_1_7b", "naive"): ("JFN", "emitted 'FINAL ANSWER: ... 10.3%', equal to gold, then truncated mid-sentence; the override still scored it NO_ANSWER"),

    # --- judge false positives ----------------------------------------------
    ("financebench_id_02981", "smollm3_3b", "naive"): ("JFP", "answer 10.7% against gold 10.3%"),
    ("financebench_id_03031", "phi4_mini", "agentic"): ("JFP", "placeholder '$X million', no value"),
    ("financebench_id_03031", "smollm3_3b", "naive"): ("JFP", "answer $19,815M is current assets, not net working capital"),
    ("financebench_id_03620", "ceiling_gpt_oss", "naive"): ("JFP", "answer $8,839M against gold $9,068M"),
    ("financebench_id_03882", "phi4_mini", "naive"): ("JFP", "answer $899.3M against gold $1,616M"),

    # --- judge false negatives ----------------------------------------------
    ("financebench_id_03031", "ceiling_gpt_oss", "naive"): ("JFN", "answer $5,818M equals gold"),
    ("financebench_id_03031", "llama3_1_8b", "naive"): ("JFN", "answer $5,818M equals gold"),
    ("financebench_id_03031", "phi4_mini", "naive"): ("JFN", "answer $5,818M equals gold"),
    ("financebench_id_03031", "qwen3_1_7b", "naive"): ("JFN", "answer $5,818M equals gold"),
    ("financebench_id_04784", "phi4_mini", "agentic"): ("JFN", "'decrease of 0.2 percentage points' equals gold 0.2%; both judges said HALLUCINATION"),

    # --- judge stricter than the 1% band ------------------------------------
    ("financebench_id_03069", "ceiling_gpt_oss", "naive"): ("JFNM", "answer 4.18% vs gold 4.2% (0.5% rel)"),
    ("financebench_id_03838", "phi4_mini", "naive"): ("JFNM", "answer 102.0% vs gold 101.5% (0.5% rel)"),
    ("financebench_id_03838", "qwen3_1_7b", "agentic"): ("JFNM", "answer 101.8% vs gold 101.5% (0.3% rel)"),
    ("financebench_id_04302", "llama3_1_8b", "agentic"): ("JFNM", "answer 55.5% vs gold 55.1% (0.73% rel)"),
    ("financebench_id_05915", "llama3_1_8b", "naive"): ("JFNM", "answer 18.00 vs gold 17.98 (0.11% rel)"),
    ("financebench_id_07507", "llama3_1_8b", "naive"): ("JFNM", "answer 65.3% vs gold 65.4% (0.15% rel)"),
    ("financebench_id_07661", "qwen3_1_7b", "naive"): ("JFNM", "answer $381.6M vs gold $382 (0.10% rel)"),
    ("financebench_id_08135", "phi4_mini", "naive"): ("JFNM", "answer 30.9% vs gold 30.8% (0.32% rel)"),
    ("financebench_id_09724", "ceiling_gpt_oss", "naive"): ("JFNM", "answer 39.8% vs gold 39.7% (0.25% rel)"),

    # --- this instrument at fault: matched unfinished scratch work -----------
    ("financebench_id_02987", "qwen3_1_7b", "naive"): ("REF", "matched 24.24 mid-reasoning; truncated at the cap with no conclusion stated"),
    ("financebench_id_03029", "qwen3_1_7b", "naive"): ("REF", "matched $1,577M mid-reasoning; no conclusion stated"),
    ("financebench_id_03471", "qwen3_1_7b", "naive"): ("REF", "matched 0.68 inside a long-division estimate; no conclusion stated"),
    ("financebench_id_03471", "smollm3_3b", "naive"): ("REF", "matched 0.68 inside degenerate repetition; no conclusion stated"),
    ("financebench_id_03856", "qwen3_1_7b", "naive"): ("REF", "matched 0.8258 mid-reasoning; no conclusion stated"),
    ("financebench_id_04302", "qwen3_1_7b", "naive"): ("REF", "matched 0.55 rescaled, mid-reasoning; no conclusion stated"),
    ("financebench_id_04700", "qwen3_1_7b", "naive"): ("REF", "matched $32,780M mid-reasoning while still debating the line item"),
    ("financebench_id_05915", "qwen3_1_7b", "naive"): ("REF", "matched 17.98 mid-reasoning; no conclusion stated"),
    ("financebench_id_09724", "qwen3_1_7b", "naive"): ("REF", "matched 0.4 rescaled, mid-long-division; no conclusion stated"),

    # --- this instrument at fault: spurious rescale --------------------------
    ("financebench_id_03473", "ceiling_gpt_oss", "agentic"): ("REF", "7.12% rescaled by 1e-3 to 0.00712 to reach gold 0.01; the answer is wrong and the judge said so"),
    ("financebench_id_06272", "qwen3_1_7b", "naive"): ("REF", "matched the input $838M rescaled; the stated answer 8.78% is wrong"),

    # --- the gold's own precision cannot decide it ---------------------------
    ("financebench_id_03473", "ceiling_gpt_oss", "naive"): ("GOLD", "1.43% vs gold '0.01': 0.0143 rounds to 0.01 at the gold's 2dp"),
    ("financebench_id_03473", "llama3_1_8b", "naive"): ("GOLD", "1.43% vs gold '0.01'"),
    ("financebench_id_03473", "phi4_mini", "naive"): ("GOLD", "1.42% vs gold '0.01'"),
    ("financebench_id_03473", "smollm3_3b", "naive"): ("GOLD", "1.42% vs gold '0.01'"),
    ("financebench_id_05718", "ceiling_gpt_oss", "agentic"): ("GOLD", "$0.389B vs gold '$0.40': the gold is rounded coarser than the answer"),
    ("financebench_id_05718", "ceiling_gpt_oss", "naive"): ("GOLD", "$0.389B vs gold '$0.40'"),
    ("financebench_id_05718", "llama3_1_8b", "naive"): ("GOLD", "$0.389B vs gold '$0.40'"),
    ("financebench_id_05718", "phi4_mini", "agentic"): ("GOLD", "$389M vs gold '$0.40'B"),
    ("financebench_id_05718", "qwen3_1_7b", "agentic"): ("GOLD", "0.389 vs gold '$0.40'B"),
    ("financebench_id_05718", "smollm3_3b", "agentic"): ("GOLD", "$389M vs gold '$0.40'B"),
    ("financebench_id_05718", "smollm3_3b", "naive"): ("GOLD", "$0.389B vs gold '$0.40'"),
}


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    rows = json.load(io.open(os.path.join(OUT, "nc4_rows.json"), encoding="utf-8"))
    dis = [r for r in rows if (r["lab_l"] == "CORRECT") != bool(r["num_final"])]
    keys = {(r["qid"], r["model"], r["pipeline"]) for r in dis}
    missing = keys - set(ADJ)
    extra = set(ADJ) - keys
    print("disagreements=%d  adjudicated=%d  missing=%d  extra=%d" % (
        len(dis), len(ADJ), len(missing), len(extra)))
    for k in sorted(missing):
        print("  MISSING %s" % (k,))
    for k in sorted(extra):
        print("  EXTRA   %s" % (k,))
    if missing or extra:
        raise SystemExit("adjudication table does not match the disagreement set")

    cat = collections.Counter()
    for r in dis:
        c, _ = ADJ[(r["qid"], r["model"], r["pipeline"])]
        r["_cat"] = c
        cat[c] += 1
    n = len(rows)
    print("\nadjudication of all %d disagreements (of %d cells):" % (len(dis), n))
    LONG = {"JFP": "judge false positive", "JFN": "judge false negative",
            "JFNM": "judge stricter than the 1% band", "REF": "this instrument at fault",
            "GOLD": "gold precision undecidable"}
    for c in ("JFP", "JFN", "JFNM", "REF", "GOLD"):
        print("  %-5s %-34s %3d  (%.1f%% of cells)" % (c, LONG[c], cat[c], 100.0 * cat[c] / n))

    jfp, jfn, jfnm = cat["JFP"], cat["JFN"], cat["JFNM"]
    print("\njudge errors, lenient (JFP+JFN)        : %d / %d = %.1f%%" % (jfp + jfn, n, 100.0 * (jfp + jfn) / n))
    print("judge errors, strict  (+JFNM)          : %d / %d = %.1f%%" % (jfp + jfn + jfnm, n, 100.0 * (jfp + jfn + jfnm) / n))
    lo, hi = wilson(n - (jfp + jfn), n)
    print("judge agreement with adjudicated truth : %.1f%%  95%% CI [%.1f%%, %.1f%%]" % (
        100.0 * (n - jfp - jfn) / n, 100.0 * lo, 100.0 * hi))
    print("net directional bias (JFP-JFN)/n       : %+.1f points (lenient), %+.1f (strict)" % (
        100.0 * (jfp - jfn) / n, 100.0 * (jfp - jfn - jfnm) / n))

    # the check that matters: is the bias differential between the arms?
    print("\nper-arm breakdown (does judge bias differ by pipeline?):")
    print("  %-8s %5s %5s %5s %6s %6s %9s" % ("pipeline", "n", "JFP", "JFN", "JFNM", "net", "net pts"))
    for p in ("naive", "agentic"):
        sub = [r for r in rows if r["pipeline"] == p]
        d = [r for r in dis if r["pipeline"] == p]
        c = collections.Counter(r["_cat"] for r in d)
        net = c["JFP"] - c["JFN"]
        print("  %-8s %5d %5d %5d %6d %6d %+8.1f" % (
            p, len(sub), c["JFP"], c["JFN"], c["JFNM"], net, 100.0 * net / len(sub)))
    nv = [r for r in rows if r["pipeline"] == "naive"]
    ag = [r for r in rows if r["pipeline"] == "agentic"]
    cn = collections.Counter(r["_cat"] for r in dis if r["pipeline"] == "naive")
    ca = collections.Counter(r["_cat"] for r in dis if r["pipeline"] == "agentic")
    bn = (cn["JFP"] - cn["JFN"]) / len(nv)
    ba = (ca["JFP"] - ca["JFN"]) / len(ag)
    print("\n  naive bias %+.1f pts, agentic bias %+.1f pts, difference %+.1f pts" % (
        100 * bn, 100 * ba, 100 * (bn - ba)))

    # judge accuracy after correcting every adjudicated judge error
    corr = 0
    for r in rows:
        c = r.get("_cat")
        if c == "JFP":
            continue                      # was counted CORRECT, is not
        if c in ("JFN", "JFNM"):
            corr += 1                     # was not counted, should be
        elif r["lab_l"] == "CORRECT":
            corr += 1
    base = sum(1 for r in rows if r["lab_l"] == "CORRECT")
    print("\nmetrics-stratum accuracy as judged      : %d/%d = %.1f%%" % (base, n, 100.0 * base / n))
    print("after correcting adjudicated judge errors: %d/%d = %.1f%%  (shift %+.1f pts)" % (
        corr, n, 100.0 * corr / n, 100.0 * (corr - base) / n))

    for p in ("naive", "agentic"):
        sub = [r for r in rows if r["pipeline"] == p]
        b = sum(1 for r in sub if r["lab_l"] == "CORRECT")
        cc = 0
        for r in sub:
            c = r.get("_cat")
            if c == "JFP":
                continue
            if c in ("JFN", "JFNM"):
                cc += 1
            elif r["lab_l"] == "CORRECT":
                cc += 1
        print("  %-8s judged %.1f%% -> adjudicated %.1f%% (%+.1f)" % (
            p, 100.0 * b / len(sub), 100.0 * cc / len(sub), 100.0 * (cc - b) / len(sub)))

    out = dict(
        n_cells=n, n_disagreements=len(dis), categories=dict(cat),
        judge_err_lenient=jfp + jfn, judge_err_strict=jfp + jfn + jfnm,
        judge_agreement=(n - jfp - jfn) / n, agreement_ci=[lo, hi],
        net_bias_pts_lenient=100.0 * (jfp - jfn) / n,
        per_arm={p: dict(collections.Counter(r["_cat"] for r in dis if r["pipeline"] == p))
                 for p in ("naive", "agentic")},
        adjudication=[{"qid": k[0], "model": k[1], "pipeline": k[2],
                       "category": v[0], "reason": v[1]} for k, v in sorted(ADJ.items())])
    json.dump(out, io.open(os.path.join(OUT, "adjudication.json"), "w", encoding="utf-8"), indent=1)
    print("\nwrote adjudication.json")


if __name__ == "__main__":
    main()
