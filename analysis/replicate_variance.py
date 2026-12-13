# -*- coding: utf-8 -*-
"""
Run-to-run variance of the DOC-FILTERED agentic arm.

This is what the pre-registration's extra runs were for. The paper's existing
reproducibility figures (14.7% of naive and 18.0% of agentic answers changing
under a byte-identical configuration) were measured on the UNFILTERED arm, and
until now the filtered arm's variance was assumed to carry over rather than
measured. That assumption matters, because the doc-filter control's Result 2
rests on a 2.0-point (primary judge) and 4.4-point (second judge) difference: if
the filtered arm's own noise were of that size, those effects would be
indistinguishable from it.

Two families of statistic, deliberately separated:

  * ANSWER CHURN needs no judge at all. It is the share of questions whose
    answer text differs between two executions of an identical configuration.
    Directly comparable to the 14.7%/18.0% already in the paper.
  * ACCURACY DRIFT needs the judge, and is the quantity Result 2 is measured
    in. Reported only for models whose replicate has been judged.

The runs compared are df_s13 (results_docfilter) and df_r2
(results_docfilter_rep). Same caps, same retrieval tag, same doc filter, same
seed label; at temperature 0 the seed cannot matter, so these are replicate
executions rather than different seeds.

    python analysis/replicate_variance.py
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
sys.path.insert(0, HERE)
from judged_summary import label_for  # noqa: E402

RUN_A = (os.path.join(MR, "results_docfilter"), os.path.join(MR, "judgments_docfilter"))
RUN_B = (os.path.join(MR, "results_docfilter_rep"), os.path.join(MR, "judgments_docfilter_rep"))


def load_cells(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with io.open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[(r["qid"], r["model"], r["pipeline"])] = r
    return out


def load_judg(d, nm):
    out = {}
    p = os.path.join(d, nm)
    if os.path.exists(p):
        with io.open(p, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[(r["cell_qid"], r["cell_model"], r["cell_pipeline"])] = r
    return out


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def norm(t):
    return " ".join((t or "").split())


def main():
    A, B = load_cells(RUN_A[0]), load_cells(RUN_B[0])
    models = sorted({k[1] for k in B})
    if not models:
        raise SystemExit("no replicate data in %s" % RUN_B[0])

    print("=" * 78)
    print("ANSWER CHURN  (no judge involved)")
    hdr = "%-14s %6s %9s %9s %18s" % ("contestant", "n", "identical", "changed", "churn 95% CI")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in models:
        ks = sorted(k for k in B if k[1] == m and k in A)
        if not ks:
            continue
        same = sum(1 for k in ks if norm(A[k].get("answer")) == norm(B[k].get("answer")))
        ch = len(ks) - same
        lo, hi = wilson(ch, len(ks))
        print("%-14s %6d %9d %9d   [%.1f%%, %.1f%%]  %.1f%%"
              % (m, len(ks), same, ch, 100 * lo, 100 * hi, 100.0 * ch / len(ks)))
        rows.append(dict(model=m, n=len(ks), identical=same, changed=ch,
                         churn=ch / len(ks), churn_ci=[lo, hi]))

    print("\nfor comparison, the UNFILTERED arm as already reported in the paper:")
    print("   naive 14.7%  agentic 18.0%  (one contestant, one rerun)")

    # behavioural churn, also judge-free
    print("\n" + "=" * 78)
    print("BEHAVIOURAL CHURN (iterations and issued queries)")
    for m in models:
        ks = sorted(k for k in B if k[1] == m and k in A)
        it_same = q_same = n_q = 0
        for k in ks:
            ta = (A[k].get("trajectory") or {})
            tb = (B[k].get("trajectory") or {})
            if ta.get("iterations") == tb.get("iterations"):
                it_same += 1
            qa, qb = ta.get("queries"), tb.get("queries")
            if qa is not None and qb is not None:
                n_q += 1
                if qa == qb:
                    q_same += 1
        print("   %-14s iterations identical %3d/%3d (%.1f%%)%s"
              % (m, it_same, len(ks), 100.0 * it_same / len(ks),
                 "   queries identical %d/%d (%.1f%%)"
                 % (q_same, n_q, 100.0 * q_same / n_q) if n_q else ""))

    # accuracy drift, needs the judge
    print("\n" + "=" * 78)
    print("ACCURACY DRIFT (needs the judge; the unit Result 2 is measured in)")
    jA = load_judg(RUN_A[1], "judge_llama.jsonl")
    jB = load_judg(RUN_B[1], "judge_llama.jsonl")
    if not jB:
        print("   replicate not judged yet (%s absent)." % RUN_B[1])
        print("   Churn above already bounds the arm's instability without a judge.")
    else:
        hdr2 = "%-14s %6s %9s %9s %8s %8s %11s" % (
            "contestant", "n", "run A", "run B", "delta", "disc.", "McNemar p")
        print(hdr2)
        print("-" * len(hdr2))
        for m in models:
            ks = sorted(k for k in B if k[1] == m and k in A and k in jB)
            if not ks:
                continue
            aa = [label_for(A[k], jA.get(k))[0] == "CORRECT" for k in ks]
            bb = [label_for(B[k], jB.get(k))[0] == "CORRECT" for k in ks]
            ca, cb = sum(aa), sum(bb)
            b_only = sum(1 for x, y in zip(aa, bb) if x and not y)
            a_only = sum(1 for x, y in zip(aa, bb) if y and not x)
            print("%-14s %6d %8.1f%% %8.1f%% %+7.1f %4d/%-4d %11.4g"
                  % (m, len(ks), 100.0 * ca / len(ks), 100.0 * cb / len(ks),
                     100.0 * (cb - ca) / len(ks), a_only, b_only,
                     exact_mcnemar(b_only, a_only)))
            for r in rows:
                if r["model"] == m:
                    r.update(acc_a=ca / len(ks), acc_b=cb / len(ks),
                             acc_delta=(cb - ca) / len(ks), n_judged=len(ks),
                             disc_b_only=b_only, disc_a_only=a_only,
                             mcnemar_p=exact_mcnemar(b_only, a_only))
        print("\n   Read this against Result 2's effect sizes of 2.0 and 4.4 points:")
        print("   an aggregate drift materially smaller than those supports treating")
        print("   them as signal; drift of comparable size would not.")

    d = os.path.join(HERE, "out")
    if not os.path.isdir(d):
        os.makedirs(d)
    json.dump(rows, io.open(os.path.join(d, "replicate_variance.json"), "w",
                            encoding="utf-8"), indent=1)
    print("\nwrote out/replicate_variance.json")
    inc = [r["model"] for r in rows if r["n"] < 150]
    if inc:
        print("NOTE: %s replicate is still running; its n is reported as achieved."
              % ", ".join(inc))


if __name__ == "__main__":
    main()
