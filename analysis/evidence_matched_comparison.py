# -*- coding: utf-8 -*-
"""Does the agentic penalty survive once evidence availability is held fixed?

THE OBJECTION THIS ANSWERS. The agentic loop may answer before retrieving
anything, while the naive arm always retrieves. So a naive-versus-agentic
contrast partly measures retrieval POLICY rather than agentic reasoning. The
proper fix is a forced-retrieval agentic arm, which we have not run. This is
the observational substitute, and it is available because
evidence_recall.py scores every cell for whether the gold evidence was
actually placed in front of the generator, with no language model involved.

THE DESIGN. For each (question, contestant) pair we hold evidence availability
fixed by keeping only pairs where BOTH arms cleared the containment threshold.
On that matched stratum the generator had the evidence in both conditions, so a
surviving penalty cannot be attributed to the agent having retrieved less.

WHAT THIS IS NOT. Stratum membership is decided by the agent's own retrieval
behaviour, which is a post-treatment variable. Conditioning on it does not give
a causal estimate and the strata are not exchangeable: the questions on which a
model chooses to search may be easier or harder than the ones it answers
directly. This is a stratified observational comparison, reported because the
alternative is an unquantified confound. It does not replace the forced-
retrieval experiment; it bounds what that experiment could find.

    python evidence_matched_comparison.py [--threshold 0.5]
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
sys.path.insert(0, HERE)
from judged_summary import label_for          # noqa: E402
from evidence_recall import grams, containment, load_gold  # noqa: E402

RESULTS = ("results_final", "results_gemma")
JUDGMENTS = ("judgments_v3", "judgments_gemma")


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tot = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2 * tot)


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def main():
    thr = 0.5
    if "--threshold" in sys.argv:
        thr = float(sys.argv[sys.argv.index("--threshold") + 1])

    gold = load_gold()
    cells = {}
    for d in RESULTS:
        for f in glob.glob(os.path.join(MR, d, "*.jsonl")):
            for line in io.open(f, encoding="utf-8"):
                line = line.strip()
                if line:
                    r = json.loads(line)
                    cells[(r["qid"], r["model"], r["pipeline"])] = r
    J = {}
    for d in JUDGMENTS:
        p = os.path.join(MR, d, "judge_llama.jsonl")
        if os.path.exists(p):
            for line in io.open(p, encoding="utf-8"):
                line = line.strip()
                if line:
                    r = json.loads(line)
                    J[(r["cell_qid"], r["cell_model"], r["cell_pipeline"])] = r

    # per-cell evidence containment, computed once
    cont = {}
    for key, cell in cells.items():
        g = gold.get(key[0])
        if not g or not g["texts"]:
            continue
        union = set()
        for c in cell.get("contexts") or []:
            union |= grams(c)
        cont[key] = sum(containment(t, union) for t in g["texts"]) / len(g["texts"])

    def correct(key):
        if key not in J:
            return None
        v = label_for(cells[key], J[key], strict=True)
        v = v[0] if isinstance(v, tuple) else v
        return v == "CORRECT"

    models = sorted({k[1] for k in cells})
    print("evidence containment threshold tau = %.2f" % thr)
    print("matched stratum = (question, contestant) pairs where BOTH arms")
    print("cleared tau, so the evidence was available in both conditions.\n")

    hdr = ("  %-17s %6s %6s %8s %8s %8s %7s %9s"
           % ("contestant", "all n", "matched", "naive", "agentic", "delta",
              "n->a/a->n", "p"))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    out = {}
    pooled_b = pooled_c = 0
    for m in models:
        qids = sorted({k[0] for k in cells if k[1] == m})
        all_n = matched = 0
        b = c = both = neither = 0
        for q in qids:
            kn, ka = (q, m, "naive"), (q, m, "agentic")
            if kn not in cont or ka not in cont:
                continue
            all_n += 1
            if cont[kn] < thr or cont[ka] < thr:
                continue
            cn, ca = correct(kn), correct(ka)
            if cn is None or ca is None:
                continue
            matched += 1
            if cn and not ca:
                b += 1
            elif ca and not cn:
                c += 1
            elif cn and ca:
                both += 1
            else:
                neither += 1
        if matched == 0:
            print("  %-17s %6d %6d   (no matched pairs at this threshold)"
                  % (m, all_n, 0))
            continue
        acc_n = 100.0 * (both + b) / matched
        acc_a = 100.0 * (both + c) / matched
        p = exact_mcnemar(b, c)
        pooled_b += b
        pooled_c += c
        star = " *" if p < 0.05 else ""
        print("  %-17s %6d %6d %7.1f%% %7.1f%% %+7.1f %4d/%-4d %8.4f%s"
              % (m, all_n, matched, acc_n, acc_a, acc_a - acc_n, b, c, p, star))
        out[m] = dict(all_n=all_n, matched=matched, naive=acc_n, agentic=acc_a,
                      delta=acc_a - acc_n, b=b, c=c, p=p)

    print("\n  pooled discordant pairs: naive-only-correct %d, agentic-only-correct %d,"
          % (pooled_b, pooled_c))
    print("  exact McNemar p = %.6f" % exact_mcnemar(pooled_b, pooled_c))
    print("  (pooled test shown for completeness only; the contestants answer")
    print("   the same questions, so it is anticonservative and the")
    print("   per-contestant rows carry the claim.)")

    n_sig = sum(1 for v in out.values() if v["p"] < 0.05 and v["delta"] < 0)
    print("\n  contestants with a SIGNIFICANT agentic penalty on the matched")
    print("  stratum: %d of %d" % (n_sig, len(out)))
    print("\n  Read this against the unmatched grid, where the penalty is")
    print("  significant for 5 of 6. A penalty that survives matching is not")
    print("  explained by the agent retrieving less.")

    p = os.path.join(HERE, "evidence_matched_%0.2f.json" % thr)
    json.dump(out, io.open(p, "w", encoding="utf-8"), indent=1)
    print("\nwrote %s" % os.path.basename(p))


if __name__ == "__main__":
    main()
