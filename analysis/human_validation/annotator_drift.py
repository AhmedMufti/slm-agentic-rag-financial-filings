# -*- coding: utf-8 -*-
"""
Did the blind annotator hold one threshold across the 200 items, or did it move?

WHAT THIS FOUND, AND THE MISTAKE IT NEARLY SHIPPED
--------------------------------------------------
Batch 1 (R001-R050) contains 0 of the annotator's 19 correctness dissents from
the judge, against 19 in the other 150 (Fisher p=0.0044). Read on its own that
looks like a rater who started lenient and tightened up, which would make the
pooled 90.5% agreement figure an average over a moving target.

That reading is wrong, and the control that kills it is the JUDGE-VS-JUDGE
comparison, which does not involve the annotator at all:

    batch              1      2      3      4
    Llama vs Qwen      0/50   6/50   8/50   7/50     disagree on correctness
    annotator vs Qwen  0/50   6/50   9/50   7/50

The two 70B judges also agree perfectly on batch 1 and not elsewhere
(p=0.0025), and their full 10-label agreement is 45/50 against 35-36/50. No
property of the annotator can cause the judges to agree with each other, so
batch 1 is simply an easier, less ambiguous draw. Row order is an rng.shuffle
(build_sample.py:211), so that is chance in the draw and not a design flaw.
Selecting "batch 1 vs the rest" after seeing the data also costs a forking-paths
penalty: taking the minimum over four batches puts that p nearer 0.018.

So the dissent pattern is NOT evidence of drift, and the trend test agrees:
dissents across batch order give p=0.235.

WHAT DOES SURVIVE
-----------------
One real, robust shift, on a different quantity. Restricted to the 86 items the
judge called CORRECT, the annotator's use of strict CORRECT rather than
CORRECT_UNGROUNDED falls 81%, 53%, 55%, 30% across the batches (z=-3.38,
p=0.0007; p=0.0034 excluding the ceiling model; it survives Holm over the whole
family of tests here, and a logistic fit adjusting for model, pipeline,
question type, judge label, context length and answer length still leaves a
negative batch coefficient).

That shift moves the GROUNDED/UNGROUNDED distinction, not correctness: both
labels count as correct, which is why the correctness agreement barely moves.
The honest conclusion is therefore narrow. Correctness agreement is sound;
the grounded-versus-ungrounded judgement is not stable enough to report as
validated off one annotator.

Four ordinal points also cannot separate drift over time from variation between
the four annotation sessions, and the series is not monotone (22, 10, 13, 6).
This script says the annotator's threshold differed across batches; it does not
establish that it moved steadily with time.

    python annotator_drift.py [--author path/to/validation_workbook.xlsx]

With --author the same tests, and the same judge-vs-judge control, run on the
author's labels. Run it partway through: a threshold that is still moving can
be fixed by re-reading the early items while there is time.
"""
import io, json, glob, os, sys, math, collections

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
BATCH_SIZE = 50
CEILING = "ceiling_gpt_oss"
AS_CORRECT = {"CORRECT", "CORRECT_UNGROUNDED"}


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def trend(ids, flag, batch):
    """Cochran-Armitage test for a linear trend in `flag` across batch order."""
    x = [batch(r) for r in ids]
    y = [1 if flag(r) else 0 for r in ids]
    n = len(y)
    if n == 0:
        return 0.0, 1.0, 0
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (c - my) for a, c in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    var = my * (1 - my) * sxx
    if var <= 0:                     # a constant flag has no trend to find
        return 0.0, 1.0, n
    z = sxy / math.sqrt(var)
    return z, 2 * (1 - norm_cdf(abs(z))), n


def fisher(a, b, c, d):
    """Two-sided Fisher exact on [[a,b],[c,d]]."""
    lf = lambda k: math.lgamma(k + 1)

    def p_tab(a, b, c, d):
        n = a + b + c + d
        return math.exp(lf(a + b) + lf(c + d) + lf(a + c) + lf(b + d)
                        - lf(n) - lf(a) - lf(b) - lf(c) - lf(d))
    obs = p_tab(a, b, c, d)
    r1, r2, c1 = a + b, c + d, a + c
    tot = 0.0
    for i in range(max(0, c1 - r2), min(r1, c1) + 1):
        p = p_tab(i, r1 - i, c1 - i, r2 - c1 + i)
        if p <= obs * (1 + 1e-9):
            tot += p
    return min(1.0, tot)


def holm(ps):
    """Holm step-down adjusted p-values, returned in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def load_model():
    M = {}
    for f in sorted(glob.glob(os.path.join(OUT, "blind", "labels_batch_*.json"))):
        for rec in json.load(io.open(f, encoding="utf-8")):
            M[str(rec["row_id"]).strip()] = (rec.get("label") or "").strip().upper()
    return M


def load_author(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Labeling"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h or "").strip() for h in rows[0]]
    i_id, i_lab = hdr.index("row_id"), hdr.index("YOUR_LABEL")
    out = {}
    for r in rows[1:]:
        if r and r[i_id] and r[i_lab]:
            out[str(r[i_id]).strip()] = str(r[i_lab]).strip().upper()
    wb.close()
    return out


def judge_control(ids, key, batch, nb):
    """The control that separates 'the rater moved' from 'the items were easier'.

    Neither judge ever saw the annotator, so anything visible here is a
    property of the items in that batch and not of the rater under test.
    """
    print("\n  CONTROL -- the two judges against each other (annotator absent):")
    jd = lambda r: (key[r]["judge_llama"] == "CORRECT") != (key[r]["judge_qwen"] == "CORRECT")
    jf = lambda r: key[r]["judge_llama_fine"] == key[r]["judge_qwen_fine"]
    for b in range(1, nb + 1):
        g = [r for r in ids if batch(r) == b]
        if g:
            print("    batch %d: correctness disagreement %2d/%-3d   full-label agreement %2d/%d"
                  % (b, sum(1 for r in g if jd(r)), len(g),
                     sum(1 for r in g if jf(r)), len(g)))
    g1 = [r for r in ids if batch(r) == 1]
    gr = [r for r in ids if batch(r) != 1]
    if g1 and gr:
        a, c = sum(jd(r) for r in g1), sum(jd(r) for r in gr)
        p = fisher(a, len(g1) - a, c, len(gr) - c)
        print("    batch 1 vs rest: %d/%d vs %d/%d  Fisher p=%.4f" % (a, len(g1), c, len(gr), p))
        if p < 0.05:
            print("    => batch 1 is an easier draw for raters who never met each other.")
            print("       A batch-1 anomaly in the rater under test is therefore NOT")
            print("       evidence that the rater moved.")


def report(name, L, key):
    batch = lambda r: (int(r[1:]) - 1) // BATCH_SIZE + 1
    ids = sorted(L)
    nb = max(batch(r) for r in ids)
    nonceil = [r for r in ids if key[r]["model"] != CEILING]
    judge_correct = [r for r in ids if key[r]["resolved"] == "CORRECT"]
    jc_nonceil = [r for r in judge_correct if key[r]["model"] != CEILING]
    dissent = lambda r: (L[r] in AS_CORRECT) != (key[r]["resolved"] == "CORRECT")

    print("=" * 74)
    print("%s -- %d labels, batches of %d" % (name, len(ids), BATCH_SIZE))
    print("=" * 74)

    hdr = "  %-7s %5s %9s %9s %11s %9s" % ("batch", "n", "CORRECT", "UNGROUND",
                                           "RF_GUESSED", "dissent")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for b in range(1, nb + 1):
        g = [r for r in ids if batch(r) == b]
        if not g:
            continue
        c = collections.Counter(L[r] for r in g)
        print("  %-7d %5d %9d %9d %11d %9d"
              % (b, len(g), c["CORRECT"], c["CORRECT_UNGROUNDED"],
                 c["RETRIEVAL_FAILURE_GUESSED"], sum(1 for r in g if dissent(r))))

    # The grounding threshold is only meaningful where the answer IS correct:
    # among judge-wrong items, "strict CORRECT" is a disagreement, not a
    # threshold choice, so pooling the two confounds the question.
    print("\n  strict CORRECT as a share of the annotator's own correct calls,")
    print("  restricted to items the judge called CORRECT:")
    for b in range(1, nb + 1):
        g = [r for r in judge_correct if batch(r) == b]
        if g:
            s = sum(1 for r in g if L[r] == "CORRECT")
            print("    batch %d: %2d/%2d = %3.0f%%" % (b, s, len(g), 100.0 * s / len(g)))

    TESTS = [
        ("strict CORRECT | judge-correct", lambda r: L[r] == "CORRECT", judge_correct),
        ("strict CORRECT | jc, non-ceiling", lambda r: L[r] == "CORRECT", jc_nonceil),
        ("strict CORRECT, all items", lambda r: L[r] == "CORRECT", ids),
        ("strict CORRECT, non-ceiling", lambda r: L[r] == "CORRECT", nonceil),
        ("CORRECT_UNGROUNDED, all", lambda r: L[r] == "CORRECT_UNGROUNDED", ids),
        ("RF_GUESSED, all", lambda r: L[r] == "RETRIEVAL_FAILURE_GUESSED", ids),
        ("RF_GUESSED, non-ceiling", lambda r: L[r] == "RETRIEVAL_FAILURE_GUESSED", nonceil),
        ("dissents from judge, all", dissent, ids),
        ("dissents from judge, non-ceiling", dissent, nonceil),
    ]
    rows = [(nm,) + trend(sel, flag, batch) for nm, flag, sel in TESTS]
    adj = holm([r[2] for r in rows])

    print("\n  trend across batch order (Cochran-Armitage), Holm-corrected over")
    print("  the %d tests below, because they were all run before choosing any:" % len(rows))
    print("    %-34s %7s %9s %10s %6s" % ("test", "z", "p", "p(Holm)", "n"))
    for (nm, z, p, n), pa in zip(rows, adj):
        mark = "  <-- survives" if pa < 0.05 else ""
        print("    %-34s %+7.2f %9.4f %10.4f %6d%s" % (nm, z, p, pa, n, mark))

    judge_control(ids, key, batch, nb)

    agr = lambda sel: (sum(1 for r in sel if not dissent(r)), len(sel))
    gr = [r for r in ids if batch(r) != 1]
    k, n = agr(ids)
    k1, n1 = agr(gr)
    print("\n  correctness agreement  all batches: %d/%d = %.1f%%" % (k, n, 100.0 * k / n))
    if n1:
        print("                      excluding b1: %d/%d = %.1f%%" % (k1, n1, 100.0 * k1 / n1))
    print("  Report both. The gap is the easy draw in batch 1, not a rater who moved.")
    return dict(n=len(ids), agreement_all=k / n if n else None,
                agreement_excl_b1=(k1 / n1) if n1 else None,
                tests=[dict(name=nm, z=z, p=p, p_holm=pa, n=n_)
                       for (nm, z, p, n_), pa in zip(rows, adj)])


def main():
    key = {r["row_id"]: r for r in json.load(
        io.open(os.path.join(OUT, "sample_key.json"), encoding="utf-8"))}
    mism = [r for r in key if key[r]["resolved"] != key[r]["judge_llama"]]
    print("note: 'resolved' equals the primary (Llama) judge on %d of %d items, so"
          % (len(key) - len(mism), len(key)))
    print("      agreement against 'resolved' is agreement against Llama alone, not")
    print("      against an arbitration of the two judges.\n")

    res = {"model_annotator": report("BLIND MODEL ANNOTATOR", load_model(), key)}

    if "--author" in sys.argv:
        i = sys.argv.index("--author")
        path = (sys.argv[i + 1] if len(sys.argv) > i + 1 and not sys.argv[i + 1].startswith("-")
                else os.path.join(OUT, "validation_workbook.xlsx"))
        A = load_author(path)
        if not A:
            print("\n(no author labels in %s yet)" % os.path.basename(path))
        else:
            # Same provenance check as score_three_way.py: a workbook holding a
            # copy of a model's labels must not be reported under a human's name.
            name = "AUTHOR"
            try:
                from score_three_way import known_model_labels
                for other, nm in known_model_labels():
                    sh = set(A) & set(other)
                    if len(sh) >= 20 and all(A[r] == other[r] for r in sh):
                        name = nm.upper() + " -- NOT a human pass"
                        break
            except Exception:
                pass
            print()
            res["author"] = report(name, A, key)
            if len(A) < 200:
                print("\n  (part-finished: %d of 200. Judge the trends against the" % len(A))
                print("   control block above, not on their own.)")

    json.dump(res, io.open(os.path.join(OUT, "drift_result.json"), "w",
                           encoding="utf-8"), indent=1)
    print("\nwrote out/drift_result.json")


if __name__ == "__main__":
    main()
