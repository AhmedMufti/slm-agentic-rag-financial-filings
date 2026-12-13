# -*- coding: utf-8 -*-
"""Score the two blind annotators against the judges and the deterministic layer.

Three questions, each answered against annotator A, annotator B, and the two
together (an item counts as agreed only where A and B agree):

 1. CORRECTNESS. Does each judge's L1 verdict match the annotator's?
    Every accuracy number in the paper rests on this.
 2. EVIDENCE. Does the deterministic evidence measure (5-gram containment
    >= tau) agree with an annotator's reading of whether the shown excerpts
    contain what is needed? The hierarchy's L2 and L3 rest on this.
 3. OUTCOME. Does the pipeline's full hierarchical outcome match the outcome
    implied by the annotator's three labels, at two granularities?

Also reported: agreement between the annotators, which bounds how well any
rater could do on these labels, and a bootstrap interval for every agreement
rate (items resampled).

    python score_v3.py
"""
import io, json, glob, os, sys, math, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import core  # noqa: E402
from core import load_arm, load_gold, containment_table, resolve, is_correct, JUDGES  # noqa: E402

OUT = os.path.join(HERE, "out")
SEED = 20261122


def load_labels(who):
    out = {}
    for f in sorted(glob.glob(os.path.join(OUT, "labels", "%s_batch_*.json" % who))):
        for r in json.load(io.open(f, encoding="utf-8")):
            out[r["row_id"]] = r
    return out


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan"), 0
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return k, po, n


def boot_ci(pairs, fn, n_boot=5000):
    rng = random.Random(SEED)
    n = len(pairs)
    vals = []
    for _ in range(n_boot):
        s = [pairs[rng.randrange(n)] for _ in range(n)]
        v = fn(s)
        if v == v:
            vals.append(v)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def agree(pairs):
    return 100.0 * sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else float("nan")


def report(name, pairs, with_kappa=True):
    k, po, n = kappa(pairs)
    lo, hi = boot_ci(pairs, agree)
    s = "  %-50s n=%3d  agreement %5.1f%% [%4.1f, %5.1f]" % (name, n, 100 * po, lo, hi)
    if with_kappa:
        kl, kh = boot_ci(pairs, lambda p: kappa(p)[0])
        s += "   kappa %.3f [%.2f, %.2f]" % (k, kl, kh)
    print(s)
    return dict(n=n, agreement=100 * po, ci=[lo, hi], kappa=k)


ABSTENTION_TYPES = {"honest_abstention", "false_abstention"}


def annotator_outcome(lab):
    """Outcome implied by one annotator's three labels, on the same scale as
    core.resolve, using the annotator's evidence reading instead of containment."""
    c, e, t = lab["correct"], lab["evidence_in_excerpts"], lab["error_type"]
    present = e == "yes"
    if c == "ambiguous_gold":
        return "AMBIGUOUS_GOLD"
    if c == "yes":
        return "CORRECT_GROUNDED" if present else "CORRECT_UNGROUNDED"
    if not present:
        return ("EVIDENCE_ABSENT_ABSTAINED" if t in ABSTENTION_TYPES
                else "EVIDENCE_ABSENT_GUESSED")
    return {"numerical_error": "NUMERICAL_ERROR", "wrong_entity": "WRONG_ENTITY",
            "incomplete": "INCOMPLETE", "false_abstention": "FALSE_ABSTENTION",
            "honest_abstention": "FALSE_ABSTENTION",
            "unsupported_claim": "FABRICATION"}.get(t, "FABRICATION")


def coarse(o):
    if o.startswith("CORRECT"):
        return "correct"
    if o.startswith("EVIDENCE_ABSENT"):
        return "wrong, evidence absent"
    if o in ("NO_ANSWER", "AMBIGUOUS_GOLD", "UNJUDGED"):
        return o.lower()
    return "wrong, evidence present"


def main():
    TAGA, TAGB = os.environ.get("ANN_A", "A"), os.environ.get("ANN_B", "B")
    A, B = load_labels(TAGA), load_labels(TAGB)
    key = {r["row_id"]: r for r in json.load(io.open(os.path.join(OUT, os.environ.get("SAMPLE_KEY", "sample_key.json")),
                                                     encoding="utf-8"))}
    print("labels: A=%d  B=%d  sample=%d\n" % (len(A), len(B), len(key)))
    if not A or not B:
        raise SystemExit("need both annotators' labels")

    gold = load_gold()
    cells, judg, cont = {}, {}, {}
    for arm in ("ctl", "rc"):
        c, j = load_arm(arm)
        cells[arm], judg[arm] = c, j
        cont[arm] = containment_table(arm, c, gold) if c else {}

    def locate(k):
        m, pipe, q = k["model"], k["pipeline"], k["qid"]
        for arm in ("ctl", "rc"):
            if (m, pipe, q) in cells[arm]:
                return arm, (m, pipe, q)
        return None, None

    rows = []
    miss = 0
    for rid, k in key.items():
        if rid not in A or rid not in B:
            continue
        arm, ck = locate(k)
        if ck is None:
            continue
        r = dict(rid=rid, arm=arm, key=ck, A=A[rid], B=B[rid],
                 cell=cells[arm][ck], cont=cont[arm].get(ck))
        for jn in JUDGES:
            r[jn] = judg[arm][jn].get(ck)
        if r["judge_llama"] is None or r["judge_qwen"] is None:
            miss += 1
        rows.append(r)
    print("items scored: %d   (items missing a judgment: %d)\n" % (len(rows), miss))
    # The annotator and evidence checks need no judgment, so they use every
    # item; the judge-dependent sections use only items both judges have
    # labelled, and say how many that is.
    all_rows = rows
    rows_j = [r for r in rows if r["judge_llama"] is not None and r["judge_qwen"] is not None]
    R = {"n": len(all_rows), "n_judged": len(rows_j)}
    rows = all_rows

    # ---- annotators against each other
    print("=" * 84 + "\nANNOTATOR A vs ANNOTATOR B (the ceiling for any rater on these labels)\n" + "=" * 84)
    R["A_vs_B"] = {}
    for fld in ("correct", "evidence_in_excerpts", "error_type"):
        R["A_vs_B"][fld] = report(fld, [(r["A"][fld], r["B"][fld]) for r in rows])
    R["A_vs_B"]["outcome"] = report(
        "implied outcome (10-way)", [(annotator_outcome(r["A"]), annotator_outcome(r["B"])) for r in rows])
    R["A_vs_B"]["outcome_coarse"] = report(
        "implied outcome (3-way)",
        [(coarse(annotator_outcome(r["A"])), coarse(annotator_outcome(r["B"]))) for r in rows])

    both = [r for r in rows if r["A"]["correct"] == r["B"]["correct"]]
    print("\n  items where A and B agree on correctness: %d of %d" % (len(both), len(rows)))

    # ---- 1. correctness  (judge-dependent: uses rows_j)
    rows = rows_j
    # recompute: `both` above was taken over every item, including those the
    # judges have not labelled yet, which then counted as "judge says not
    # correct" in the direction table below
    both = [r for r in rows if r["A"]["correct"] == r["B"]["correct"]]
    print(chr(10) + "[sections 1 and 3 use the %d items both judges have labelled]" % len(rows))
    print("\n" + "=" * 84 + "\n1. CORRECTNESS: judge L1 verdict vs annotator (binary: correct yes / not)\n" + "=" * 84)
    R["correctness"] = {}
    for who in ("A", "B"):
        for jn in JUDGES:
            pr = [((r[who]["correct"] == "yes"), bool(is_correct(r["cell"], r[jn]))) for r in rows]
            R["correctness"]["%s|%s" % (who, jn)] = report("annotator %s vs %s" % (who, jn), pr)
    for jn in JUDGES:
        pr = [((r["A"]["correct"] == "yes"), bool(is_correct(r["cell"], r[jn])))
              for r in rows if r["A"]["correct"] == r["B"]["correct"]]
        R["correctness"]["AB|%s" % jn] = report("A and B agree, vs %s" % jn, pr)
    pr = [(bool(is_correct(r["cell"], r["judge_llama"])), bool(is_correct(r["cell"], r["judge_qwen"])))
          for r in rows]
    R["correctness"]["judge|judge"] = report("judge_llama vs judge_qwen", pr)

    # where the judge and BOTH annotators disagree, show the direction
    print("\n  disagreements with the primary judge, by direction (A and B in agreement):")
    d = collections.Counter()
    for r in both:
        a = r["A"]["correct"] == "yes"
        j = bool(is_correct(r["cell"], r["judge_llama"]))
        if a != j:
            d["judge says correct, annotators say not" if j else "judge says not, annotators say correct"] += 1
    for k, v in d.items():
        print("    %-45s %d" % (k, v))
    R["correctness"]["direction"] = dict(d)
    d2 = collections.Counter()
    for r in both:
        a = r["A"]["correct"] == "yes"
        j = bool(is_correct(r["cell"], r["judge_qwen"]))
        if a != j:
            d2["judge says correct, annotators say not" if j else "judge says not, annotators say correct"] += 1
    R["correctness"]["direction_second_judge"] = dict(d2)
    print("    second judge direction:", dict(d2))

    # ---- 2. evidence  (judge-free: uses every item)
    rows = all_rows
    print("\n" + "=" * 84 + "\n2. EVIDENCE: containment >= %.1f vs annotator reading of the excerpts\n" % core.TAU + "=" * 84)
    R["evidence"] = {}
    for who in ("A", "B"):
        pr = [((r[who]["evidence_in_excerpts"] == "yes"), (r["cont"] or 0) >= core.TAU) for r in rows]
        R["evidence"][who] = report("annotator %s (yes) vs containment" % who, pr)
        pr3 = [(r[who]["evidence_in_excerpts"], "yes" if (r["cont"] or 0) >= core.TAU else "no") for r in rows]
        report("annotator %s (3-level, partly counted as no)" % who,
               [("yes" if a == "yes" else "no", b) for a, b in pr3])
    both_e = [r for r in rows if r["A"]["evidence_in_excerpts"] == r["B"]["evidence_in_excerpts"]]
    pr = [((r["A"]["evidence_in_excerpts"] == "yes"), (r["cont"] or 0) >= core.TAU) for r in both_e]
    R["evidence"]["AB"] = report("A and B agree (n above), vs containment", pr)
    # how does the partial class behave?
    print("\n  annotator A evidence label against containment value:")
    for lvl in ("yes", "partly", "no"):
        v = [r["cont"] or 0 for r in rows if r["A"]["evidence_in_excerpts"] == lvl]
        if v:
            print("    %-7s n=%3d  mean containment %.2f   share >= tau %.0f%%"
                  % (lvl, len(v), sum(v) / len(v), 100.0 * sum(1 for x in v if x >= core.TAU) / len(v)))
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        pr = [((r["A"]["evidence_in_excerpts"] == "yes"), (r["cont"] or 0) >= tau) for r in rows]
        k, po, n = kappa(pr)
        print("    tau=%.1f  agreement %.1f%%  kappa %.3f" % (tau, 100 * po, k))
        R["evidence"]["tau_%.1f" % tau] = dict(agreement=100 * po, kappa=k)

    # The error is asymmetric, so report its two halves separately, at the
    # pre-specified tau, for each annotator and by pipeline.
    print(chr(10) + "  error profile at the pre-specified tau = %.1f:" % core.TAU)
    for who in ("A", "B"):
        for label, sel in (("all", rows),
                           ("naive", [r for r in rows if r["key"][1] == "naive"]),
                           ("agentic", [r for r in rows if r["key"][1] == "agentic"])):
            yes = [r for r in sel if r[who]["evidence_in_excerpts"] == "yes"]
            no = [r for r in sel if r[who]["evidence_in_excerpts"] != "yes"]
            sens = 100.0 * sum(1 for r in yes if (r["cont"] or 0) >= core.TAU) / len(yes) if yes else float("nan")
            spec = 100.0 * sum(1 for r in no if (r["cont"] or 0) < core.TAU) / len(no) if no else float("nan")
            rate_a = 100.0 * len(yes) / len(sel) if sel else float("nan")
            rate_c = 100.0 * sum(1 for r in sel if (r["cont"] or 0) >= core.TAU) / len(sel) if sel else float("nan")
            print("    %s %-8s n=%3d  reader says present %5.1f%% | containment says present %5.1f%% "
                  "| catches present %5.1f%% | catches absent %5.1f%%" % (who, label, len(sel), rate_a, rate_c, sens, spec))
            R["evidence"]["profile_%s_%s" % (who, label)] = dict(
                n=len(sel), reader_present=rate_a, containment_present=rate_c, sensitivity=sens, specificity=spec)

    # ---- 3. full outcome  (judge-dependent: uses rows_j)
    rows = rows_j
    print("\n" + "=" * 84 + "\n3. OUTCOME: pipeline hierarchy vs outcome implied by the annotator\n" + "=" * 84)
    R["outcome"] = {}
    for jn in JUDGES:
        for who in ("A", "B"):
            pr10 = [(resolve(r["cell"], r[jn], r["cont"]), annotator_outcome(r[who])) for r in rows]
            pr3 = [(coarse(a), coarse(b)) for a, b in pr10]
            R["outcome"]["%s|%s|10" % (who, jn)] = report("%s vs %s, 10-way" % (who, jn), pr10)
            R["outcome"]["%s|%s|3" % (who, jn)] = report("%s vs %s, 3-way" % (who, jn), pr3)

    # the comparison the paper cares about: does the hierarchy raise agreement
    # with a reader over the flat judged label?
    print("\n  flat judged label vs the same annotator (coarse 3-way), for contrast:")
    FLAT = {"CORRECT": "correct", "CORRECT_UNGROUNDED": "correct",
            "RETRIEVAL_FAILURE_ABSTAINED": "wrong, evidence absent",
            "RETRIEVAL_FAILURE_GUESSED": "wrong, evidence absent"}
    for jn in ("judge_llama", "judge_qwen"):
        pr = []
        for r in rows:
            j = r[jn].get("label_fine") or r[jn].get("label")
            f = FLAT.get(j, "wrong, evidence present")
            pr.append((f, coarse(annotator_outcome(r["A"]))))
        R["outcome"]["flat|%s|3" % jn] = report("flat %s vs A" % jn, pr)
        pr = [(coarse(resolve(r["cell"], r[jn], r["cont"])), coarse(annotator_outcome(r["A"]))) for r in rows]
        R["outcome"]["hier|%s|3" % jn] = report("hierarchy %s vs A" % jn, pr)

    # confusion of the pipeline outcome vs annotator A (primary judge), coarse
    print("\n  confusion, pipeline (rows) vs annotator A (columns), primary judge, 3-way:")
    cf = collections.Counter()
    for r in rows:
        cf[(coarse(resolve(r["cell"], r["judge_llama"], r["cont"])),
            coarse(annotator_outcome(r["A"])))] += 1
    labs = sorted({a for a, _ in cf} | {b for _, b in cf})
    print("    %-26s" % "" + " ".join("%-24s" % l[:24] for l in labs))
    for a in labs:
        print("    %-26s" % a[:26] + " ".join("%-24d" % cf[(a, b)] for b in labs))

    json.dump(R, io.open(os.path.join(OUT, "score_v3.json" if TAGA == "A" else "score_%s_%s.json" % (TAGA, TAGB)), "w", encoding="utf-8"), indent=1)
    print("\nwrote out/score_v3.json")


if __name__ == "__main__":
    main()
