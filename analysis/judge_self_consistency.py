# -*- coding: utf-8 -*-
"""
Do the judges obey the labelling rule they were given?

This asks nothing of any external annotator and uses no codebook of ours. It
compares each judge's LABEL against the other two things the SAME judge emitted
in the SAME response: its context_recall score and its free-text rationale.

The prompt the judges were given (JUDGE_SYSTEM_V3, modal_app.py:2158) gates the
two labels on whether the evidence was retrieved at all:

    RETRIEVAL_FAILURE_GUESSED - required evidence is absent AND the model
                                answered anyway.
    HALLUCINATION             - evidence IS present, but the answer asserts
                                something the context contradicts or does not
                                support.

So HALLUCINATION asserts the evidence was present. context_recall is defined in
the same prompt as "context contains the ground-truth aspects". A judge that
labels HALLUCINATION while scoring context_recall at 0.0 has asserted both that
the evidence was there and that it was not, in one response.

WHY THIS MATTERS. Two independent blind frontier annotators both relabelled most
of the judges' HALLUCINATION cells as retrieval failure. That could have been
our codebook steering them, since both read the same one. This script removes
that objection: it is judge-internal, so it cannot be an artefact of our
instrument.

CONTROL. If the judges used context_recall as noise, this would prove nothing.
They do not: on cells they label RETRIEVAL_FAILURE_GUESSED the mean recall is
0.18-0.23, against 0.51-0.61 on HALLUCINATION cells. The scale carries meaning
for them, which is what makes the contradictory cells contradictory.

    python judge_self_consistency.py [--judgments DIR]
"""
import io, json, os, re, sys, glob, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Both dirs by default: judgments_v3 holds the original five contestants and
# judgments_gemma the sixth, added later. The paper reports the six-contestant
# figures, so the default here has to be the union or the audit will compare
# the paper against a five-contestant recomputation and fail for the wrong
# reason.
DEFAULT = [os.path.join(ROOT, "judgments_v3"), os.path.join(ROOT, "judgments_gemma")]

# Phrases in which the judge itself says the evidence was not retrieved. Kept
# narrow on purpose: each has to be about the CONTEXT lacking something, not
# about the answer being wrong.
ABSENT = [
    r"context does not (?:provide|contain|include|mention|specify|state|have)",
    r"context lacks",
    r"not (?:provided|contained|present|available|included|mentioned|stated) in the (?:context|excerpts?|retrieved)",
    r"(?:excerpts?|retrieved context) do(?:es)? not (?:provide|contain|include|mention|specify|state)",
    r"no (?:such )?(?:information|figures?|data|details?) in the (?:context|excerpts?)",
    r"absent from the (?:context|excerpts?)",
    r"cannot be (?:verified|determined|found) (?:from|in) the (?:context|excerpts?)",
    r"context is (?:insufficient|silent)",
    r"missing from the (?:context|excerpts?)",
]
ABSENT_RE = re.compile("|".join(ABSENT), re.I)


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def load(path):
    rows = []
    for ln in io.open(path, encoding="utf-8"):
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("parse_error"):
            continue
        rows.append(r)
    return rows


def recall(r):
    v = (r.get("ragas") or {}).get("context_recall")
    return v if isinstance(v, (int, float)) else None


def main():
    dirs = list(DEFAULT)
    if "--judgments" in sys.argv:
        dirs = [sys.argv[sys.argv.index("--judgments") + 1]]
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        raise SystemExit("none of the judgment dirs exist: %s" % DEFAULT)

    # group the same judge's files across dirs so each judge is one population
    byjudge = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "judge_*.jsonl"))):
            byjudge.setdefault(os.path.basename(f).replace(".jsonl", ""), []).append(f)
    if not byjudge:
        raise SystemExit("no judge_*.jsonl under %s" % dirs)
    print("judgment dirs: %s" % ", ".join(os.path.basename(d) for d in dirs))

    out = {}
    for jf, files in sorted(byjudge.items()):
        rows = []
        for f in files:
            rows.extend(load(f))
        # The deterministic override replaces the judge's own label, so those
        # cells cannot test what the judge decided. Exclude them.
        rows = [r for r in rows if not r.get("deterministic")]
        hal = [r for r in rows if r.get("label_fine") == "HALLUCINATION"]
        rfg = [r for r in rows if r.get("label_fine") == "RETRIEVAL_FAILURE_GUESSED"]

        print("=" * 72)
        print("%s   %d non-deterministic judgments" % (jf, len(rows)))
        print("=" * 72)

        print("  CONTROL -- is context_recall used consistently at all?")
        for nm, g in (("HALLUCINATION", hal), ("RETRIEVAL_FAILURE_GUESSED", rfg)):
            vs = [recall(r) for r in g]
            vs = [v for v in vs if v is not None]
            if vs:
                print("    %-26s n=%4d  mean context_recall = %.3f"
                      % (nm, len(vs), sum(vs) / len(vs)))
        print("    The gap is the control: a judge that scored recall at random")
        print("    would show no difference between these two label groups.")

        scored = [r for r in hal if recall(r) is not None]
        bad = [r for r in scored if recall(r) <= 0.3]
        zero = [r for r in scored if recall(r) == 0.0]
        lo, hi = wilson(len(bad), len(scored))
        print("\n  SIGNAL 1 -- label contradicts the judge's own recall score")
        print("    HALLUCINATION cells with context_recall <= 0.3 : %d / %d = %.1f%%"
              % (len(bad), len(scored), 100.0 * len(bad) / len(scored) if scored else 0))
        print("      95%% CI [%.1f%%, %.1f%%]" % (100 * lo, 100 * hi))
        print("    of those, context_recall exactly 0.0            : %d" % len(zero))
        print("    Its own prompt says HALLUCINATION requires the evidence to be")
        print("    present. A recall of 0.0 says it was not.")

        said = [r for r in hal if ABSENT_RE.search(r.get("rationale") or "")]
        lo2, hi2 = wilson(len(said), len(hal))
        print("\n  SIGNAL 2 -- the rationale itself says the evidence was absent")
        print("    HALLUCINATION cells whose rationale states the context lacked")
        print("    the information: %d / %d = %.1f%%  95%% CI [%.1f%%, %.1f%%]"
              % (len(said), len(hal), 100.0 * len(said) / len(hal) if hal else 0,
                 100 * lo2, 100 * hi2))
        both = [r for r in said if recall(r) is not None and recall(r) <= 0.3]
        print("    and ALSO scored context_recall <= 0.3: %d" % len(both))
        for r in both[:4]:
            print("      [%s/%s] recall=%.1f  %s"
                  % (r.get("cell_model", "?"), r.get("cell_pipeline", "?"),
                     recall(r), (r.get("rationale") or "")[:96]))

        # How much of the headline hallucination rate is at stake
        n_all = len(rows)
        print("\n  WHAT IS AT STAKE")
        print("    HALLUCINATION as labelled              : %d / %d = %.1f%%"
              % (len(hal), n_all, 100.0 * len(hal) / n_all))
        move = set(id(r) for r in bad) | set(id(r) for r in said)
        kept = len(hal) - len(move)
        print("    if every self-contradicting cell were")
        print("    relabelled retrieval failure           : %d / %d = %.1f%%"
              % (kept, n_all, 100.0 * kept / n_all))
        print("    That is a bound, not a correction: it assumes every flagged")
        print("    cell is wrong, which this script does not establish.")

        out[jf] = dict(n=n_all, n_hallucination=len(hal),
                       # n_scored is the denominator the paper quotes: cells
                       # whose recall score actually parsed. It differs from
                       # n_hallucination and conflating the two shifts the
                       # headline share, so store it explicitly.
                       n_hallucination_scored=len(scored),
                       n_recall_contradiction=len(bad), n_recall_zero=len(zero),
                       share_recall_contradiction=(len(bad) / len(scored)
                                                   if scored else None),
                       n_rationale_absent=len(said), n_both=len(both),
                       hallucination_rate=len(hal) / n_all if n_all else None,
                       hallucination_rate_floor=kept / n_all if n_all else None)
        print()

    p = os.path.join(HERE, "judge_self_consistency.json")
    json.dump(out, io.open(p, "w", encoding="utf-8"), indent=1)
    print("wrote %s" % os.path.basename(p))
    print("\nThis does not show the judges are wrong about which answers are")
    print("CORRECT. Correctness agreement with both blind annotators is 88-91%.")
    print("It shows the hallucination-vs-retrieval-failure split is unreliable,")
    print("and the judges' own outputs are the evidence.")


if __name__ == "__main__":
    main()
