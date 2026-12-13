# -*- coding: utf-8 -*-
"""A deterministic retrieval gate for the failure taxonomy.

WHY. The judge prompt reserves HALLUCINATION for answers whose supporting
evidence was retrieved, and assigns RETRIEVAL_FAILURE_GUESSED when the evidence
is absent and the model answered anyway. Both judges break that rule, most
visibly on cells the harness served no context at all: 47.4% of the primary
judge's HALLUCINATION labels and 31.2% of the second judge's went to
empty-context cells, while the label the prompt reserves for exactly that case
was used on just 3 of 102 and 5 of 82 such cells. See
judge_self_consistency.py.

WHAT THIS DOES. It enforces the precondition mechanically instead of trusting
the judge to apply it. Rule, in full:

    if the cell was served NO retrieved context, then the required evidence is
    absent as a matter of record, so the label cannot be HALLUCINATION or
    WRONG_ENTITY. It becomes RETRIEVAL_FAILURE_ABSTAINED when the answer
    declines or says the information is missing, and
    RETRIEVAL_FAILURE_GUESSED otherwise.

CORRECT and CORRECT_UNGROUNDED are deliberately left alone. A right answer
given with no context is already distinguished by CORRECT_UNGROUNDED, and
whether that should count as correct is a separate question from the one this
gate settles.

WHAT THIS DOES NOT DO. It does not adjudicate cells that WERE served context.
Deciding whether retrieved chunks contain the gold evidence needs the numeric
matcher in judge_validation/step3_corrected.py for numeric golds, and has no
model-free answer for prose golds. Those cells keep the judge's label, so the
gate is a floor on the correction, not the whole of it.

    python retrieval_gate.py              # report the effect
    python retrieval_gate.py --write DIR  # emit gated judgments to DIR
"""
import io, json, glob, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
RESULTS = ("results_final", "results_gemma")
JUDGMENTS = ("judgments_v3", "judgments_gemma")

UNGATEABLE = {"HALLUCINATION", "WRONG_ENTITY"}

# Phrases by which an answer declines or reports the evidence missing. Kept
# deliberately tight: a false positive here turns a guess into an abstention,
# which flatters the model.
ABSTAIN = re.compile(
    r"\b(?:i (?:do not|don't) (?:have|know)"
    r"|cannot (?:be )?(?:determin|answer|comput|calculat|verif|find)"
    r"|can(?:not|'t) be (?:determined|answered|computed|found)"
    r"|not (?:available|provided|possible to determine)"
    r"|no (?:relevant )?(?:information|context|data|excerpts?)"
    r"|(?:context|excerpts?) (?:do(?:es)? not|don't) (?:contain|provide|include|mention)"
    r"|insufficient (?:information|context|data)"
    r"|unable to (?:determine|answer|compute|find))",
    re.I)


def load_cells():
    out = {}
    for d in RESULTS:
        for f in glob.glob(os.path.join(MR, d, "*.jsonl")):
            for l in io.open(f, encoding="utf-8"):
                l = l.strip()
                if not l:
                    continue
                r = json.loads(l)
                out[(r["qid"], r["model"], r["pipeline"])] = r
    return out


def served_nothing(cell):
    return len(cell.get("contexts") or []) == 0


def gated_label(cell, label):
    """Return the label after the gate, plus whether the gate fired."""
    if label not in UNGATEABLE:
        return label, False
    if not served_nothing(cell):
        return label, False
    ans = cell.get("answer") or ""
    if ABSTAIN.search(ans):
        return "RETRIEVAL_FAILURE_ABSTAINED", True
    return "RETRIEVAL_FAILURE_GUESSED", True


def main():
    cells = load_cells()
    print("cells: %d   served no context: %d (agentic only: %s)"
          % (len(cells), sum(1 for c in cells.values() if served_nothing(c)),
             all(k[2] == "agentic" for k, c in cells.items() if served_nothing(c))))

    write_dir = None
    if "--write" in sys.argv:
        write_dir = sys.argv[sys.argv.index("--write") + 1]
        os.makedirs(write_dir, exist_ok=True)

    for jn in ("judge_llama", "judge_qwen"):
        rows = []
        for d in JUDGMENTS:
            p = os.path.join(MR, d, jn + ".jsonl")
            if os.path.exists(p):
                for l in io.open(p, encoding="utf-8"):
                    l = l.strip()
                    if l:
                        rows.append(json.loads(l))
        live = [r for r in rows if not r.get("parse_error")
                and not r.get("deterministic")]
        before = collections.Counter(r["label_fine"] for r in live)
        fired = 0
        after = collections.Counter()
        for r in live:
            k = (r["cell_qid"], r["cell_model"], r["cell_pipeline"])
            c = cells.get(k)
            if c is None:
                after[r["label_fine"]] += 1
                continue
            new, hit = gated_label(c, r["label_fine"])
            after[new] += 1
            fired += 1 if hit else 0

        n = len(live)
        print("\n" + "=" * 70)
        print("%s   %d non-deterministic cells   gate fired on %d"
              % (jn, n, fired))
        print("=" * 70)
        print("  %-30s %>8s" % ("label", "") if False else
              "  %-30s %8s %8s %9s" % ("label", "before", "after", "delta"))
        keys = sorted(set(before) | set(after),
                      key=lambda k2: -max(before.get(k2, 0), after.get(k2, 0)))
        for k2 in keys:
            b, a = before.get(k2, 0), after.get(k2, 0)
            if b == 0 and a == 0:
                continue
            mark = "  <--" if b != a else ""
            print("  %-30s %7d%% %7d%% %+8d%s"
                  % (k2, round(100.0 * b / n), round(100.0 * a / n), a - b, mark))
        hb = 100.0 * before.get("HALLUCINATION", 0) / n
        ha = 100.0 * after.get("HALLUCINATION", 0) / n
        print("  HALLUCINATION share: %.1f%% -> %.1f%% (a floor; cells that WERE"
              % (hb, ha))
        print("  served context keep the judge's label and are not adjudicated here)")

        if write_dir:
            p = os.path.join(write_dir, jn + ".jsonl")
            with io.open(p, "w", encoding="utf-8", newline="\n") as fh:
                for r in rows:
                    k = (r["cell_qid"], r["cell_model"], r["cell_pipeline"])
                    c = cells.get(k)
                    if c is not None and not r.get("parse_error") \
                            and not r.get("deterministic"):
                        new, hit = gated_label(c, r["label_fine"])
                        if hit:
                            r["label_fine_ungated"] = r["label_fine"]
                            r["label_fine"] = new
                            r["retrieval_gate"] = "fired"
                    fh.write(json.dumps(r) + "\n")
            print("  wrote %s" % p)


if __name__ == "__main__":
    main()
