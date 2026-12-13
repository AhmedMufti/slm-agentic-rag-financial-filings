# -*- coding: utf-8 -*-
"""
Are the judges' self-contradicting HALLUCINATION cells the same cells the paper
describes as "answering without retrieving"?

This matters because the paper currently runs two arguments that turn out to be
the same observation seen from two sides:

  (a) Section 4 (hallucination): most agentic hallucination comes from cells
      where the model never issued a SEARCH, so it answered with no retrieved
      context at all, and the paper calls those cells hallucination.
  (b) judge_self_consistency.py: 30-45% of HALLUCINATION labels carry the
      judge's own context_recall at or near zero, which its prompt says makes
      them RETRIEVAL_FAILURE_GUESSED instead.

If (a) and (b) are the same cells, then the paper's "answering without
retrieving" finding is not a mechanism for hallucination. It is a description of
cells the judges mislabelled, and the correct label for them is retrieval
failure. The paper's own taxonomy table is the source of the confusion: it
defines retrieval_failure as "gold not in retrieved context; model says so or
guesses" and hallucination as "model asserts a fact not in context", and a
guess made with no evidence satisfies both at once. The judge prompt
(modal_app.py:2158) does not have that hole, because it gates hallucination on
the evidence being present.

    python hallucination_vs_nocontext.py
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
sys.path.insert(0, HERE)

RESULTS = os.path.join(MR, "results_final")
JUDG = os.path.join(MR, "judgments_v3")


def load_cells(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for line in io.open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[(r["qid"], r["model"], r["pipeline"])] = r
    return out


def retrieved_nothing(cell):
    """True when the cell was served no context at all.

    This is the same test hallucination_by_search.py uses: the served
    `contexts` list is what the generator actually saw, so an empty list means
    it answered with nothing in front of it. Counting SEARCH: strings in the
    raw record does NOT work -- the turn log echoes the prompt's instructions,
    which mention SEARCH:, so every cell appears to have searched.
    """
    return len(cell.get("contexts") or []) == 0


def recall(j):
    v = (j.get("ragas") or {}).get("context_recall")
    return v if isinstance(v, (int, float)) else None


def low_recall(j, thr=0.3):
    """Careful: context_recall of 0.0 is the most important case and it is
    falsy, so `recall(j) or 1.0` silently drops exactly the cells that matter.
    """
    v = recall(j)
    return v is not None and v <= thr


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    cells = load_cells(RESULTS)
    print("cells loaded: %d" % len(cells))

    for jn in ("judge_llama", "judge_qwen"):
        p = os.path.join(JUDG, jn + ".jsonl")
        if not os.path.exists(p):
            continue
        rows = []
        for line in io.open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("parse_error") or r.get("deterministic"):
                continue
            rows.append(r)

        hal = [r for r in rows if r.get("label_fine") == "HALLUCINATION"]
        print("=" * 72)
        print("%s   HALLUCINATION cells: %d" % (jn, len(hal)))
        print("=" * 72)

        # join to the trajectory
        joined, unmatched = [], 0
        for r in hal:
            k = (r["cell_qid"], r["cell_model"], r["cell_pipeline"])
            c = cells.get(k)
            if c is None:
                unmatched += 1
                continue
            joined.append((r, c))
        print("  joined to a trajectory: %d   unmatched: %d" % (len(joined), unmatched))

        ag = [(r, c) for r, c in joined if r["cell_pipeline"] == "agentic"]
        nv = [(r, c) for r, c in joined if r["cell_pipeline"] == "naive"]
        print("  agentic: %d   naive: %d" % (len(ag), len(nv)))

        never = [(r, c) for r, c in ag if retrieved_nothing(c)]
        print("\n  AGENTIC hallucination cells that never issued a SEARCH")
        print("  (so they had no retrieved context of their own): %d / %d = %.1f%%"
              % (len(never), len(ag), 100.0 * len(never) / len(ag) if ag else 0))

        lowr = [(r, c) for r, c in joined if low_recall(r)]
        print("\n  HALLUCINATION cells with the judge's own context_recall <= 0.3: %d"
              % len(lowr))
        nev_low = [(r, c) for r, c in never if low_recall(r)]
        print("    of which also never searched (agentic): %d" % len(nev_low))
        if lowr:
            print("    so 'never searched' explains %.1f%% of the low-recall cells"
                  % (100.0 * len(nev_low) / len(lowr)))

        # The decisive question: are the low-recall cells ONLY the never-searched
        # ones? If a large share did search and still scored recall 0, the
        # mislabelling is broader than the paper's no-search story.
        did_search_low = [(r, c) for r, c in lowr if not retrieved_nothing(c)]
        k, n = len(did_search_low), len(lowr)
        lo, hi = wilson(k, n)
        print("\n  low-recall HALLUCINATION cells that DID retrieve (or are naive):")
        print("    %d / %d = %.1f%%  95%% CI [%.1f%%, %.1f%%]"
              % (k, n, 100.0 * k / n if n else 0, 100 * lo, 100 * hi))
        print("    These cannot be explained by 'it never searched'. The judge")
        print("    had context, scored it as not containing the answer, and")
        print("    still chose HALLUCINATION over RETRIEVAL_FAILURE_GUESSED.")

        by_pipe = collections.Counter(r["cell_pipeline"] for r, _ in lowr)
        by_model = collections.Counter(r["cell_model"] for r, _ in lowr)
        print("\n    low-recall cells by pipeline: %s" % dict(by_pipe))
        print("    low-recall cells by model   : %s" % dict(by_model))
        for r, c in did_search_low[:3]:
            print("      e.g. %s/%s recall=%.1f  %s"
                  % (r["cell_model"], r["cell_pipeline"], (recall(r) if recall(r) is not None else -1),
                     (r.get("rationale") or "")[:88]))
        print()


if __name__ == "__main__":
    main()
