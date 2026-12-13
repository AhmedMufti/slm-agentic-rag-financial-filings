# -*- coding: utf-8 -*-
"""
Split the agentic hallucination rate by whether the model retrieved anything.

A TMLR review pointed out that the paper's hallucination story and its
context-accumulation mechanism are contradicted by its own data: much of the
agentic hallucination comes from cells where the model never issued a SEARCH at
all, so it answered with NO retrieved context. Those cells are hallucination by
the taxonomy's own definition, and no amount of accumulated context explains
them, because there was none.

This computes the split directly so the paper can report it instead of a
mechanism it has not tested.

    python analysis/hallucination_by_search.py
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
sys.path.insert(0, HERE)
from judged_summary import label_for  # noqa: E402

ARMS = {
    "unfiltered agentic": (os.path.join(MR, "results_final"), os.path.join(MR, "judgments_v3")),
    "doc-filtered agentic": (os.path.join(MR, "results_docfilter"),
                             os.path.join(MR, "judgments_docfilter")),
}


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


def searched(cell):
    """Did the agentic loop issue at least one SEARCH, i.e. retrieve anything?

    The trajectory records iterations and the served context. A cell that
    answers on turn one with no search has no retrieved chunks of its own.
    """
    tr = cell.get("trajectory") or {}
    q = tr.get("queries") or tr.get("search_queries")
    if q is not None:
        return len(q) > 0
    # fall back on the served context: no chunks means nothing was retrieved
    return len(cell.get("contexts") or []) > 0


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    out_rows = []
    for arm, (rd, jd) in ARMS.items():
        if not os.path.isdir(rd):
            continue
        cells = load_cells(rd)
        jl = load_judg(jd, "judge_llama.jsonl")
        print("=" * 78)
        print(arm.upper())
        hdr = ("%-16s %7s %9s %9s %11s %11s %9s"
               % ("contestant", "n", "no-search", "searched",
                  "hall|no-srch", "hall|srch", "hall all"))
        print(hdr)
        print("-" * len(hdr))
        for m in sorted({k[1] for k in cells}):
            ks = [k for k in cells if k[1] == m and k[2] == "agentic"]
            if not ks:
                continue
            ns = [k for k in ks if not searched(cells[k])]
            sr = [k for k in ks if searched(cells[k])]

            def hall(keys):
                return sum(1 for k in keys
                           if label_for(cells[k], jl.get(k))[0] == "HALLUCINATION")
            hn, hs, ha = hall(ns), hall(sr), hall(ks)
            print("%-16s %7d %9d %9d %5d/%-5d %5d/%-5d %8.1f%%"
                  % (m, len(ks), len(ns), len(sr), hn, len(ns), hs, len(sr),
                     100.0 * ha / len(ks)))
            out_rows.append(dict(
                arm=arm, model=m, n=len(ks), n_nosearch=len(ns), n_searched=len(sr),
                hall_nosearch=hn, hall_searched=hs, hall_total=ha,
                rate_nosearch=(hn / len(ns) if ns else None),
                rate_searched=(hs / len(sr) if sr else None),
                share_of_hall_from_nosearch=(hn / ha if ha else None)))
        print()
        for r in out_rows:
            if r["arm"] != arm or not r["hall_total"]:
                continue
            print("   %-16s %d of %d hallucination cells (%.0f%%) come from"
                  " cells that never searched"
                  % (r["model"], r["hall_nosearch"], r["hall_total"],
                     100.0 * r["hall_nosearch"] / r["hall_total"]))
        print()

    # the naive comparison the paper's claim needs
    cells = load_cells(os.path.join(MR, "results_final"))
    jl = load_judg(os.path.join(MR, "judgments_v3"), "judge_llama.jsonl")
    print("=" * 78)
    print("NAIVE baseline hallucination rate, for comparison")
    for m in sorted({k[1] for k in cells}):
        ks = [k for k in cells if k[1] == m and k[2] == "naive"]
        h = sum(1 for k in ks if label_for(cells[k], jl.get(k))[0] == "HALLUCINATION")
        ag = [k for k in cells if k[1] == m and k[2] == "agentic"]
        agsr = [k for k in ag if searched(cells[k])]
        hsr = sum(1 for k in agsr
                  if label_for(cells[k], jl.get(k))[0] == "HALLUCINATION")
        print("   %-16s naive %5.1f%%   agentic-that-searched %5.1f%%   (n=%d)"
              % (m, 100.0 * h / len(ks),
                 100.0 * hsr / len(agsr) if agsr else float("nan"), len(agsr)))

    d = os.path.join(HERE, "out")
    if not os.path.isdir(d):
        os.makedirs(d)
    json.dump(out_rows, io.open(os.path.join(d, "hallucination_by_search.json"), "w",
                                encoding="utf-8"), indent=1)
    print("\nwrote out/hallucination_by_search.json")


if __name__ == "__main__":
    main()
