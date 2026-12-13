# -*- coding: utf-8 -*-
"""
The raised-cap effect, generation-level signals only.

Most of the cap-sensitivity story needs no judge at all: whether a cell ran out
of tokens, whether it ever stated a conclusion, how long its answers were, and
whether the agentic loop ever emitted an ANSWER directive are all readable from
the harness trace. Reporting them separately from accuracy matters because they
are not judge-conditional, so they survive any objection to the judge.

Compares the base condition (MAX_TOKENS_GEN=768, AGENT_MAX_ITERS=3) against the
raised condition (2048, 5) for the contestants that have both.

    python analysis/raisedcap_effect.py
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
from modal_app import _deterministic_label  # noqa: E402

BASE = os.path.join(MR, "results_final")
RAISED = [os.path.join(MR, "results_raisedcap2"), os.path.join(MR, "results_raisedcap")]


def load(dirs):
    out = {}
    for d in dirs if isinstance(dirs, list) else [dirs]:
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            with io.open(f, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    out[(r["qid"], r["model"], r["pipeline"])] = r
    return out


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def two_prop_p(k1, n1, k2, n2):
    """two-sided normal-approximation test on two independent proportions."""
    if not n1 or not n2:
        return float("nan")
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def sig(cell):
    st = cell.get("stats") or {}
    tr = cell.get("trajectory") or {}
    return dict(
        noconc=_deterministic_label(cell, strict=True) is not None,
        trunc=(st.get("finish_reason") == "length") or bool(st.get("truncated"))
              or bool(st.get("truncated_turns")),
        out_tok=st.get("output_tokens") or 0,
        iters=tr.get("iterations"),
        repeated=bool(tr.get("repeated_queries")),
    )


def main():
    base, rais = load(BASE), load(RAISED)
    models = sorted({k[1] for k in rais} & {k[1] for k in base})
    if not models:
        raise SystemExit("no model has both conditions")
    print("contestants with both conditions: %s\n" % ", ".join(models))

    hdr = ("%-14s %-8s %6s %22s %22s %9s" %
           ("model", "pipe", "n", "no conclusion stated", "hit the token cap", "p(noconc)"))
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in models:
        for p in ("naive", "agentic"):
            bk = [k for k in base if k[1] == m and k[2] == p]
            rk = [k for k in rais if k[1] == m and k[2] == p]
            if not bk or not rk:
                continue
            bs = [sig(base[k]) for k in bk]
            rs = [sig(rais[k]) for k in rk]
            bn = sum(1 for s in bs if s["noconc"])
            rn = sum(1 for s in rs if s["noconc"])
            bt = sum(1 for s in bs if s["trunc"])
            rt = sum(1 for s in rs if s["trunc"])
            pv = two_prop_p(bn, len(bs), rn, len(rs))
            print("%-14s %-8s %6s %10s -> %-9s %10s -> %-9s %9s" % (
                m, p, "%d/%d" % (len(bs), len(rs)),
                "%.1f%%" % (100.0 * bn / len(bs)), "%.1f%%" % (100.0 * rn / len(rs)),
                "%.1f%%" % (100.0 * bt / len(bs)), "%.1f%%" % (100.0 * rt / len(rs)),
                ("%.4f" % pv) if pv == pv else "-"))
            rows.append(dict(model=m, pipeline=p, n_base=len(bs), n_raised=len(rs),
                             noconc_base=bn, noconc_raised=rn,
                             trunc_base=bt, trunc_raised=rt, p_noconc=pv))

    print("\nmedian output tokens, and repetition in the agentic loop")
    print("%-14s %-8s %14s %14s %18s" % ("model", "pipe", "median tok base",
                                         "median tok raised", "repeated-query share"))
    import statistics
    for m in models:
        for p in ("naive", "agentic"):
            bk = [base[k] for k in base if k[1] == m and k[2] == p]
            rk = [rais[k] for k in rais if k[1] == m and k[2] == p]
            if not bk or not rk:
                continue
            bt = statistics.median([sig(c)["out_tok"] for c in bk])
            rt = statistics.median([sig(c)["out_tok"] for c in rk])
            rep = ""
            if p == "agentic":
                br = 100.0 * sum(1 for c in bk if sig(c)["repeated"]) / len(bk)
                rr = 100.0 * sum(1 for c in rk if sig(c)["repeated"]) / len(rk)
                rep = "%.0f%% -> %.0f%%" % (br, rr)
            print("%-14s %-8s %14d %14d %18s" % (m, p, bt, rt, rep))

    out = os.path.join(HERE, "out")
    if not os.path.isdir(out):
        os.makedirs(out)
    json.dump(rows, io.open(os.path.join(out, "raisedcap_effect.json"), "w",
                            encoding="utf-8"), indent=1)
    print("\nwrote out/raisedcap_effect.json")
    print("\nNOTE: accuracy under the raised caps needs the judge and is not here.")
    print("These signals are judge-independent, so they stand regardless of any")
    print("objection to the judge.")


if __name__ == "__main__":
    main()
