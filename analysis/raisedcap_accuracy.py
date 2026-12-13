# -*- coding: utf-8 -*-
"""
Raised-cap accuracy, base (768/3) versus raised (2048/5).

Kept separate from raisedcap_effect.py on purpose: that script reports
judge-independent generation signals, this one needs the judge, and a reader
should be able to see which claims depend on which.

Pairing: the PAIRED test is primary. An earlier version of this script argued
that the conditions should not be paired, because raising the cap changes the
generation trajectory from the first token so the two observations are "not the
same draw". That argument was wrong, and an independent review caught it.
Pairing does not require the two observations to be the same draw; it requires
only that correctness on a given question be correlated across conditions,
because question difficulty is shared. It is, strongly: the phi coefficient
between conditions runs 0.62-0.66 for qwen3 and 0.85-0.99 for the other three.

Treating paired data as independent is still *valid*, just conservative, and it
cost a real conclusion: unpaired, qwen3's agentic gain is p=0.063 under the
second judge and looks non-significant; paired, it is p=0.0043. Both tests are
reported, paired first.

    python analysis/raisedcap_accuracy.py
"""
import io, json, glob, os, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
sys.path.insert(0, MR)
sys.path.insert(0, HERE)
from judged_summary import label_for  # noqa: E402

CONDS = {
    "base 768/3": (os.path.join(MR, "results_final"), os.path.join(MR, "judgments_v3")),
    "raised 2048/5": (os.path.join(MR, "results_raisedcap2"),
                      os.path.join(MR, "judgments_raisedcap2")),
    "raised 2048/5 (batch 1)": (os.path.join(MR, "results_raisedcap"),
                                os.path.join(MR, "judgments_raisedcap")),
}


def load_cells(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        with io.open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[(r["qid"], r["model"], r["pipeline"])] = r
    return out


def load_judg(d, name):
    out = {}
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return out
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


def two_prop_p(k1, n1, k2, n2):
    if not n1 or not n2:
        return float("nan")
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p1 - p2) / se
    return 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def exact_mcnemar(b, c):
    """Exact two-sided binomial test on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    s = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        v = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


def paired(cells_b, judg_b, cells_r, judg_r, model, pipe):
    """(raised_only, base_only, n, phi, identical_answers) over shared questions."""
    ks = sorted(k for k in cells_r if k[1] == model and k[2] == pipe and k in cells_b)
    if not ks:
        return None
    bb = [label_for(cells_b[k], judg_b.get(k))[0] == "CORRECT" for k in ks]
    rr = [label_for(cells_r[k], judg_r.get(k))[0] == "CORRECT" for k in ks]
    a = sum(1 for x, y in zip(bb, rr) if x and y)
    d = sum(1 for x, y in zip(bb, rr) if not x and not y)
    b_only = sum(1 for x, y in zip(bb, rr) if x and not y)
    r_only = sum(1 for x, y in zip(bb, rr) if y and not x)
    den = math.sqrt((a + r_only) * (a + b_only) * (d + r_only) * (d + b_only)) or 1
    same = sum(1 for k in ks
               if (cells_b[k].get("answer") or "") == (cells_r[k].get("answer") or ""))
    return r_only, b_only, len(ks), (a * d - r_only * b_only) / den, same


def acc(cells, judg, model, pipe):
    ks = [k for k in cells if k[1] == model and k[2] == pipe]
    if not ks:
        return None
    ok = sum(1 for k in ks if label_for(cells[k], judg.get(k))[0] == "CORRECT")
    unj = sum(1 for k in ks if k not in judg)
    return ok, len(ks), unj


def main():
    data = {}
    for lbl, (rd, jd) in CONDS.items():
        if not os.path.isdir(rd):
            continue
        data[lbl] = (load_cells(rd), load_judg(jd, "judge_llama.jsonl"),
                     load_judg(jd, "judge_qwen.jsonl"))
        print("%-26s cells=%4d  llama=%4d  qwen=%4d"
              % (lbl, len(data[lbl][0]), len(data[lbl][1]), len(data[lbl][2])))

    raised = [k for k in data if k.startswith("raised")]
    models = sorted({k[1] for lbl in raised for k in data[lbl][0]})
    print("\nACCURACY, primary judge (Llama-3.3-70B), two-proportion test")
    hdr = "%-14s %-8s %16s %16s %8s %9s" % ("model", "pipe", "base 768/3",
                                            "raised 2048/5", "delta", "p")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in models:
        src = next((lbl for lbl in raised if any(k[1] == m for k in data[lbl][0])), None)
        for p in ("naive", "agentic"):
            b = acc(data["base 768/3"][0], data["base 768/3"][1], m, p)
            r = acc(data[src][0], data[src][1], m, p)
            if not b or not r:
                continue
            pv = two_prop_p(b[0], b[1], r[0], r[1])
            lo1, hi1 = wilson(b[0], b[1])
            lo2, hi2 = wilson(r[0], r[1])
            print("%-14s %-8s %7.1f%% [%.0f,%.0f] %7.1f%% [%.0f,%.0f] %+7.1f %9s%s" % (
                m, p, 100.0 * b[0] / b[1], 100 * lo1, 100 * hi1,
                100.0 * r[0] / r[1], 100 * lo2, 100 * hi2,
                100.0 * r[0] / r[1] - 100.0 * b[0] / b[1],
                ("%.4f" % pv) if pv == pv else "-",
                "  (%d unjudged)" % r[2] if r[2] else ""))
            rows.append(dict(model=m, pipeline=p, batch=src,
                             base_correct=b[0], base_n=b[1],
                             raised_correct=r[0], raised_n=r[1],
                             raised_unjudged=r[2], p=pv))

    print("\nsame, second judge (Qwen2.5-72B), as a sensitivity")
    print(hdr)
    print("-" * len(hdr))
    for m in models:
        src = next((lbl for lbl in raised if any(k[1] == m for k in data[lbl][0])), None)
        for p in ("naive", "agentic"):
            b = acc(data["base 768/3"][0], data["base 768/3"][2], m, p)
            r = acc(data[src][0], data[src][2], m, p)
            if not b or not r:
                continue
            pv = two_prop_p(b[0], b[1], r[0], r[1])
            print("%-14s %-8s %16s %16s %+7.1f %9s%s" % (
                m, p, "%.1f%%" % (100.0 * b[0] / b[1]), "%.1f%%" % (100.0 * r[0] / r[1]),
                100.0 * r[0] / r[1] - 100.0 * b[0] / b[1],
                ("%.4f" % pv) if pv == pv else "-",
                "  (%d unjudged)" % r[2] if r[2] else ""))

    # ---- primary analysis: paired, both judges, with Holm correction
    print("\n" + "=" * 78)
    print("PAIRED (exact McNemar) -- THE PRIMARY ANALYSIS")
    hdr2 = ("%-14s %-8s %-7s %7s %7s %12s %6s %10s %9s"
            % ("model", "pipe", "judge", "r_only", "b_only", "McNemar p",
               "phi", "Holm p", "identical"))
    print(hdr2)
    print("-" * len(hdr2))
    pack = []
    for m in models:
        src = next((lbl for lbl in raised if any(k[1] == m for k in data[lbl][0])), None)
        for p in ("naive", "agentic"):
            for ji, jn in ((1, "primary"), (2, "second")):
                pr = paired(data["base 768/3"][0], data["base 768/3"][ji],
                            data[src][0], data[src][ji], m, p)
                if not pr:
                    continue
                ro, bo, n, phi, same = pr
                pack.append((m, p, jn, ro, bo, n, phi, same, exact_mcnemar(bo, ro)))
    adj = holm([x[-1] for x in pack])
    for (m, p, jn, ro, bo, n, phi, same, pv), ap in zip(pack, adj):
        print("%-14s %-8s %-7s %7d %7d %12.4g %6.2f %10.4g %6d/%d"
              % (m, p, jn, ro, bo, pv, phi, ap, same, n))
        rows.append(dict(model=m, pipeline=p, judge=jn, raised_only=ro, base_only=bo,
                         n=n, phi=phi, mcnemar_p=pv, holm_p=ap, identical_answers=same))
    print("\nHolm correction is over all %d paired tests shown." % len(pack))
    print("'identical' counts questions whose answer text is byte-identical between")
    print("the two conditions: at temperature 0 that is the most direct evidence of")
    print("no effect, and it is why the three null results are informative despite")
    print("the modest sample.")

    out = os.path.join(HERE, "out")
    if not os.path.isdir(out):
        os.makedirs(out)
    json.dump(rows, io.open(os.path.join(out, "raisedcap_accuracy.json"), "w",
                            encoding="utf-8"), indent=1)
    print("\nwrote out/raisedcap_accuracy.json")
    print("\nAn 'unjudged' cell counts as not-correct, which is the convention used")
    print("throughout: a cell we failed to score is not a cell the model got right.")


if __name__ == "__main__":
    main()
