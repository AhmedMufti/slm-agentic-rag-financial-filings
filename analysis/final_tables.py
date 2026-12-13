# -*- coding: utf-8 -*-
"""Every number in the revised paper, computed in one pass from raw cells.

    python final_tables.py            # prints all tables, writes out/final_tables.json

Primary grid (what the paper leads with)
  naive    2048-token cap           rc arm for four SLMs, ctl arm for Gemma + ceiling
  agentic  controlled loop, 2048/5  ctl arm, all six

Secondary (sensitivity / what the earlier draft reported)
  base arm: 768-token cap, 3 iterations, original loop.

If the ctl arm is not on disk yet the script falls back to the base arm as the
grid and says so loudly, so it can be developed before the run lands.
"""
import io, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402
from core import (MODELS, NICE, JUDGES, OUTCOMES, load_arm, load_gold,
                  containment_table, is_correct, resolve, wilson,
                  exact_mcnemar, holm, paired_diff_ci, clustered_diff_ci,
                  served_nothing, same_turn_answer, n_searches)

R = {}          # everything printed is also stored here
gold = load_gold()
QIDS = sorted(gold)

arms = {}
for a in core.ARMS:
    cells, judg = load_arm(a)
    if cells:
        arms[a] = dict(cells=cells, judg=judg, cont=containment_table(a, cells, gold))
        print("arm %-5s cells=%5d  judged: %s" % (
            a, len(cells), {j: len(judg[j]) for j in JUDGES}))

HAVE_CTL = "ctl" in arms and any(k[1] == "agentic" for k in arms["ctl"]["cells"])
# The primary grid is used only when EVERY controlled-arm cell has a verdict from
# BOTH judges. A partly judged arm silently reports 0% for whole contestants and
# would be mistaken for a result, so "some rows exist" is not enough.
if HAVE_CTL:
    _n = len(arms["ctl"]["cells"])
    _have = {j: len(arms["ctl"]["judg"][j]) for j in JUDGES}
    ctl_judged = all(v >= _n for v in _have.values())
    print("controlled arm: %d cells; judgments %s; complete: %s\n" % (_n, _have, ctl_judged))
else:
    ctl_judged = False
    print("controlled arm not on disk\n")


def src(model, pipe, which):
    """Which arm supplies (model, pipe) for grid `which` ('primary'|'base')."""
    if which == "base":
        return "base"
    if pipe == "agentic":
        return "ctl"
    if "rc" in arms and (model, "naive", QIDS[0]) in arms["rc"]["cells"]:
        return "rc"
    return "ctl"


def cell(model, pipe, q, which):
    a = src(model, pipe, which)
    if a not in arms:
        return None, None, a
    return arms[a]["cells"].get((model, pipe, q)), a, a


def correct_vec(model, pipe, which, judge):
    out = []
    for q in QIDS:
        c, a, _ = cell(model, pipe, q, which)
        if c is None:
            out.append(None)
            continue
        out.append(is_correct(c, arms[a]["judg"][judge].get((model, pipe, q))))
    return out


def acc(v):
    v = [x for x in v if x is not None]
    return (100.0 * sum(v) / len(v), sum(v), len(v)) if v else (float("nan"), 0, 0)


def section(t):
    print("\n" + "=" * 84 + "\n" + t + "\n" + "=" * 84)


GRID = "primary" if ctl_judged else "base"
if GRID == "base":
    print("!! controlled arm not judged yet: tables below use the BASE (768/3) grid !!")

# ------------------------------------------------------------------ A. headline
def headline(G, tag):
    for judge in JUDGES:
        section("A. HEADLINE (%s grid, %s): naive vs agentic, paired" % (G, judge))
        print("%-14s %7s %-13s %7s %-13s %7s %-15s %6s %9s %9s" % (
            "contestant", "naive", "95% CI", "agent", "95% CI", "diff",
            "boot 95% CI", "b/c", "McNemar", "Holm"))
        rows, ps = [], []
        for m in MODELS:
            vn, va = correct_vec(m, "naive", G, judge), correct_vec(m, "agentic", G, judge)
            pairs = [(x, y) for x, y in zip(vn, va) if x is not None and y is not None]
            if not pairs:
                continue
            a_, b_ = [int(x) for x, _ in pairs], [int(y) for _, y in pairs]
            d, lo, hi = paired_diff_ci(a_, b_)
            b = sum(1 for x, y in pairs if x and not y)
            c = sum(1 for x, y in pairs if y and not x)
            p = exact_mcnemar(b, c)
            an, kn, nn = acc(a_)
            aa, ka, na = acc(b_)
            rows.append([m, an, wilson(kn, nn), aa, wilson(ka, na), d, lo, hi, b, c, p, len(pairs)])
            ps.append(p)
        adj = holm(ps)
        for r, pa in zip(rows, adj):
            m, an, cn, aa, ca, d, lo, hi, b, c, p, n = r
            print("%-14s %6.1f%% [%4.1f,%5.1f] %6.1f%% [%4.1f,%5.1f] %+6.1f [%+5.1f,%+5.1f] %3d/%-3d %9.5f %9.5f" % (
                NICE[m], an, cn[0], cn[1], aa, ca[0], ca[1], d, lo, hi, b, c, p, pa))
            R.setdefault(tag, {}).setdefault(judge, {})[m] = dict(
                naive=an, naive_ci=cn, agentic=aa, agentic_ci=ca, diff=d,
                diff_ci=[lo, hi], b=b, c=c, p=p, p_holm=pa, n=n)
        # pooled, questions as clusters
        byq = collections.defaultdict(list)
        for m in MODELS:
            vn, va = correct_vec(m, "naive", G, judge), correct_vec(m, "agentic", G, judge)
            for q, x, y in zip(QIDS, vn, va):
                if x is not None and y is not None:
                    byq[q].append((int(x), int(y)))
        if byq:
            d, lo, hi = clustered_diff_ci(byq)
            print("pooled over contestants, questions resampled as clusters: "
                  "%+.1f points [%+.1f, %+.1f]" % (d, lo, hi))
            R[tag][judge]["_pooled_clustered"] = dict(diff=d, ci=[lo, hi])


headline(GRID, "headline")
if GRID != "base":
    # the original comparison (768 tokens, original loop), kept as a diagnostic
    headline("base", "headline_base")

# ------------------------------------------------------- B. budget sensitivity
section("B. GENERATION BUDGET: naive accuracy at 768 vs 2048 tokens (primary judge)")
print("%-14s %8s %8s %7s %-15s %9s %9s  %s" % (
    "contestant", "768", "2048", "diff", "boot 95% CI", "McNemar", "Holm", "source of 2048"))
rows, ps = [], []
for m in MODELS:
    v768 = correct_vec(m, "naive", "base", "judge_llama")
    a2 = src(m, "naive", "primary")
    if a2 not in arms or (m, "naive", QIDS[0]) not in arms[a2]["cells"]:
        continue
    v2048 = [is_correct(arms[a2]["cells"][(m, "naive", q)],
                        arms[a2]["judg"]["judge_llama"].get((m, "naive", q)))
             if (m, "naive", q) in arms[a2]["cells"] else None for q in QIDS]
    pairs = [(x, y) for x, y in zip(v768, v2048) if x is not None and y is not None]
    if not pairs:
        continue
    a_, b_ = [int(x) for x, _ in pairs], [int(y) for _, y in pairs]
    d, lo, hi = paired_diff_ci(a_, b_)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if y and not x)
    p = exact_mcnemar(b, c)
    rows.append([m, acc(a_)[0], acc(b_)[0], d, lo, hi, p, a2])
    ps.append(p)
for r, pa in zip(rows, holm(ps) if ps else []):
    m, x, y, d, lo, hi, p, a2 = r
    print("%-14s %7.1f%% %7.1f%% %+6.1f [%+5.1f,%+5.1f] %9.5f %9.5f  %s" % (
        NICE[m], x, y, d, lo, hi, p, pa, a2))
    R.setdefault("budget", {})[m] = dict(acc768=x, acc2048=y, diff=d, ci=[lo, hi],
                                         p=p, p_holm=pa, source=a2)

# ---------------------------------------------- C. original vs controlled loop
section("C. AGENTIC LOOP: original vs controlled (primary judge)")
print("%-14s | %-30s | %-22s | %s" % ("", "original loop 768/3", "original 2048/5", "controlled 2048/5"))
print("%-14s | %6s %6s %7s %8s | %6s %6s %7s | %6s %6s %7s %8s %7s" % (
    "contestant", "acc", "no-ans", "empty", "same-turn", "acc", "no-ans", "empty",
    "acc", "no-ans", "empty", "searched", "discard"))
for m in MODELS:
    def stats(arm):
        if arm not in arms:
            return None
        ks = [(m, "agentic", q) for q in QIDS if (m, "agentic", q) in arms[arm]["cells"]]
        if not ks:
            return None
        C, J = arms[arm]["cells"], arms[arm]["judg"]["judge_llama"]
        v = [is_correct(C[k], J.get(k)) for k in ks]
        v = [x for x in v if x is not None]
        na = sum(1 for k in ks if core._deterministic_label(C[k], strict=True) is not None)
        em = sum(1 for k in ks if served_nothing(C[k]))
        st = sum(1 for k in ks if same_turn_answer(C[k]))
        se = sum(1 for k in ks if n_searches(C[k]) > 0)
        di = sum(1 for k in ks for t in (C[k].get("trajectory") or {}).get("turn_log") or []
                 if t.get("same_turn_answer_discarded"))
        n = len(ks)
        return dict(n=n, acc=100.0 * sum(v) / len(v) if v else float("nan"),
                    noans=100.0 * na / n, empty=100.0 * em / n, same_turn=st,
                    searched=100.0 * se / n, discarded=di, judged=len(v))
    b, r, c = stats("base"), stats("rc"), stats("ctl")
    f = lambda s, k, fmt="%5.1f%%": (fmt % s[k]) if s else "   -- "
    print("%-14s | %s %s %s %8s | %s %s %s | %s %s %s %s %7s" % (
        NICE[m], f(b, "acc"), f(b, "noans"), f(b, "empty"), (b["same_turn"] if b else "--"),
        f(r, "acc"), f(r, "noans"), f(r, "empty"),
        f(c, "acc"), f(c, "noans"), f(c, "empty"), f(c, "searched"),
        (c["discarded"] if c else "--")))
    R.setdefault("loop", {})[m] = dict(base=b, rc=r, ctl=c)
tot_empty = sum(1 for k, c in arms["base"]["cells"].items() if k[1] == "agentic" and served_nothing(c))
tot_st = sum(1 for k, c in arms["base"]["cells"].items()
             if k[1] == "agentic" and served_nothing(c) and same_turn_answer(c))
print("\noriginal loop: %d agentic cells served no context; in %d of them the model wrote\n"
      "SEARCH: and ANSWER: in the same first turn and the harness took the answer." % (tot_empty, tot_st))
R["loop"]["_empty_total"] = tot_empty
R["loop"]["_same_turn_total"] = tot_st

# ------------------------------------------------ D. hierarchical composition
def composition(which, judge, tau=core.TAU):
    out = {}
    for m in MODELS:
        for pipe in ("naive", "agentic"):
            cnt = collections.Counter()
            for q in QIDS:
                c, a, _ = cell(m, pipe, q, which)
                if c is None:
                    continue
                cnt[resolve(c, arms[a]["judg"][judge].get((m, pipe, q)),
                            arms[a]["cont"].get((m, pipe, q)), tau)] += 1
            if cnt:
                out[(m, pipe)] = cnt
    return out


SHORT = ["C.grnd", "C.ungr", "no-ans", "abs.gss", "abs.abst", "fabric", "w.ent",
         "num.err", "incompl", "f.abst"]
for judge in JUDGES:
    section("D. OUTCOME COMPOSITION, hierarchical taxonomy (%s grid, %s, tau=%.1f), %% of cells"
            % (GRID, judge, core.TAU))
    print("%-14s %-8s " % ("contestant", "pipe") + " ".join("%8s" % s for s in SHORT) + "    n")
    comp = composition(GRID, judge)
    for (m, pipe), cnt in comp.items():
        n = sum(cnt.values())
        print("%-14s %-8s " % (NICE[m], pipe) + " ".join(
            "%7.1f%%" % (100.0 * cnt[o] / n) for o in OUTCOMES[:10]) + " %4d" % n)
        R.setdefault("composition", {}).setdefault(judge, {})["%s|%s" % (m, pipe)] = {
            o: 100.0 * cnt[o] / n for o in OUTCOMES}
    for pipe in ("naive", "agentic"):
        tot = collections.Counter()
        for (m, p2), cnt in comp.items():
            if p2 == pipe:
                tot.update(cnt)
        n = sum(tot.values())
        if n:
            print("%-14s %-8s " % ("ALL", pipe) + " ".join(
                "%7.1f%%" % (100.0 * tot[o] / n) for o in OUTCOMES[:10]) + " %4d" % n)
            R["composition"][judge]["ALL|%s" % pipe] = {o: 100.0 * tot[o] / n for o in OUTCOMES}

section("D2. tau sensitivity of the pooled composition (primary judge)")
for tau in (0.3, 0.5, 0.8):
    comp = composition(GRID, "judge_llama", tau)
    for pipe in ("naive", "agentic"):
        tot = collections.Counter()
        for (m, p2), cnt in comp.items():
            if p2 == pipe:
                tot.update(cnt)
        n = sum(tot.values())
        if n:
            print("tau=%.1f %-8s " % (tau, pipe) + " ".join(
                "%s=%4.1f%%" % (s, 100.0 * tot[o] / n) for s, o in zip(SHORT, OUTCOMES[:10])))
            R.setdefault("composition_tau", {})["%.1f|%s" % (tau, pipe)] = {
                o: 100.0 * tot[o] / n for o in OUTCOMES}

# ----------------------------------- D3. does the hierarchy make judges agree?
section("D3. INTER-JUDGE AGREEMENT: flat judged label vs hierarchical outcome")


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan"), 0
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    return (po - pe) / (1 - pe), po, n


flat, hier, hier_nd = [], [], []
for m in MODELS:
    for pipe in ("naive", "agentic"):
        for q in QIDS:
            c, a, _ = cell(m, pipe, q, GRID)
            if c is None:
                continue
            j1 = arms[a]["judg"]["judge_llama"].get((m, pipe, q))
            j2 = arms[a]["judg"]["judge_qwen"].get((m, pipe, q))
            if j1 is None or j2 is None:
                continue
            det = core._deterministic_label(c, strict=True) is not None
            ct = arms[a]["cont"].get((m, pipe, q))
            h = (resolve(c, j1, ct), resolve(c, j2, ct))
            hier.append(h)
            if not det:
                flat.append((j1.get("label_fine"), j2.get("label_fine")))
                hier_nd.append(h)
for nm, pr in (("flat 10-label judged taxonomy, judged cells", flat),
               ("hierarchical outcome, same judged cells", hier_nd),
               ("hierarchical outcome, all cells", hier)):
    k, po, n = kappa(pr)
    print("  %-46s n=%4d  agreement=%5.1f%%  kappa=%.3f" % (nm, n, 100 * po, k))
    R.setdefault("agreement", {})[nm] = dict(n=n, agreement=100 * po, kappa=k)

# ------------------------------------------------------------ E. question type
section("E. ACCURACY BY QUESTION TYPE (%s grid, primary judge)" % GRID)
types = sorted({g["qtype"] for g in gold.values()})
print("%-14s %-8s " % ("contestant", "pipe") + " ".join("%18s" % t for t in types))
for m in MODELS:
    for pipe in ("naive", "agentic"):
        v = correct_vec(m, pipe, GRID, "judge_llama")
        cells_ = []
        for t in types:
            sel = [x for q, x in zip(QIDS, v) if gold[q]["qtype"] == t and x is not None]
            cells_.append((100.0 * sum(sel) / len(sel), len(sel)) if sel else (float("nan"), 0))
        print("%-14s %-8s " % (NICE[m], pipe) + " ".join("%11.1f%% (n=%2d)" % c for c in cells_))
        R.setdefault("qtype", {})["%s|%s" % (m, pipe)] = {t: c[0] for t, c in zip(types, cells_)}
for pipe in ("naive", "agentic"):
    line = []
    for t in types:
        sel = []
        for m in MODELS:
            v = correct_vec(m, pipe, GRID, "judge_llama")
            sel += [x for q, x in zip(QIDS, v) if gold[q]["qtype"] == t and x is not None]
        line.append((100.0 * sum(sel) / len(sel), len(sel)) if sel else (float("nan"), 0))
    print("%-14s %-8s " % ("ALL", pipe) + " ".join("%11.1f%% (n=%3d)" % c for c in line))
    R["qtype"]["ALL|%s" % pipe] = {t: c[0] for t, c in zip(types, line)}

# --------------------------------------------------------------- F. efficiency
section("F. EFFICIENCY (%s grid): per-query means from the run logs" % GRID)
print("%-14s %-8s %9s %10s %10s %7s %9s %10s" % (
    "contestant", "pipe", "latency s", "in tokens", "out tokens", "turns", "searches", "truncated"))
for m in MODELS:
    for pipe in ("naive", "agentic"):
        rows = []
        for q in QIDS:
            c, a, _ = cell(m, pipe, q, GRID)
            if c is not None:
                rows.append(c)
        if not rows:
            continue
        g = lambda k: [(r.get("stats") or {}).get(k) or 0 for r in rows]
        n = len(rows)
        lat, it, ot = sum(g("latency_seconds")) / n, sum(g("input_tokens")) / n, sum(g("output_tokens")) / n
        turns = sum((r.get("stats") or {}).get("turns") or 1 for r in rows) / n
        se = sum(n_searches(r) for r in rows) / n
        tr = 100.0 * sum(1 for r in rows if (r.get("stats") or {}).get("truncated")) / n
        print("%-14s %-8s %9.1f %10.0f %10.0f %7.2f %9.2f %9.1f%%" % (
            NICE[m], pipe, lat, it, ot, turns, se, tr))
        R.setdefault("efficiency", {})["%s|%s" % (m, pipe)] = dict(
            latency=lat, in_tokens=it, out_tokens=ot, turns=turns, searches=se, truncated=tr)

# ------------------------------------------------- G. numerical error subtypes
section("G. NUMERICAL-ERROR SUBTYPES (keyword-coded from the primary judge's rationale)")
SUB = [
    ("scale / unit", r"unit|scale|order of magnitude|million|billion|thousand|percentage point|basis point|decimal place|\bpercent\b.*\bratio\b"),
    ("sign", r"\bsign\b|negative|positive"),
    ("formula / denominator", r"denominator|numerator|formula|divid|instead of|average of|ratio of|wrong (?:base|basis)|should (?:be|have) (?:calculated|computed|used)"),
    ("period / line item", r"\bfy ?\d|fiscal|year|quarter|period|line item|wrong (?:figure|value|input)"),
    ("rounding / precision", r"round|precision|approximat|slightly"),
]
cnt = collections.Counter()
tot = 0
for m in MODELS:
    for pipe in ("naive", "agentic"):
        for q in QIDS:
            c, a, _ = cell(m, pipe, q, GRID)
            if c is None:
                continue
            j = arms[a]["judg"]["judge_llama"].get((m, pipe, q))
            if resolve(c, j, arms[a]["cont"].get((m, pipe, q))) != "NUMERICAL_ERROR":
                continue
            tot += 1
            rat = (j.get("rationale") or "").lower()
            hit = False
            for name, pat in SUB:
                if re.search(pat, rat):
                    cnt[name] += 1
                    hit = True
                    break
            if not hit:
                cnt["arithmetic, unspecified"] += 1
for name, v in cnt.most_common():
    print("  %-26s %3d  %5.1f%%" % (name, v, 100.0 * v / tot if tot else 0))
print("  total numerical-error cells: %d (first matching category wins; a coding of the\n"
      "  judge's one-sentence rationale, not an independent audit)" % tot)
R["numeric_subtypes"] = dict(total=tot, counts=dict(cnt))

# ---------------------------------------------------- H. evidence by arm
section("H. EVIDENCE SERVED (containment >= %.1f), by arm" % core.TAU)
for a in arms:
    for pipe in ("naive", "agentic"):
        ks = [k for k in arms[a]["cells"] if k[1] == pipe]
        if not ks:
            continue
        hit = sum(1 for k in ks if (arms[a]["cont"].get(k) or 0) >= core.TAU)
        em = sum(1 for k in ks if served_nothing(arms[a]["cells"][k]))
        lo, hi = wilson(hit, len(ks))
        print("  %-5s %-8s n=%4d  evidence served %5.1f%% [%4.1f,%5.1f]   no context %5.1f%%" % (
            a, pipe, len(ks), 100.0 * hit / len(ks), lo, hi, 100.0 * em / len(ks)))
        R.setdefault("evidence", {})["%s|%s" % (a, pipe)] = dict(
            n=len(ks), served=100.0 * hit / len(ks), ci=[lo, hi], empty=100.0 * em / len(ks))

# ------------------------------------------------- I. closed-book and oracle
if "bl" in arms and arms["bl"]["judg"]["judge_llama"]:
    for judge in JUDGES:
        section("I. BASELINES (%s): closed-book | naive 2048 | oracle evidence" % judge)
        print("%-14s %8s %8s %8s | %-24s %9s | %-24s %9s" % (
            "contestant", "closed", "naive", "oracle", "naive - closed [95% CI]", "Holm",
            "oracle - naive [95% CI]", "Holm"))
        rows, p1, p2 = [], [], []
        B = arms["bl"]
        for m in MODELS:
            def vec(pipe):
                return [is_correct(B["cells"][(m, pipe, q)], B["judg"][judge].get((m, pipe, q)))
                        if (m, pipe, q) in B["cells"] else None for q in QIDS]
            vc, vo = vec("closedbook"), vec("oracle")
            vn = correct_vec(m, "naive", "primary", judge)
            def cmp(x, y):
                pr = [(a_, b_) for a_, b_ in zip(x, y) if a_ is not None and b_ is not None]
                if not pr:
                    return None
                a_, b_ = [int(u) for u, _ in pr], [int(v) for _, v in pr]
                d, lo, hi = paired_diff_ci(a_, b_)
                bb = sum(1 for u, v in pr if u and not v)
                cc = sum(1 for u, v in pr if v and not u)
                return dict(d=d, lo=lo, hi=hi, p=exact_mcnemar(bb, cc), n=len(pr))
            c1, c2 = cmp(vc, vn), cmp(vn, vo)
            if c1 is None or c2 is None:
                continue
            rows.append((m, acc(vc)[0], acc(vn)[0], acc(vo)[0], c1, c2))
            p1.append(c1["p"]); p2.append(c2["p"])
        h1, h2 = holm(p1), holm(p2)
        for (m, ac, an, ao, c1, c2), a1, a2 in zip(rows, h1, h2):
            print("%-14s %7.1f%% %7.1f%% %7.1f%% | %+6.1f [%+5.1f,%+5.1f]      %9.5f | %+6.1f [%+5.1f,%+5.1f]      %9.5f" % (
                NICE[m], ac, an, ao, c1["d"], c1["lo"], c1["hi"], a1, c2["d"], c2["lo"], c2["hi"], a2))
            R.setdefault("baselines", {}).setdefault(judge, {})[m] = dict(
                closed=ac, naive=an, oracle=ao,
                naive_minus_closed=dict(c1, p_holm=a1), oracle_minus_naive=dict(c2, p_holm=a2))

R["_grid"] = GRID
os.makedirs(core.OUT, exist_ok=True)
json.dump(R, io.open(os.path.join(core.OUT, "final_tables.json"), "w", encoding="utf-8"),
          indent=1, default=str)
print("\nwrote out/final_tables.json  (grid = %s)" % GRID)
