# -*- coding: utf-8 -*-
"""For each disagreement, report WHICH extracted number and WHICH rescaling
produced the numeric match. Adjudication has to rest on that, not on my
inference about why a match fired.

Also evaluates a CORRECTED matcher. Adjudication exposed two over-permissive
rules in the pre-specified one:
  * a sign-insensitive fallback, which let a model that reported +1.54% match a
    gold of -0.02 (the sign is the answer for a negative-ROA question);
  * unit and percent rescaling applied together, which let 3.97% match a gold of
    39.7% -- exactly the factor-of-ten error the metric is supposed to catch.
Both are reported, pre-specified first.
"""
import json, io, os, re, sys, collections
import step1_numeric_match as N

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")


def match_prov(cands, gold, relmul=1.0, sign_insensitive=True, combine=True):
    """(matched, provenance) -- provenance names the number and factors used."""
    g, _p, hulp = gold
    tol = max(0.01 * relmul * abs(g), hulp)
    for v, _ in cands:
        for uf in N.UNIT_FACTORS:
            for pf in N.PCT_FACTORS:
                if not combine and uf != 1.0 and pf != 1.0:
                    continue
                x = v * uf * pf
                if abs(x - g) <= tol:
                    return True, "%g x%g x%g -> %g (gold %g, tol %g)" % (v, uf, pf, x, g, tol)
                if sign_insensitive and abs(abs(x) - abs(g)) <= tol:
                    return True, "SIGNLESS %g x%g x%g -> %g (gold %g)" % (v, uf, pf, x, g)
    return False, ""


def main():
    rows = json.load(io.open(os.path.join(OUT, "nc2_rows.json"), encoding="utf-8"))
    # rebuild candidate lists from the stored window text
    for r in rows:
        gold = (r["gold"], None, r["half_ulp"])
        cw = N.extract(r["window"])
        r["_prov"] = match_prov(cw, gold)[1]
        r["num_fixed"] = match_prov(cw, gold, sign_insensitive=False, combine=False)[0]

    dis = [r for r in rows if (r["lab_l"] == "CORRECT") != bool(r["num"])]
    print("disagreements under the pre-specified matcher: %d\n" % len(dis))
    for i, r in enumerate(sorted(dis, key=lambda r: (r["qid"], r["model"])), 1):
        side = "J+/n-" if r["lab_l"] == "CORRECT" else "J-/n+"
        print("[%2d] %s %-16s %-7s %s" % (i, side, r["model"], r["pipeline"], r["qid"]))
        print("     gold=%-11s L=%-16s Q=%-16s n_win=%d" % (
            r["gold_raw"], r["lab_l"], r["lab_q"], r["n_win"]))
        if r["_prov"]:
            print("     MATCH VIA: %s" % r["_prov"])
        print("     WIN: %s" % re.sub(r"\s+", " ", r["window"])[:150])

    # corrected matcher
    print("\n" + "=" * 70)
    a = [1 if r["lab_l"] == "CORRECT" else 0 for r in rows]
    for tag, nm in (("num", "pre-specified"), ("num_fixed", "corrected")):
        b = [1 if r[tag] else 0 for r in rows]
        n = len(rows)
        ag = sum(1 for x, y in zip(a, b) if x == y)
        print("%-14s matcher: n=%d agree=%.1f%% kappa=%.3f num+=%.1f%% disagreements=%d" % (
            nm, n, 100.0 * ag / n, N.kappa(a, b), 100.0 * sum(b) / n, n - ag))
    bq = [1 if r["lab_q"] == "CORRECT" else 0 for r in rows]
    b = [1 if r["num_fixed"] else 0 for r in rows]
    print("%-14s matcher: qwen judge kappa=%.3f agree=%.1f%%" % (
        "corrected", N.kappa(bq, b),
        100.0 * sum(1 for x, y in zip(bq, b) if x == y) / len(rows)))

    json.dump(rows, io.open(os.path.join(OUT, "nc3_rows.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nwrote nc3_rows.json")


if __name__ == "__main__":
    main()
