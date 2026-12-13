# -*- coding: utf-8 -*-
"""Disagreement list under the corrected matcher, with provenance, for adjudication."""
import json, io, os, re
import step1_numeric_match as N
from step2_provenance import match_prov

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")

# a 4-digit number introduced by a fiscal-year marker is a year, not a quantity
_YEAR = re.compile(r"(?:FY|fiscal\s+year|year\s+ended|ended|in|for)\s*:?\s*$", re.I)


def extract_noyear(text):
    t = N.norm(text)
    out = []
    for m in N.NUM_RE.finditer(t):
        raw = m.group("num").replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        if re.fullmatch(r"(19|20)\d\d", raw) and not m.group("suf"):
            # drop bare years, whether or not a marker precedes them
            continue
        lead = (m.group("lead") or "").strip()
        neg = lead.startswith("-") or lead.startswith("(")
        suf = (m.group("suf") or "").lower().strip()
        if suf in N.SCALE:
            v *= N.SCALE[suf]
        out.append((-v if neg else v, suf in ("%", "percent")))
    return out


def main():
    rows = json.load(io.open(os.path.join(OUT, "nc3_rows.json"), encoding="utf-8"))
    for r in rows:
        gold = (r["gold"], None, r["half_ulp"])
        cw = extract_noyear(r["window"])
        ok, prov = match_prov(cw, gold, sign_insensitive=False, combine=False)
        r["num_final"], r["prov_final"] = ok, prov

    a = [1 if r["lab_l"] == "CORRECT" else 0 for r in rows]
    for tag, nm in (("num", "pre-specified"), ("num_fixed", "corrected"), ("num_final", "corrected+noyear")):
        b = [1 if r[tag] else 0 for r in rows]
        ag = sum(1 for x, y in zip(a, b) if x == y)
        print("%-18s n=%d agree=%5.1f%% kappa=%.3f num+=%.1f%% disagree=%d" % (
            nm, len(rows), 100.0 * ag / len(rows), N.kappa(a, b),
            100.0 * sum(b) / len(rows), len(rows) - ag))
    bq = [1 if r["lab_q"] == "CORRECT" else 0 for r in rows]
    b = [1 if r["num_final"] else 0 for r in rows]
    print("%-18s qwen judge: agree=%5.1f%% kappa=%.3f" % (
        "corrected+noyear", 100.0 * sum(1 for x, y in zip(bq, b) if x == y) / len(rows), N.kappa(bq, b)))

    dis = sorted([r for r in rows if (r["lab_l"] == "CORRECT") != bool(r["num_final"])],
                 key=lambda r: (r["qid"], r["model"], r["pipeline"]))
    print("\n%d disagreements to adjudicate\n" % len(dis))
    for i, r in enumerate(dis, 1):
        side = "J+/n-" if r["lab_l"] == "CORRECT" else "J-/n+"
        print("[%2d] %s %-16s %-7s %s  gold=%s" % (
            i, side, r["model"], r["pipeline"], r["qid"], r["gold_raw"]))
        print("     L=%-16s Q=%-16s n_win=%d%s" % (
            r["lab_l"], r["lab_q"], r["n_win"],
            ("  via %s" % r["prov_final"]) if r["prov_final"] else ""))
        print("     WIN: %s" % re.sub(r"\s+", " ", r["window"])[:165])

    json.dump(rows, io.open(os.path.join(OUT, "nc4_rows.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nwrote nc4_rows.json")


if __name__ == "__main__":
    main()
