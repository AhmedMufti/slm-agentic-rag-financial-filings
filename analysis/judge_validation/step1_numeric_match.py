# -*- coding: utf-8 -*-
"""
Programmatic validation of the judges' CORRECT verdicts against FinanceBench
gold numerics. No language model is in the reference loop.

Differences from the first pass, both of which were bugs in the first pass:

  1. The comparison is now against the RESOLVED label the analysis pipeline
     uses -- label_for(cell, judgment), i.e. with the deterministic NO_ANSWER
     override applied -- not the raw judge label. The first pass compared
     against raw judge output and so counted 18 cells as judge errors that the
     pipeline already neutralises. The resolved label is what produced every
     number in the paper, so it is what has to be validated.

  2. The absolute tolerance floor is derived from each gold's own written
     precision (half a unit in the last decimal place) instead of a fixed 0.01.
     A fixed floor of 0.01 is simultaneously far too loose for a gold of "0.01"
     and too tight for a gold of "$0.40" billion.

Pre-specified: subset = metrics-generated with scalar gold; window = final-answer
window; tolerance = max(1% relative, half-ULP of the gold); unit and percent
rescaling allowed.
"""
import json, io, os, re, glob, math, sys, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCR = os.path.dirname(os.path.abspath(__file__))
JUDG = os.path.join(ROOT, "judgments_v3")
OUT = os.path.join(SCR, "out")
if not os.path.isdir(OUT):
    os.makedirs(OUT)

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from judged_summary import label_for  # noqa: E402

_NARROW = "\u202f\u00a0\u2009\u2007\u2008\u2006\u2005\u2004\u2003\u2002\u2000\u2001"


def norm(t):
    if not t:
        return ""
    t = re.sub(r"(?<=\d)[" + _NARROW + r"](?=\d)", "", t)
    t = re.sub(r"[" + _NARROW + r"]", " ", t)
    for bad in ("\u2212", "\u2013", "\u2014", "\u2011"):
        t = t.replace(bad, "-")
    return t


GOLD_RE = re.compile(
    r"^\s*\(?\s*(?P<neg>-)?\s*\$?\s*(?P<num>\d[\d,]*(?:\.(?P<dec>\d+))?)\s*"
    r"(?P<suf>%|percent|x|million|billion|thousand)?\s*\)?\s*$", re.I)
SCALE = {"million": 1e6, "billion": 1e9, "thousand": 1e3, "mn": 1e6, "bn": 1e9,
         "m": 1e6, "b": 1e9, "k": 1e3}


def parse_gold(g):
    """(value, is_pct, half_ulp) or None when the gold is not a bare scalar."""
    m = GOLD_RE.match(norm(g or ""))
    if not m:
        return None
    v = float(m.group("num").replace(",", ""))
    if m.group("neg"):
        v = -v
    suf = (m.group("suf") or "").lower()
    ndec = len(m.group("dec") or "")
    half_ulp = 0.5 * (10.0 ** (-ndec))
    if suf in SCALE:
        v *= SCALE[suf]
        half_ulp *= SCALE[suf]
    return v, suf in ("%", "percent"), half_ulp


MARKERS = [r"final\s+answ\w*\s*[:\-]", r"\banswer\s*[:\-]", r"\bthe answer is\b",
           r"\banswer is\b", r"\bin conclusion\b", r"\btherefore\b", r"\bthus\b",
           r"\bhence\b", r"\bso,\s", r"\bresult(?:ing)?\s*(?:is|:)"]
_MARK_RE = re.compile("|".join(MARKERS), re.I)


def final_window(ans):
    a = norm(ans).strip()
    if not a:
        return ""
    hits = list(_MARK_RE.finditer(a))
    if hits:
        w = a[hits[-1].end():]
        if len(w.strip()) >= 2:
            return w
    lines = [l for l in a.splitlines() if l.strip()]
    return lines[-1] if lines else ""


NUM_RE = re.compile(r"(?P<lead>[-(]\s*)?\$?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
                    r"(?P<suf>%|percent|million|billion|thousand|bn|mn|[bmk]\b|x\b)?", re.I)


def extract(text):
    out = []
    for m in NUM_RE.finditer(norm(text)):
        try:
            v = float(m.group("num").replace(",", ""))
        except ValueError:
            continue
        lead = (m.group("lead") or "").strip()
        neg = lead.startswith("-") or lead.startswith("(")
        suf = (m.group("suf") or "").lower().strip()
        if suf in SCALE:
            v *= SCALE[suf]
        out.append((-v if neg else v, suf in ("%", "percent")))
    return out


UNIT_FACTORS = [1.0, 1e-12, 1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9, 1e12]
PCT_FACTORS = [1.0, 0.01, 100.0]


def match(cands, gold, relmul=1.0):
    g, _p, hulp = gold
    tol = max(0.01 * relmul * abs(g), hulp)
    for v, _ in cands:
        for uf in UNIT_FACTORS:
            for pf in PCT_FACTORS:
                x = v * uf * pf
                if abs(x - g) <= tol or abs(abs(x) - abs(g)) <= tol:
                    return True
    return False


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe != 1 else float("nan")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def main():
    cells = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "results_final", "*.jsonl"))):
        with io.open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                cells[(r["qid"], r["model"], r["pipeline"])] = r
    J = {}
    for tag, nm in (("jl", "judge_llama.jsonl"), ("jq", "judge_qwen.jsonl")):
        d = {}
        with io.open(os.path.join(JUDG, nm), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                d[(r["cell_qid"], r["cell_model"], r["cell_pipeline"])] = r
        J[tag] = d

    rows = []
    for key, c in sorted(cells.items()):
        if c.get("question_type") != "metrics-generated":
            continue
        gold = parse_gold(c.get("ground_truth"))
        if gold is None:
            continue
        ans = c.get("answer") or ""
        win = final_window(ans)
        cw, ca = extract(win), extract(ans)
        lab_l, det_l = label_for(c, J["jl"].get(key), strict=True)
        lab_q, det_q = label_for(c, J["jq"].get(key), strict=True)
        rows.append(dict(
            qid=c["qid"], model=c["model"], pipeline=c["pipeline"],
            gold=gold[0], gold_raw=c["ground_truth"], half_ulp=gold[2],
            n_win=len(cw), n_all=len(ca),
            num=match(cw, gold), num_all=match(ca, gold),
            num_tight=match(cw, gold, 0.5), num_loose=match(cw, gold, 2.0),
            lab_l=lab_l, det_l=det_l, lab_q=lab_q, det_q=det_q,
            raw_l=(J["jl"].get(key) or {}).get("label"),
            raw_q=(J["jq"].get(key) or {}).get("label"),
            window=win[:500], answer_tail=ans[-700:]))

    print("metrics-generated cells with scalar gold: %d" % len(rows))
    print("cells resolved by the deterministic override: %d" % sum(1 for r in rows if r["det_l"]))

    print("\n%-34s %5s %7s %7s %8s %7s" % ("comparison", "n", "agree", "kappa", "judge+", "num+"))
    out = {}
    for lab, tag in (("resolved llama", "lab_l"), ("resolved qwen", "lab_q"),
                     ("RAW llama (first pass)", "raw_l"), ("RAW qwen (first pass)", "raw_q")):
        sel = [r for r in rows if r[tag] is not None]
        a = [1 if r[tag] == "CORRECT" else 0 for r in sel]
        b = [1 if r["num"] else 0 for r in sel]
        n = len(sel)
        ag = sum(1 for x, y in zip(a, b) if x == y)
        lo, hi = wilson(ag, n)
        print("%-34s %5d %6.1f%% %7.3f %7.1f%% %6.1f%%  CI[%.3f,%.3f]" % (
            lab, n, 100.0 * ag / n, kappa(a, b), 100.0 * sum(a) / n, 100.0 * sum(b) / n, lo, hi))
        out[lab] = dict(n=n, agree=ag, kappa=kappa(a, b), judge_pos=sum(a),
                        num_pos=sum(b), agree_ci=[lo, hi])

    print("\nsensitivity (resolved llama):")
    for nm, tag in (("tol x0.5", "num_tight"), ("tol x1", "num"), ("tol x2", "num_loose"),
                    ("whole response", "num_all")):
        a = [1 if r["lab_l"] == "CORRECT" else 0 for r in rows]
        b = [1 if r[tag] else 0 for r in rows]
        print("   %-16s agree=%5.1f%%  kappa=%.3f  num+=%.1f%%" % (
            nm, 100.0 * sum(1 for x, y in zip(a, b) if x == y) / len(rows),
            kappa(a, b), 100.0 * sum(b) / len(rows)))

    # windows with many numbers make "any number matches" weak; show it is not driving the result
    nar = [r for r in rows if r["n_win"] <= 3]
    a = [1 if r["lab_l"] == "CORRECT" else 0 for r in nar]
    b = [1 if r["num"] else 0 for r in nar]
    print("   %-16s agree=%5.1f%%  kappa=%.3f  (n=%d cells whose answer window holds <=3 numbers)" % (
        "narrow window", 100.0 * sum(1 for x, y in zip(a, b) if x == y) / len(nar), kappa(a, b), len(nar)))

    conf = collections.Counter()
    for r in rows:
        conf[("CORRECT" if r["lab_l"] == "CORRECT" else "not", "num+" if r["num"] else "num-")] += 1
    print("\nconfusion (resolved primary judge x numeric):")
    for k2 in sorted(conf):
        print("   judge=%-8s %-5s %4d" % (k2[0], k2[1], conf[k2]))

    dis = [r for r in rows if (r["lab_l"] == "CORRECT") != bool(r["num"])]
    print("\ndisagreements to adjudicate: %d" % len(dis))
    for k2, v in collections.Counter(
            (("judge+" if r["lab_l"] == "CORRECT" else "judge-"), r["lab_l"]) for r in dis).most_common():
        print("   %s %-18s %3d" % (k2[0], k2[1], v))

    print("\nper-contestant (resolved primary judge):")
    for m in sorted(set(r["model"] for r in rows)):
        for p in ("naive", "agentic"):
            sel = [r for r in rows if r["model"] == m and r["pipeline"] == p]
            if not sel:
                continue
            a = [1 if r["lab_l"] == "CORRECT" else 0 for r in sel]
            b = [1 if r["num"] else 0 for r in sel]
            print("   %-16s %-8s n=%3d agree=%5.1f%% kappa=%6.3f judge+=%4.1f%% num+=%4.1f%%" % (
                m, p, len(sel), 100.0 * sum(1 for x, y in zip(a, b) if x == y) / len(sel),
                kappa(a, b), 100.0 * sum(a) / len(sel), 100.0 * sum(b) / len(sel)))

    json.dump(rows, io.open(os.path.join(OUT, "nc2_rows.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(dict(n=len(rows), comparisons=out,
                   confusion={"%s|%s" % k2: v for k2, v in conf.items()}),
              io.open(os.path.join(OUT, "nc2_summary.json"), "w", encoding="utf-8"), indent=1)
    with io.open(os.path.join(OUT, "nc2_disagreements.txt"), "w", encoding="utf-8") as fh:
        for i, r in enumerate(sorted(dis, key=lambda r: (r["qid"], r["model"])), 1):
            fh.write("=" * 78 + "\n")
            fh.write("[%d] %s %s %s | gold=%r (%s, halfULP=%s)\n" % (
                i, r["qid"], r["model"], r["pipeline"], r["gold_raw"], r["gold"], r["half_ulp"]))
            fh.write("    resolved llama=%s qwen=%s | raw llama=%s qwen=%s | det=%s | n_win=%d\n" % (
                r["lab_l"], r["lab_q"], r["raw_l"], r["raw_q"], r["det_l"], r["n_win"]))
            fh.write("    WIN : %s\n" % re.sub(r"\s+", " ", r["window"])[:400])
            fh.write("    TAIL: %s\n" % re.sub(r"\s+", " ", r["answer_tail"])[:400])
    print("\nwrote nc2_rows.json / nc2_summary.json / nc2_disagreements.txt")


if __name__ == "__main__":
    main()
