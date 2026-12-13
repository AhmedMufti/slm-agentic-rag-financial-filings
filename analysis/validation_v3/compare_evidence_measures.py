# -*- coding: utf-8 -*-
"""Which deterministic evidence measure best tracks a careful reader?

The pre-specified measure (character 5-gram containment of the gold span in the
UNION of served text) was validated against two blind annotators and agreed only
moderately: it almost never misses evidence a reader sees, but credits
generic overlap, and it rises with the amount of text served, so it is biased
upward for any arm that retrieves more.

This tests alternatives that are less sensitive to volume or that target the
specific facts. Every candidate is reported, not only the best, and the sample
is the same 102 items the annotators labelled, so any choice made from it is
optimistic by construction; the paper says so. The candidate set was fixed
before any of its scores were computed.

  union5     char 5-gram containment, union of all served chunks   (pre-specified)
  best5      same, but against the single best served chunk
  num        share of the gold span's numbers (>= 3 digits, commas stripped)
             that appear in the served text
  word       share of the gold span's content words (>= 5 letters, not in a
             short stop list) that appear in the served text
  numword    num when the span has at least 3 such numbers, else word

    python compare_evidence_measures.py
"""
import io, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import core  # noqa: E402
from core import load_arm, load_gold, grams  # noqa: E402
from score_v3 import load_labels, kappa, boot_ci, agree  # noqa: E402
from build_sample import split_chunks  # noqa: E402

NUM = re.compile(r"\d[\d,]*\.?\d*")
WORD = re.compile(r"[A-Za-z]{5,}")
STOP = set("""which their there these those would could should about after before
between during other under while where because through against being having
company companies year years ended total including related""".split())


def numbers(t):
    out = set()
    for m in NUM.findall(t or ""):
        d = m.replace(",", "").rstrip(".")
        if len(re.sub(r"\D", "", d)) >= 3:
            out.add(d)
    return out


def words(t):
    return {w.lower() for w in WORD.findall(t or "") if w.lower() not in STOP}


def measures(cell, spans):
    ctxs = cell.get("contexts") or []
    chunks = split_chunks(ctxs)
    served = "\n".join(ctxs)
    sn, sw = numbers(served), words(served)
    union = set()
    for c in ctxs:
        union |= grams(c)
    cg = [grams(c) for c in chunks]
    u5, b5, nm, wd, nw = [], [], [], [], []
    for t in spans:
        g = grams(t)
        u5.append(len(g & union) / len(g) if g else 0.0)
        b5.append(max((len(g & x) / len(g) for x in cg), default=0.0) if g else 0.0)
        nn, ww = numbers(t), words(t)
        n_ = len(nn & sn) / len(nn) if nn else None
        w_ = len(ww & sw) / len(ww) if ww else 0.0
        nm.append(n_ if n_ is not None else w_)
        wd.append(w_)
        nw.append(n_ if (n_ is not None and len(nn) >= 3) else w_)
    m = lambda v: sum(v) / len(v) if v else 0.0
    return dict(union5=m(u5), best5=m(b5), num=m(nm), word=m(wd), numword=m(nw))


def main():
    A, B = load_labels("A"), load_labels("B")
    key = json.load(io.open(os.path.join(HERE, "out", "sample_key.json"), encoding="utf-8"))
    gold = load_gold()
    cells = {a: load_arm(a)[0] for a in ("ctl", "rc")}
    rows = []
    for k in key:
        ck = (k["model"], k["pipeline"], k["qid"])
        arm = "ctl" if ck in cells["ctl"] else "rc"
        rows.append((k["row_id"], k["pipeline"], measures(cells[arm][ck], gold[k["qid"]]["texts"])))
    names = ["union5", "best5", "num", "word", "numword"]
    print("%d items; reader 'present' = annotator said yes; kappa and agreement vs each annotator\n" % len(rows))
    print("%-9s %5s | %-26s | %-26s | %s" % ("measure", "tau", "annotator A", "annotator B", "gap: says-present minus reader-present  (naive / agentic)"))
    out = {}
    for nm in names:
        for tau in (0.3, 0.5, 0.7, 0.8, 0.9):
            line, res = [], {}
            for who, L in (("A", A), ("B", B)):
                pr = [((L[r]["evidence_in_excerpts"] == "yes"), m[nm] >= tau) for r, _, m in rows]
                k, po, n = kappa(pr)
                lo, hi = boot_ci(pr, lambda p: kappa(p)[0], 2000)
                res[who] = dict(kappa=k, agreement=100 * po, k_lo=lo, k_hi=hi)
                line.append("agree %4.1f%%  k=%.2f [%.2f,%.2f]" % (100 * po, k, lo, hi))
            gaps = []
            for pipe in ("naive", "agentic"):
                sel = [(r, m) for r, p, m in rows if p == pipe]
                said = 100.0 * sum(1 for r, m in sel if m[nm] >= tau) / len(sel)
                real = 100.0 * sum(1 for r, m in sel if A[r]["evidence_in_excerpts"] == "yes") / len(sel)
                gaps.append(said - real)
            res["gap_naive"], res["gap_agentic"] = gaps
            out["%s|%.1f" % (nm, tau)] = res
            print("%-9s %5.1f | %-26s | %-26s | %+5.1f / %+5.1f" % (nm, tau, line[0], line[1], gaps[0], gaps[1]))
        print()
    best = max(out.items(), key=lambda kv: (kv[1]["A"]["kappa"] + kv[1]["B"]["kappa"]) / 2)
    print("highest mean kappa: %s  (A %.3f, B %.3f)" % (best[0], best[1]["A"]["kappa"], best[1]["B"]["kappa"]))
    json.dump(out, io.open(os.path.join(HERE, "out", "evidence_measures.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
