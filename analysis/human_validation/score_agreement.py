# -*- coding: utf-8 -*-
"""
Score the two-annotator validation once both sheets are filled in.

Run from this directory, with whichever instrument the annotators used:

  python score_agreement.py                                  # the default workbook
  python score_agreement.py path/to/filled_workbook.xlsx      # a workbook elsewhere
  python score_agreement.py --forms out/labels_A.json out/labels_B.json

The HTML form (build_form.py) exports one JSON per annotator; the spreadsheet
(build_sample.py) carries both sheets in one file. Either is accepted, and both
join back to the sample on row_id, so the two instruments are interchangeable.

Reports, in the order a reviewer will want them:

  1. completeness and any labels outside the codebook
  2. annotator A vs annotator B      -- can humans do this task at all?
  3. each annotator vs the judge     -- is the judge doing what a human would?
  4. majority human vs the judge     -- the headline number for the paper
  5. per-category kappa              -- which labels are unreliable
  6. correctness only (CORRECT vs not), which is what the accuracy numbers use
  7. the confusion matrix, so the failure mode of the labelling is visible

Nothing here is specific to a particular result. If the humans disagree with
the judge, this prints that just as readily.
"""
import json, io, os, sys, math, collections

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")

COARSE = {
    "CORRECT": "CORRECT", "CORRECT_UNGROUNDED": "CORRECT",
    "RETRIEVAL_FAILURE_ABSTAINED": "RETRIEVAL_FAILURE",
    "RETRIEVAL_FAILURE_GUESSED": "RETRIEVAL_FAILURE",
    "HALLUCINATION": "HALLUCINATION", "WRONG_ENTITY": "HALLUCINATION",
    "NUMERICAL_ERROR": "NUMERICAL_ERROR", "INCOMPLETE": "INCOMPLETE",
    "REFUSAL_DECLINED": "REFUSAL", "AMBIGUOUS_GOLD": "EXCLUDED",
    # judge/harness coarse labels pass through unchanged
    "RETRIEVAL_FAILURE": "RETRIEVAL_FAILURE", "REFUSAL": "REFUSAL",
    "NO_ANSWER": "NO_ANSWER", "EXCLUDED": "EXCLUDED",
}


def kappa(pairs):
    """Cohen's kappa over (a, b) categorical pairs."""
    n = len(pairs)
    if n == 0:
        return float("nan"), float("nan"), 0
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    k = (po - pe) / (1 - pe) if pe != 1 else float("nan")
    return k, po, n


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def read_forms(path_a, path_b):
    """Read the HTML form's exported JSON, one file per annotator."""
    got = {}
    for who, p in (("A", path_a), ("B", path_b)):
        if not os.path.exists(p):
            raise SystemExit("no export at %s" % p)
        blob = json.load(io.open(p, encoding="utf-8"))
        said = str(blob.get("annotator") or "").strip().upper()
        if said and said != who:
            print("  note: %s says annotator=%r but was passed as %s; using %s"
                  % (os.path.basename(p), said, who, who))
        d = {}
        for rec in blob.get("labels") or []:
            rid = str(rec.get("row_id") or "").strip()
            if not rid:
                continue
            lab = rec.get("label")
            d[rid] = dict(
                label=(str(lab).strip().upper() if lab else None),
                conf=rec.get("confidence"),
                note=rec.get("note"))
        got[who] = d
    return got


def read_sheets(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    got = {}
    for who in ("A", "B"):
        nm = "Annotator_%s" % who
        if nm not in wb.sheetnames:
            raise SystemExit("workbook has no sheet %r" % nm)
        ws = wb[nm]
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(h or "") for h in rows[0]]
        try:
            i_id = hdr.index("row_id")
            i_lab = hdr.index("YOUR_LABEL")
            i_cf = hdr.index("YOUR_CONFIDENCE")
            i_nt = hdr.index("YOUR_NOTES")
        except ValueError:
            raise SystemExit("sheet %s is missing one of the expected columns" % nm)
        d = {}
        for r in rows[1:]:
            if not r or not r[i_id]:
                continue
            d[str(r[i_id]).strip()] = dict(
                label=(str(r[i_lab]).strip().upper() if r[i_lab] else None),
                conf=(str(r[i_cf]).strip() if r[i_cf] else None),
                note=(str(r[i_nt]).strip() if r[i_nt] else None))
        got[who] = d
    wb.close()
    return got


def main():
    argv = sys.argv[1:]
    keyp = os.path.join(OUT, "sample_key.json")
    if not os.path.exists(keyp):
        raise SystemExit("no key at %s -- run build_sample.py first" % keyp)
    key = {r["row_id"]: r for r in json.load(io.open(keyp, encoding="utf-8"))}

    if argv and argv[0] == "--forms":
        if len(argv) != 3:
            raise SystemExit("usage: score_agreement.py --forms labels_A.json labels_B.json")
        print("reading HTML-form exports:\n  A: %s\n  B: %s" % (argv[1], argv[2]))
        ann = read_forms(argv[1], argv[2])
    else:
        path = argv[0] if argv else os.path.join(OUT, "annotation_workbook.xlsx")
        if not os.path.exists(path):
            raise SystemExit("no workbook at %s -- run build_sample.py first, or pass "
                             "--forms labels_A.json labels_B.json" % path)
        print("reading workbook: %s" % path)
        ann = read_sheets(path)

    unknown = sorted({r for who in ("A", "B") for r in ann[who]} - set(key))
    if unknown:
        print("  warning: %d row_id(s) not in the sample key, ignored: %s"
              % (len(unknown), ", ".join(unknown[:6])))

    # ---- 1. completeness
    print("=" * 68)
    print("COMPLETENESS")
    valid = set(COARSE)
    for who in ("A", "B"):
        d = ann[who]
        filled = [k for k, v in d.items() if v["label"]]
        bad = sorted({v["label"] for v in d.values() if v["label"] and v["label"] not in valid})
        print("  annotator %s: %d of %d rows labelled%s" % (
            who, len(filled), len(key), ("" if len(filled) == len(key) else "   <-- INCOMPLETE")))
        if bad:
            print("     labels outside the codebook: %s" % ", ".join(bad))
    both = [r for r in key if ann["A"].get(r, {}).get("label") and ann["B"].get(r, {}).get("label")]
    both = [r for r in both
            if ann["A"][r]["label"] in valid and ann["B"][r]["label"] in valid]
    print("  rows usable (both annotators, valid labels): %d" % len(both))
    if not both:
        raise SystemExit("\nNothing to score yet. Fill in YOUR_LABEL on both sheets.")

    # cells either annotator flagged as unscoreable are excluded, as the
    # codebook says they should be, but the count is reported
    excl = [r for r in both if "AMBIGUOUS_GOLD" in (ann["A"][r]["label"], ann["B"][r]["label"])]
    scor = [r for r in both if r not in set(excl)]
    print("  flagged AMBIGUOUS_GOLD by at least one annotator: %d (excluded below)" % len(excl))
    print("  scored: %d" % len(scor))

    def fine(who, r):
        return ann[who][r]["label"]

    def crs(x):
        return COARSE.get(x, x)

    # ---- 2. annotator vs annotator
    print("\n" + "=" * 68)
    print("ANNOTATOR A vs ANNOTATOR B  (can humans do this task?)")
    for gran, f in (("fine (10 labels)", lambda r: (fine("A", r), fine("B", r))),
                    ("coarse (7 groups)", lambda r: (crs(fine("A", r)), crs(fine("B", r))))):
        k, po, n = kappa([f(r) for r in scor])
        lo, hi = wilson(int(round(po * n)), n)
        print("  %-20s kappa=%.3f  observed agreement=%.1f%%  95%% CI [%.1f%%, %.1f%%]  n=%d" % (
            gran, k, 100 * po, 100 * lo, 100 * hi, n))

    # ---- 3. each annotator vs the judge
    print("\n" + "=" * 68)
    print("EACH ANNOTATOR vs THE AUTOMATED JUDGE")
    for jname, jkey, jfine in (("Llama-3.3-70B (primary)", "judge_llama", "judge_llama_fine"),
                               ("Qwen2.5-72B (second)", "judge_qwen", "judge_qwen_fine")):
        print("  %s" % jname)
        for who in ("A", "B"):
            kf, pof, nf = kappa([(fine(who, r), key[r][jfine] or key[r][jkey]) for r in scor])
            kc, poc, nc = kappa([(crs(fine(who, r)), crs(key[r][jkey])) for r in scor])
            print("     annotator %s: fine kappa=%.3f (%.1f%%)   coarse kappa=%.3f (%.1f%%)" % (
                who, kf, 100 * pof, kc, 100 * poc))

    # ---- 4. majority human vs judge  (the headline)
    print("\n" + "=" * 68)
    print("CONSENSUS HUMAN vs THE JUDGE  (the number to report)")
    agree_rows = [r for r in scor if crs(fine("A", r)) == crs(fine("B", r))]
    print("  rows where the two annotators agree at coarse level: %d of %d (%.1f%%)" % (
        len(agree_rows), len(scor), 100.0 * len(agree_rows) / len(scor)))
    for jname, jkey in (("primary judge", "judge_llama"), ("second judge", "judge_qwen")):
        k, po, n = kappa([(crs(fine("A", r)), crs(key[r][jkey])) for r in agree_rows])
        lo, hi = wilson(int(round(po * n)), n)
        print("  consensus vs %-14s kappa=%.3f  agreement=%.1f%%  95%% CI [%.1f%%, %.1f%%]  n=%d" % (
            jname, k, 100 * po, 100 * lo, 100 * hi, n))

    # ---- 5. per-category
    print("\n" + "=" * 68)
    print("PER-CATEGORY kappa (one-vs-rest), consensus humans vs primary judge")
    cats = sorted({crs(fine("A", r)) for r in agree_rows} |
                  {crs(key[r]["judge_llama"]) for r in agree_rows})
    print("  %-20s %7s %7s %8s" % ("category", "n_human", "n_judge", "kappa"))
    for c in cats:
        pairs = [(crs(fine("A", r)) == c, crs(key[r]["judge_llama"]) == c) for r in agree_rows]
        k, _po, _n = kappa(pairs)
        print("  %-20s %7d %7d %8.3f" % (
            c, sum(1 for a, _ in pairs if a), sum(1 for _, b in pairs if b), k))

    # ---- 6. correctness only
    print("\n" + "=" * 68)
    print("CORRECTNESS ONLY (CORRECT vs not) -- what the accuracy numbers rest on")
    for gran, pairs in (
            ("A vs B", [(crs(fine("A", r)) == "CORRECT", crs(fine("B", r)) == "CORRECT") for r in scor]),
            ("A vs judge", [(crs(fine("A", r)) == "CORRECT", crs(key[r]["judge_llama"]) == "CORRECT") for r in scor]),
            ("B vs judge", [(crs(fine("B", r)) == "CORRECT", crs(key[r]["judge_llama"]) == "CORRECT") for r in scor]),
            ("consensus vs judge", [(crs(fine("A", r)) == "CORRECT", crs(key[r]["judge_llama"]) == "CORRECT") for r in agree_rows])):
        k, po, n = kappa(pairs)
        hp = sum(1 for a, _ in pairs if a) / max(1, n)
        jp = sum(1 for _, b in pairs if b) / max(1, n)
        print("  %-20s kappa=%.3f  agreement=%.1f%%  human CORRECT=%.1f%%  judge CORRECT=%.1f%%  n=%d" % (
            gran, k, 100 * po, 100 * hp, 100 * jp, n))

    # ---- 7. confusion
    print("\n" + "=" * 68)
    print("CONFUSION: consensus human (row) x primary judge (column)")
    conf = collections.Counter()
    for r in agree_rows:
        conf[(crs(fine("A", r)), crs(key[r]["judge_llama"]))] += 1
    hs = sorted({a for a, _ in conf})
    js = sorted({b for _, b in conf})
    print("  %-18s %s" % ("", " ".join("%10s" % j[:10] for j in js)))
    for h in hs:
        print("  %-18s %s" % (h[:18], " ".join("%10d" % conf[(h, j)] for j in js)))

    # ---- disagreement dump, so adjudication can follow
    dis = [r for r in scor if crs(fine("A", r)) != crs(key[r]["judge_llama"])
           or crs(fine("B", r)) != crs(key[r]["judge_llama"])]
    with io.open(os.path.join(OUT, "human_judge_disagreements.txt"), "w", encoding="utf-8") as fh:
        for r in dis:
            k2 = key[r]
            fh.write("=" * 76 + "\n")
            fh.write("%s %s %s %s\n" % (r, k2["qid"], k2["model"], k2["pipeline"]))
            fh.write("  A=%s  B=%s  judge=%s/%s\n" % (
                fine("A", r), fine("B", r), k2["judge_llama"], k2["judge_qwen"]))
            fh.write("  A note: %s\n  B note: %s\n" % (
                ann["A"][r]["note"] or "-", ann["B"][r]["note"] or "-"))
            fh.write("  Q: %s\n  GOLD: %s\n  ANSWER: %s\n" % (
                k2["question"][:300], k2["gold"][:300], k2["answer"][:600]))
    print("\nwrote out/human_judge_disagreements.txt (%d rows) for adjudication" % len(dis))

    json.dump(dict(
        n_sample=len(key), n_usable=len(both), n_scored=len(scor),
        n_ambiguous_gold=len(excl), n_annotators_agree=len(agree_rows),
        aa_fine=kappa([(fine("A", r), fine("B", r)) for r in scor])[0],
        aa_coarse=kappa([(crs(fine("A", r)), crs(fine("B", r))) for r in scor])[0],
        consensus_vs_primary=kappa([(crs(fine("A", r)), crs(key[r]["judge_llama"])) for r in agree_rows])[0],
        consensus_vs_second=kappa([(crs(fine("A", r)), crs(key[r]["judge_qwen"])) for r in agree_rows])[0],
    ), io.open(os.path.join(OUT, "human_validation_result.json"), "w", encoding="utf-8"), indent=1)
    print("wrote out/human_validation_result.json")


if __name__ == "__main__":
    main()
