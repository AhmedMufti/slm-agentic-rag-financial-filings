# -*- coding: utf-8 -*-
"""
Three-way agreement: the author's labels, a blind frontier-model annotator, and
the two 70B judges.

Run it on the workbook at any point; it reports the n reached rather than
requiring all 200.

    python score_three_way.py [path/to/validation_workbook.xlsx]

What each pairing is for:

  author vs model annotator   do two independent readers of the same codebook
                              converge? If not, the taxonomy is underspecified
                              and that is the finding, whatever the judges did.
  author vs judge             the comparison the paper needs, and the one it
                              currently cannot report at all.
  model annotator vs judge    already computed in score_model_annotator.py;
                              repeated here on the same subset so all three
                              pairings are measured on identical items.

What this is NOT: ground truth. One of the three raters is an author of the
work being evaluated and another is a language model. Both facts belong next to
any number this prints.
"""
import io, json, glob, os, sys, math, collections

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
BLIND = os.path.join(OUT, "blind")

COARSE = {
    "CORRECT": "CORRECT", "CORRECT_UNGROUNDED": "CORRECT",
    "RETRIEVAL_FAILURE_ABSTAINED": "RETRIEVAL_FAILURE",
    "RETRIEVAL_FAILURE_GUESSED": "RETRIEVAL_FAILURE",
    "HALLUCINATION": "HALLUCINATION", "WRONG_ENTITY": "HALLUCINATION",
    "NUMERICAL_ERROR": "NUMERICAL_ERROR", "INCOMPLETE": "INCOMPLETE",
    "REFUSAL_DECLINED": "REFUSAL", "AMBIGUOUS_GOLD": "EXCLUDED",
    "RETRIEVAL_FAILURE": "RETRIEVAL_FAILURE", "REFUSAL": "REFUSAL",
    "NO_ANSWER": "NO_ANSWER", "EXCLUDED": "EXCLUDED",
}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return float("nan"), float("nan"), 0
    po = sum(1 for a, b in pairs if a == b) / n
    ca = collections.Counter(a for a, _ in pairs)
    cb = collections.Counter(b for _, b in pairs)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    return ((po - pe) / (1 - pe) if pe != 1 else float("nan")), po, n


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def read_workbook(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if "Labeling" not in wb.sheetnames:
        raise SystemExit("no 'Labeling' sheet in %s" % path)
    ws = wb["Labeling"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = [str(h or "").strip() for h in rows[0]]
    try:
        i_id = hdr.index("row_id")
        i_lab = hdr.index("YOUR_LABEL")
        i_cf = hdr.index("YOUR_CONFIDENCE")
        i_nt = hdr.index("YOUR_NOTES")
    except ValueError:
        raise SystemExit("Labeling sheet is missing an expected column")
    out = {}
    for r in rows[1:]:
        if not r or not r[i_id]:
            continue
        lab = (str(r[i_lab]).strip().upper() if r[i_lab] else None)
        if not lab:
            continue
        out[str(r[i_id]).strip()] = dict(
            label=lab,
            conf=(str(r[i_cf]).strip() if r[i_cf] else None),
            note=(str(r[i_nt]).strip() if r[i_nt] else None))
    wb.close()
    return out


def read_model():
    out = {}
    for f in sorted(glob.glob(os.path.join(BLIND, "labels_batch_*.json"))):
        for rec in json.load(io.open(f, encoding="utf-8")):
            rid = str(rec.get("row_id") or "").strip()
            lab = (rec.get("label") or "").strip().upper()
            if rid and lab:
                out[rid] = dict(label=lab, conf=rec.get("confidence"),
                                note=rec.get("note"))
    return out


def known_model_labels():
    """Every label set on disk that a language model produced.

    Each is a candidate for 'the workbook was filled from this', so the list
    has to stay complete: a new model annotator that is not registered here
    can be scored as a human without anything objecting.
    """
    out = []
    m = read_model()
    if m:
        out.append((m, "blind_A (claude-opus-5, language model)"))
    for fn in sorted(glob.glob(os.path.join(OUT, "*_labels.json"))):
        try:
            d = json.load(io.open(fn, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and isinstance(d.get("labels"), list):
            if d.get("annotator_type") != "language_model":
                continue
            lab = {str(r["row_id"]).strip(): (r.get("label") or "").strip().upper()
                   for r in d["labels"]}
            out.append((lab, "%s (language model)" % d.get("annotator", os.path.basename(fn))))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "validation_workbook.xlsx")
    if not os.path.exists(path):
        raise SystemExit("workbook not found: %s" % path)
    key = {r["row_id"]: r for r in json.load(io.open(os.path.join(OUT, "sample_key.json"),
                                                     encoding="utf-8"))}
    H = read_workbook(path)          # the labels in the workbook
    M = read_model()                 # the blind model annotator's labels

    # A workbook is only the HUMAN pass if a human filled it in. The workbook is
    # an ordinary .xlsx and anything can write to it, so check whether what came
    # back is just a model's label set copied in. Reporting a model pass in a
    # column headed "author" would put "a human validated the judges" into the
    # paper on the strength of no human having done so.
    rater = "author"
    for other, name in known_model_labels():
        shared = set(H) & set(other)
        if len(shared) < 20:
            continue
        eq = sum(1 for r in shared if H[r]["label"] == other[r])
        frac = eq / len(shared)
        if frac == 1.0:
            rater = name
            print("!" * 74)
            print("PROVENANCE: the workbook's labels are identical to %s" % name)
            print("on all %d shared items. This is a MODEL pass, not a human pass." % len(shared))
            print("Scoring it as '%s'. The human validation is still outstanding." % name)
            print("!" * 74)
            break
        if frac >= 0.90:
            # Not identical, so this could be a human who happens to agree, or a
            # copy with a few edits. The two are indistinguishable from the file
            # alone, so say so rather than pick one.
            print("!" * 74)
            print("PROVENANCE WARNING: the workbook matches %s" % name)
            print("on %d of %d items (%.1f%%). Two independent raters rarely agree"
                  % (eq, len(shared), 100 * frac))
            print("that closely on this taxonomy -- the two language models already")
            print("scored agree with each other on 89.1%. Confirm this is a genuine")
            print("independent pass before any of it goes into the paper.")
            print("!" * 74)

    # The paper's labels are the RESOLVED ones (deterministic NO_ANSWER override
    # applied on top of the judge verdict). Comparing against the raw primary
    # judge is only the same comparison while the two coincide on this sample,
    # which they do because the sample universe excluded override cells. Check
    # it rather than trust it: an earlier version of this analysis scored raw
    # labels by mistake and the error was invisible in the output.
    mism = [r for r in key if key[r]["resolved"] != key[r]["judge_llama"]]
    if mism:
        raise SystemExit("resolved != primary judge on %d items (e.g. %s). "
                         "Score against 'resolved', not the raw verdict."
                         % (len(mism), ", ".join(sorted(mism)[:5])))
    print("  resolved == primary judge on all %d items (checked)" % len(key))

    print("=" * 74)
    print("COVERAGE")
    print("  sample                      : %d items" % len(key))
    print("  workbook labelled           : %d" % len(H))
    print("  model annotator labelled    : %d" % len(M))
    both = sorted(set(H) & set(M) & set(key))
    print("  all three raters present    : %d" % len(both))
    if not both:
        print("\nNothing to compare yet. Fill in YOUR_LABEL on the Labeling sheet and rerun.")
        return
    badH = sorted({H[r]["label"] for r in H} - set(COARSE))
    if badH:
        print("  workbook labels outside the codebook: %s" % ", ".join(badH))

    # a rater flagging the gold as unscoreable removes the item, as the codebook says
    excl = [r for r in both if "AMBIGUOUS_GOLD" in (H[r]["label"], M[r]["label"])]
    scor = [r for r in both if r not in set(excl)]
    print("  flagged AMBIGUOUS_GOLD by either rater: %d (excluded)" % len(excl))
    print("  scored                      : %d" % len(scor))
    if not scor:
        return

    def crs(x):
        return COARSE.get(x, x)

    def lab(src, r, gran):
        if src == "H":
            v = H[r]["label"]
        elif src == "M":
            v = M[r]["label"]
        elif src == "JL":
            v = key[r]["judge_llama_fine"] if gran == "fine" else key[r]["judge_llama"]
            v = v or key[r]["judge_llama"]
        else:
            v = key[r]["judge_qwen_fine"] if gran == "fine" else key[r]["judge_qwen"]
            v = v or key[r]["judge_qwen"]
        return v if gran == "fine" else crs(v)

    PAIRS = [(rater, "H", "primary judge", "JL"),
             (rater, "H", "second judge", "JQ"),
             (rater, "H", "blind_A", "M"),
             ("blind_A", "M", "primary judge", "JL")]

    print("\n" + "=" * 74)
    print("TAXONOMY AGREEMENT")
    hdr = "%-38s %6s %10s %8s" % ("pairing", "n", "agreement", "kappa")
    print(hdr)
    print("-" * len(hdr))
    res = {}
    for gran in ("coarse", "fine"):
        print("  -- %s --" % gran)
        for an, a, bn, b in PAIRS:
            pairs = [(lab(a, r, gran), lab(b, r, gran)) for r in scor]
            k, po, n = kappa(pairs)
            lo, hi = wilson(int(round(po * n)), n)
            print("%-38s %6d %9.1f%% %8.3f  CI [%.1f%%, %.1f%%]"
                  % ("  %s vs %s" % (an, bn), n, 100 * po, k, 100 * lo, 100 * hi))
            res["%s|%s|%s" % (a, b, gran)] = dict(n=n, agreement=po, kappa=k)

    print("\n" + "=" * 74)
    print("CORRECTNESS ONLY (correct vs not) -- what every accuracy number rests on")
    for an, a, bn, b in PAIRS:
        pairs = [(lab(a, r, "coarse") == "CORRECT", lab(b, r, "coarse") == "CORRECT")
                 for r in scor]
        k, po, n = kappa(pairs)
        print("  %-34s kappa=%6.3f  agreement=%5.1f%%  (n=%d)"
              % ("%s vs %s" % (an, bn), k, 100 * po, n))

    print("\n" + "=" * 74)
    print("WHERE %s AND THE PRIMARY JUDGE DIVERGE (coarse)" % rater.upper())
    conf = collections.Counter()
    for r in scor:
        conf[(lab("H", r, "coarse"), lab("JL", r, "coarse"))] += 1
    rs = sorted({a for a, _ in conf})
    cs = sorted({b for _, b in conf})
    w = max([len(x) for x in rs] + [6]) + 1
    print("  %-*s %s" % (w, rater[:12] + "\\judge", " ".join("%10s" % c[:10] for c in cs)))
    for a in rs:
        print("  %-*s %s" % (w, a[:w], " ".join("%10d" % conf[(a, c)] for c in cs)))
    off = sorted(((v, a, b) for (a, b), v in conf.items() if a != b), reverse=True)
    if off:
        print("\n  largest disagreements:")
        for v, a, b in off[:6]:
            print("    %4d  %-14s %-18s judge %s" % (v, rater[:14], a, b))

    print("\n" + "=" * 74)
    print("THE BOUNDARY IN QUESTION: retrieval failure vs hallucination")
    for nm, src in ((rater, "H"), ("blind_A", "M"),
                    ("primary judge", "JL"), ("second judge", "JQ")):
        c = collections.Counter(lab(src, r, "coarse") for r in scor)
        tot = sum(c.values())
        print("  %-16s RETRIEVAL_FAILURE %3d (%4.1f%%)   HALLUCINATION %3d (%4.1f%%)"
              % (nm, c["RETRIEVAL_FAILURE"], 100.0 * c["RETRIEVAL_FAILURE"] / tot,
                 c["HALLUCINATION"], 100.0 * c["HALLUCINATION"] / tot))
    print("\n  Two language models reading the same codebook land in different")
    print("  places here; so do the two judges. Until a human labels this sample,")
    print("  no rater on this list settles the boundary.")

    print("\n" + "=" * 74)
    print("BY QUESTION TYPE (%s vs primary judge, coarse)" % rater)
    for qt in sorted({key[r]["question_type"] for r in scor}):
        sel = [r for r in scor if key[r]["question_type"] == qt]
        k, po, n = kappa([(lab("H", r, "coarse"), lab("JL", r, "coarse")) for r in sel])
        print("  %-20s n=%3d  agreement=%5.1f%%  kappa=%6.3f" % (qt, n, 100 * po, k))

    cc = collections.Counter(H[r]["conf"] for r in scor)
    print("\n%s confidence: %s" % (rater, dict(cc)))

    json.dump(dict(n_sample=len(key), n_author=len(H), n_model=len(M),
                   n_scored=len(scor), n_excluded=len(excl), results=res,
                   confusion={"%s|%s" % k2: v for k2, v in conf.items()}),
              io.open(os.path.join(OUT, "three_way_result.json"), "w",
                      encoding="utf-8"), indent=1)
    print("wrote out/three_way_result.json")
    print("\nNeither the author nor the model annotator is ground truth: one wrote")
    print("the work being evaluated, the other is a language model. Report both.")
    print("\nTwo caveats the figures above cannot show.")
    print("  1. 'resolved' equals the primary judge on all 200 items, so the")
    print("     author-vs-judge and annotator-vs-judge columns are both measured")
    print("     against Llama alone, not against an arbitration of the two")
    print("     judges. The pairings overlap more than they appear to.")
    print("  2. The blind annotator's strict-CORRECT vs CORRECT_UNGROUNDED")
    print("     threshold differs across its four batches (p=0.0007 among")
    print("     judge-correct items, Holm-corrected 0.0065). That moves the")
    print("     grounding label, not correctness. Its correctness dissents show")
    print("     no such trend (p=0.235), and batch 1's clean sheet is an easy")
    print("     draw: the two judges agree with EACH OTHER on 50/50 there too.")
    print("Run the same tests, with that control, on the author's labels:")
    print("    python annotator_drift.py --author %s" % os.path.basename(path))


if __name__ == "__main__":
    main()
