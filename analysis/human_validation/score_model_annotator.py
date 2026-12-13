# -*- coding: utf-8 -*-
"""
Score a blind model annotator against the two 70B judges.

The annotator saw only the codebook and the annotator-visible fields (question,
gold, retrieved excerpts, model answer). It did not see either judge's label,
the resolved outcome, or which contestant produced the answer, so its labels are
formed independently of the pipeline being evaluated.

What this can and cannot claim is worth stating in the code, because the
distinction is the whole point:

  * it CAN establish whether the taxonomy is specified well enough that an
    independent reader converges with the judges, and where it does not;
  * it CAN cover the ~100 prose questions that the arithmetic validation in
    ../judge_validation/ cannot reach;
  * it CANNOT serve as human validation. A frontier model is still a language
    model, and shared failure modes stay invisible. Report it as a judge-family
    agreement study, never as ground truth.

    python score_model_annotator.py
"""
import io, json, glob, os, sys, math, collections

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
BLIND = os.path.join(OUT, "blind")
MR = os.path.dirname(os.path.dirname(SCR))
sys.path.insert(0, MR)
sys.path.insert(0, os.path.join(MR, "analysis"))
from judged_summary import label_for  # noqa: E402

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


def main():
    key = {r["row_id"]: r for r in json.load(io.open(os.path.join(OUT, "sample_key.json"),
                                                     encoding="utf-8"))}
    ann, dupes = {}, []
    files = sorted(glob.glob(os.path.join(BLIND, "labels_batch_*.json")))
    if not files:
        raise SystemExit("no labels_batch_*.json in %s" % BLIND)
    for f in files:
        for rec in json.load(io.open(f, encoding="utf-8")):
            rid = str(rec.get("row_id") or "").strip()
            lab = (rec.get("label") or "").strip().upper()
            if not rid or not lab:
                continue
            if rid in ann:
                dupes.append(rid)
            ann[rid] = dict(label=lab, conf=rec.get("confidence"), note=rec.get("note"))
    print("batches read      : %d" % len(files))
    print("items labelled    : %d of %d" % (len(ann), len(key)))
    if dupes:
        print("  duplicate row_ids: %d %s" % (len(dupes), sorted(set(dupes))[:5]))
    bad = sorted({v["label"] for v in ann.values()} - set(COARSE))
    if bad:
        print("  labels outside the codebook: %s" % ", ".join(bad))
    unknown = sorted(set(ann) - set(key))
    if unknown:
        print("  row_ids not in the sample: %s" % ", ".join(unknown[:6]))

    usable = [r for r in key if r in ann and ann[r]["label"] in COARSE]
    excl = [r for r in usable if ann[r]["label"] == "AMBIGUOUS_GOLD"]
    scor = [r for r in usable if r not in set(excl)]
    print("usable            : %d" % len(usable))
    print("flagged AMBIGUOUS_GOLD by the annotator: %d (excluded below)" % len(excl))
    print("scored            : %d" % len(scor))

    def crs(x):
        return COARSE.get(x, x)

    print("\n" + "=" * 74)
    print("AGREEMENT: blind model annotator vs each 70B judge")
    hdr = "%-26s %6s %9s %9s" % ("comparison", "n", "agreement", "kappa")
    print(hdr)
    print("-" * len(hdr))
    res = {}
    for jn, jkey, jfine in (("primary (Llama-3.3-70B)", "judge_llama", "judge_llama_fine"),
                            ("second (Qwen2.5-72B)", "judge_qwen", "judge_qwen_fine")):
        for gran in ("coarse", "fine"):
            if gran == "coarse":
                pairs = [(crs(ann[r]["label"]), crs(key[r][jkey])) for r in scor]
            else:
                pairs = [(ann[r]["label"], key[r][jfine] or key[r][jkey]) for r in scor]
            k, po, n = kappa(pairs)
            lo, hi = wilson(int(round(po * n)), n)
            print("%-26s %6d %8.1f%% %9.3f   95%% CI [%.1f%%, %.1f%%]"
                  % ("%s, %s" % (jn.split()[0], gran), n, 100 * po, k, 100 * lo, 100 * hi))
            res["%s|%s" % (jkey, gran)] = dict(n=n, agreement=po, kappa=k)

    print("\n" + "=" * 74)
    print("CORRECTNESS ONLY (correct vs not) -- what the accuracy numbers rest on")
    for jn, jkey in (("primary", "judge_llama"), ("second", "judge_qwen")):
        pairs = [(crs(ann[r]["label"]) == "CORRECT", crs(key[r][jkey]) == "CORRECT")
                 for r in scor]
        k, po, n = kappa(pairs)
        ap = sum(1 for a, _ in pairs if a) / n
        jp = sum(1 for _, b in pairs if b) / n
        print("  vs %-9s kappa=%.3f  agreement=%.1f%%  annotator says correct %.1f%%,"
              " judge %.1f%%" % (jn, k, 100 * po, 100 * ap, 100 * jp))

    print("\n" + "=" * 74)
    print("WHERE THEY DIVERGE: annotator (row) x primary judge (column), coarse")
    conf = collections.Counter()
    for r in scor:
        conf[(crs(ann[r]["label"]), crs(key[r]["judge_llama"]))] += 1
    rows = sorted({a for a, _ in conf})
    cols = sorted({b for _, b in conf})
    w = max(len(x) for x in rows) + 1
    print("  %-*s %s" % (w, "", " ".join("%9s" % c[:9] for c in cols)))
    for a in rows:
        print("  %-*s %s" % (w, a[:w], " ".join("%9d" % conf[(a, c)] for c in cols)))

    print("\n  largest disagreement cells:")
    off = sorted(((v, a, b) for (a, b), v in conf.items() if a != b), reverse=True)
    for v, a, b in off[:6]:
        print("    %4d  annotator %-18s judge %s" % (v, a, b))

    print("\n" + "=" * 74)
    print("BY QUESTION TYPE (the prose strata are what arithmetic cannot reach)")
    for qt in sorted({key[r]["question_type"] for r in scor}):
        sel = [r for r in scor if key[r]["question_type"] == qt]
        pairs = [(crs(ann[r]["label"]), crs(key[r]["judge_llama"])) for r in sel]
        k, po, n = kappa(pairs)
        print("  %-20s n=%3d  agreement=%5.1f%%  kappa=%.3f" % (qt, n, 100 * po, k))

    # annotator confidence as a sanity signal
    cc = collections.Counter(ann[r]["conf"] for r in scor)
    print("\nannotator confidence: %s" % dict(cc))
    low = [r for r in scor if ann[r]["conf"] == "Low"]
    if low:
        pairs = [(crs(ann[r]["label"]), crs(key[r]["judge_llama"])) for r in low]
        _k, po, n = kappa(pairs)
        print("  agreement on its own Low-confidence items: %.1f%% (n=%d)" % (100 * po, n))

    json.dump(dict(n_labelled=len(ann), n_scored=len(scor), n_ambiguous=len(excl),
                   results=res,
                   confusion={"%s|%s" % k2: v for k2, v in conf.items()}),
              io.open(os.path.join(OUT, "model_annotator_result.json"), "w",
                      encoding="utf-8"), indent=1)
    print("\nwrote out/model_annotator_result.json")
    print("\nThis is a judge-family agreement study, not ground truth: the annotator")
    print("is a language model and shares failure modes with the judges it is")
    print("compared against. Human labels remain uncollected.")


if __name__ == "__main__":
    main()
