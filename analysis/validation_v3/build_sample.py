# -*- coding: utf-8 -*-
"""Blind annotation sample drawn from the PRIMARY grid.

The earlier validation sample (analysis/human_validation) was drawn from the
original loop. The paper's primary grid is the controlled agentic arm plus 2048-
token naive, so the judge has to be validated there too.

What an annotator is asked (and what they are not shown)
  shown    question type, question, gold answer, the model's answer, and the
           three served chunks that overlap the gold evidence span most
  hidden   contestant, pipeline, both judges' labels, containment scores,
           anything about how the cell was produced
  asked    (1) does the model answer match the gold answer?
           (2) if not, what kind of error is it?
           (3) do the shown excerpts contain the evidence needed to answer?

Question (3) is a direct, independent check on the deterministic evidence
measure the hierarchy rests on (5-gram containment >= 0.5), so it is asked of
every item, not only wrong ones.

Cells the run trace already resolves as NO_ANSWER are excluded: no judge is
consulted for them, so there is nothing to validate.

Chunk selection uses the gold evidence span purely to decide which three of the
served chunks to SHOW, because showing all eight would cost ~4x the reading and
buries the answer. The annotator still decides for themselves whether those
chunks suffice. Disclosed in the paper.

    python build_sample.py [--per-model-ctl 10] [--per-model-naive 7] [--batch 25]
"""
import io, json, os, re, sys, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import core  # noqa: E402
from core import MODELS, load_arm, load_gold, grams, _deterministic_label  # noqa: E402

SEED = 20261122
OUT = os.path.join(HERE, "out")
BATCHES = os.path.join(OUT, "batches")


def arg(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


HEADER = re.compile(r"\[chunk \d+ \| [^\]]*\]\n")
CAP = 3800     # one real chunk is about 2-3k characters; this never cuts one


def split_chunks(ctxs):
    """Recover individual chunks from the stored contexts.

    A naive cell stores eight separate chunk strings. An agentic cell stores one
    string per retrieval round, each a block of up to eight chunks joined with
    '[chunk i | file p.N]' headers. Treating a block as a single chunk and
    truncating it showed annotators only its first part, which is how the first
    annotation pass went wrong.
    """
    out, seen = [], set()
    for c in ctxs:
        parts = [p.strip() for p in HEADER.split(c)] if HEADER.search(c) else [c.strip()]
        for p in parts:
            if p and p not in seen:
                seen.add(p)
                out.append(p)
    return out


def best_chunks(cell, gold, k=4):
    g = gold.get(cell["qid"])
    chunks = split_chunks(cell.get("contexts") or [])
    if not chunks:
        return []
    gg = set()
    for t in (g["texts"] if g else []):
        gg |= grams(t)
    scored = []
    for i, c in enumerate(chunks):
        cg = grams(c)
        sc = len(gg & cg) / len(gg) if gg else 0.0
        scored.append((sc, i, c))
    scored.sort(key=lambda x: (-x[0], x[1]))
    keep = sorted(scored[:k], key=lambda x: x[1])
    return [c[:CAP] for _, _, c in keep]


def main():
    per_ctl, per_naive, bsz = arg("--per-model-ctl", 10), arg("--per-model-naive", 7), arg("--batch", 25)
    gold = load_gold()
    ctl, _ = load_arm("ctl")
    rc, _ = load_arm("rc")
    # primary naive: rc for four SLMs, ctl for Gemma and the ceiling
    naive = {}
    for k, c in rc.items():
        if k[1] == "naive":
            naive[k] = c
    have = {x[0] for x in naive}          # computed once, before adding any
    for k, c in ctl.items():
        if k[1] == "naive" and k[0] not in have:
            naive[k] = c
    rng = random.Random(SEED)
    chosen = []
    for pool, per in ((ctl, per_ctl), (naive, per_naive)):
        for m in MODELS:
            ks = sorted(k for k, c in pool.items()
                        if k[0] == m and (pool is not ctl or k[1] == "agentic")
                        and _deterministic_label(c, strict=True) is None)
            rng.shuffle(ks)
            chosen += [(pool, k) for k in ks[:per]]
    rng.shuffle(chosen)

    items, key = [], []
    for i, (pool, k) in enumerate(chosen, 1):
        c = pool[k]
        rid = "V%03d" % i
        g = gold[k[2]]
        items.append(dict(
            row_id=rid, question_type=g["qtype"], question=c["question"],
            gold_answer=c.get("ground_truth", g["answer"]),
            model_answer=(c.get("answer") or "")[:3500],
            excerpts=best_chunks(c, gold)))
        key.append(dict(row_id=rid, model=k[0], pipeline=k[1], qid=k[2]))
    os.makedirs(BATCHES, exist_ok=True)
    for f in os.listdir(BATCHES):
        os.remove(os.path.join(BATCHES, f))
    nb = 0
    for s in range(0, len(items), bsz):
        nb += 1
        json.dump(items[s:s + bsz],
                  io.open(os.path.join(BATCHES, "batch_%02d.json" % nb), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    json.dump(key, io.open(os.path.join(OUT, "sample_key.json"), "w", encoding="utf-8"), indent=1)

    # leak check: nothing identifying may appear in what annotators see
    blob = "".join(io.open(os.path.join(BATCHES, f), encoding="utf-8").read()
                   for f in os.listdir(BATCHES)).lower()
    import re
    # whole-word match: a substring test flags "directly" for "ctl"
    bad = [w for w in ("judge_llama", "judge_qwen", "ctl", "agentic", "qwen3", "smollm", "phi4",
                       "llama3", "gemma", "gpt_oss", "containment")
           if re.search(r"\b" + re.escape(w) + r"\b", blob)]
    print("items %d in %d batches; by pipeline %s; by model %s"
          % (len(items), nb, dict(collections.Counter(x["pipeline"] for x in key)),
             dict(collections.Counter(x["model"] for x in key))))
    print("leak check:", "CLEAN" if not bad else "FOUND %s" % bad)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
