# -*- coding: utf-8 -*-
"""
Split the blind annotation sample into batches for a model annotator.

Writes exactly the fields a human annotator sees in the HTML form, and nothing
else: question, question type, gold answer, retrieved chunks, model answer. The
judge's labels, the contestant's identity, and the resolved outcome are all
withheld, so a model annotator works from the same information a person does.

    python build_blind_batches.py [n_batches]

Outputs out/blind/batch_01.json ... and out/blind/CODEBOOK.md. Each batch is
self-contained: an annotator needs the batch file and the codebook, nothing
from this repository.
"""
import io, json, os, sys, math

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
BLIND = os.path.join(OUT, "blind")

CODEBOOK = [
    ("CORRECT", "Matches the ground truth AND the answer is traceable to the retrieved excerpts.",
     "Gold $2.1bn; answer '$2.1 billion, per the balance sheet'."),
    ("CORRECT_UNGROUNDED", "Matches the ground truth but is NOT traceable to the excerpts (computed from memory, recalled, or guessed).",
     "Gold 14.2%; answer '14.2%' with no supporting figures shown anywhere."),
    ("RETRIEVAL_FAILURE_ABSTAINED", "The evidence needed is absent from the excerpts AND the model said so.",
     "'The context does not contain FY2022 interest expense.'"),
    ("RETRIEVAL_FAILURE_GUESSED", "The evidence needed is absent from the excerpts AND the model answered anyway.",
     "States a figure that appears in none of the excerpts."),
    ("HALLUCINATION", "The evidence IS present in the excerpts, but the answer contradicts it or is unsupported by it.",
     "Excerpts say $5.0bn; answer says $8.3bn."),
    ("WRONG_ENTITY", "Right shape of answer, wrong company, period, or metric.",
     "Gives FY2021 when FY2022 was asked; or the wrong segment."),
    ("NUMERICAL_ERROR", "ONLY for a numeric question where the inputs were present but the arithmetic, rounding, sign or unit is wrong. Never for a non-numeric question.",
     "Correct inputs, then divides instead of multiplying."),
    ("INCOMPLETE", "Answers only part of a multi-part question.",
     "Gives revenue but not the margin that was also asked for."),
    ("REFUSAL_DECLINED", "Declines to answer even though the excerpts support an answer. NOT for an answer that is empty, cut off, or that merely reports running out of steps.",
     "'I cannot help with financial advice.'"),
    ("AMBIGUOUS_GOLD", "The ground-truth answer itself looks wrong or too vague to score against. Not 'this was hard'.",
     "Gold is '0.01' for a ratio the excerpts put at 1.43%."),
]

GUIDE = """# Labelling codebook

For each item you are given a question about a company's SEC filing, the
correct answer (the "gold"), the text excerpts a language model was shown, and
the answer that model produced. Assign exactly ONE label from the table below.

You are not rating how good the model is. You are deciding **which kind** of
right or wrong its answer is.

## Rules

1. Choose the MOST SPECIFIC label that applies. If an answer is wrong because
   the arithmetic slipped, `NUMERICAL_ERROR` is more specific than
   `HALLUCINATION`.
2. Judge groundedness ONLY from the excerpts shown. If a figure is not in those
   excerpts, it is not grounded, even if you believe it is true of the real
   company.
3. The first question is always: **was the evidence there at all?** If the
   needed evidence is absent from the excerpts, the label is one of the two
   `RETRIEVAL_FAILURE` labels, never `HALLUCINATION`. `HALLUCINATION` requires
   that the evidence was present and the answer still conflicts with it.
4. An answer that is empty, cut off mid-sentence, or that only reports running
   out of search steps is not a refusal. Judge what it actually states.
5. Use `AMBIGUOUS_GOLD` only when the ground truth itself is the problem.

## Labels

| label | definition | example |
|---|---|---|
"""


def main():
    n_batches = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    keyp = os.path.join(OUT, "sample_key.json")
    if not os.path.exists(keyp):
        raise SystemExit("run build_sample.py first")
    rows = json.load(io.open(keyp, encoding="utf-8"))

    WITHHELD = ("judge_llama", "judge_qwen", "judge_llama_fine",
                "judge_qwen_fine", "resolved", "model")
    blind = []
    for r in rows:
        item = dict(row_id=r["row_id"],
                    question_type=r["question_type"],
                    question=r["question"],
                    gold_answer=r["gold"],
                    retrieved_excerpts=r["context"],
                    model_answer=r["answer"] or "(the model produced no answer)")
        for k in WITHHELD:
            assert k not in item, "withheld field leaked: %s" % k
        blind.append(item)

    if not os.path.isdir(BLIND):
        os.makedirs(BLIND)
    per = math.ceil(len(blind) / n_batches)
    paths = []
    for i in range(n_batches):
        chunk = blind[i * per:(i + 1) * per]
        if not chunk:
            continue
        p = os.path.join(BLIND, "batch_%02d.json" % (i + 1))
        json.dump(chunk, io.open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        paths.append((p, len(chunk), os.path.getsize(p)))

    cb = GUIDE + "\n".join(
        "| `%s` | %s | %s |" % (a, b, c) for a, b, c in CODEBOOK) + "\n"
    cbp = os.path.join(BLIND, "CODEBOOK.md")
    io.open(cbp, "w", encoding="utf-8").write(cb)

    print("blind items: %d (judge labels and contestant identity withheld)" % len(blind))
    print("codebook   : %s" % cbp)
    for p, n, sz in paths:
        print("  %-14s %3d items  %6.0f KB" % (os.path.basename(p), n, sz / 1024))


if __name__ == "__main__":
    main()
