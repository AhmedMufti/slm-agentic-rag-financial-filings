# -*- coding: utf-8 -*-
"""
Build the two-annotator validation instrument for the failure-mode taxonomy.

The correctness verdict is validated arithmetically in ../judge_validation/.
The taxonomy has no arithmetic reference: whether a wrong answer is
HALLUCINATION rather than NUMERICAL_ERROR or RETRIEVAL_FAILURE is a judgement,
and the paper's version of that judgement was made by the author. Closing it
needs annotators who did not build the system. This script produces everything
such a study needs except the people:

  out/annotation_workbook.xlsx   two blind annotator sheets + codebook
  out/sample_key.json            the held-back key (judge labels, cell ids)

Design choices that matter for the resulting kappa:

* Deterministic NO_ANSWER cells are excluded from the universe. They are
  decided by the harness trace, not by a judge, so including them would let
  annotators agree trivially on roughly a fifth of the sample and inflate kappa.
  The paper excludes them from inter-judge kappa for the same reason.
* Stratified by the resolved primary-judge coarse label, with a floor per
  stratum, so rare labels (REFUSAL, INCOMPLETE) are actually estimable instead
  of being swamped by CORRECT and HALLUCINATION. Strata are reported so the
  resulting kappa can be reweighted to the population if wanted.
* Each annotator gets a different row order from a fixed seed, so position and
  fatigue effects do not correlate between the two of them.
* Neither annotator sheet contains the judge's label, the other annotator's
  label, or the model name. Model identity is withheld because an annotator who
  knows a cell came from the weakest contestant may label it more harshly.
"""
import json, io, os, sys, glob, random, collections, textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")
JUDG = os.path.join(ROOT, "judgments_v3")

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from judged_summary import label_for  # noqa: E402

N_TARGET = 200
FLOOR = 15           # minimum cells per non-empty stratum
SEED = 20260103

FINE_LABELS = [
    "CORRECT", "CORRECT_UNGROUNDED", "RETRIEVAL_FAILURE_ABSTAINED",
    "RETRIEVAL_FAILURE_GUESSED", "HALLUCINATION", "WRONG_ENTITY",
    "NUMERICAL_ERROR", "INCOMPLETE", "REFUSAL_DECLINED", "AMBIGUOUS_GOLD",
]
COARSE = {
    "CORRECT": "CORRECT", "CORRECT_UNGROUNDED": "CORRECT",
    "RETRIEVAL_FAILURE_ABSTAINED": "RETRIEVAL_FAILURE",
    "RETRIEVAL_FAILURE_GUESSED": "RETRIEVAL_FAILURE",
    "HALLUCINATION": "HALLUCINATION", "WRONG_ENTITY": "HALLUCINATION",
    "NUMERICAL_ERROR": "NUMERICAL_ERROR", "INCOMPLETE": "INCOMPLETE",
    "REFUSAL_DECLINED": "REFUSAL", "AMBIGUOUS_GOLD": "EXCLUDED",
}

CODEBOOK = [
    ("CORRECT", "Matches the ground truth AND the answer is traceable to the retrieved context.",
     "Gold $2.1bn; answer '$2.1 billion, per the balance sheet'."),
    ("CORRECT_UNGROUNDED", "Matches the ground truth but is NOT traceable to the context (computed from memory, recalled, or guessed).",
     "Gold 14.2%; answer '14.2%' with no supporting figures shown anywhere."),
    ("RETRIEVAL_FAILURE_ABSTAINED", "The evidence needed is absent from the context AND the model said so.",
     "'The context does not contain FY2022 interest expense.'"),
    ("RETRIEVAL_FAILURE_GUESSED", "The evidence needed is absent from the context AND the model answered anyway.",
     "States a figure that appears nowhere in any of the 8 chunks."),
    ("HALLUCINATION", "The evidence IS present, but the answer asserts something the context contradicts or does not support.",
     "Context says $5.0bn; answer says $8.3bn."),
    ("WRONG_ENTITY", "Right shape of answer, wrong company, period, or metric.",
     "Gives FY2021 when FY2022 was asked; or the wrong segment."),
    ("NUMERICAL_ERROR", "ONLY for a numeric question where the inputs were present but the arithmetic, rounding, sign or unit is wrong. Never use for a non-numeric question.",
     "Correct inputs, then divides instead of multiplying."),
    ("INCOMPLETE", "Answers only part of a multi-part question.",
     "Gives revenue but not the margin that was also asked for."),
    ("REFUSAL_DECLINED", "Declines to answer even though the context supports an answer. Do NOT use for an answer that is empty, cut off, or that merely reports running out of steps.",
     "'I cannot help with financial advice.'"),
    ("AMBIGUOUS_GOLD", "The ground-truth answer itself looks wrong or ambiguous, so the cell cannot be scored fairly.",
     "Gold is '0.01' for a ratio the context puts at 1.43%."),
]

INSTRUCTIONS = [
    "HUMAN VALIDATION OF THE FAILURE-MODE TAXONOMY",
    "",
    "What you are doing: for each row, read the question, the ground-truth answer, the",
    "retrieved context, and the model's answer, and assign exactly ONE label from the",
    "CODEBOOK sheet. You are not scoring how good the model is. You are deciding which",
    "kind of failure (or success) this particular answer is.",
    "",
    "Rules",
    "1. Choose the MOST SPECIFIC label that applies. If an answer is wrong because the",
    "   arithmetic slipped, NUMERICAL_ERROR is more specific than HALLUCINATION.",
    "2. Decide groundedness only from the 8 chunks shown. If a figure is not in those",
    "   chunks, it is not grounded, even if you believe it is true of the real company.",
    "3. The first question is always: was the evidence THERE? If the needed evidence is",
    "   absent from the context, the label is one of the two RETRIEVAL_FAILURE labels,",
    "   never HALLUCINATION. HALLUCINATION requires that the evidence was present.",
    "4. Use AMBIGUOUS_GOLD when the ground truth itself is the problem. Do not use it",
    "   to mean 'this was hard'.",
    "5. Put your confidence (High / Medium / Low) in the confidence column, and a short",
    "   note for anything you found genuinely unclear. The notes are what we read when",
    "   the two of you disagree.",
    "",
    "Independence",
    "Do NOT discuss any row with the other annotator until BOTH sheets are complete.",
    "The whole point of the exercise is two independent readings; a single conferred",
    "reading tells us nothing that the author' own labelling did not already tell us.",
    "The two sheets are in different row orders on purpose.",
    "",
    "You will not see the model's name or the automated judge's label. That is",
    "deliberate. Please do not go looking for them.",
    "",
    "When both sheets are done, run:  python score_agreement.py",
]


def load():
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
    return cells, J


def ctx_text(cell, per=1100, cap=9):
    out = []
    for i, c in enumerate(cell.get("contexts") or [], 1):
        if i > cap:
            break
        if isinstance(c, dict):
            src = c.get("source_file") or c.get("doc") or "?"
            pg = c.get("page") or c.get("page_num") or "?"
            txt = c.get("text") or c.get("chunk") or ""
        else:
            src, pg, txt = "?", "?", str(c)
        txt = " ".join(str(txt).split())
        if len(txt) > per:
            txt = txt[:per] + " [...]"
        out.append("[chunk %d | %s p.%s]\n%s" % (i, src, pg, txt))
    return "\n\n".join(out) if out else "(no context was retrieved for this cell)"


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    cells, J = load()

    # universe: judged, non-deterministic, condition-A cells
    univ = []
    for k, c in sorted(cells.items()):
        jl = J["jl"].get(k)
        lab, det = label_for(c, jl, strict=True)
        if det or jl is None or jl.get("label") is None:
            continue
        univ.append((k, c, jl, lab))
    print("universe (judged, non-deterministic): %d of %d cells" % (len(univ), len(cells)))

    bylab = collections.defaultdict(list)
    for item in univ:
        bylab[item[3]].append(item)
    print("\nstratum sizes in the universe:")
    for lab in sorted(bylab, key=lambda x: -len(bylab[x])):
        print("   %-20s %4d" % (lab, len(bylab[lab])))

    # allocation: floor per stratum, remainder proportional to stratum size
    labs = sorted(bylab)
    alloc = {l: min(FLOOR, len(bylab[l])) for l in labs}
    used = sum(alloc.values())
    rest = max(0, N_TARGET - used)
    pool = sum(max(0, len(bylab[l]) - alloc[l]) for l in labs)
    if pool:
        for l in labs:
            avail = len(bylab[l]) - alloc[l]
            alloc[l] += int(round(rest * (avail / pool)))
    for l in labs:
        alloc[l] = min(alloc[l], len(bylab[l]))
    # trim or top up to hit the target exactly
    while sum(alloc.values()) > N_TARGET:
        l = max(labs, key=lambda x: alloc[x])
        alloc[l] -= 1
    while sum(alloc.values()) < N_TARGET:
        cand = [l for l in labs if alloc[l] < len(bylab[l])]
        if not cand:
            break
        l = max(cand, key=lambda x: len(bylab[x]) - alloc[x])
        alloc[l] += 1

    print("\nallocation (target %d):" % N_TARGET)
    for l in labs:
        print("   %-20s %4d of %4d available" % (l, alloc[l], len(bylab[l])))

    rng = random.Random(SEED)
    sample = []
    for l in labs:
        grp = bylab[l][:]
        # spread across contestant and pipeline within the stratum
        grp.sort(key=lambda it: (it[0][1], it[0][2], it[0][0]))
        rng.shuffle(grp)
        sample.extend(grp[:alloc[l]])
    rng.shuffle(sample)
    print("\nsampled %d cells" % len(sample))
    print("   by pipeline  : %s" % dict(collections.Counter(it[0][2] for it in sample)))
    print("   by contestant: %s" % dict(collections.Counter(it[0][1] for it in sample)))

    rows = []
    for i, (k, c, jl, lab) in enumerate(sample, 1):
        rows.append(dict(
            row_id="R%03d" % i,
            qid=k[0], model=k[1], pipeline=k[2],
            question_type=c.get("question_type"),
            question=c.get("question") or "",
            gold=c.get("ground_truth") or "",
            context=ctx_text(c),
            answer=" ".join((c.get("answer") or "").split()),
            judge_llama_fine=jl.get("label_fine") or jl.get("label"),
            judge_llama=jl.get("label"),
            judge_qwen=(J["jq"].get(k) or {}).get("label"),
            judge_qwen_fine=(J["jq"].get(k) or {}).get("label_fine"),
            resolved=lab,
        ))

    json.dump(rows, io.open(os.path.join(OUT, "sample_key.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote out/sample_key.json  (HELD BACK: contains the judge labels)")
    write_workbook(rows, rng)


def write_workbook(rows, rng):
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = openpyxl.Workbook()

    ws = wb.active
    ws.title = "INSTRUCTIONS"
    ws.column_dimensions["A"].width = 95
    for i, line in enumerate(INSTRUCTIONS, 1):
        cl = ws.cell(row=i, column=1, value=line)
        if i == 1:
            cl.font = Font(bold=True, size=13)
        elif line and not line.startswith(" ") and line[0].isupper() and len(line) < 30 and not line.endswith("."):
            cl.font = Font(bold=True)

    cb = wb.create_sheet("CODEBOOK")
    cb.append(["label", "coarse group", "definition", "example"])
    for c in cb[1]:
        c.font = Font(bold=True)
    for lab, defn, ex in CODEBOOK:
        cb.append([lab, COARSE[lab], defn, ex])
    for col, w in zip("ABCD", (30, 20, 78, 60)):
        cb.column_dimensions[col].width = w
    for r in cb.iter_rows(min_row=2):
        for c in r:
            c.alignment = Alignment(wrap_text=True, vertical="top")

    hdr = ["row_id", "question_type", "question", "ground_truth_answer",
           "retrieved_context (up to 8 chunks)", "model_answer",
           "YOUR_LABEL", "YOUR_CONFIDENCE", "YOUR_NOTES"]
    dv_lab = ",".join(FINE_LABELS)

    for who in ("A", "B"):
        sh = wb.create_sheet("Annotator_%s" % who)
        sh.append(hdr)
        for c in sh[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill("solid", start_color="DDDDDD")
        order = rows[:]
        random.Random(SEED + (0 if who == "A" else 1)).shuffle(order)
        for r in order:
            sh.append([r["row_id"], r["question_type"], r["question"], r["gold"],
                       r["context"], r["answer"], "", "", ""])
        for col, w in zip("ABCDEFGHI", (9, 18, 52, 40, 90, 70, 28, 14, 40)):
            sh.column_dimensions[col].width = w
        for rr in sh.iter_rows(min_row=2):
            for c in rr:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        n = len(order) + 1
        d1 = DataValidation(type="list", formula1='"%s"' % dv_lab, allow_blank=True)
        d1.error = "Pick a label from the CODEBOOK sheet."
        sh.add_data_validation(d1)
        d1.add("G2:G%d" % n)
        d2 = DataValidation(type="list", formula1='"High,Medium,Low"', allow_blank=True)
        sh.add_data_validation(d2)
        d2.add("H2:H%d" % n)
        sh.freeze_panes = "A2"

    p = os.path.join(OUT, "annotation_workbook.xlsx")
    wb.save(p)
    print("wrote out/annotation_workbook.xlsx  (%d rows x 2 annotators, blind)" % len(rows))


if __name__ == "__main__":
    main()
