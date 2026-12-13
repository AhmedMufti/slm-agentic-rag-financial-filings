# -*- coding: utf-8 -*-
"""
Build a single-annotator Excel workbook for the taxonomy validation.

Design decisions that matter for usability, since the obvious layout is
unusable: each item carries up to eight retrieved excerpts totalling ~9 KB, and
putting those in one cell beside the question makes a row nobody can read. So
the excerpts live on their own sheet, one row per excerpt, with an autofilter —
the annotator filters that sheet by row_id when they need to check grounding,
which is what Excel is actually good at.

Sheets produced:
  READ_ME    instructions, the decision order, and a live progress counter
  CODEBOOK   the ten labels with definitions, examples and coarse grouping
  Labeling   200 rows, dropdowns for label and confidence, frozen header
  Excerpts   1,600 rows (row_id, excerpt no, source, text), autofiltered

Withheld from every sheet: both 70B judges' labels, the model annotator's
labels, the resolved outcome, and which contestant produced each answer.

    python build_excel_form.py   ->  out/validation_workbook.xlsx
"""
import io, json, os, re

SCR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCR, "out")

LABELS = [
    ("CORRECT", "CORRECT",
     "Right answer, and you can point to it in the excerpts.",
     "Gold $2.1bn; answer says $2.1 billion and cites the balance sheet."),
    ("CORRECT_UNGROUNDED", "CORRECT",
     "Right answer, but it is NOT in the excerpts. Recalled or guessed.",
     "Gold 14.2%; answer says 14.2% with no supporting figures anywhere."),
    ("RETRIEVAL_FAILURE_ABSTAINED", "RETRIEVAL_FAILURE",
     "The evidence needed is missing from the excerpts AND the model said so.",
     "'The context does not contain FY2022 interest expense.'"),
    ("RETRIEVAL_FAILURE_GUESSED", "RETRIEVAL_FAILURE",
     "The evidence needed is missing from the excerpts AND the model answered anyway.",
     "States a figure that appears in none of the excerpts."),
    ("HALLUCINATION", "HALLUCINATION",
     "The evidence IS in the excerpts, but the answer contradicts it or is unsupported by it.",
     "Excerpts say $5.0bn; answer says $8.3bn."),
    ("WRONG_ENTITY", "HALLUCINATION",
     "Right kind of answer, wrong company, year, or metric.",
     "Gives FY2021 when FY2022 was asked; or the wrong segment."),
    ("NUMERICAL_ERROR", "NUMERICAL_ERROR",
     "Numeric question, the inputs WERE present, but the maths, rounding, sign or unit is wrong. Never for a non-numeric question.",
     "Picks the right two numbers, then divides instead of multiplying."),
    ("INCOMPLETE", "INCOMPLETE",
     "Answers only part of a multi-part question.",
     "Gives revenue but not the margin that was also asked for."),
    ("REFUSAL_DECLINED", "REFUSAL",
     "Refuses although the excerpts support an answer. NOT for an answer that is empty or cut off.",
     "'I cannot help with financial advice.'"),
    ("AMBIGUOUS_GOLD", "EXCLUDED",
     "The GOLD answer itself looks wrong or too vague to score against. Not 'this was hard'.",
     "Gold is '0.01' for a ratio the excerpts put at 1.43%."),
]

READ_ME = [
    ("h", "Failure-mode labelling"),
    ("p", ""),
    ("p", "For each of the 200 items you will see a question about a company's SEC filing, the"),
    ("p", "correct answer (the \"gold\"), what a language model answered, and the text excerpts"),
    ("p", "that model was shown. Your job is to say WHICH KIND of right or wrong the answer is."),
    ("p", "You are not rating how good the model is."),
    ("p", ""),
    ("h2", "How to work"),
    ("p", "1. Go to the 'Labeling' sheet. Each row is one item."),
    ("p", "2. Read the question, the gold answer and the model's answer."),
    ("p", "3. When you need to check whether something was actually in the retrieved text, go to"),
    ("p", "   the 'Excerpts' sheet and filter column A by that item's row_id. Up to 8 excerpts"),
    ("p", "   per item are listed there."),
    ("p", "4. Pick a label in column F from the dropdown, and a confidence in column G."),
    ("p", "5. Column H is for a short note. Worth filling in whenever you hesitated."),
    ("p", ""),
    ("h2", "The one rule that settles most items"),
    ("p", "Ask FIRST whether the evidence the question needs was in the excerpts AT ALL."),
    ("p", ""),
    ("p", "   - Not there, and the model answered anyway  ->  RETRIEVAL_FAILURE_GUESSED"),
    ("p", "   - Not there, and the model said so          ->  RETRIEVAL_FAILURE_ABSTAINED"),
    ("p", "   - It WAS there, and the answer still conflicts with it  ->  HALLUCINATION"),
    ("p", ""),
    ("p", "HALLUCINATION requires that the evidence was present. If the figure simply is not in"),
    ("p", "the excerpts, it is a retrieval failure no matter how confidently the model answered."),
    ("p", "This boundary is where the automated judges and an independent reader disagreed most,"),
    ("p", "so it is the thing your labels are most useful for."),
    ("p", ""),
    ("h2", "Other rules"),
    ("p", "- Choose the MOST SPECIFIC label that applies. A maths slip on the right inputs is"),
    ("p", "  NUMERICAL_ERROR, which is more specific than HALLUCINATION."),
    ("p", "- Judge grounding ONLY from the excerpts shown, even if you know something is true of"),
    ("p", "  the real company."),
    ("p", "- An answer that is empty, cut off mid-sentence, or that only reports running out of"),
    ("p", "  search steps is NOT a refusal. Judge what it actually commits to."),
    ("p", "- An answer may state the right quantity in different units (\"$389 million\" against a"),
    ("p", "  gold of \"$0.40 billion\"). Same quantity, differently expressed, counts as matching."),
    ("p", "- Use AMBIGUOUS_GOLD when the ground truth itself is the problem, not when the item"),
    ("p", "  was merely hard."),
    ("p", ""),
    ("h2", "Notes"),
    ("p", "- Stopping early is fine. Partial work is usable and the analysis reports how many"),
    ("p", "  items you reached."),
    ("p", "- You are labelling blind: this workbook does not contain the automated judges'"),
    ("p", "  labels, or which model produced each answer. That is deliberate."),
    ("p", "- Save the file as you go. When you are done, or whenever you want a progress check,"),
    ("p", "  hand the file back and the agreement analysis runs off it directly."),
]


def main():
    import openpyxl
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    rows = json.load(io.open(os.path.join(OUT, "sample_key.json"), encoding="utf-8"))

    wb = openpyxl.Workbook()
    thin = Side(style="thin", color="D9D9D9")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    HEAD = PatternFill("solid", start_color="1F4E5A")
    ACCENT = PatternFill("solid", start_color="E3EEF3")
    GOLDF = PatternFill("solid", start_color="FBF4E4")
    INPUT = PatternFill("solid", start_color="FFF9E6")

    # ---------------------------------------------------------- READ_ME
    ws = wb.active
    ws.title = "READ_ME"
    ws.column_dimensions["A"].width = 100
    r = 1
    for kind, text in READ_ME:
        c = ws.cell(row=r, column=1, value=text)
        if kind == "h":
            c.font = Font(bold=True, size=16, color="1F4E5A")
        elif kind == "h2":
            c.font = Font(bold=True, size=12, color="1F4E5A")
        else:
            c.font = Font(size=11)
        r += 1
    r += 1
    ws.cell(row=r, column=1, value="PROGRESS").font = Font(bold=True, size=12, color="1F4E5A")
    r += 1
    ws.cell(row=r, column=1,
            value='=CONCATENATE("Labelled ",COUNTIF(Labeling!F2:F201,"<>"),'
                  '" of 200 items (",TEXT(COUNTIF(Labeling!F2:F201,"<>")/200,"0%"),")")'
            ).font = Font(size=12, bold=True)

    # ---------------------------------------------------------- CODEBOOK
    cb = wb.create_sheet("CODEBOOK")
    cb.append(["label", "coarse group", "definition", "example"])
    for c in cb[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(vertical="center")
    for lab, grp, defn, ex in LABELS:
        cb.append([lab, grp, defn, ex])
    for col, w in zip("ABCD", (30, 20, 74, 58)):
        cb.column_dimensions[col].width = w
    for row in cb.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = box
        row[0].font = Font(bold=True, size=10)
    cb.freeze_panes = "A2"

    # ---------------------------------------------------------- Labeling
    lb = wb.create_sheet("Labeling")
    hdr = ["row_id", "question_type", "question", "gold_answer", "model_answer",
           "YOUR_LABEL", "YOUR_CONFIDENCE", "YOUR_NOTES"]
    lb.append(hdr)
    for c in lb[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(vertical="center", wrap_text=True)

    for r_ in rows:
        lb.append([r_["row_id"], r_["question_type"], r_["question"], r_["gold"],
                   " ".join((r_["answer"] or "(the model produced no answer)").split()),
                   "", "", ""])
    for col, w in zip("ABCDEFGH", (9, 18, 52, 34, 72, 28, 14, 34)):
        lb.column_dimensions[col].width = w
    for row in lb.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = box
        row[3].fill = GOLDF
        for j in (5, 6, 7):
            row[j].fill = INPUT
        lb.row_dimensions[row[0].row].height = 86
    lb.freeze_panes = "C2"
    lb.auto_filter.ref = "A1:H%d" % (len(rows) + 1)

    n = len(rows) + 1
    dv = DataValidation(type="list",
                        formula1="\"%s\"" % ",".join(l[0] for l in LABELS),
                        allow_blank=True, showDropDown=False)
    dv.error = "Pick a label from the CODEBOOK sheet."
    dv.errorTitle = "Not a codebook label"
    lb.add_data_validation(dv)
    dv.add("F2:F%d" % n)
    dv2 = DataValidation(type="list", formula1='"High,Medium,Low"',
                         allow_blank=True, showDropDown=False)
    lb.add_data_validation(dv2)
    dv2.add("G2:G%d" % n)

    # ---------------------------------------------------------- Excerpts
    ex = wb.create_sheet("Excerpts")
    ex.append(["row_id", "excerpt", "source", "text"])
    for c in ex[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEAD
    nx = 0
    for r_ in rows:
        blocks = [b.strip() for b in (r_["context"] or "").split("\n\n") if b.strip()]
        if not blocks:
            ex.append([r_["row_id"], 0, "(none)",
                       "No excerpts were retrieved for this item."])
            nx += 1
            continue
        for k, b in enumerate(blocks, 1):
            if b.startswith("[chunk"):
                head, _, body = b.partition("\n")
                src = head.strip("[]")
            else:
                src, body = "excerpt", b
            ex.append([r_["row_id"], k, src, body.strip()])
            nx += 1
    for col, w in zip("ABCD", (10, 9, 34, 150)):
        ex.column_dimensions[col].width = w
    for row in ex.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ex.row_dimensions[row[0].row].height = 100
    ex.freeze_panes = "A2"
    ex.auto_filter.ref = "A1:D%d" % (nx + 1)
    ex.cell(row=1, column=6,
            value="Filter column A by a row_id to see only that item's excerpts."
            ).font = Font(italic=True, size=10, color="1F4E5A")

    p = os.path.join(OUT, "validation_workbook.xlsx")
    wb.save(p)
    print("wrote %s" % p)
    print("  Labeling : %d items, dropdowns on F and G, header frozen" % len(rows))
    print("  Excerpts : %d rows, autofiltered by row_id" % nx)
    print("  size     : %.1f MB" % (os.path.getsize(p) / 1e6))


if __name__ == "__main__":
    main()
