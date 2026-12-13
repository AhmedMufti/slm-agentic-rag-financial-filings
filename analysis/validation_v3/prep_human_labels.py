"""Convert the two returned human workbooks into the label-file format of score_v3.py
and make score_v3.py accept ANN_A / ANN_B environment overrides."""
import io, json, os, sys
import openpyxl
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"H1": os.environ.get("ANN_H1", "annotation_workbook_annotated.xlsx"),
         "H2": os.environ.get("ANN_H2", "annotation_workbook_annotated_2.xlsx")}
for tag, p in FILES.items():
    ws = openpyxl.load_workbook(p, data_only=True)["Items"]
    arr = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[0]:
            continue
        f = lambda x: str(x).strip().lower() if x is not None else ""
        arr.append({"row_id": r[0], "correct": f(r[5]), "error_type": f(r[6]),
                    "evidence_in_excerpts": f(r[7]), "confidence": f(r[8]), "note": f(r[9])})
    out = os.path.join(HERE, "out", "labels", "%s_batch_01.json" % tag)
    json.dump(arr, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("wrote", out, len(arr))

p = os.path.join(HERE, "score_v3.py")
s = io.open(p, encoding="utf-8").read()
if "TAGA" not in s:
    s = s.replace('A, B = load_labels("A"), load_labels("B")',
                  'TAGA, TAGB = os.environ.get("ANN_A", "A"), os.environ.get("ANN_B", "B")\n'
                  '    A, B = load_labels(TAGA), load_labels(TAGB)')
    s = s.replace('os.path.join(OUT, "score_v3.json")',
                  'os.path.join(OUT, "score_v3.json" if TAGA == "A" else "score_%s_%s.json" % (TAGA, TAGB))')
    io.open(p, "w", encoding="utf-8").write(s)
    print("patched score_v3.py")
