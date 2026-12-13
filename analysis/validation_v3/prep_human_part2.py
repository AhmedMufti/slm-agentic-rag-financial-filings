"""After the annotators return PART2: convert their workbooks, merge with the first 102,
and write sample_key_all.json so score_v3.py can score all 198 cells.

  python prep_human_part2.py <H1_part2.xlsx> <H2_part2.xlsx>
  ANN_A=H1all ANN_B=H2all SAMPLE_KEY=sample_key_all.json python score_v3.py
"""
import io, json, os, sys
import openpyxl
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(HERE, "out", "labels")
f1, f2 = sys.argv[1], sys.argv[2]
items = json.load(io.open(os.path.join(HERE, "out", "ext_items.json"), encoding="utf-8"))
ids = [i["row_id"] for i in items]
for tag, p in (("H1", f1), ("H2", f2)):
    ws = openpyxl.load_workbook(p, data_only=True)["Items"]
    arr = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            f = lambda x: str(x).strip().lower() if x is not None else ""
            arr.append({"row_id": r[0], "correct": f(r[5]), "error_type": f(r[6]),
                        "evidence_in_excerpts": f(r[7]), "confidence": f(r[8]), "note": f(r[9])})
    miss = [i for i in ids if i not in {a["row_id"] for a in arr}]
    blank = sum(1 for a in arr if not (a["correct"] and a["error_type"] and a["evidence_in_excerpts"]))
    print(tag, "rows", len(arr), "missing", len(miss), "incomplete rows", blank)
    first = json.load(io.open(os.path.join(LAB, "%s_batch_01.json" % tag), encoding="utf-8"))
    json.dump(first + arr, io.open(os.path.join(LAB, "%sall_batch_01.json" % tag), "w", encoding="utf-8"),
              ensure_ascii=False)
k1 = json.load(io.open(os.path.join(HERE, "out", "sample_key.json"), encoding="utf-8"))
k2 = json.load(io.open(os.path.join(HERE, "out", "sample_key_ext.json"), encoding="utf-8"))
json.dump(k1 + k2, io.open(os.path.join(HERE, "out", "sample_key_all.json"), "w", encoding="utf-8"), indent=1)
print("combined key", len(k1 + k2))
