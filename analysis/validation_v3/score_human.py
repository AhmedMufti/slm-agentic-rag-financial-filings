import os, glob, json, collections, sys, io
import openpyxl
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
FILES = {"H1": os.environ.get("ANN_H1", "annotation_workbook_annotated.xlsx"),
         "H2": os.environ.get("ANN_H2", "annotation_workbook_annotated_2.xlsx")}
VALID = {"correct": {"yes", "no", "ambiguous_gold"},
         "err": {"none", "numerical_error", "wrong_entity", "incomplete", "false_abstention",
                 "honest_abstention", "unsupported_claim"},
         "ev": {"yes", "partly", "no"}, "conf": {"high", "medium", "low"}}

def load_xlsx(p):
    ws = openpyxl.load_workbook(p, data_only=True)["Items"]
    out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0]:
            f = lambda x: (str(x).strip().lower() if x is not None else "")
            out[r[0]] = dict(correct=f(r[5]), err=f(r[6]), ev=f(r[7]), conf=f(r[8]), note=f(r[9]))
    return out

def load_llm(prefix):
    d = {}
    for f in sorted(glob.glob(H + "/labels/%s_batch_*.json" % prefix)):
        for x in json.load(open(f, encoding="utf-8")):
            d[x["row_id"]] = dict(correct=x["correct"], err=x["error_type"], ev=x["evidence_in_excerpts"])
    return d

def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")

R = {k: load_xlsx(v) for k, v in FILES.items()}
R["A"], R["B"] = load_llm("A"), load_llm("B")
ids = sorted(R["A"])

print("== COMPLETENESS AND VALIDITY")
for k in ("H1", "H2"):
    d = R[k]; miss = [i for i in ids if i not in d]
    blank = {f: sum(1 for i in ids if i in d and not d[i][f]) for f in ("correct", "err", "ev", "conf")}
    bad = {f: sum(1 for i in ids if i in d and d[i][f] and d[i][f] not in VALID[g])
           for f, g in (("correct", "correct"), ("err", "err"), ("ev", "ev"), ("conf", "conf"))}
    incons = [i for i in ids if i in d and ((d[i]["correct"] == "yes") != (d[i]["err"] == "none"))
              and d[i]["correct"] != "ambiguous_gold"]
    print(k, "rows", len(d), "missing", len(miss), "blank", blank, "invalid", bad,
          "correct/error_type inconsistent", len(incons), incons[:6])
    print("   label counts: correct", dict(collections.Counter(d[i]["correct"] for i in ids if i in d)),
          "| evidence", dict(collections.Counter(d[i]["ev"] for i in ids if i in d)),
          "| confidence", dict(collections.Counter(d[i]["conf"] for i in ids if i in d)))
    print("   notes written:", sum(1 for i in ids if i in d and d[i]["note"]))

print("\n== AGREEMENT (n=%d items)" % len(ids))
pairs = [("H1", "H2"), ("H1", "A"), ("H1", "B"), ("H2", "A"), ("H2", "B"), ("A", "B")]
for fld, name in (("correct", "correct"), ("ev", "evidence in excerpts"), ("err", "error type")):
    print("--", name)
    for x, y in pairs:
        a = [R[x][i][fld] for i in ids if i in R[x]]; b = [R[y][i][fld] for i in ids if i in R[y]]
        if len(a) == len(b) == len(ids):
            po, k = kappa(a, b); print("   %s vs %s  agree %.1f%%  kappa %.3f" % (x, y, 100 * po, k))
print("\n-- evidence, 'partly' merged with 'no' (as in the evidence measure comparison)")
m = lambda v: "yes" if v == "yes" else "no"
for x, y in pairs:
    a = [m(R[x][i]["ev"]) for i in ids]; b = [m(R[y][i]["ev"]) for i in ids]
    po, k = kappa(a, b); print("   %s vs %s  agree %.1f%%  kappa %.3f" % (x, y, 100 * po, k))

print("\n== TIME / EFFORT SIGNALS")
wb = openpyxl.load_workbook(FILES["H1"]); print("H1 about-you sheet:",
    [[c.value for c in r] for r in wb["About you"].iter_rows(min_row=3, max_col=2)][:8])
wb = openpyxl.load_workbook(FILES["H2"]); print("H2 about-you sheet:",
    [[c.value for c in r] for r in wb["About you"].iter_rows(min_row=3, max_col=2)][:8])
json.dump({k: R[k] for k in ("H1", "H2")}, open(H + "/labels/human_H1_H2.json", "w", encoding="utf-8"))
