"""Accuracy on table-heavy versus prose questions, main grid.

A question is TABLE-HEAVY if its gold evidence span(s), taken together, contain at
least 8 numeric tokens and at least 25% of their whitespace tokens are numeric
(digits with optional commas, decimals, parentheses or %). The rule was fixed here
before any accuracy was computed. Everything else is PROSE.
"""
import io, json, os, re, sys, collections
sys.stdout.reconfigure(encoding="utf-8")
import core
from core import MODELS, NICE, load_arm, load_gold, wilson, clustered_diff_ci, is_correct

gold = load_gold()
NUM = re.compile(r"^\(?\$?\(?-?[\d,]+(\.\d+)?\)?%?\)?$")


def is_table(qid):
    toks = " ".join(gold[qid]["texts"]).split()
    if not toks:
        return None
    nums = sum(1 for t in toks if NUM.match(t) and re.search(r"\d", t))
    return nums >= 8 and nums / len(toks) >= 0.25


qids = sorted(gold)
kind = {q: is_table(q) for q in qids}
print("table-heavy questions: %d   prose: %d   undetermined: %d" % (
    sum(1 for v in kind.values() if v), sum(1 for v in kind.values() if v is False),
    sum(1 for v in kind.values() if v is None)))
bytype = collections.Counter((gold[q]["qtype"], kind[q]) for q in qids)
print("by question type:", dict(bytype))

arms = {a: load_arm(a) for a in ("rc", "ctl")}
SMALL4 = ("qwen3_1_7b", "smollm3_3b", "phi4_mini", "llama3_1_8b")
R = {}
for jn in ("judge_llama", "judge_qwen"):
    rows = []  # (qid, pipe, model, correct)
    for m in MODELS:
        for pipe in ("naive", "agentic"):
            arm = "rc" if (pipe == "naive" and m in SMALL4) else "ctl"
            cells, judg = arms[arm]
            for q in qids:
                k = (m, pipe, q)
                if k in cells and judg[jn].get(k) is not None:
                    rows.append((q, pipe, m, bool(is_correct(cells[k], judg[jn][k]))))
    print("\n== %s" % jn)
    print("%-9s %-8s %5s %9s" % ("kind", "pipe", "n", "accuracy [95% CI]"))
    for kd, name in ((True, "table"), (False, "prose")):
        for pipe in ("naive", "agentic"):
            sel = [r for r in rows if kind[r[0]] is kd and r[1] == pipe]
            k = sum(r[3] for r in sel)
            lo, hi = wilson(k, len(sel))
            R["%s|%s|%s" % (jn, name, pipe)] = dict(n=len(sel), acc=100 * k / len(sel), ci=[lo, hi])
            print("%-9s %-8s %5d %6.1f%% [%4.1f, %4.1f]" % (name, pipe, len(sel), 100 * k / len(sel), lo, hi))
    # paired agentic - naive within each kind, question-clustered
    for kd, name in ((True, "table"), (False, "prose")):
        by = collections.defaultdict(list)
        d = {}
        for q, pipe, m, c in rows:
            if kind[q] is kd:
                d[(q, m, pipe)] = int(c)
        for (q, m, pipe), c in d.items():
            if pipe == "naive" and (q, m, "agentic") in d:
                by[q].append((c, d[(q, m, "agentic")]))
        diff, lo, hi = clustered_diff_ci(by)
        R["%s|%s|diff" % (jn, name)] = dict(diff=diff, ci=[lo, hi], n_q=len(by))
        print("  agentic minus naive, %s (%d questions, clustered): %+.1f [%+.1f, %+.1f]" % (name, len(by), diff, lo, hi))
json.dump(R, io.open(os.path.join(core.OUT, "table_vs_prose.json"), "w", encoding="utf-8"), indent=1)
