"""Offline tests for the v3 judging pipeline. No GPU, no network, no cost.

Run:  python test_taxonomy_v3.py [results_dir]

Guards three v2 defects:
  1. NUMERICAL_ERROR was applied to non-numeric questions, so the label is now
     gated by a deterministic classifier on the gold answer.
  2. The judge rubber-stamped REFUSAL on the harness's own canned fallback
     sentence. Those cells are now labelled deterministically from the trace
     and never reach an LLM.
  3. An unparsable judge reply was silently relabelled INCOMPLETE, making judge
     failures indistinguishable from genuinely incomplete answers.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modal_app import (  # noqa: E402
    AGENT_FALLBACK_ANSWER, PROCESS_NO_ANSWER, TAXONOMY_V3,
    _build_judge_prompt, _deterministic_label, _is_numeric_question,
    _parse_judge_output,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_final")

fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("  FAIL %s" % msg)


print("=== 1. taxonomy mapping is total and collapses as intended ===")
coarse = sorted(set(TAXONOMY_V3.values()))
print("  fine labels  : %d" % len(TAXONOMY_V3))
print("  coarse labels: %s" % coarse)
check(TAXONOMY_V3["CORRECT_UNGROUNDED"] == "CORRECT", "ungrounded collapses to CORRECT")
check(TAXONOMY_V3["WRONG_ENTITY"] == "HALLUCINATION", "wrong entity collapses")
check(TAXONOMY_V3["AMBIGUOUS_GOLD"] == "EXCLUDED", "ambiguous gold excluded")
check("REFUSAL" in coarse, "REFUSAL survives as coarse")

print()
print("=== 2. numeric classifier on synthetic cases ===")
NUMERIC = ["$2.1 billion", "14.2%", "3.4x", "1,234 million", "-0.5%",
           "$5,000 million and $800 million", "2.15"]
QUALITATIVE = ["Revenue increased due to higher volumes.",
               "Yes, the company expects growth.",
               "The filing does not disclose this.",
               "JPMorgan's CIB segment.",
               "No", "Because margins compressed in FY2022."]
for g in NUMERIC:
    r = _is_numeric_question(g)
    check(r, "expected numeric: %r -> %s" % (g, r))
for g in QUALITATIVE:
    r = _is_numeric_question(g)
    check(not r, "expected NON-numeric: %r -> %s" % (g, r))
print("  numeric cases   : %d" % len(NUMERIC))
print("  qualitative     : %d" % len(QUALITATIVE))

print()
print("=== 3. parser: valid label maps, invalid label does NOT get a default ===")
ok = _parse_judge_output(
    '{"label":"CORRECT_UNGROUNDED","rationale":"matches gold, not traceable",'
    '"faithfulness":0.2,"answer_relevance":0.9,"context_precision":0.5,'
    '"context_recall":0.4}')
check(ok["label_fine"] == "CORRECT_UNGROUNDED", "fine label kept")
check(ok["label"] == "CORRECT", "coarse label derived")
check(ok["error"] is None, "no error on valid input")
check(ok["faithfulness"] == 0.2, "scores parsed")

bad = _parse_judge_output('{"label":"TOTALLY_MADE_UP","rationale":"x"}')
check(bad["label"] is None, "invalid label must NOT become a real label")
check(bad["label_fine"] is None, "invalid fine label must be None")
check(bad["error"] is not None, "invalid label must record an error")

empty = _parse_judge_output("")
check(empty["label"] is None and empty["error"], "empty reply errors")
nojson = _parse_judge_output("I think it is correct.")
check(nojson["label"] is None and nojson["error"], "non-JSON reply errors")
print("  4 parser cases checked")

print()
print("=== 4. deterministic no-answer labelling against REAL cells ===")
files = sorted(glob.glob(os.path.join(RESULTS, "*.jsonl")))
if not files:
    print("  no results found at %s (skipping)" % RESULTS)
else:
    tot = det = judged = 0
    by_reason = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                cell = json.loads(line)
                tot += 1
                d = _deterministic_label(cell)
                if d is None:
                    judged += 1
                    # A cell sent to the judge must NOT be the fallback string.
                    check((cell.get("answer") or "").strip() != AGENT_FALLBACK_ANSWER,
                          "fallback cell wrongly sent to judge: %s" % cell["qid"])
                else:
                    det += 1
                    by_reason[d["label_fine"]] = by_reason.get(d["label_fine"], 0) + 1
                    check(d["label"] in PROCESS_NO_ANSWER.values(),
                          "bad coarse process label %r" % d["label"])
                    check(d["label_fine"] not in TAXONOMY_V3,
                          "process label must not collide with judged taxonomy")
    print("  cells total            : %d" % tot)
    print("  deterministic (no LLM) : %d  (%.1f%%)" % (det, 100.0 * det / max(tot, 1)))
    print("  sent to judge          : %d" % judged)
    for k in sorted(by_reason):
        print("     %-22s %d" % (k, by_reason[k]))
    print("  judge calls avoided    : %d" % det)

print()
print("=== 5. judge prompt: context uncapped, numeric hint present ===")
row = {"question": "What was FY2022 revenue?", "ground_truth": "$2.1 billion",
       "contexts": ["x" * 9000, "y" * 9000], "answer": "$2.1 billion"}
msgs = _build_judge_prompt(row)
user = msgs[1]["content"]
check(msgs[0]["content"].startswith("You are a strict evaluator"), "v3 system prompt")
check("CORRECT_UNGROUNDED" in msgs[0]["content"], "v3 labels in system prompt")
check(len(user) > 17000, "context NOT truncated to 6000 (len=%d)" % len(user))
check("Question is numeric: yes" in user, "numeric hint present")
row2 = dict(row, ground_truth="Revenue rose on higher volumes.")
u2 = _build_judge_prompt(row2)[1]["content"]
check("Question is numeric: no" in u2, "non-numeric hint present")
check("NUMERICAL_ERROR is not a valid label here" in u2, "numeric gate stated")
print("  prompt length with 18k context: %d chars" % len(user))

print()
print("=== 6. the LIVE judge driver is actually wired to the new logic ===")
# This exists because the unit tests above all pass while the real driver is
# unwired. The deterministic gate and the fine label were first written into
# _run_judge (the Groq path, which nothing calls), so judge_llama/judge_qwen
# would have sent all 1,200 cells to the paid LLM and dropped label_fine from
# every row, with every unit test still green. A real end-to-end test needs a
# GPU, so assert on the source of the function that actually runs.
import inspect  # noqa: E402

from modal_app import _run_judge_modal_cls  # noqa: E402

live = inspect.getsource(_run_judge_modal_cls)
check("_deterministic_label(cell)" in live,
      "live driver must call _deterministic_label")
check('"label_fine"' in live, "live driver must write label_fine")
check('"deterministic"' in live, "live driver must record the deterministic flag")
check("_build_judge_prompt(cell)" in live, "live driver must use the v3 prompt")
check("_parse_judge_output(" in live, "live driver must use the v3 parser")
print("  5 integration assertions on _run_judge_modal_cls source")

print()
print("=== 7. judge token budget covers full coverage ===")
from modal_app import JUDGE_TOKEN_BUDGET  # noqa: E402

# 1,241 LLM-judged cells x ~4.7k input + up to 600 output on the full
# 5-contestant grid. Recomputed after the ceiling model was added.
NEEDED = 6_600_000
for k in ("judge_llama", "judge_qwen"):
    b = JUDGE_TOKEN_BUDGET[k]
    check(b >= NEEDED * 1.5,
          "%s budget %d is under 1.5x the %d worst case" % (k, b, NEEDED))
    print("  %-12s budget %10d  (%.1fx worst case)" % (k, b, b / NEEDED))

print()
print("FAILURES: %d" % fails)
sys.exit(1 if fails else 0)
