"""Offline tests for ReAct directive parsing. No GPU, no network, no cost.

Run:  python test_directive_parsing.py

Guards the v2 defect where re.search(r"ANSWER:\\s*(.+)", text, re.S) matched the
literal "ANSWER:" anywhere in a generation, including inside the model's own
<think> block. Because SYSTEM_AGENTIC contains the sentence "output exactly one
of SEARCH: or ANSWER: per turn", models that quoted the instruction while
reasoning had the ReAct loop terminated on the quote, their genuine SEARCH:
discarded, and a fragment of reasoning stored as the final answer.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modal_app import _RE_ANSWER, _RE_SEARCH, _strip_reasoning, _norm_finish  # noqa: E402

# The exact v2 logic, kept here so the regression is demonstrable.
_OLD_SEARCH = lambda t: re.search(r"SEARCH:\s*(.+)", t)
_OLD_ANSWER = lambda t: re.search(r"ANSWER:\s*(.+)", t, re.S)


def parse_new(text):
    """Returns ('search'|'answer'|None, payload)."""
    act = _strip_reasoning(text)
    sm = _RE_SEARCH.search(act)
    am = _RE_ANSWER.search(act)
    if sm and not am:
        return "search", sm.group(1).strip().strip('"').strip()
    if am:
        return "answer", am.group(1).strip()
    return None, None


def parse_old(text):
    sm = _OLD_SEARCH(text)
    am = _OLD_ANSWER(text)
    if sm and not am:
        return "search", sm.group(1).strip().strip('"').strip()
    if am:
        return "answer", am.group(1).strip()
    return None, None


# Faithful reconstruction of qwen3_1_7b / financebench_id_01911, whose stored
# answer field begins "per turn. Since the context is insufficient..." and
# still contains a stray </think> followed by the real SEARCH:.
REAL_BUG = (
    "<think>\n"
    "Okay, the user wants MGM's interest coverage ratio for FY2022.\n"
    "The rules say I must output exactly one of SEARCH: or ANSWER: per turn.\n"
    "Since the context is insufficient, I need to perform the search.\n"
    "So the correct line is SEARCH: <natural-language query>.\n"
    "</think>\n"
    "\n"
    'SEARCH: "MGM Interest Coverage Ratio FY2022 Adjusted EBIT"'
)

CASES = []


def case(name, text, want_kind, want_payload=None):
    CASES.append((name, text, want_kind, want_payload))


case("real bug: instruction quoted in reasoning, real SEARCH after",
     REAL_BUG, "search", "MGM Interest Coverage Ratio FY2022 Adjusted EBIT")

case("plain search, no reasoning",
     'SEARCH: "total revenue FY2022"', "search", "total revenue FY2022")

case("plain answer, no reasoning",
     "ANSWER: $12.4 billion", "answer", "$12.4 billion")

case("answer after closed reasoning",
     "<think>Let me compute 3+4.</think>\nANSWER: 7", "answer", "7")

case("multi-line answer is preserved whole",
     "ANSWER: line one\nline two", "answer", "line one\nline two")

case("truncated mid-reasoning yields no directive",
     "<think>I should first check the balance sheet and then", None, None)

case("truncated mid-reasoning that quotes the rules yields no directive",
     "<think>The rules say output exactly one of SEARCH: or ANSWER: per turn"
     " so I will", None, None)

case("answer mentioned in prose but real directive is search",
     "<think>I could ANSWER: now but I lack data.</think>\n"
     "SEARCH: operating margin 2023", "search", "operating margin 2023"),

case("indented directive still parses",
     "   ANSWER: 42", "answer", "42")

# --- cases contributed by independent review ---

case("NESTED think blocks must not leak a reasoning fragment",
     "<think>outer <think>inner</think> ANSWER: sneaky </think>\n"
     "ANSWER: real-answer", "answer", "real-answer")

case("two sequential think blocks, decoy in the second",
     "<think>first</think>ok<think>I could ANSWER: decoy</think>\n"
     "SEARCH: revenue 2022", "search", "revenue 2022")

case("stray closing tag with no opener does not crash",
     "a</think>\nANSWER: 5", "answer", "5")

case("empty string yields no directive",
     "", None, None)

case("lowercase answer: must not match (directives are case-sensitive)",
     "answer: nope", None, None)

case("tab-indented directive parses",
     "\tANSWER: tabbed", "answer", "tabbed")

case("unterminated reasoning hiding a fake SEARCH yields nothing",
     "<think>I will look this up.\nSEARCH: hidden query", None, None)

case("search query containing quotes and spaces survives",
     'SEARCH: "cost of goods sold" vs operating expenses 2022',
     "search", 'cost of goods sold" vs operating expenses 2022')


def _check_env_guards():
    """AGENT_MAX_ITERS/MAX_TOKENS_GEN became env-configurable, so a typo must
    fail loudly rather than silently emitting placeholder rows for every cell."""
    import subprocess
    fails = 0
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for var, bad in (("AGENT_MAX_ITERS", "0"), ("AGENT_MAX_ITERS", "-1"),
                     ("MAX_TOKENS_GEN", "0")):
        env = dict(os.environ, **{var: bad})
        p = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0,'.'); import modal_app"],
            cwd=root, env=env, capture_output=True, text=True)
        if p.returncode == 0:
            print("  FAIL %s=%s was accepted silently" % (var, bad))
            fails += 1
    print("env guards: 3 bad values checked")
    return fails


def main():
    fails = 0
    print("%-62s %-8s %-8s" % ("case", "new", "old"))
    print("-" * 82)
    for name, text, want_kind, want_payload in CASES:
        got_kind, got_payload = parse_new(text)
        old_kind, _ = parse_old(text)
        ok = (got_kind == want_kind) and (
            want_payload is None or got_payload == want_payload)
        if not ok:
            fails += 1
        print("%-62s %-8s %-8s %s" % (
            name[:62], str(got_kind), str(old_kind), "PASS" if ok else "FAIL"))
        if not ok:
            print("      wanted %r / %r" % (want_kind, want_payload))
            print("      got    %r / %r" % (got_kind, got_payload))

    # The regression itself: old and new must disagree on the real bug.
    old_kind, old_payload = parse_old(REAL_BUG)
    new_kind, new_payload = parse_new(REAL_BUG)
    print()
    print("REGRESSION on the real shipped failure:")
    print("  old parser -> %s  %r" % (old_kind, (old_payload or "")[:60]))
    print("  new parser -> %s  %r" % (new_kind, (new_payload or "")[:60]))
    if old_kind == "answer" and new_kind == "search":
        print("  OK: old mis-read reasoning as a final answer, new recovers the search")
    else:
        print("  FAIL: regression not demonstrated")
        fails += 1

    # finish-reason normalisation
    print()
    norm_cases = [("length", "length"), ("MAX_TOKENS", "length"),
                  ("stop", "stop"), ("STOP", "stop"), (None, None)]
    for raw, want in norm_cases:
        got = _norm_finish(raw)
        if got != want:
            print("  FAIL _norm_finish(%r) -> %r, wanted %r" % (raw, got, want))
            fails += 1
    print("_norm_finish: %d cases checked" % len(norm_cases))

    print()
    fails += _check_env_guards()

    print()
    print("FAILURES: %d" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
