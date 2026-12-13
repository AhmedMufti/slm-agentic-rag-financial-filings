"""Stage 1 zero-GPU audit.

Quantifies contestant-side confounds that no judge change can fix:
  A. grid completeness (missing cells named, not silently absorbed)
  B. generation truncation against MAX_TOKENS_GEN
  C. unclosed <think> blocks (model never emitted a final answer)
  D. agentic fallback decomposed by CAUSE: genuine iteration exhaustion
     vs protocol/format violation. These have different fixes, so the
     split matters more than the total.
  E. agentic answer-extraction corruption (ANSWER: matched inside reasoning)

KNOWN LIMIT: for agentic cells the raw generation text is never persisted
(only the extracted `answer` survives) and per-turn token stats are hardcoded
empty at modal_app.py:860 and :1535. So a turn cut off by the token cap and a
turn that genuinely broke protocol are INDISTINGUISHABLE in shipped data.
Resolving that requires re-running generation with stats instrumented.

Reads only shipped JSONLs. Costs nothing. Writes analysis/out/stage1_audit.json
"""
import json
import glob
import os
from collections import defaultdict

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Optional argv[1] selects a different results directory, so the same audit
# runs against the original shipped data and against any re-run namespace.
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results_final")
_tag = os.path.basename(os.path.normpath(RESULTS))
OUT = os.path.join(HERE, "out", "stage1_audit_%s.json" % _tag)

MAX_TOKENS_GEN = 768          # modal_app.py:125
AGENT_MAX_ITERS = 3           # modal_app.py:128
FALLBACK = "I could not arrive at an answer within the iteration budget."
PIPELINES = ("naive", "agentic")


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def completeness(rows):
    """Name every missing cell. An audit must not absorb gaps into a total."""
    models = sorted({r["model"] for r in rows})
    qids = sorted({r["qid"] for r in rows})
    have = {(r["model"], r["pipeline"], r["qid"]) for r in rows}
    missing = [
        {"model": m, "pipeline": p, "qid": q}
        for m in models for p in PIPELINES for q in qids
        if (m, p, q) not in have
    ]
    return {
        "models": len(models),
        "questions": len(qids),
        "expected_cells": len(models) * len(PIPELINES) * len(qids),
        "actual_cells": len(rows),
        "missing_cells": missing,
    }


def audit(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["pipeline"])].append(r)

    report = {}
    for (model, pipe), rs in sorted(cells.items()):
        n = len(rs)
        ans = [(r.get("answer") or "") for r in rs]
        rec = {"n": n}

        # B. truncation.
        #
        # MAX_TOKENS_GEN is a PER-TURN cap. For naive there is exactly one
        # turn, so comparing stats.output_tokens against it is valid. For
        # agentic, stats.output_tokens is the CUMULATIVE total across turns,
        # so the same comparison is meaningless and silently manufactures a
        # plausible-looking truncation rate. Agentic must use the per-turn
        # counter the instrumented harness records instead.
        toks = [(r.get("stats") or {}).get("output_tokens") for r in rs]
        toks = [t for t in toks if t is not None]
        rec["stats_present"] = len(toks)
        rec["stats_complete"] = (len(toks) == n)

        if pipe == "naive" and toks:
            # finish_reason is AUTHORITATIVE and cap-independent. Prefer it.
            #
            # The token comparison below is only a fallback for pre-instrument
            # data, and it is actively wrong across runs with different caps:
            # MAX_TOKENS_GEN is read from THIS process's environment, so
            # auditing a run made at cap 2048 while the local default is 768
            # counts every output over 768 as truncated and reported 54%
            # truncation where the true rate was 12%.
            fins = [(r.get("stats") or {}).get("finish_reason") for r in rs]
            if any(f is not None for f in fins):
                at_cap = sum(1 for f in fins if f == "length")
                rec["truncation_source"] = "finish_reason"
            else:
                at_cap = sum(1 for t in toks if t >= MAX_TOKENS_GEN)
                rec["truncation_source"] = (
                    "output_tokens >= MAX_TOKENS_GEN=%d (approximate; valid "
                    "only if the run used this cap)" % MAX_TOKENS_GEN)
            rec["truncated"] = at_cap
            rec["truncated_pct"] = round(100.0 * at_cap / len(toks), 1)
            rec["max_output_tokens"] = max(toks)
            rec["median_output_tokens"] = sorted(toks)[len(toks) // 2]
        elif pipe == "agentic":
            # Per-turn truncation, only available post-instrumentation.
            tt = [(r.get("stats") or {}).get("truncated_turns") for r in rs]
            if any(t is not None for t in tt):
                cells = sum(1 for t in tt if (t or 0) > 0)
                rec["truncated"] = cells
                rec["truncated_pct"] = round(100.0 * cells / n, 1)
                rec["truncated_turns_total"] = sum(t or 0 for t in tt)
            else:
                rec["truncated"] = None
                rec["truncated_pct"] = None
                rec["note_stats"] = ("per-turn tokens never recorded; "
                                     "stats hardcoded {} at modal_app.py:860/:1535")
            rec["cumulative_output_tokens_median"] = (
                sorted(toks)[len(toks) // 2] if toks else None)
        else:
            rec["truncated"] = None
            rec["truncated_pct"] = None

        # C. unclosed reasoning block => no final answer produced.
        # Report both denominators; they only coincide when a model either
        # always or never opens <think>.
        opened = sum(1 for a in ans if "<think>" in a)
        unclosed = sum(1 for a in ans if "<think>" in a and "</think>" not in a)
        rec["think_opened"] = opened
        rec["think_unclosed"] = unclosed
        rec["think_unclosed_pct_of_arm"] = round(100.0 * unclosed / n, 1)
        rec["think_unclosed_pct_of_opened"] = (
            round(100.0 * unclosed / opened, 1) if opened else None
        )

        if pipe == "agentic":
            traj = [(r.get("trajectory") or {}) for r in rs]
            rec["at_iter_cap"] = sum(
                1 for t in traj if t.get("iterations", 0) >= AGENT_MAX_ITERS)
            rec["at_iter_cap_pct"] = round(100.0 * rec["at_iter_cap"] / n, 1)
            rec["tool_format_errors"] = sum(
                1 for t in traj if t.get("tool_format_errors", 0) > 0)
            # Only present in instrumented re-runs. In the original data a
            # truncated turn was miscounted as a format error, which is the
            # ambiguity this field exists to resolve, so absence is meaningful
            # and must not be silently reported as zero.
            if any("truncation_breaks" in t for t in traj):
                rec["truncation_breaks"] = sum(
                    1 for t in traj if t.get("truncation_breaks", 0) > 0)
                rec["turns_truncated"] = sum(
                    r.get("stats", {}).get("truncated_turns", 0) for r in rs)
            else:
                rec["truncation_breaks"] = None
                rec["turns_truncated"] = None

            # D. decompose the fallback by cause. THREE causes, not two:
            # a turn cut off by the token cap, a turn that genuinely broke
            # protocol, and a run that used every iteration still searching.
            # Defining exhaustion as merely "not a format error" silently
            # absorbs truncation into it, which inverts the conclusion for a
            # reasoning model (qwen3: 61 of 75 fallbacks are truncation, and
            # would be misread as budget exhaustion).
            fb = [(r, (r.get("trajectory") or {})) for r in rs
                  if (r.get("answer") or "").strip() == FALLBACK]
            # None, not 0, when the field was never recorded. A missing
            # measurement must not render as "measured zero truncation".
            has_tb = any("truncation_breaks" in t for _, t in fb)
            fb_trunc = (sum(1 for _, t in fb if t.get("truncation_breaks", 0) > 0)
                        if has_tb else None)
            fb_fmt = sum(1 for _, t in fb if t.get("tool_format_errors", 0) > 0)
            rec["canned_fallback"] = len(fb)
            rec["canned_fallback_pct"] = round(100.0 * len(fb) / n, 1)
            rec["fallback_truncation"] = fb_trunc
            rec["fallback_protocol_violation"] = fb_fmt
            exh = (len(fb) - fb_fmt) if fb_trunc is None else (
                len(fb) - fb_trunc - fb_fmt)
            rec["fallback_iteration_exhaustion"] = exh
            rec["fallback_exhaustion_is_upper_bound"] = fb_trunc is None
            rec["fallback_exhaustion_share_pct"] = (
                round(100.0 * exh / len(fb), 1) if fb else None)

            # E. extraction corruption. LOWER BOUND: only catches leaks that
            # left a </think> residue. Misses any case where the model recited
            # "ANSWER:" after closing its reasoning, or used no tags at all.
            leak = sum(1 for a in ans if "</think>" in a)
            rec["extraction_leak_lower_bound"] = leak
            rec["extraction_leak_pct"] = round(100.0 * leak / n, 1)

        report[f"{model}__{pipe}"] = rec
    return report


def main():
    rows = load()
    comp = completeness(rows)
    rep = audit(rows)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({
            "constants": {"MAX_TOKENS_GEN": MAX_TOKENS_GEN,
                          "AGENT_MAX_ITERS": AGENT_MAX_ITERS},
            "completeness": comp,
            "cells": rep,
        }, fh, indent=2)

    print("GRID COMPLETENESS")
    print(f"  expected {comp['expected_cells']}  actual {comp['actual_cells']}")
    if comp["missing_cells"]:
        print(f"  MISSING {len(comp['missing_cells'])}:")
        for m in comp["missing_cells"]:
            print(f"    {m['model']} / {m['pipeline']} / {m['qid']}")
    else:
        print("  complete")

    print()
    print("TRUNCATION AND REASONING (naive arm has token stats)")
    h = "%-18s %-8s %5s %7s %10s"
    print(h % ("model", "pipe", "n", "trunc", "unclosed"))
    for k, v in rep.items():
        model, pipe = k.rsplit("__", 1)
        if pipe != "naive":
            continue
        print(h % (model, pipe, v["n"], f"{v['truncated_pct']}%",
                   f"{v['think_unclosed_pct_of_arm']}%"))

    print()
    print("AGENTIC FAILURE DECOMPOSITION")
    h2 = "%-18s %5s %9s %10s %11s %9s %6s"
    print(h2 % ("model", "n", "fallback", "truncation", "exhaustion",
                "protocol", "leak"))
    instrumented = False
    for k, v in rep.items():
        model, pipe = k.rsplit("__", 1)
        if pipe != "agentic":
            continue
        tb = v["fallback_truncation"]
        if tb is not None:
            instrumented = True
        print(h2 % (model, v["n"],
                    f"{v['canned_fallback_pct']}%",
                    "n/a" if tb is None else tb,
                    v["fallback_iteration_exhaustion"],
                    v["fallback_protocol_violation"],
                    v["extraction_leak_lower_bound"]))
    print()
    if instrumented:
        print("Truncation is measured directly (finish_reason == 'length').")
    else:
        print("NOTE: truncation is NOT separable in this dataset. Raw turn")
        print("      text and token stats were never persisted, so anything")
        print("      cut off mid-turn was miscounted under 'protocol'.")
    print()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
