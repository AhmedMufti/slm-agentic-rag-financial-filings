"""Validate that a rebuilt retrieval cache reproduces the shipped v2 contexts.

The v2 Modal volume lost its index/, data/ and retrievals_v2.jsonl, so an
instrumented re-run has to rebuild retrieval from scratch. That rebuild is only
safe to compare against v2 if it returns the SAME chunks in the SAME order.

The shipped results preserve exactly that: every naive cell stored
`contexts = [c.page_content for c in chunks]`, and wherever two models share a
qid their contexts agree byte-for-byte (shared precomputed cache). Note the
grid is 1499 not 1500 cells: ceiling_gpt_oss is missing naive
financebench_id_00288, so that one qid is witnessed by 4 models, not 5.

So the shipped naive contexts are a ground-truth target. This script compares a
candidate retrievals_*.jsonl against them and reports any drift.

NOTE ON SCOPE: chunk TEXT and ORDER are checkable. Chunk METADATA
(source_file, page) is not, because it was never stored in the results, yet it
does reach the model via _format_context's "[chunk i | src p.N]" header. So a
perfect score here means the retrieved passages match, not that the rendered
prompt is byte-identical.

Usage:
  python analysis/validate_retrieval.py <candidate_retrievals.jsonl>
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results_final")


def shipped_contexts():
    """{qid: [chunk_text, ...]} from the naive arm, asserting model agreement."""
    per_qid = {}
    conflicts = []
    for f in sorted(glob.glob(os.path.join(RESULTS, "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("pipeline") != "naive":
                    continue
                ctx = tuple(r.get("contexts") or [])
                qid = r["qid"]
                if qid in per_qid and per_qid[qid] != ctx:
                    conflicts.append((qid, r["model"]))
                per_qid[qid] = ctx
    return per_qid, conflicts


def load_candidate(path):
    """Returns (mapping, duplicate_qids, parse_errors).

    Duplicates are reported rather than silently last-line-wins: the rebuild
    step is resumable and appends, so an interrupted rebuild can legitimately
    emit two rows for one qid, and quietly keeping the later one would hide a
    corrupt cache behind a green verdict.
    """
    out = {}
    dupes = []
    errors = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append("line %d: not valid JSON (%s)" % (lineno, e.msg))
                continue
            if not isinstance(row, dict) or "qid" not in row:
                errors.append("line %d: missing 'qid' key" % lineno)
                continue
            qid = row["qid"]
            chunks = row.get("chunks") or []
            if not isinstance(chunks, list):
                errors.append("line %d: 'chunks' is not a list" % lineno)
                continue
            if qid in out:
                dupes.append((qid, lineno))
            out[qid] = tuple(
                (c.get("text", "") if isinstance(c, dict) else "")
                for c in chunks)
    return out, dupes, errors


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cand_path = sys.argv[1]
    if not os.path.exists(cand_path):
        print("candidate not found: %s" % cand_path)
        return 2

    target, conflicts = shipped_contexts()
    cand, dupes, parse_errors = load_candidate(cand_path)

    print("shipped qids : %d" % len(target))
    print("candidate qids: %d" % len(cand))
    if conflicts:
        print("WARNING: %d model-disagreements in shipped contexts" % len(conflicts))
    if parse_errors:
        print("MALFORMED ROWS: %d" % len(parse_errors))
        for e in parse_errors[:5]:
            print("   %s" % e)
    if dupes:
        print("DUPLICATE qid rows: %d (a resumable rebuild may have appended twice)"
              % len(dupes))
        for qid, lineno in dupes[:5]:
            print("   %s repeated at line %d" % (qid, lineno))

    missing = sorted(set(target) - set(cand))
    extra = sorted(set(cand) - set(target))
    exact = 0
    count_mismatch = []
    order_only = []
    text_mismatch = []

    for qid in sorted(set(target) & set(cand)):
        t, c = target[qid], cand[qid]
        if t == c:
            exact += 1
        elif len(t) != len(c):
            count_mismatch.append((qid, len(t), len(c)))
        elif sorted(t) == sorted(c):
            order_only.append(qid)
        else:
            text_mismatch.append(qid)

    n_common = len(set(target) & set(cand))
    print()
    print("exact match (text + order): %d / %d" % (exact, n_common))
    print("wrong chunk COUNT         : %d" % len(count_mismatch))
    print("same chunks, wrong ORDER  : %d" % len(order_only))
    print("different chunk TEXT      : %d" % len(text_mismatch))
    print("missing from candidate    : %d" % len(missing))
    print("extra in candidate        : %d" % len(extra))

    for qid, a, b in count_mismatch[:5]:
        print("  count %s: shipped %d vs candidate %d" % (qid, a, b))
    for qid in text_mismatch[:3]:
        t, c = target[qid], cand[qid]
        for i, (x, y) in enumerate(zip(t, c)):
            if x != y:
                print("  first text drift in %s at chunk %d:" % (qid, i + 1))
                print("    shipped  : %r" % x[:110])
                print("    candidate: %r" % y[:110])
                break

    print()
    clean = (exact == n_common and not missing and not extra
             and not dupes and not parse_errors)
    if clean:
        print("VERDICT: chunk TEXT and ORDER match v2 for all %d qids." % n_common)
        print("         NOT verified: chunk metadata (source_file, page). It was")
        print("         never stored in the results, yet _format_context renders")
        print("         '[chunk i | src p.N]' into the prompt, so the rendered")
        print("         prompt may still differ from v2. Treat as 'same passages',")
        print("         not 'byte-identical prompt'.")
        return 0
    print("VERDICT: retrieval DRIFTED. A re-run is not directly comparable to v2")
    print("         and the drift must be reported, not silently absorbed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
