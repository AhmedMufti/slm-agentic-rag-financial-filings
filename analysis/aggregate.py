"""Aggregate Phase-2 results into a paper-ready summary.

Inputs (all under modal_run/):
  - results_final/{model}.jsonl           — per-cell SLM/ceiling outputs
  - judgments_final/judge_llama.jsonl     — Llama-3.3-70B AWQ judgments
  - judgments_final/judge_qwen.jsonl — Prometheus-7B-v2.0 judgments
  - logs_final_2/{model}_errors.jsonl     — CONTEXT_OVERFLOW + other crashes

Outputs (under modal_run/analysis/out/):
  - summary.json                — per-(model, pipeline) numeric block
  - failure_modes.csv           — label distribution per cell-group
  - ragas_means.csv             — mean RAGAS per cell-group, per judge
  - inter_judge_agreement.json  — Cohen's κ + Spearman ρ across judges
  - operational.csv             — mean latency / tokens per cell-group
  - per_stratum.json            — per (model, pipeline, question_type)
  - run_meta.json               — counts + warnings + provenance
"""

from __future__ import annotations

import csv
import glob
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results_final"
JUDGMENTS_DIR = ROOT / "judgments_final"
LOGS_DIR = ROOT / "logs_final_2" / "logs"   # nested because we pulled the whole dir
OUT_DIR = HERE / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 10-category failure-mode taxonomy. Order matters for CSV columns.
# OUTCOME labels: what the answer was. Taxonomy v3 coarse level, plus the
# deterministic no-answer bucket and an explicit unjudged bucket.
#
# UNJUDGED exists because the judge now returns label=None when its reply
# cannot be parsed. Folding that into INCOMPLETE (which this script used to do
# via `... or "INCOMPLETE"`) makes judge failures indistinguishable from
# genuinely incomplete answers and inflates that category with our own bugs.
LABELS = [
    "CORRECT",
    "RETRIEVAL_FAILURE",
    "HALLUCINATION",
    "NUMERICAL_ERROR",
    "REFUSAL",
    "INCOMPLETE",
    "NO_ANSWER",        # deterministic: model emitted no answer at all
    "CONTEXT_OVERFLOW",  # no generation exists to judge
    "UNJUDGED",          # judge reply unparsable, or cell never judged
    "EXCLUDED",          # gold answer itself unusable (AMBIGUOUS_GOLD)
]

# PROCESS labels: how the run behaved. Recorded ALONGSIDE an outcome, never
# instead of one. v2 let TOOL_FORMAT_ERROR overwrite a judged CORRECT, which
# both discarded correct answers and inflated the process category.
# TOOL_ARG_HALLUCINATION is retired: the tool takes no arguments, so it was
# architecturally unobservable.
PROCESS_LABELS = [
    "TOOL_FORMAT_ERROR",
    "GENERATION_TRUNCATED",
    "INFINITE_LOOP",
]
RAGAS_KEYS = ["faithfulness", "answer_relevance", "context_precision", "context_recall"]


# ---- Loaders --------------------------------------------------------------

def load_cells():
    """Return dict {(model, pipeline, qid): cell_row} pulled from all
    contestant JSONLs in results_final/."""
    cells = {}
    paths = sorted(RESULTS_DIR.glob("*.jsonl"))
    for p in paths:
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                key = (r["model"], r["pipeline"], r["qid"])
                cells[key] = r
    return cells


def load_judgments(judge_file):
    """Return dict {(model, pipeline, qid): judgment_row} for a single judge."""
    out = {}
    p = JUDGMENTS_DIR / judge_file
    if not p.exists():
        return out
    with p.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = (r["cell_model"], r["cell_pipeline"], r["cell_qid"])
            out[key] = r
    return out


def load_context_overflow_qids():
    """Walk logs_final_2/.../*_errors.jsonl, return set of (model, pipeline, qid)
    whose errors indicate CONTEXT_OVERFLOW (token-length / context blown errors).
    SLM error files are named {model}_errors.jsonl."""
    out = set()
    if not LOGS_DIR.exists():
        return out
    for p in LOGS_DIR.glob("*_errors.jsonl"):
        # filename: {model}_errors.jsonl OR ceiling_*_errors.jsonl OR judge_*_errors.jsonl
        stem = p.stem.replace("_errors", "")
        # Skip non-SLM files; CONTEXT_OVERFLOW only applies to small models that
        # have small context windows. Ceilings (gemini, gpt_oss) and judges
        # have huge contexts, so any errors there aren't context-overflow.
        if stem.startswith("ceiling_") or stem.startswith("judge_"):
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    err = json.loads(line)
                except Exception:
                    continue
                msg = (err.get("error", "") + " " + err.get("trace", "")).lower()
                # The vLLM error class for input-too-long is
                # ValueError with "longer than the maximum model length" or
                # "exceeds the model's max_model_len".
                if any(s in msg for s in (
                        "longer than the maximum model length",
                        "exceeds the model's max",
                        "max_model_len",
                        "context length",
                        "context window",
                        "too long",
                )):
                    out.add((stem, err.get("pipeline", ""), err.get("qid", "")))
    return out


# ---- Trajectory-derived labels -------------------------------------------

def trajectory_label(cell):
    """Process signature computable without an LLM, or None.

    This is a PROCESS label and is recorded alongside the outcome label, never
    in place of it. Precedence: GENERATION_TRUNCATED > TOOL_FORMAT_ERROR >
    INFINITE_LOOP. Truncation comes first because the v2 harness had no way to
    see it and miscounted every truncated turn as a formatting failure: on the
    instrumented re-run, 61 of qwen3's 75 no-answer cells were truncation and
    exactly 1 cell in 600 was a genuine format error.
    """
    if cell.get("pipeline") != "agentic":
        return None
    traj = cell.get("trajectory", {}) or {}
    stats = cell.get("stats", {}) or {}
    if traj.get("truncation_breaks", 0) > 0 or stats.get("truncated_turns", 0) > 0:
        return "GENERATION_TRUNCATED"
    if traj.get("tool_format_errors", 0) > 0:
        return "TOOL_FORMAT_ERROR"
    repeated = traj.get("repeated_queries") or []
    if traj.get("iterations", 0) >= 3 and len(repeated) >= 2:
        # rough INFINITE_LOOP heuristic: hit iter cap + ≥2 search queries that
        # are near-duplicates (same first 6 words)
        sigs = [" ".join((q or "").split()[:6]).lower() for q in repeated]
        if len(set(sigs)) < len(sigs):  # any duplicate signature
            return "INFINITE_LOOP"
    return None


# ---- Aggregation ----------------------------------------------------------

def aggregate():
    cells = load_cells()
    j_llama = load_judgments("judge_llama.jsonl")
    j_prom = load_judgments("judge_qwen.jsonl")
    overflow_qids = load_context_overflow_qids()

    # Group cells by (model, pipeline)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for key, cell in cells.items():
        groups[(cell["model"], cell["pipeline"])].append(cell)

    # Add CONTEXT_OVERFLOW pseudo-cells (cells that crashed and aren't in results)
    overflow_added = 0
    for (model, pipeline, qid) in overflow_qids:
        if (model, pipeline, qid) not in cells:
            groups[(model, pipeline)].append({
                "qid": qid, "model": model, "pipeline": pipeline,
                "_overflow": True,
            })
            overflow_added += 1

    summary: dict = {}
    label_per_cell: dict[tuple[str, str, str], dict] = {}

    for (model, pipeline), rows in groups.items():
        n = len(rows)
        labels: list[str] = []
        process_labels: list[str] = []
        ragas_llama: dict[str, list[float]] = {k: [] for k in RAGAS_KEYS}
        ragas_prom: dict[str, list[float]] = {k: [] for k in RAGAS_KEYS}
        latencies: list[float] = []
        in_toks: list[int] = []
        out_toks: list[int] = []
        agentic_iters: list[int] = []

        for cell in rows:
            cell_key = (model, pipeline, cell["qid"])

            # Operational stats (only if the cell ran — overflow cells have no stats)
            if not cell.get("_overflow"):
                stats = cell.get("stats") or {}
                if "latency_seconds" in stats:
                    latencies.append(stats["latency_seconds"])
                if "input_tokens" in stats:
                    in_toks.append(stats["input_tokens"])
                if "output_tokens" in stats:
                    out_toks.append(stats["output_tokens"])
                traj = cell.get("trajectory") or {}
                if traj.get("iterations") is not None:
                    agentic_iters.append(traj["iterations"])

            # Determine the cell's OUTCOME label.
            #
            # A process signature must NOT overwrite an outcome. v2 checked the
            # trajectory first and returned TOOL_FORMAT_ERROR even when the
            # judge had scored the answer CORRECT, which silently deleted
            # correct answers and inflated the process category.
            #
            # CONTEXT_OVERFLOW is the one real override: no generation exists,
            # so there is nothing to judge.
            j = j_llama.get(cell_key)
            if cell.get("_overflow") or cell_key in {(m, p, q) for (m, p, q) in overflow_qids}:
                lbl = "CONTEXT_OVERFLOW"
            elif j is None:
                lbl = "UNJUDGED"          # never judged
            elif j.get("label") is None:
                lbl = "UNJUDGED"          # judge replied, reply unparsable
            else:
                lbl = j["label"]

            # Process label recorded separately, for its own table.
            proc = trajectory_label(cell)
            if proc:
                process_labels.append(proc)

            labels.append(lbl)

            # Collect RAGAS scores from each judge (only for non-overflow cells).
            if not cell.get("_overflow"):
                for j_dict, accum in ((j_llama, ragas_llama), (j_prom, ragas_prom)):
                    j = j_dict.get(cell_key)
                    if j and isinstance(j.get("ragas"), dict):
                        for k in RAGAS_KEYS:
                            v = j["ragas"].get(k)
                            if isinstance(v, (int, float)):
                                accum[k].append(float(v))

            label_per_cell[cell_key] = {"final": lbl,
                                          "llama": (j_llama.get(cell_key) or {}).get("label"),
                                          "qwen": (j_prom.get(cell_key) or {}).get("label")}

        counts = Counter(labels)
        denom = sum(counts.values()) or 1

        summary[f"{model}__{pipeline}"] = {
            "n": n,
            # Accuracy over ALL cells. UNJUDGED, NO_ANSWER and
            # CONTEXT_OVERFLOW stay in the denominator: a cell we failed to
            # score is not a cell the model got right. EXCLUDED (unusable gold)
            # is reported but also left in, so the number is never quietly
            # computed over a shrinking base.
            "accuracy": round(counts.get("CORRECT", 0) / denom, 4),
            "unjudged": counts.get("UNJUDGED", 0),
            "no_answer": counts.get("NO_ANSWER", 0),
            "failure_distribution": {
                lbl: {"count": counts.get(lbl, 0),
                       "pct": round(counts.get(lbl, 0) / denom, 4)}
                for lbl in LABELS
            },
            "process_distribution": {
                pl: {"count": Counter(process_labels).get(pl, 0),
                     "pct": round(Counter(process_labels).get(pl, 0) / denom, 4)}
                for pl in PROCESS_LABELS
            },
            "ragas_llama_mean": {
                k: round(statistics.fmean(v), 4) if v else None
                for k, v in ragas_llama.items()
            },
            "ragas_qwen_mean": {
                k: round(statistics.fmean(v), 4) if v else None
                for k, v in ragas_prom.items()
            },
            "operational": {
                "mean_latency_s": round(statistics.fmean(latencies), 3) if latencies else None,
                "mean_input_tokens": round(statistics.fmean(in_toks), 1) if in_toks else None,
                "mean_output_tokens": round(statistics.fmean(out_toks), 1) if out_toks else None,
                "mean_agent_iterations": round(statistics.fmean(agentic_iters), 2) if agentic_iters else None,
            },
        }

    return summary, label_per_cell, overflow_added


# ---- Inter-judge agreement -----------------------------------------------

def cohens_kappa(pairs):
    """pairs: list of (label_a, label_b). Returns Cohen's κ."""
    n = len(pairs)
    if n == 0:
        return None
    # observed agreement
    agree = sum(1 for a, b in pairs if a == b) / n
    # expected by chance
    cnt_a = Counter(a for a, _ in pairs)
    cnt_b = Counter(b for _, b in pairs)
    pe = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in set(cnt_a) | set(cnt_b))
    if pe >= 1.0:
        return 1.0 if agree == 1.0 else 0.0
    return round((agree - pe) / (1 - pe), 4)


def spearman_rho(xs, ys):
    """Plain Spearman ρ on two equal-length lists. Returns None if too few."""
    n = len(xs)
    if n < 2:
        return None
    # rank xs, ys (average ranks for ties)
    def rank(arr):
        idx = sorted(range(len(arr)), key=lambda i: arr[i])
        ranks = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[idx[j + 1]] == arr[idx[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranks[idx[k]] = avg
            i = j + 1
        return ranks
    rx, ry = rank(xs), rank(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    vx = sum((rx[i] - mx) ** 2 for i in range(n))
    vy = sum((ry[i] - my) ** 2 for i in range(n))
    if vx == 0 or vy == 0:
        return None
    return round(cov / ((vx * vy) ** 0.5), 4)


def inter_judge_agreement():
    j_llama = load_judgments("judge_llama.jsonl")
    j_prom = load_judgments("judge_qwen.jsonl")
    overlap = set(j_llama) & set(j_prom)
    label_pairs = [
        (j_llama[k]["label"], j_prom[k]["label"])
        for k in overlap
        if j_llama[k].get("label") and j_prom[k].get("label")
    ]
    out = {
        "n_overlap": len(overlap),
        "n_with_both_labels": len(label_pairs),
        "cohens_kappa_label": cohens_kappa(label_pairs),
        "spearman_ragas": {},
        "label_agreement_rate": round(
            sum(1 for a, b in label_pairs if a == b) / max(len(label_pairs), 1), 4
        ),
    }
    for k in RAGAS_KEYS:
        xs, ys = [], []
        for key in overlap:
            l = j_llama[key].get("ragas", {}).get(k)
            p = j_prom[key].get("ragas", {}).get(k)
            if isinstance(l, (int, float)) and isinstance(p, (int, float)):
                xs.append(float(l)); ys.append(float(p))
        out["spearman_ragas"][k] = spearman_rho(xs, ys)
        out[f"n_for_{k}"] = len(xs)
    return out


# ---- Per-stratum breakdown -----------------------------------------------

def per_stratum():
    cells = load_cells()
    j_llama = load_judgments("judge_llama.jsonl")
    overflow_qids = load_context_overflow_qids()

    by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)

    for (model, pipeline, qid), cell in cells.items():
        stratum = cell.get("question_type") or "unknown"
        if (model, pipeline, qid) in overflow_qids:
            lbl = "CONTEXT_OVERFLOW"
        else:
            j = j_llama.get((model, pipeline, qid))
            if j is None or j.get("label") is None:
                lbl = "UNJUDGED"
            else:
                lbl = j["label"]
        by_stratum[(model, pipeline, stratum)].append(lbl)

    # Add CONTEXT_OVERFLOW pseudo-cells from errors not in results
    for (model, pipeline, qid) in overflow_qids:
        if (model, pipeline, qid) not in cells:
            by_stratum[(model, pipeline, "unknown")].append("CONTEXT_OVERFLOW")

    out: dict = {}
    for (model, pipeline, stratum), labels in by_stratum.items():
        n = len(labels)
        c = Counter(labels)
        out[f"{model}__{pipeline}__{stratum}"] = {
            "n": n,
            "accuracy": round(c.get("CORRECT", 0) / n, 4) if n else None,
            "label_counts": dict(c),
        }
    return out


# ---- CSV writers ----------------------------------------------------------

def write_failure_modes_csv(summary):
    p = OUT_DIR / "failure_modes.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "pipeline", "n", "accuracy"] + LABELS)
        for cell_id, m in sorted(summary.items()):
            model, pipeline = cell_id.split("__", 1)
            row = [model, pipeline, m["n"], m["accuracy"]]
            row += [m["failure_distribution"][lbl]["pct"] for lbl in LABELS]
            w.writerow(row)
    return p


def write_ragas_csv(summary):
    p = OUT_DIR / "ragas_means.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["model", "pipeline", "n"]
        for judge in ("llama", "qwen"):
            for k in RAGAS_KEYS:
                cols.append(f"{judge}_{k}")
        w.writerow(cols)
        for cell_id, m in sorted(summary.items()):
            model, pipeline = cell_id.split("__", 1)
            row = [model, pipeline, m["n"]]
            for judge_key in ("ragas_llama_mean", "ragas_qwen_mean"):
                for k in RAGAS_KEYS:
                    v = m[judge_key].get(k)
                    row.append(v if v is not None else "")
            w.writerow(row)
    return p


def write_operational_csv(summary):
    p = OUT_DIR / "operational.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "pipeline", "n", "mean_latency_s", "mean_input_tokens",
                     "mean_output_tokens", "mean_agent_iterations"])
        for cell_id, m in sorted(summary.items()):
            model, pipeline = cell_id.split("__", 1)
            op = m["operational"]
            w.writerow([model, pipeline, m["n"],
                        op["mean_latency_s"] if op["mean_latency_s"] is not None else "",
                        op["mean_input_tokens"] if op["mean_input_tokens"] is not None else "",
                        op["mean_output_tokens"] if op["mean_output_tokens"] is not None else "",
                        op["mean_agent_iterations"] if op["mean_agent_iterations"] is not None else ""])
    return p


# ---- Run ------------------------------------------------------------------

def main():
    summary, label_per_cell, overflow_added = aggregate()
    agreement = inter_judge_agreement()
    strata = per_stratum()

    # write outputs
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "inter_judge_agreement.json").write_text(json.dumps(agreement, indent=2), encoding="utf-8")
    (OUT_DIR / "per_stratum.json").write_text(json.dumps(strata, indent=2), encoding="utf-8")
    write_failure_modes_csv(summary)
    write_ragas_csv(summary)
    write_operational_csv(summary)

    # provenance
    meta = {
        "n_cells_with_results": sum(m["n"] for m in summary.values()),
        "n_overflow_pseudo_added": overflow_added,
        "groups": list(summary.keys()),
    }
    (OUT_DIR / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # console summary
    print("\n=== Summary ===")
    for cell_id, m in sorted(summary.items()):
        fd = m["failure_distribution"]
        print(f"{cell_id:40s}  n={m['n']:4d}  acc={m['accuracy']:.3f}  "
              f"halluc={fd['HALLUCINATION']['pct']:.3f}  "
              f"overflow={fd['CONTEXT_OVERFLOW']['pct']:.3f}")
    print(f"\n=== Inter-judge agreement (n={agreement['n_with_both_labels']}) ===")
    print(f"  Cohen's κ on labels: {agreement['cohens_kappa_label']}")
    for k in RAGAS_KEYS:
        print(f"  Spearman ρ on {k}: {agreement['spearman_ragas'][k]} (n={agreement.get(f'n_for_{k}',0)})")
    print(f"\nOutputs in {OUT_DIR}/")


if __name__ == "__main__":
    main()
