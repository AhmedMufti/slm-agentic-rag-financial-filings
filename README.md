# Agentic retrieval for small language models over financial filings

Code for the CS-878 Deep Learning group project (NUST, Fall 2026). It compares single-pass retrieval-augmented question answering with a ReAct-style agent loop for small open language models on FinanceBench, and includes the evaluation pipeline (outcome taxonomy, evidence measure, statistics).

Author: Muhammad Ahmed Mufti (Reg. No. 582245).

## What is in this repository
| Path | Purpose |
|---|---|
| `modal_app.py` | Harness: retrieval, naive and agent pipelines, closed-book and gold-evidence baselines, LLM judges. Runs on Modal. |
| `data/financebench_open_source.jsonl` | The 150 public FinanceBench questions, gold answers and evidence spans. |
| `data/retrievals_v3.jsonl` | Cached top-8 retrieval for each of the 150 questions, used by every pipeline. |
| `analysis/core.py` | Arms, fact-containment evidence measure, outcome taxonomy, statistics. Imported by the other analysis scripts. |
| `analysis/final_tables.py`, `analysis/aggregate.py`, `analysis/judged_summary.py` and the other `analysis/*.py` | Turn run outputs into tables and summaries. |
| `analysis/out/` | Summary files (JSON, CSV, PNG) produced by those scripts. |
| `analysis/judge_validation/`, `analysis/human_validation/`, `analysis/validation_v3/` | Scripts for judge and annotator validation. |
| `retrieval_ablation_app.py`, `retrieval_ablation_v2_app.py` | Retrieval-only ablation (Modal apps). |
| `test_directive_parsing.py`, `test_taxonomy_v3.py` | Unit tests. |
| `check_gemma_access.py` | Checks that the Hugging Face token can load the gated Gemma model. |

Not included: the FinanceBench filing PDFs (download from https://github.com/patronus-ai/financebench), API keys, model weights (all models are public), the raw per-question generations and judge outputs (`results_*`, `judgments_*`, `logs_*`), and the annotators' labels and workbooks.

## Setup
1. Python 3.11, then `pip install -r requirements.txt`. The tests and the analysis scripts need no GPU.
2. For the harness, create a Modal account (`modal setup`) and these Modal secrets: `huggingface` (token with access to the gated Gemma and Llama models) and, for the 120B reference model, `groq`, `groq_2`, `groq_3`, `groq_4`, `groq_5` and `groq_6` (each holds a Groq API key as `GROQ_API_KEY`, `GROQ_API_KEY_2`, and so on; the harness rotates keys because each has a daily cap). Runs of the five small models need only `huggingface`.
3. Build the filing index: `modal run modal_app.py::bootstrap_v2` downloads the FinanceBench PDFs and builds the search index on a Modal volume. Then either run `modal run modal_app.py::precompute_v2` to recompute retrieval, or upload `data/retrievals_v3.jsonl` to the volume as `/vol/retrievals_v3.jsonl` to reuse the cache from the paper.

## Running the tests
```
python test_directive_parsing.py
python test_taxonomy_v3.py
```

## Running the experiments
Settings are environment variables, echoed by `modal run modal_app.py::check_config` before a run. Outputs go to `results_<RUN_TAG>/`, `judgments_<RUN_TAG>/` and `logs_<RUN_TAG>/` on the volume.

```
# controlled agent loop (2,048-token cap, 5 turns)
RUN_TAG=ctl RETRIEVAL_TAG=v3 MAX_TOKENS_GEN=2048 AGENT_MAX_ITERS=5 \
AGENTIC_DOC_FILTER=1 AGENT_SEED_RETRIEVAL=1 AGENT_FIRST_DIRECTIVE=1 AGENT_FORCE_FINAL=1 \
modal run modal_app.py::run_controlled

# closed-book and gold-evidence baselines
RUN_TAG=bl RETRIEVAL_TAG=v3 MAX_TOKENS_GEN=2048 CEILING_PIPELINES=closedbook,oracle \
modal run modal_app.py::run_baselines

# grade the outputs with the primary judge
RUN_TAG=ctl modal run modal_app.py::run_judge_one --judge llama
```

Pull the output folders from the volume into the repository root (for example `modal volume get <volume> results_ctl .`). The other run folders that `analysis/core.py` expects (`results_final`, `results_gemma`, `results_raisedcap*`, `results_docfilter`) come from earlier configurations of the same harness; their settings are recorded in each result row under `run_config`.

## Running the analysis
```
cd analysis
python final_tables.py
```
The analysis scripts read the `results_*`, `judgments_*` and `logs_*` folders from the repository root. Those folders are not in this public repository, so on a fresh clone the scripts stop at the first missing folder; `analysis/out/` shows what they produce. The raw outputs are available to the course instructor on request.

## Licence and citation
MIT licence (see `LICENSE`). Citation details are in `CITATION.cff`. FinanceBench: Islam et al. (2023), https://doi.org/10.48550/arXiv.2311.11944.
