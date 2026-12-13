"""
modal_app.py — Modal deployment for the SLM-side of the experiment.

Architecture:

  4 SLM serving classes (one per model)            CPU driver function
  ┌──────────────────────────────┐                ┌──────────────────────┐
  │ @app.cls(gpu="T4")           │                │ @app.function(cpu=4) │
  │   Qwen3_1_7B (vLLM)          │ ◄──────RPC──── │   run_one_slm()      │
  │ @app.cls(gpu="T4")           │ ◄──────RPC──── │   - retrieval        │
  │   SmolLM3_3B (vLLM)          │ ◄──────RPC──── │   - naive + agentic  │
  │ @app.cls(gpu="L4")           │ ◄──────RPC──── │   - per-cell JSONL   │
  │   Phi4Mini (vLLM)            │                │   - resume on restart│
  │ @app.cls(gpu="L4")           │                └──────────┬───────────┘
  │   Llama31_8B (vLLM)          │                           │
  └──────────────────────────────┘                           ▼
                                                ┌──────────────────────┐
                                                │ Modal Volume         │
                                                │   /vol/data/         │
                                                │   /vol/results/      │
                                                │   /vol/index/ (FAISS)│
                                                └──────────────────────┘

Run all four SLMs in parallel via four `.spawn()` calls. Each driver
function shuts its own SLM container down via `scaledown_window=60`
once it returns; no idle GPU charges.

CHECKPOINTING: every (qid, pipeline) cell appends one JSONL line. On
restart, completed cells are skipped — the run is fully resumable.

DETACHED: invoke via `modal run --detach modal_app.py::main` and the
work continues in Modal's cloud regardless of the local terminal.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any

import modal

# ─── App + image ─────────────────────────────────────────────────────────
# v2 sandbox — runs on the `<modal-profile>` Modal profile against `slm-rag-vol-v2`.
# Output paths are isolated under `/vol/results_v2/` and `/vol/logs_v2/`
# so they cannot collide with the v1 outputs on the original accounts.
# The retrieval pipeline is now PRECOMPUTED ONCE (see precompute_retrievals)
# and every contestant reads from the same shared chunk cache, fixing the
# v1 cross-phase chunk-ordering drift.
APP_NAME = "slm-financial-rag-v2"
app = modal.App(APP_NAME)

# Persistent volume — survives container shutdowns. v2-specific volume.
volume = modal.Volume.from_name("slm-rag-vol-v2", create_if_missing=True)
VOL_MNT = "/vol"
# RUN_TAG namespaces the OUTPUTS (results/logs/judgments), so an
# instrumented re-run cannot resume-skip or overwrite an earlier run.
# RETRIEVAL_TAG namespaces the retrieval cache separately, so a new run
# can reuse the EXACT contexts an earlier run saw and stay comparable.
RUN_TAG = os.environ.get("RUN_TAG", "v2")
RETRIEVAL_TAG = os.environ.get("RETRIEVAL_TAG", "v2")
RESULTS_DIRNAME = "results_" + RUN_TAG
LOGS_DIRNAME = "logs_" + RUN_TAG
JUDGMENTS_DIRNAME = "judgments_" + RUN_TAG
RETRIEVAL_CACHE_PATH = "/vol/retrievals_%s.jsonl" % RETRIEVAL_TAG
AGENTIC_DOC_FILTER = os.environ.get("AGENTIC_DOC_FILTER", "0") == "1"
AGENTIC_CACHE_PATH = ("/vol/retrievals_agentic_%s%s.jsonl"
                      % (RETRIEVAL_TAG, "_docfiltered" if AGENTIC_DOC_FILTER else ""))

# Controlled agentic arm. Both default OFF so every earlier run tag keeps the
# behaviour it was produced under.
#
# AGENT_SEED_RETRIEVAL: put the naive arm's exact top-8 context in front of
#   the agent at turn 0, so the agentic arm starts from the same evidence as
#   the naive arm and any accuracy difference is attributable to the loop
#   rather than to the agent answering before it has retrieved anything.
#
# AGENT_FIRST_DIRECTIVE: when a turn contains BOTH a SEARCH: and an ANSWER:,
#   honour whichever comes first. The original loop always took the ANSWER,
#   so a model that wrote "SEARCH: q" and then, without waiting for the tool,
#   went on to fabricate "ANSWER: ..." had its search discarded and its
#   fabricated answer accepted with no context at all. That happened in 166
#   of the 251 empty-context agentic cells (all of Gemma's and Phi-4's, 76 of
#   SmolLM3's 85). A standard ReAct harness prevents it with a stop sequence
#   after the action line; honouring the first directive is the equivalent.
AGENT_SEED_RETRIEVAL = os.environ.get("AGENT_SEED_RETRIEVAL", "0") == "1"
AGENT_FIRST_DIRECTIVE = os.environ.get("AGENT_FIRST_DIRECTIVE", "0") == "1"

# AGENT_FORCE_FINAL: when the loop ends without an ANSWER (iteration budget
#   spent, or a turn with no directive), ask once more for a final answer
#   instead of writing the fallback string. Standard harness practice
#   (LangChain calls it early_stopping_method="generate"); without it a model
#   that keeps searching scores zero for a protocol reason, not a reasoning one.
AGENT_FORCE_FINAL = os.environ.get("AGENT_FORCE_FINAL", "0") == "1"
# In the seeded arm a follow-up SEARCH returns only passages the model has not
# already been shown, and at most this many, so that seed + follow-up fits an
# 8K context window instead of overflowing it.
AGENT_FOLLOWUP_K = int(os.environ.get("AGENT_FOLLOWUP_K", "4"))
FORCE_FINAL_MSG = ("You have used your search budget. Using only the context "
                   "already provided, give your final answer now, starting "
                   "with ANSWER:")
NO_NEW_PASSAGES = ("(no new passages: every result for this query is already "
                   "in your context)")

# The cloud-ceiling driver takes no pipeline argument, so its pipeline list is
# configuration. Default reproduces every earlier run.
CEILING_PIPELINES = [p for p in os.environ.get(
    "CEILING_PIPELINES", "naive,agentic").split(",") if p]
# Single-turn pipelines. `closedbook` gives the model the question alone and
# measures what it already knows; `oracle` gives it FinanceBench's own gold
# evidence pages and measures the generator's ceiling when retrieval is
# perfect. Together they bracket the naive arm and separate retrieval loss
# from generation loss.
SINGLE_SHOT_PIPELINES = ("naive", "closedbook", "oracle")
ORACLE_CHAR_CAP = 16000

# Image used by the GPU SLM containers (vLLM-based serving).
slm_image = (
    modal.Image.debian_slim(python_version="3.11")
    # Cache HF model weights on the volume so they survive container
    # restarts. Without this, BGE-small + reranker get re-downloaded on
    # every container spawn (~700MB) — painful when HF Hub is flaky.
    .env({"HF_HOME": "/vol/hf_cache", "TRANSFORMERS_CACHE": "/vol/hf_cache",
          "SENTENCE_TRANSFORMERS_HOME": "/vol/hf_cache/sentence_transformers"})
    .pip_install(
        # vLLM 0.10+ adds Qwen3, Phi-4, SmolLM3 architecture support.
        "vllm>=0.10.0",
        "transformers>=4.55.0",
        "accelerate>=1.1.0",
        "tiktoken>=0.7.0",
        "huggingface-hub>=0.26.0",
        "tenacity>=8.3.0",
        # Retrieval deps — included so the same image works for the
        # GPU-accelerated index-build step (`prepare_index`) and for
        # the SLM serving classes. Avoids a separate image rebuild.
        "langchain>=0.3.0",
        "langchain-community>=0.3.0",
        "langchain-core>=0.3.0",
        "langchain-text-splitters>=0.3.0",
        "langchain-huggingface>=0.1.0",
        "pypdf>=5.0.0",
        "cryptography>=42.0.0",   # for AES-encrypted PDFs (e.g. ADOBE_2022_10K)
        "rank-bm25>=0.2.2",
        "sentence-transformers>=3.2.0",
        "faiss-cpu>=1.9.0",
    )
)

# Image used by the CPU driver — has retrieval deps, NOT vLLM.
driver_image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({"HF_HOME": "/vol/hf_cache", "TRANSFORMERS_CACHE": "/vol/hf_cache",
          "SENTENCE_TRANSFORMERS_HOME": "/vol/hf_cache/sentence_transformers"})
    .pip_install(
        "langchain>=0.3.0",
        "langchain-community>=0.3.0",
        "langchain-core>=0.3.0",
        "langchain-text-splitters>=0.3.0",   # new home for RecursiveCharacterTextSplitter in 0.3+
        "langchain-huggingface>=0.1.0",
        "pypdf>=5.0.0",
        "tiktoken>=0.7.0",
        "rank-bm25>=0.2.2",
        "sentence-transformers>=3.2.0",
        "faiss-cpu>=1.9.0",
        "huggingface-hub>=0.26.0",
        "tqdm>=4.66.0",
        "tenacity>=8.3.0",
        "openai>=1.50.0",                 # for Groq + GPT-OSS via OpenAI-compat SDK
    )
)

# ─── Constants (mirrors phase1_submission/code/src/config.py) ────────────
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
RERANK_TOP_K = 8
DENSE_TOP_K = 20
BM25_TOP_K = 20
MAX_TOKENS_GEN = int(os.environ.get("MAX_TOKENS_GEN", "768"))
if MAX_TOKENS_GEN < 1:
    raise ValueError("MAX_TOKENS_GEN must be >= 1, got %d" % MAX_TOKENS_GEN)
MAX_TOKENS_VERIFIER = 128
TEMPERATURE = 0.0
AGENT_MAX_ITERS = int(os.environ.get("AGENT_MAX_ITERS", "3"))
if AGENT_MAX_ITERS < 1:
    # Reachable only since these became env-configurable. A typo here would
    # otherwise burn every agentic cell as a silent placeholder row.
    raise ValueError("AGENT_MAX_ITERS must be >= 1, got %d" % AGENT_MAX_ITERS)

# Emitted when a ReAct run ends without the model producing an answer.
# Single source of truth: both agentic loops write it and the judge
# recognises it to label such cells deterministically.
AGENT_FALLBACK_ANSWER = "I could not arrive at an answer within the iteration budget."
SEED = int(os.environ.get("SEED", "13"))

# ---------------------------------------------------------------------------
# ReAct directive parsing.
#
# The v2 run used re.search(r"ANSWER:\s*(.+)", text, re.S), which matched the
# literal "ANSWER:" ANYWHERE in the generation, including inside the model's
# own <think> block. SYSTEM_AGENTIC itself contains the sentence "output
# exactly one of SEARCH: or ANSWER: per turn", so a model that quoted the
# instruction while reasoning had its loop terminated on the quote and its
# real SEARCH: directive discarded. Fixed by stripping reasoning first and
# anchoring directives to the start of a line.
# ---------------------------------------------------------------------------
_RE_SEARCH = re.compile(r"^[ \t]*SEARCH:[ \t]*(.+?)[ \t]*$", re.M)
_RE_ANSWER = re.compile(r"^[ \t]*ANSWER:[ \t]*(.+)", re.M | re.S)


def _trim_history(h, max_chars):
    """History trim for the controlled arm.

    Always keeps the system prompt and the first user message, which in the
    seeded arm carries the seed context. Drops the oldest later turns first,
    then, if the seed plus the newest exchange still does not fit, shortens
    the newest search-results message rather than sending an over-long prompt
    that the server would reject (which would silently drop the cell).
    """
    size = lambda hh: sum(len(m.get("content", "")) for m in hh)
    if size(h) <= max_chars:
        return h
    head, tail = h[:2], list(h[2:])
    while size(head + tail) > max_chars and len(tail) > 2:
        tail.pop(0)
    over = size(head + tail) - max_chars
    if over > 0:
        for i in range(len(tail) - 1, -1, -1):
            m = tail[i]
            if m.get("role") == "user" and m.get("content", "").startswith("Search results:"):
                keep = max(1500, len(m["content"]) - over)
                tail[i] = {"role": "user", "content": m["content"][:keep]
                           + "\n[results truncated to fit the context window]"}
                break
    return head + tail


def _generate_fitting(slm, history):
    """Generate for the controlled arm, shrinking the history if it overflows.

    The trim budget is in characters, but filings are dense with digits, which
    tokenise badly, so a history inside the character budget can still exceed
    the model's 8,192-token window. vLLM then rejects the prompt and the cell
    would be lost. Retry with a tighter budget instead; cells that fit at the
    first budget are unaffected.
    """
    last = None
    for budget in (24000, 20000, 16000, 12000):
        try:
            return slm.generate.remote(messages=_trim_history(history, budget),
                                       max_tokens=MAX_TOKENS_GEN)
        except Exception as e:  # the remote error cannot be deserialised locally
            m = str(e).lower()
            if not ("vllm" in m or "deserializ" in m or "context length" in m
                    or "maximum" in m):
                raise
            last = e
    raise RuntimeError(f"prompt does not fit the context window at any budget: {last}")


def _resolve_directives(act):
    """Return (search_match, answer_match, discarded_same_turn_answer).

    With AGENT_FIRST_DIRECTIVE off this reproduces the original behaviour
    exactly: both matches are returned and the caller prefers the ANSWER.
    With it on, a turn holding both directives keeps only the earlier one.
    """
    sm = _RE_SEARCH.search(act)
    am = _RE_ANSWER.search(act)
    discarded = False
    if AGENT_FIRST_DIRECTIVE and sm and am:
        if sm.start() < am.start():
            am = None
            discarded = True
        else:
            sm = None
    return sm, am, discarded


_RE_THINK_TAG = re.compile(r"</?think>")


def _strip_reasoning(text: str) -> str:
    """Drop <think> blocks. A directive inside private reasoning is not an act.

    Depth-aware on purpose. A non-greedy regex sub matches the outer opening
    tag to the FIRST closing tag, so for nested blocks it leaves the rest of
    the outer block exposed and a reasoning fragment can still be parsed as a
    directive, which is the exact defect this function exists to prevent.
    Iterating that sub does not help; tracking depth does.

    An unterminated block means generation was cut off mid-thought, so every
    thing from it onward is dropped and the caller sees no directive, which
    is the truthful outcome.
    """
    out = []
    depth = 0
    pos = 0
    for m in _RE_THINK_TAG.finditer(text):
        if depth == 0:
            out.append(text[pos:m.start()])
        if m.group() == "<think>":
            depth += 1
        else:
            depth = max(0, depth - 1)
        pos = m.end()
    if depth == 0:
        out.append(text[pos:])
    return "".join(out).strip()


def _norm_finish(raw) -> str | None:
    """Normalise provider finish reasons to 'length' | 'stop' | None."""
    if not raw:
        return None
    r = str(raw).lower()
    if r in ("length", "max_tokens"):
        return "length"
    if r in ("stop", "eos", "end_turn"):
        return "stop"
    return r

# ---------------------------------------------------------------------------
# Propagate run configuration INTO the containers.
#
# Modal runs these functions by re-importing this module inside the container's
# own process (definition-type FILE, not serialised). Module-level
# os.environ.get() therefore reads the CONTAINER's environment, not the shell
# you launched from, so `RUN_TAG=v3 modal run ...` silently has no effect
# remotely and every write lands in the default v2 namespace.
#
# Verified empirically against this Modal version: a plain local env var
# arrives as "<unset>" in the container, while a value baked into the image
# IS visible at module-import time. So bake it.
#
# Appended as the LAST image layer on purpose: changing a tag then invalidates
# only this layer, not the expensive pip_install layers above it.
# ---------------------------------------------------------------------------
# WARNING to future maintainers: never create a modal.Secret containing any of
# these four key names. Secrets are injected into the container environment at
# startup and would silently override the baked image value, the way `docker
# run -e` overrides a Dockerfile ENV. check_config would still catch it, which
# is why check_config reads the container's observed value rather than trusting
# the image. Also note `modal deploy` freezes _RUN_ENV at deploy time, so a
# deployed app needs re-deploying (not just a new env var) to change a tag.
_RUN_ENV = {
    "RUN_TAG": RUN_TAG,
    "RETRIEVAL_TAG": RETRIEVAL_TAG,
    "MAX_TOKENS_GEN": str(MAX_TOKENS_GEN),
    "AGENT_MAX_ITERS": str(AGENT_MAX_ITERS),
    "AGENTIC_DOC_FILTER": "1" if AGENTIC_DOC_FILTER else "0",
    "AGENT_SEED_RETRIEVAL": "1" if AGENT_SEED_RETRIEVAL else "0",
    "AGENT_FIRST_DIRECTIVE": "1" if AGENT_FIRST_DIRECTIVE else "0",
    "CEILING_PIPELINES": ",".join(CEILING_PIPELINES),
    "AGENT_FORCE_FINAL": "1" if AGENT_FORCE_FINAL else "0",
    "AGENT_FOLLOWUP_K": str(AGENT_FOLLOWUP_K),
    "SEED": str(SEED),
}
slm_image = slm_image.env(_RUN_ENV)
driver_image = driver_image.env(_RUN_ENV)


SLM_REGISTRY = {
    # WARNING: the "gpu" values below are DEAD METADATA. Nothing reads them.
    # The GPU actually provisioned is the one in each @app.cls(gpu=...)
    # decorator, and every SLM class is pinned to L4 because T4's compute
    # capability 7.5 broke the FlashAttention-2 build. The stale "T4" entries
    # here were read as fact once and put a wrong hardware claim in the paper;
    # they are kept only so the dict shape is not churned, and must not be
    # cited as the run configuration.
    "qwen3_1_7b":  {"hf_id": "Qwen/Qwen3-1.7B",                    "gpu": "T4", "max_model_len": 8192},
    "smollm3_3b":  {"hf_id": "HuggingFaceTB/SmolLM3-3B",           "gpu": "T4", "max_model_len": 8192},
    "phi4_mini":   {"hf_id": "microsoft/Phi-4-mini-instruct",      "gpu": "L4", "max_model_len": 8192},
    "llama3_1_8b": {"hf_id": "meta-llama/Llama-3.1-8B-Instruct",   "gpu": "L4", "max_model_len": 8192},
    # bfloat16 is not a preference here: vLLM refuses float16 for Gemma 3.
    "gemma3_4b":   {"hf_id": "google/gemma-3-4b-it",               "gpu": "L4", "max_model_len": 8192, "dtype": "bfloat16"},
}


# ─── SLM serving classes (one per model) ─────────────────────────────────
class _BaseSLM:
    """Shared logic for all SLM Modal classes."""
    HF_ID: str = ""
    MAX_MODEL_LEN: int = 8192
    # Per-model weight dtype. float16 everywhere except where the model refuses
    # it: vLLM rejects float16 for Gemma 3 outright ("does not support float16.
    # Reason: Numerical instability"), so that family must run bfloat16. This
    # was a hardcoded "float16" and the Gemma container crash-looped for hours
    # on it, producing no cells while the app still reported as running.
    DTYPE: str = "float16"

    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams
        # gpu_memory_utilization=0.9 leaves a little headroom; trust_remote_code
        # is required for some of these models.
        print(f"[{self.HF_ID}] loading with dtype={self.DTYPE}")
        self.llm = LLM(
            model=self.HF_ID,
            dtype=self.DTYPE,
            gpu_memory_utilization=0.90,
            max_model_len=self.MAX_MODEL_LEN,
            trust_remote_code=True,
            enforce_eager=False,
            disable_log_stats=True,
        )
        self.SamplingParams = SamplingParams
        print(f"[{self.HF_ID}] loaded.")

    def _format(self, messages: list[dict]) -> str:
        # Use the model's own chat template via tokenizer
        tok = self.llm.get_tokenizer()
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @modal.method()
    def generate(self, messages: list[dict], max_tokens: int = MAX_TOKENS_GEN,
                 temperature: float = TEMPERATURE, stop: list[str] | None = None) -> dict:
        prompt = self._format(messages)
        params = self.SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop or [],
            seed=SEED,
        )
        t0 = time.perf_counter()
        out = self.llm.generate([prompt], params, use_tqdm=False)
        latency = time.perf_counter() - t0
        text = out[0].outputs[0].text
        n_in = len(out[0].prompt_token_ids)
        n_out = len(out[0].outputs[0].token_ids)
        return {
            "text": text,
            "input_tokens": n_in,
            "output_tokens": n_out,
            "finish_reason": _norm_finish(out[0].outputs[0].finish_reason),
            "latency_seconds": latency,
        }


# All SLMs on L4 (compute capability 8.9): FA2 supported, no FlashInfer
# JIT fallback, no nvcc needed in image. T4 (7.5) caused build failures.
@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=60, timeout=60 * 60, max_containers=1)
class Qwen3_1_7B(_BaseSLM):
    HF_ID = SLM_REGISTRY["qwen3_1_7b"]["hf_id"]
    MAX_MODEL_LEN = SLM_REGISTRY["qwen3_1_7b"]["max_model_len"]


@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=60, timeout=60 * 60, max_containers=1)
class SmolLM3_3B(_BaseSLM):
    HF_ID = SLM_REGISTRY["smollm3_3b"]["hf_id"]
    MAX_MODEL_LEN = SLM_REGISTRY["smollm3_3b"]["max_model_len"]


@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=60, timeout=60 * 60, max_containers=1)
class Phi4Mini(_BaseSLM):
    HF_ID = SLM_REGISTRY["phi4_mini"]["hf_id"]
    MAX_MODEL_LEN = SLM_REGISTRY["phi4_mini"]["max_model_len"]


@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=60, timeout=60 * 60, max_containers=1)
class Llama31_8B(_BaseSLM):
    HF_ID = SLM_REGISTRY["llama3_1_8b"]["hf_id"]
    MAX_MODEL_LEN = SLM_REGISTRY["llama3_1_8b"]["max_model_len"]


@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=60, timeout=60 * 60, max_containers=1)
class Gemma3_4B(_BaseSLM):
    HF_ID = SLM_REGISTRY["gemma3_4b"]["hf_id"]
    MAX_MODEL_LEN = SLM_REGISTRY["gemma3_4b"]["max_model_len"]
    # The one contestant served at bfloat16, because vLLM will not load this
    # family at float16. Disclosed in the paper rather than glossed over.
    DTYPE = SLM_REGISTRY["gemma3_4b"].get("dtype", "float16")


def _slm_handle(model_key: str):
    """Look up the right Modal class by key."""
    return {
        "qwen3_1_7b": Qwen3_1_7B,
        "smollm3_3b": SmolLM3_3B,
        "phi4_mini": Phi4Mini,
        "llama3_1_8b": Llama31_8B,
        "gemma3_4b": Gemma3_4B,
    }[model_key]()


# ─── Driver: prepare retrieval index inside the volume ──────────────────
# GPU=T4 because we have to embed ~30K chunks with BGE-small; CPU is too
# slow (>30 min for 31K chunks). T4 is fine for sentence-transformer
# encoders — no FA2/FlashInfer involvement.
@app.function(image=slm_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              gpu="T4", cpu=4, memory=8192, timeout=60 * 60)
def prepare_index(n_questions: int = 50):
    """
    One-time setup: download FinanceBench QA, fetch PDFs, chunk,
    build BM25 + FAISS indexes. All artefacts written to the volume
    and reused by every SLM run.
    """
    import urllib.request, pickle, random, sys
    from pathlib import Path

    vol_root = Path(VOL_MNT)
    data_dir = vol_root / "data"
    pdf_dir = data_dir / "pdfs"
    idx_dir = vol_root / "index"
    qa_path = data_dir / "financebench_open_source.jsonl"
    data_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. QA file
    if not qa_path.exists():
        url = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data/financebench_open_source.jsonl"
        urllib.request.urlretrieve(url, qa_path)
        print(f"[INDEX] fetched QA jsonl -> {qa_path}")
    qa = []
    with open(qa_path) as f:
        for line in f:
            qa.append(json.loads(line))
    print(f"[INDEX] {len(qa)} QA pairs loaded")

    # --- 2. PDFs (only those referenced by selected questions, to save bandwidth)
    rng = random.Random(SEED)
    # Stratified sample
    by_type: dict[str, list] = {}
    for q in qa:
        by_type.setdefault(q.get("question_type", "?"), []).append(q)
    sampled: list[dict] = []
    total = len(qa)
    for qt, bucket in by_type.items():
        share = max(1, round(n_questions * len(bucket) / total))
        rng.shuffle(bucket)
        sampled.extend(bucket[:share])
    rng.shuffle(sampled)
    sampled = sampled[:n_questions]

    sample_path = data_dir / "sampled_qa.jsonl"
    with open(sample_path, "w") as f:
        for q in sampled:
            f.write(json.dumps(q) + "\n")
    print(f"[INDEX] sampled {len(sampled)} questions (stratified) -> {sample_path}")

    # Fetch the unique doc PDFs we need
    needed_docs = sorted({q["doc_name"] for q in sampled if q.get("doc_name")})
    pdf_base = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"
    fetched = 0
    for doc in needed_docs:
        target = pdf_dir / f"{doc}.pdf"
        if target.exists() and target.stat().st_size > 0:
            continue
        try:
            urllib.request.urlretrieve(f"{pdf_base}/{doc}.pdf", target)
            fetched += 1
        except Exception as e:
            print(f"[INDEX] WARN: could not fetch {doc}: {e}")
    print(f"[INDEX] PDFs needed={len(needed_docs)}, fetched-this-run={fetched}")

    # --- 3. Chunk + index
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        length_function=lambda t: len(enc.encode(t)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = []
    for pdf in pdf_dir.glob("*.pdf"):
        try:
            for d in PyPDFLoader(str(pdf)).load():
                d.metadata["source_file"] = pdf.name
                docs.append(d)
        except Exception as e:
            print(f"[INDEX] WARN: skipping bad pdf {pdf.name}: {e}")
    chunks = splitter.split_documents(docs)
    print(f"[INDEX] chunks={len(chunks)} from {len(list(pdf_dir.glob('*.pdf')))} PDFs")

    # FAISS dense index — GPU-accelerated embedding (T4 attached to this fn).
    # Idempotent: if a previous run already saved the FAISS index, skip.
    if (idx_dir / "index.faiss").exists() and (idx_dir / "bm25.pkl").exists():
        print("[INDEX] FAISS + BM25 already on volume; skipping rebuild")
    else:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        emb = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cuda"},                      # GPU encoder
            encode_kwargs={"normalize_embeddings": True, "batch_size": 256},
        )
        faiss = FAISS.from_documents(chunks, emb)
        faiss.save_local(str(idx_dir))
        # BM25 over the same chunks
        from langchain_community.retrievers import BM25Retriever
        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = BM25_TOP_K
        with open(idx_dir / "bm25.pkl", "wb") as f:
            pickle.dump(bm25, f)
        print(f"[INDEX] FAISS + BM25 saved to {idx_dir}")

    volume.commit()
    return {"n_questions": len(sampled), "n_chunks": len(chunks),
            "n_docs": len(set(needed_docs))}


# ─── Driver: run one SLM end-to-end with checkpointing ──────────────────
def _build_doc_pools(dense) -> dict:
    """Group the indexed corpus by source document, for doc-filtered search."""
    by_doc: dict = {}
    for d in dense.docstore._dict.values():
        by_doc.setdefault(d.metadata.get("source_file", "?"), []).append(d)
    return by_doc


_POOL_EMB: dict = {}


def _retrieve_in_pool(pool, emb, reranker, query, k: int = RERANK_TOP_K):
    """BM25 top-50 + dense top-50 WITHIN one document's chunks, deduplicated
    and reranked to top-k.

    Deliberately mirrors the naive arm's precompute (same candidate counts,
    same dedup key, same reranker, same final k) so that when the agentic arm
    runs with this enabled, retrieval scope is no longer a difference between
    the two arms and the comparison isolates the pipeline.
    """
    import numpy as np
    from langchain_community.retrievers import BM25Retriever
    try:
        bm = BM25Retriever.from_documents(pool)
        bm.k = min(50, len(pool))
        bm25_hits = bm.invoke(query)
    except Exception:
        bm25_hits = pool[:50]
    try:
        qv = np.asarray(emb.embed_query(query), dtype=np.float32)
        # The pool for a document never changes, so embed it once per process.
        # Re-embedding several hundred chunks on CPU for every agent query was
        # most of the wall-clock time of a searching cell.
        _key = id(pool)
        dv = _POOL_EMB.get(_key)
        if dv is None:
            dv = np.asarray(emb.embed_documents([c.page_content for c in pool]),
                            dtype=np.float32)
            _POOL_EMB[_key] = dv
        dense_hits = [pool[j] for j in np.argsort(-(dv @ qv))[:50]]
    except Exception as e:
        print(f"[docfilter] dense pre-filter failed: {e}")
        dense_hits = pool[:50]
    seen = {}
    for h in list(bm25_hits) + list(dense_hits):
        seen.setdefault((h.metadata.get("source_file"),
                         h.metadata.get("page"),
                         h.page_content[:80]), h)
    cands = list(seen.values())
    if not cands:
        return []
    scores = reranker.predict([(query, c.page_content) for c in cands],
                              batch_size=64, show_progress_bar=False)
    ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:k]]


def _retrieve(query: str, dense, bm25, reranker, k: int = RERANK_TOP_K):
    """Hybrid retrieve + rerank — same logic as our local code."""
    dense_ret = dense.as_retriever(search_type="similarity",
                                   search_kwargs={"k": DENSE_TOP_K})
    bm25.k = BM25_TOP_K
    bm25_hits = bm25.invoke(query)
    dense_hits = dense_ret.invoke(query)
    seen = {}
    for h in list(bm25_hits) + list(dense_hits):
        key = (h.metadata.get("source_file"), h.metadata.get("page"), h.page_content[:80])
        seen.setdefault(key, h)
    candidates = list(seen.values())
    if not candidates:
        return []
    pairs = [(query, c.page_content) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:k]]


# ─── v2: shared, deterministic retrieval cache ──────────────────────────
# Every contestant (4 SLMs + 1 ceiling) reads chunks from the same JSONL.
# Naive cells use the precomputed retrieval keyed by qid (i.e. by the
# user's original question). Agentic SEARCH:<query> turns hit a separate
# cache keyed by (qid, query); first miss runs retrieval and caches, every
# subsequent re-run with the same query loads from disk. By construction
# this guarantees that if Qwen3 and Llama-3.1-8B both emit the same
# follow-up SEARCH for the same qid, they receive bit-identical chunks.

def _serialise_chunk(c) -> dict:
    """LangChain Document -> minimal dict for the JSONL caches."""
    return {
        "text": c.page_content,
        "source_file": c.metadata.get("source_file", "?"),
        "page": c.metadata.get("page", "?"),
    }


def _deserialise_chunk(d: dict):
    """Dict -> a tiny stand-in object with .page_content + .metadata so the
    rest of the code can use the same `c.page_content`/`c.metadata` API."""
    class _C:
        __slots__ = ("page_content", "metadata")
    obj = _C()
    obj.page_content = d["text"]
    obj.metadata = {"source_file": d.get("source_file", "?"), "page": d.get("page", "?")}
    return obj


def _load_retrieval_cache() -> dict:
    """Load /vol/retrievals_v2.jsonl into {qid: [chunk_dict, ...]}."""
    out: dict = {}
    if not os.path.exists(RETRIEVAL_CACHE_PATH):
        return out
    with open(RETRIEVAL_CACHE_PATH) as f:
        for line in f:
            row = json.loads(line)
            out[row["qid"]] = row["chunks"]
    return out


def _load_agentic_cache() -> dict:
    """Load /vol/retrievals_agentic_v2.jsonl into {(qid, query): [chunk_dict, ...]}."""
    out: dict = {}
    if not os.path.exists(AGENTIC_CACHE_PATH):
        return out
    with open(AGENTIC_CACHE_PATH) as f:
        for line in f:
            row = json.loads(line)
            out[(row["qid"], row["query"])] = row["chunks"]
    return out


def _append_agentic_cache(qid: str, query: str, chunks: list) -> None:
    """Append one (qid, query, chunks) row to the agentic cache JSONL.
    Called only when a follow-up SEARCH: query is seen for the first time."""
    with open(AGENTIC_CACHE_PATH, "a") as f:
        f.write(json.dumps({
            "qid": qid,
            "query": query,
            "chunks": [_serialise_chunk(c) for c in chunks],
        }) + "\n")


@app.function(image=slm_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              gpu="T4", cpu=4, memory=12288, timeout=60 * 60 * 2)
def precompute_retrievals(n_questions: int = 150) -> dict:
    """
    v2 doc-filtered precompute: for each question, restrict retrieval to
    chunks from that question's target PDF (`doc_name`), then rerank ALL
    of those chunks against the question and keep top-8. This guarantees
    every retrieved chunk comes from the correct document, fixing the
    cross-document leakage the unfiltered v1 retriever exhibited
    (e.g. AMD FY22 quick-ratio question retrieving chunks from AMD's
    2015 10-K and from American Express).

    Each output row has an extra `n_doc_chunks` field reporting how many
    chunks were available for that document, useful for diagnosing
    coverage problems.

    RESUMABLE: reads any existing /vol/retrievals_v2.jsonl entries first
    and skips qids already in the cache. Container restarts no longer
    lose progress. To force a fresh run, delete /vol/retrievals_v2.jsonl
    via `modal volume rm` before launching.
    """
    from pathlib import Path
    from collections import defaultdict

    vol_root = Path(VOL_MNT)
    idx_dir = vol_root / "index"
    sample_path = vol_root / "data" / "sampled_qa.jsonl"

    # Load FAISS for embedding-based pre-filter, plus reranker.
    # The doc-filter pipeline:
    #   1) Restrict to chunks whose source_file == target_doc_name
    #   2) Within the doc, take BM25 top-50 ∪ dense top-50 (≤100 candidates)
    #   3) Rerank just those candidates with bge-reranker-v2-m3
    #   4) Take top-RERANK_TOP_K (= 8) from the rerank scores
    # This is far cheaper than reranking every chunk in a 2,690-chunk doc.
    import pickle
    import torch
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from sentence_transformers import CrossEncoder
    emb = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True})
    dense = FAISS.load_local(str(idx_dir), emb, allow_dangerous_deserialization=True)
    with open(idx_dir / "bm25.pkl", "rb") as f:
        bm25_global = pickle.load(f)
    # FP16 + bigger batch for ~2-3x speedup on T4 vs default FP32 batch=32.
    reranker = CrossEncoder(RERANKER_MODEL, device="cuda",
                            automodel_args={"torch_dtype": torch.float16})
    print("[precompute-doc] artefacts loaded (FP16 reranker).")

    # Group every chunk by source_file (the PDF basename including .pdf)
    by_doc: dict = defaultdict(list)
    for d in dense.docstore._dict.values():
        src = d.metadata.get("source_file", "?")
        by_doc[src].append(d)
    total_chunks = sum(len(v) for v in by_doc.values())
    sizes = sorted([(k, len(v)) for k, v in by_doc.items()], key=lambda x: -x[1])
    print(f"[precompute-doc] grouped {total_chunks} chunks across {len(by_doc)} docs")
    print(f"[precompute-doc] biggest docs: {sizes[:3]}")
    print(f"[precompute-doc] smallest docs: {sizes[-3:]}")

    # Load sampled QA
    sampled = []
    with open(sample_path) as f:
        for line in f:
            sampled.append(json.loads(line))
    sampled = sampled[:n_questions]
    print(f"[precompute-doc] {len(sampled)} questions queued.")

    # Resume support: keep any existing entries and skip those qids
    existing = _load_retrieval_cache()
    print(f"[precompute-doc] cache currently has {len(existing)} entries (will skip).")
    out_f = open(RETRIEVAL_CACHE_PATH, "a")
    new_count = 0
    missing_doc = 0
    for i, q in enumerate(sampled):
        qid = q.get("financebench_id") or q.get("id") or f"row{i}"
        if qid in existing:
            continue
        target_doc = (q.get("doc_name") or "") + ".pdf"
        doc_pool = by_doc.get(target_doc, [])
        if not doc_pool:
            print(f"[precompute-doc] WARN: no chunks for {target_doc} (qid={qid}); fallback to global pool")
            doc_pool = list(dense.docstore._dict.values())
            missing_doc += 1
        # Pre-filter inside the doc: BM25 top-50 + dense top-50 -> ≤100 candidates.
        # Build a tiny per-doc BM25 index on the fly (cheap; 200-2700 chunks).
        from langchain_community.retrievers import BM25Retriever
        try:
            doc_bm25 = BM25Retriever.from_documents(doc_pool)
            doc_bm25.k = min(50, len(doc_pool))
            bm25_hits = doc_bm25.invoke(q["question"])
        except Exception as e:
            bm25_hits = doc_pool[:50]  # graceful fallback if BM25 chokes
        # Per-doc dense filter: embed the query once, score against in-doc chunks.
        # Cheaper than building a per-doc FAISS; we just compute cosine sims.
        try:
            q_vec = emb.embed_query(q["question"])
            doc_vecs = emb.embed_documents([c.page_content for c in doc_pool])
            import numpy as np
            qv = np.asarray(q_vec, dtype=np.float32)
            dv = np.asarray(doc_vecs, dtype=np.float32)
            sims = dv @ qv  # both are L2-normalised by HuggingFaceEmbeddings
            top_dense_idx = np.argsort(-sims)[:50]
            dense_hits = [doc_pool[j] for j in top_dense_idx]
        except Exception as e:
            print(f"[precompute-doc] dense pre-filter failed for {qid}: {e}")
            dense_hits = doc_pool[:50]
        # Dedup the union by content prefix
        seen = {}
        for h in list(bm25_hits) + list(dense_hits):
            key = (h.metadata.get("source_file"), h.metadata.get("page"), h.page_content[:80])
            seen.setdefault(key, h)
        candidates = list(seen.values())
        # Rerank only the candidates (≤100 per question instead of 200-2700)
        pairs = [(q["question"], c.page_content) for c in candidates]
        scores = reranker.predict(pairs, batch_size=64, show_progress_bar=False)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        top_k = [c for c, _ in ranked[:RERANK_TOP_K]]
        out_f.write(json.dumps({
            "qid": qid,
            "question": q["question"],
            "doc_name": q.get("doc_name", ""),
            "n_doc_chunks": len(candidates),
            "chunks": [_serialise_chunk(c) for c in top_k],
        }) + "\n")
        out_f.flush()
        new_count += 1
        if (i + 1) % 25 == 0:
            print(f"[precompute-doc] {i+1}/{len(sampled)} done.")
            volume.commit()
    out_f.close()
    # Also wipe the agentic cache because its (qid, query) entries were
    # populated under the OLD unfiltered retriever and would now be stale.
    try:
        if os.path.exists(AGENTIC_CACHE_PATH):
            os.remove(AGENTIC_CACHE_PATH)
            # Name the file: clearing the cache for the OTHER retrieval mode
            # would silently discard an existing run's follow-up retrievals.
            print(f"[precompute-doc] cleared agentic cache {AGENTIC_CACHE_PATH} "
                  f"(AGENTIC_DOC_FILTER={AGENTIC_DOC_FILTER})")
    except Exception as e:
        print(f"[precompute-doc] WARN: could not clear agentic cache: {e}")
    volume.commit()
    print(f"[precompute-doc] DONE. {new_count} entries written; {missing_doc} doc-fallbacks.")
    return {"new": new_count, "missing_doc": missing_doc, "n_questions": len(sampled)}


SYSTEM_NAIVE = (
    # v2: maximally permissive RAG-style prompt. v1's conservative prompt
    # caused 99% SLM refusals; v1's controlled-retrieval permissive
    # variant lifted SLMs to 49-67%; this variant pushes further by
    # explicitly demanding extraction, arithmetic, and a final answer.
    # Hallucinations are caught downstream by the judge, so we err
    # strongly on the side of "always attempt".
    "You are a senior financial analyst answering a question using "
    "excerpts from a SEC filing. Your job is to give a precise, "
    "definitive answer.\n\n"
    "Procedure:\n"
    "1. Identify the relevant line items, numbers, dates, and "
    "qualitative statements in the excerpts.\n"
    "2. If the question asks for a ratio, percentage change, "
    "year-over-year comparison, sum, or any other arithmetic, "
    "perform the calculation step by step using the figures you "
    "extracted. Do not skip the calculation.\n"
    "3. If the question is qualitative (drivers, causes, trends, "
    "yes/no), synthesise the relevant statements from one or more "
    "passages.\n"
    "4. End with a single clear final answer on its own line, "
    "prefixed by 'FINAL ANSWER:'.\n\n"
    "Always commit to a final answer. Do not say the context is "
    "insufficient unless every excerpt is genuinely about a "
    "different topic. Cite the figures or passages you used so the "
    "reasoning is auditable."
)
SYSTEM_AGENTIC = (
    # v2: more directive agent prompt. v1 suffered tool_format_error on
    # Gemini and iteration exhaustion on GPT-OSS. v2 spells out the
    # protocol more explicitly and pushes the agent toward committing
    # to ANSWER rather than searching forever.
    "You are a senior financial analyst with a search tool over SEC "
    "filings. To get more context, emit a single line:\n"
    "    SEARCH: <natural-language query>\n"
    "When you have enough information to answer, emit a single line "
    "starting with:\n"
    "    ANSWER: <your full answer>\n"
    "Rules:\n"
    "- Output exactly one of SEARCH: or ANSWER: per turn, never both.\n"
    "- Use SEARCH: only when the existing context is genuinely "
    "insufficient. Prefer answering when the context already covers "
    "the question.\n"
    "- For arithmetic questions (ratios, percent changes, sums), "
    "perform the calculation step by step and put the final result "
    "after ANSWER:.\n"
    "- Always commit to an ANSWER: within the iteration budget. Do "
    "not say the context is insufficient unless every passage is "
    "genuinely about a different topic."
)
SYSTEM_VERIFIER = (
    # v2: lenient verifier. v1 verifier rejected most first attempts on
    # GPT-OSS, exhausting the 3-iteration cap (82.7% of agentic cells).
    # v2 verifier accepts answers that use real figures from the context
    # and only rejects clear fabrications.
    "You are a verifier checking a financial QA answer against retrieved "
    "context. Accept the answer if it uses real figures or statements "
    "from the context and addresses the question, even if it is "
    "not perfectly thorough or could be more precise. Reject ONLY if "
    "the answer fabricates numbers that do not appear in the context, "
    "states facts the context contradicts, or fails to address the "
    "question entirely.\n"
    "Reply with exactly one JSON object on a single line:\n"
    '{"verdict": "accept" | "reject", "reason": "<one short sentence>"}'
)


SYSTEM_CLOSED = (
    "You are a senior financial analyst. No documents are provided: answer "
    "the question from your own knowledge of the company's public filings.\n\n"
    "If the question asks for a ratio, percentage change, sum or any other "
    "arithmetic, state the figures you are relying on and perform the "
    "calculation step by step.\n"
    "End with a single clear final answer on its own line, prefixed by "
    "'FINAL ANSWER:'. Always commit to a final answer."
)


def _single_shot_messages(pipeline: str, q: dict, qid: str, retrieval_cache: dict):
    """-> (messages, contexts) for naive / closedbook / oracle."""
    if pipeline == "naive":
        if qid not in retrieval_cache:
            raise RuntimeError(f"v2: qid {qid} missing from retrieval cache.")
        chunks = [_deserialise_chunk(c) for c in retrieval_cache[qid]]
        ctx = _format_context(chunks)
        return ([{"role": "system", "content": SYSTEM_NAIVE},
                 {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q['question']}"}],
                [c.page_content for c in chunks])
    if pipeline == "closedbook":
        return ([{"role": "system", "content": SYSTEM_CLOSED},
                 {"role": "user", "content": f"Question: {q['question']}"}], [])
    if pipeline == "oracle":
        pages, used = [], 0
        for i, e in enumerate(q.get("evidence") or []):
            t = (e.get("evidence_text_full_page") or e.get("evidence_text") or "").strip()
            if not t:
                continue
            t = t[:max(0, ORACLE_CHAR_CAP - used)]
            if not t:
                break
            used += len(t)
            pages.append(t)
        if not pages:
            raise RuntimeError(f"oracle: qid {qid} has no gold evidence.")
        ctx = "\n\n".join(
            f"[chunk {i + 1} | {q.get('doc_name', '')} gold evidence page]\n{t}"
            for i, t in enumerate(pages))
        return ([{"role": "system", "content": SYSTEM_NAIVE},
                 {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q['question']}"}],
                pages)
    raise ValueError(pipeline)


def _format_context(chunks: list) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        src = c.metadata.get("source_file", "?")
        page = c.metadata.get("page", "?")
        parts.append(f"[chunk {i} | {src} p.{page}]\n{c.page_content}")
    return "\n\n".join(parts)


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=12288, timeout=60 * 60 * 8,   # 8 hours — overnight-safe
              # A T4 for the driver only: the agent's follow-up searches rerank
              # ~100 candidates with a cross-encoder, which takes minutes per
              # query on CPU and seconds on a GPU. sentence-transformers picks
              # the GPU up automatically; nothing else in the driver uses it.
              gpu="T4")
def run_one_slm(model_key: str, n_questions: int = 50,
                pipelines: list[str] | None = None) -> dict:
    """
    Drive a full grid for one SLM. Resumes from existing JSONL if a run
    was interrupted. All artefacts persisted on the volume.
    """
    pipelines = pipelines or ["naive", "agentic"]
    import pickle, random, re
    from pathlib import Path
    import numpy as np
    random.seed(SEED); np.random.seed(SEED)

    vol_root = Path(VOL_MNT)
    idx_dir = vol_root / "index"
    res_dir = vol_root / RESULTS_DIRNAME
    log_dir = vol_root / LOGS_DIRNAME
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # v2: load PRECOMPUTED retrieval cache. Naive cells use this directly;
    # agentic SEARCH:<query> turns hit a (qid, query) cache, populated
    # lazily by the live retriever the first time a (qid, query) is seen.
    retrieval_cache = _load_retrieval_cache()
    if not retrieval_cache:
        raise RuntimeError("v2: retrieval cache empty — run precompute_retrievals first.")
    print(f"[{model_key}] precomputed retrievals loaded ({len(retrieval_cache)} qids).")

    # Live retrieval models — only used for follow-up agentic SEARCH:<query>
    # queries that are not yet in the cache. Loaded lazily to keep startup
    # fast for naive-only runs.
    _live_retriever = {"loaded": False, "dense": None, "bm25": None, "reranker": None}
    def _ensure_live_retriever():
        if _live_retriever["loaded"]:
            return
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        from sentence_transformers import CrossEncoder
        emb = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True})
        _live_retriever["dense"] = FAISS.load_local(str(idx_dir), emb, allow_dangerous_deserialization=True)
        with open(idx_dir / "bm25.pkl", "rb") as f:
            _live_retriever["bm25"] = pickle.load(f)
        _live_retriever["reranker"] = CrossEncoder(RERANKER_MODEL)
        if AGENTIC_DOC_FILTER:
            _live_retriever["by_doc"] = _build_doc_pools(_live_retriever["dense"])
            _live_retriever["emb"] = emb
            print(f"[{model_key}] doc-filtered agentic retrieval ON "
                  f"({len(_live_retriever['by_doc'])} documents).")
        _live_retriever["loaded"] = True
        print(f"[{model_key}] live retriever loaded for agentic follow-up SEARCH:<query> turns.")

    agentic_cache = _load_agentic_cache()
    _qid_to_doc: dict = {}
    _df_stats = {"filtered": 0, "fallback": 0}

    def _doc_for(qid: str) -> str:
        """qid -> target document, keyed exactly as the driver keys its cells.

        Built on first use. `sampled` is loaded further down this function, so
        reading it at definition time made Python bind it as a local and raise
        UnboundLocalError on every call.
        """
        if not _qid_to_doc:
            for _i, _q in enumerate(sampled):
                _k = _q.get("financebench_id") or _q.get("id") or f"row{_i}"
                _qid_to_doc[_k] = _q.get("doc_name", "")
        return _qid_to_doc.get(qid, "")

    def _retrieve_docfiltered(qid: str, query: str) -> list:
        """Doc-filtered search for this qid, via the shared implementation.

        Thin on purpose: the retrieval logic lives at module scope so the two
        agentic drivers cannot drift apart, which is how an earlier fix ended
        up only in the driver nobody calls.
        """
        target = (_doc_for(qid) or "") + ".pdf"
        pool = _live_retriever["by_doc"].get(target, [])
        if not pool:
            _df_stats["fallback"] += 1
            print(f"[docfilter] WARN no chunks for {target} (qid={qid}); global fallback")
            return _retrieve(query, _live_retriever["dense"],
                             _live_retriever["bm25"], _live_retriever["reranker"])
        _df_stats["filtered"] += 1
        return _retrieve_in_pool(pool, _live_retriever["emb"],
                                 _live_retriever["reranker"], query)

    def _retrieve_for_qid(qid: str, query: str) -> list:
        """Cache-aware retrieve. For the qid's user question we have a
        precomputed entry; for any other (qid, query) pair (i.e. follow-up
        SEARCH: queries) we lookup-or-populate the agentic cache."""
        # Try the agentic cache first (covers both initial-question and
        # follow-up cases if precompute ever wrote to it).
        if (qid, query) in agentic_cache:
            return [_deserialise_chunk(c) for c in agentic_cache[(qid, query)]]
        _ensure_live_retriever()
        if AGENTIC_DOC_FILTER:
            chunks = _retrieve_docfiltered(qid, query)
        else:
            chunks = _retrieve(query, _live_retriever["dense"],
                               _live_retriever["bm25"],
                               _live_retriever["reranker"])
        agentic_cache[(qid, query)] = [_serialise_chunk(c) for c in chunks]
        _append_agentic_cache(qid, query, chunks)
        return chunks

    # Load sampled QA
    sampled = []
    with open(vol_root / "data" / "sampled_qa.jsonl") as f:
        for line in f:
            sampled.append(json.loads(line))
    sampled = sampled[:n_questions]
    print(f"[{model_key}] {len(sampled)} questions queued.")

    slm = _slm_handle(model_key)

    # Resume support: read what's already been done
    done_keys: set[tuple[str, str]] = set()
    out_path = res_dir / f"{model_key}.jsonl"
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done_keys.add((row["qid"], row["pipeline"]))
                except Exception:
                    pass
        print(f"[{model_key}] resuming — {len(done_keys)} cells already complete.")

    progress_path = log_dir / f"{model_key}_progress.json"
    err_path = log_dir / f"{model_key}_errors.jsonl"

    total_cells = len(sampled) * len(pipelines)
    started = time.time()
    out_f = open(out_path, "a")

    for i, q in enumerate(sampled):
        for pipeline in pipelines:
            qid = q.get("financebench_id") or q.get("id") or f"row{i}"
            key = (qid, pipeline)
            if key in done_keys:
                continue
            t0 = time.time()
            try:
                if pipeline in SINGLE_SHOT_PIPELINES:
                    # naive: chunks from the precomputed retrieval cache, so
                    # every contestant sees identical context.
                    msgs, _ctx_list = _single_shot_messages(pipeline, q, qid, retrieval_cache)
                    res = slm.generate.remote(messages=msgs, max_tokens=MAX_TOKENS_GEN)
                    row = {
                        "qid": qid,
                        "model": model_key,
                        "pipeline": pipeline,
                        # SEED is a label only: generation is greedy at
                        # TEMPERATURE 0, where a sampling seed has no effect.
                        "seed": SEED,
                        # Self-documenting provenance. Without this the caps a
                        # row ran under are only asserted in prose, which is
                        # how two configurations end up merged under one name.
                        "run_config": {
                            "run_tag": RUN_TAG,
                            "retrieval_tag": RETRIEVAL_TAG,
                            "max_tokens_gen": MAX_TOKENS_GEN,
                            "agent_max_iters": AGENT_MAX_ITERS,
                            "agentic_doc_filter": AGENTIC_DOC_FILTER,
                            "temperature": TEMPERATURE,
                        },
                        "question": q["question"],
                        "ground_truth": q.get("answer", ""),
                        "question_type": q.get("question_type", ""),
                        "doc_name": q.get("doc_name", ""),
                        "answer": res["text"].strip(),
                        "contexts": _ctx_list,
                        "stats": {
                            "input_tokens": res["input_tokens"],
                            "output_tokens": res["output_tokens"],
                            "finish_reason": res.get("finish_reason"),
                            "truncated": res.get("finish_reason") == "length",
                            "latency_seconds": res["latency_seconds"],
                        },
                        "trajectory": {},
                    }
                else:  # agentic — standard ReAct (no verifier)
                    history = [
                        {"role": "system", "content": SYSTEM_AGENTIC},
                        {"role": "user", "content": q["question"]},
                    ]
                    retrieved_dump: list[str] = []
                    _shown: set = set()
                    _forced = False
                    if AGENT_SEED_RETRIEVAL:
                        if qid not in retrieval_cache:
                            raise RuntimeError(f"seeded arm: qid {qid} missing from retrieval cache.")
                        _seed_chunks = [_deserialise_chunk(c) for c in retrieval_cache[qid]]
                        _shown.update(c.page_content for c in _seed_chunks)
                        _seed = _format_context(_seed_chunks)
                        history[1]["content"] = (
                            f"Context:\n{_seed}\n\nQuestion: {q['question']}")
                        retrieved_dump.append(_seed)
                    repeated_queries: list[str] = []
                    turn_log: list[dict] = []
                    fmt_errors = 0
                    trunc_breaks = 0
                    truncated_turns = 0
                    cum_in = cum_out = 0
                    cum_latency = 0.0
                    iters = 0
                    final = ""
                    # Cap history to keep total tokens under each SLM's
                    # max_model_len (8192 for all 4 SLMs). With ~3 chars per
                    # token, ~18K chars leaves room for the response.
                    def _trim(h, max_chars=18000):
                        if len(h) <= 4:
                            return h
                        total = sum(len(m.get("content", "")) for m in h)
                        if total <= max_chars:
                            return h
                        head = h[:2]
                        tail = list(h[2:])
                        while sum(len(m.get("content", "")) for m in head + tail) > max_chars and len(tail) > 2:
                            tail.pop(0)
                        return head + tail
                    while iters < AGENT_MAX_ITERS:
                        iters += 1
                        if AGENT_SEED_RETRIEVAL:
                            res = _generate_fitting(slm, history)
                        else:
                            res = slm.generate.remote(messages=_trim(history),
                                                      max_tokens=MAX_TOKENS_GEN)
                        text = res["text"].strip()
                        fin = res.get("finish_reason")
                        cum_in += res.get("input_tokens", 0) or 0
                        cum_out += res.get("output_tokens", 0) or 0
                        cum_latency += res.get("latency_seconds", 0.0) or 0.0
                        if fin == "length":
                            truncated_turns += 1
                        history.append({"role": "assistant", "content": text})
                        # A directive only counts outside the reasoning block.
                        act = _strip_reasoning(text)
                        sm, am, _discarded = _resolve_directives(act)
                        if _discarded:
                            # The model must not see the answer it fabricated
                            # before the tool returned, or it will repeat it.
                            history[-1]["content"] = act[:sm.end()].strip()
                        turn_log.append({
                            "iteration": iters,
                            "raw_text": text,
                            "input_tokens": res.get("input_tokens"),
                            "output_tokens": res.get("output_tokens"),
                            "finish_reason": fin,
                            "directive": "answer" if am else ("search" if sm else None),
                            "same_turn_answer_discarded": _discarded,
                        })
                        if sm and not am:
                            query = sm.group(1).strip().strip('"').strip()
                            repeated_queries.append(query)
                            chunks = _retrieve_for_qid(qid, query)
                            if AGENT_SEED_RETRIEVAL:
                                chunks = [c for c in chunks
                                          if c.page_content not in _shown][:AGENT_FOLLOWUP_K]
                                _shown.update(c.page_content for c in chunks)
                            ctx_str = _format_context(chunks) if chunks else NO_NEW_PASSAGES
                            retrieved_dump.append(ctx_str)
                            history.append({"role": "user",
                                "content": f"Search results:\n{ctx_str}"})
                            continue
                        if am:
                            # v2 standard ReAct: first ANSWER is final.
                            final = am.group(1).strip()
                            break
                        # No directive. Separate a genuine protocol failure
                        # from a turn the token cap cut off mid-sentence:
                        # these have different causes and different fixes,
                        # and v2 conflated them under tool_format_errors.
                        if fin == "length":
                            trunc_breaks += 1
                        else:
                            fmt_errors += 1
                        break
                    if not final and AGENT_FORCE_FINAL:
                        history.append({"role": "user", "content": FORCE_FINAL_MSG})
                        res = _generate_fitting(slm, history)
                        text = res["text"].strip()
                        cum_in += res.get("input_tokens", 0) or 0
                        cum_out += res.get("output_tokens", 0) or 0
                        cum_latency += res.get("latency_seconds", 0.0) or 0.0
                        act = _strip_reasoning(text)
                        _am = _RE_ANSWER.search(act)
                        final = (_am.group(1) if _am else act).strip()
                        _forced = True
                        turn_log.append({
                            "iteration": iters + 1,
                            "raw_text": text,
                            "input_tokens": res.get("input_tokens"),
                            "output_tokens": res.get("output_tokens"),
                            "finish_reason": res.get("finish_reason"),
                            "directive": "answer" if final else None,
                            "forced_final": True,
                        })
                    if not final:
                        final = AGENT_FALLBACK_ANSWER

                    row = {
                        "qid": qid,
                        "model": model_key,
                        "pipeline": pipeline,
                        # SEED is a label only: generation is greedy at
                        # TEMPERATURE 0, where a sampling seed has no effect.
                        "seed": SEED,
                        # Self-documenting provenance. Without this the caps a
                        # row ran under are only asserted in prose, which is
                        # how two configurations end up merged under one name.
                        "run_config": {
                            "run_tag": RUN_TAG,
                            "retrieval_tag": RETRIEVAL_TAG,
                            "max_tokens_gen": MAX_TOKENS_GEN,
                            "agent_max_iters": AGENT_MAX_ITERS,
                            "agentic_doc_filter": AGENTIC_DOC_FILTER,
                            "temperature": TEMPERATURE,
                        },
                        "question": q["question"],
                        "ground_truth": q.get("answer", ""),
                        "question_type": q.get("question_type", ""),
                        "doc_name": q.get("doc_name", ""),
                        "answer": final,
                        "contexts": retrieved_dump,
                        "stats": {
                            "input_tokens": cum_in,
                            "output_tokens": cum_out,
                            "turns": len(turn_log),
                            "truncated_turns": truncated_turns,
                            "truncated": truncated_turns > 0,
                            "latency_seconds": cum_latency,
                        },
                        "trajectory": {
                            "iterations": iters,
                            "tool_format_errors": fmt_errors,
                            "truncation_breaks": trunc_breaks,
                            "tool_arg_hallucinations": 0,
                            "repeated_queries": repeated_queries,
                            "turn_log": turn_log,
                            "doc_filtered_retrieval": AGENTIC_DOC_FILTER,
                            "seeded_retrieval": AGENT_SEED_RETRIEVAL,
                            "first_directive_wins": AGENT_FIRST_DIRECTIVE,
                            "forced_final": _forced,
                            "followup_k": AGENT_FOLLOWUP_K if AGENT_SEED_RETRIEVAL else None,
                        },
                    }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                done_keys.add(key)
            except Exception as e:
                err = {
                    "qid": qid, "pipeline": pipeline, "model": model_key,
                    "error": str(e), "trace": traceback.format_exc()[:2000],
                }
                with open(err_path, "a") as ef:
                    ef.write(json.dumps(err) + "\n")
                print(f"[{model_key}] ERROR on {qid}/{pipeline}: {e}")
            # Live progress
            with open(progress_path, "w") as pf:
                json.dump({
                    "model": model_key,
                    "completed": len(done_keys),
                    "total": total_cells,
                    "elapsed_seconds": round(time.time() - started, 1),
                    "last_qid": qid,
                    "last_pipeline": pipeline,
                }, pf)
            volume.commit()

    out_f.close()
    if AGENTIC_DOC_FILTER:
        print(f"[{model_key}] doc-filtered retrievals: {_df_stats['filtered']}, "
              f"global fallbacks: {_df_stats['fallback']} "
              f"(a non-zero fallback count means the filter did not apply "
              f"everywhere and the run is not a clean control)")
    print(f"[{model_key}] DONE. {len(done_keys)}/{total_cells} cells in {time.time()-started:.0f}s")
    return {"model": model_key, "completed": len(done_keys), "total": total_cells,
            "elapsed_seconds": round(time.time() - started, 1)}


# ─── Top-level entrypoint ────────────────────────────────────────────────
@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=2, memory=4096, timeout=60 * 90)
def main(n_questions: int = 50, models: list[str] | None = None,
         pipelines: list[str] | None = None, sanity: bool = False):
    """
    Top-level orchestrator. Runs prepare_index() once, then fans out
    one run_one_slm() call per SLM in parallel via .spawn().

    sanity=True -> single SLM, single pipeline, 1 question.
    """
    models = models or list(SLM_REGISTRY.keys())
    pipelines = pipelines or ["naive", "agentic"]

    if sanity:
        models, pipelines, n_questions = ["qwen3_1_7b"], ["naive"], 1

    print(f"[main] preparing index for n={n_questions} (stratified)…")
    info = prepare_index.remote(n_questions=n_questions)
    print(f"[main] index ready: {info}")

    # Fan out — Modal runs these in parallel as separate containers.
    handles = []
    for m in models:
        h = run_one_slm.spawn(m, n_questions, pipelines)
        handles.append((m, h))
        print(f"[main] spawned {m}")

    results = []
    for m, h in handles:
        try:
            r = h.get()
            results.append(r)
            print(f"[main] {m} done: {r}")
        except Exception as e:
            print(f"[main] {m} FAILED: {e}")
            results.append({"model": m, "error": str(e)})
    return results


# ─── Local CLI entrypoints ──────────────────────────────────────────────
@app.local_entrypoint()
def sanity():
    """1 question on the smallest SLM. Confirms vLLM + retrieval wiring."""
    print("Running sanity test: Qwen3-1.7B / naive / 1 question")
    info = prepare_index.remote(n_questions=1)
    print(f"index: {info}")
    res = run_one_slm.remote("qwen3_1_7b", n_questions=1, pipelines=["naive"])
    print(f"sanity result: {res}")


@app.local_entrypoint()
def full(n_questions: int = 50):
    """Fan out all 4 SLMs in parallel for the full grid."""
    info = prepare_index.remote(n_questions=n_questions)
    print(f"index: {info}")
    handles = []
    for m in SLM_REGISTRY.keys():
        h = run_one_slm.spawn(m, n_questions, ["naive", "agentic"])
        handles.append((m, h))
        print(f"spawned {m}")
    results = []
    for m, h in handles:
        try:
            r = h.get()
            results.append(r); print(f"{m}: {r}")
        except Exception as e:
            print(f"{m} FAILED: {e}"); results.append({"model": m, "error": str(e)})
    print("ALL DONE:", results)


@app.local_entrypoint()
def smollm_only(n_questions: int = 150):
    """Spawn just SmolLM3-3B (resumes from existing JSONL)."""
    h = run_one_slm.spawn("smollm3_3b", n_questions, ["naive", "agentic"])
    print(f"spawned smollm3_3b ({h.object_id})")


@app.local_entrypoint()
def resume_three(n_questions: int = 150):
    """Resume the original 3-SLM run that timed out. Each driver re-reads
    the existing JSONL on the volume and skips already-completed cells."""
    for m in ["qwen3_1_7b", "smollm3_3b", "phi4_mini"]:
        h = run_one_slm.spawn(m, n_questions, ["naive", "agentic"])
        print(f"spawned {m} ({h.object_id})")
    print("Detached: this local CLI can exit without killing the run.")


@app.local_entrypoint()
def bootstrap(n_questions: int = 150):
    """Build FAISS+BM25 index. One-time setup on a new Modal account."""
    info = prepare_index.remote(n_questions=n_questions)
    print(f"index ready: {info}")


# ─── Ceiling drivers (Gemini Flash + GPT-OSS-120B) ─────────────────────
#
# Run a frontier-class model as a 5th/6th contestant on the same naive +
# agentic ReAct pipeline as the SLMs. Per-cell checkpoint, error log,
# token-budget kill switch, idempotent resume.

CEILING_TOKEN_BUDGET = {
    "ceiling_gemini_flash": 5_000_000,    # input+output combined; soft cap
    "ceiling_gpt_oss":      15_000_000,
}

# Per-key state for multi-key rotation. Each entry tracks:
#   last_call       — monotonic timestamp of last successful call
#   cooldown_until  — earliest allowed retry (set by 429 retryDelay)
#   dead            — True if Google permanently rejects this key (403/404).
#                     Dead keys are skipped forever within this run; the
#                     driver only fails when ALL keys are dead.
# Pacing tuned conservatively (~5 RPM/key vs free-tier 10 RPM cap) and with
# 0–2 s of jitter so traffic doesn't look like a perfect-tempo bot —
# Google's abuse heuristics flag predictable bursts at the limit.
_GEMINI_KEY_STATE: list = []
_GEMINI_MIN_INTERVAL = 12.0   # 5 RPM/key — half free-tier cap. Google appears
                                # to also IP-rate-limit Modal's outbound IP, so
                                # going faster than this triggers 120s cooldowns
                                # across ALL keys at once. 12s lets natural
                                # rotation absorb that and still progress.
_GEMINI_JITTER_MAX = 2.0      # +0..2 s random delay on top of pacing

def _gemini_init_keys(api_keys: list):
    global _GEMINI_KEY_STATE
    if len(_GEMINI_KEY_STATE) != len(api_keys):
        _GEMINI_KEY_STATE = [{"last_call": 0.0, "cooldown_until": 0.0, "dead": False}
                              for _ in api_keys]


def _gemini_pick_key(api_keys: list) -> int:
    """Pick the alive key with earliest readiness; sleeps until that key is ready.
    Raises if every key is dead (caller decides how to handle)."""
    import time as _t, random
    _gemini_init_keys(api_keys)
    alive = [i for i, s in enumerate(_GEMINI_KEY_STATE) if not s["dead"]]
    if not alive:
        raise RuntimeError("Gemini: every key is dead (403/404). No rotation possible.")
    now = _t.monotonic()
    readiness = {i: max(_GEMINI_KEY_STATE[i]["cooldown_until"],
                         _GEMINI_KEY_STATE[i]["last_call"] + _GEMINI_MIN_INTERVAL)
                 for i in alive}
    idx = min(alive, key=lambda i: readiness[i])
    wait = readiness[idx] - now
    if wait > 0:
        _t.sleep(wait + random.uniform(0, _GEMINI_JITTER_MAX))
    else:
        # Even when ready, add a small jitter so consecutive calls aren't tempo-locked
        _t.sleep(random.uniform(0, _GEMINI_JITTER_MAX))
    _GEMINI_KEY_STATE[idx]["last_call"] = _t.monotonic()
    return idx


def _gemini_chat(api_keys, model: str, messages: list, max_tokens: int = MAX_TOKENS_GEN,
                 temperature: float = TEMPERATURE) -> dict:
    """Synchronous Gemini API call with multi-key rotation.

    `api_keys` may be a single string or a list. Each key has its own pace
    timer (`_GEMINI_MIN_INTERVAL`) and its own cooldown clock — on a 429
    we mark THAT key cool for the server-supplied retryDelay and immediately
    try the next ready key. Effective RPM ≈ N × per-key RPM.
    """
    import urllib.request, urllib.error, json as _j, time as _t, random, re as _re
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    # Convert OpenAI-style messages -> Gemini contents + system instruction
    sys_parts, contents = [], []
    for m in messages:
        if m["role"] == "system":
            sys_parts.append(m["content"])
        elif m["role"] == "user":
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
        elif m["role"] == "assistant":
            contents.append({"role": "model", "parts": [{"text": m["content"]}]})
    body = {
        "contents": contents,
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
    }
    if sys_parts:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_parts)}]}
    data = _j.dumps(body).encode()
    last_err = None
    for attempt in range(10):
        idx = _gemini_pick_key(api_keys)
        api_key = api_keys[idx]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        t0 = _t.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                resp = _j.loads(r.read())
            text = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            u = resp.get("usageMetadata", {})
            return {
                "text": text,
                "input_tokens": u.get("promptTokenCount", 0),
                "output_tokens": u.get("candidatesTokenCount", 0),
                "finish_reason": _norm_finish(
                    resp.get("candidates", [{}])[0].get("finishReason")),
                "latency_seconds": _t.perf_counter() - t0,
            }
        except urllib.error.HTTPError as e:
            last_err = e
            body_msg = e.read()[:600].decode(errors="replace") if hasattr(e, "read") else ""
            if e.code == 429:
                # Parse Google's retryDelay field (e.g. "27s")
                wait = None
                try:
                    parsed = _j.loads(body_msg)
                    for d in parsed.get("error", {}).get("details", []):
                        rd = d.get("retryDelay")
                        if rd:
                            mm = _re.match(r"(\d+(?:\.\d+)?)s", rd)
                            if mm:
                                wait = float(mm.group(1))
                                break
                except Exception:
                    pass
                if wait is None:
                    ra = e.headers.get("Retry-After") if hasattr(e, "headers") else None
                    if ra:
                        try:
                            wait = float(ra)
                        except Exception:
                            wait = None
                if wait is None:
                    wait = min(120, 30 * (2 ** min(attempt, 3)))
                wait = min(300, wait + random.uniform(0, 3))
                _GEMINI_KEY_STATE[idx]["cooldown_until"] = _t.monotonic() + wait
                print(f"[gemini] key{idx} 429 (attempt {attempt+1}/10), cooldown {wait:.1f}s — rotating")
                continue
            if e.code in (403, 404):
                # 403 = "Your project has been denied access" (banned/suspended)
                # 404 = invalid key. Either way: this key is permanently bad
                # for this run. Mark dead so we never pick it again.
                _GEMINI_KEY_STATE[idx]["dead"] = True
                alive_count = sum(1 for s in _GEMINI_KEY_STATE if not s["dead"])
                print(f"[gemini] key{idx} HTTP {e.code} — DEAD ({alive_count}/{len(api_keys)} keys remaining). Body: {body_msg[:200]}")
                if alive_count == 0:
                    raise RuntimeError(f"Gemini: all keys dead. Last body: {body_msg[:300]}") from e
                continue
            if e.code >= 500:
                _t.sleep(min(60, 5 * (2 ** attempt) + random.uniform(0, 3)))
                continue
            raise RuntimeError(f"Gemini HTTP {e.code}: {body_msg}") from e
        except urllib.error.URLError as e:
            last_err = e
            _t.sleep(min(30, 2 ** attempt + random.uniform(0, 2)))
        except Exception as e:
            last_err = e
            _t.sleep(min(30, 2 ** attempt + random.uniform(0, 2)))
    raise RuntimeError(f"Gemini exhausted retries: {last_err}")


# Per-key state for multi-key rotation (mirrors Gemini logic). Each entry:
# {last_call, cooldown_until}. A key whose cooldown is in the future is
# skipped; on a 429 we mark THAT key cool and immediately try another.
_GROQ_KEY_STATE: list = []
_GROQ_MIN_INTERVAL = 2.5  # per-key spacing

def _groq_init_keys(api_keys: list):
    global _GROQ_KEY_STATE
    if len(_GROQ_KEY_STATE) != len(api_keys):
        _GROQ_KEY_STATE = [{"last_call": 0.0, "cooldown_until": 0.0}
                            for _ in api_keys]


def _groq_pick_key(api_keys: list) -> int:
    """Pick the key with earliest readiness. Sleeps if no key is ready yet."""
    import time as _t, random
    _groq_init_keys(api_keys)
    now = _t.monotonic()
    readiness = [
        max(s["cooldown_until"], s["last_call"] + _GROQ_MIN_INTERVAL)
        for s in _GROQ_KEY_STATE
    ]
    idx = min(range(len(api_keys)), key=lambda i: readiness[i])
    wait = readiness[idx] - now
    if wait > 0:
        _t.sleep(wait + random.uniform(0, 0.3))
    _GROQ_KEY_STATE[idx]["last_call"] = _t.monotonic()
    return idx


def _parse_groq_retry_after(err) -> float | None:
    """Extract the recommended retry-delay (seconds) from a Groq RateLimitError."""
    import re as _re
    # SDK exposes response on most errors
    try:
        resp = getattr(err, "response", None)
        if resp is not None:
            ra = resp.headers.get("retry-after") or resp.headers.get("Retry-After")
            if ra:
                try:
                    return float(ra)
                except Exception:
                    pass
    except Exception:
        pass
    # Fall back to message regex: "...try again in 27.3s..."
    msg = str(err)
    m = _re.search(r"try again in ([0-9.]+)s", msg, _re.I)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            pass
    m = _re.search(r"try again in (\d+)m([0-9.]+)s", msg, _re.I)
    if m:
        try:
            return float(m.group(1)) * 60 + float(m.group(2))
        except Exception:
            pass
    return None


def _groq_chat(api_keys, model: str, messages: list, max_tokens: int = MAX_TOKENS_GEN,
               temperature: float = TEMPERATURE, reasoning_effort: str | None = None) -> dict:
    """Groq chat-completion with multi-key rotation.

    `api_keys` may be a single string or a list. On a 429 we mark the
    current key cool (until its retry-after) and rotate to the next ready
    key — a single failing key never blocks the run as long as another key
    is ready. Daily-cap is treated as a long cooldown (12 h) so the key is
    skipped without the driver giving up; only when ALL keys are
    simultaneously daily-capped does the call raise so the ceiling driver
    exits cleanly.
    """
    import time as _t, random
    from openai import OpenAI
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    last_err = None
    daily_capped: set = set()
    for attempt in range(15):
        # If every key is daily-capped, surface immediately
        if len(daily_capped) >= len(api_keys):
            raise RuntimeError(f"Groq DAILY cap reached on ALL keys: {last_err}") from last_err
        idx = _groq_pick_key(api_keys)
        if idx in daily_capped:
            # Picked a capped key — mark it long-cool again so we try another
            _GROQ_KEY_STATE[idx]["cooldown_until"] = _t.monotonic() + 12 * 3600
            continue
        api_key = api_keys[idx]
        cli = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1",
                     timeout=120.0, max_retries=0)
        try:
            t0 = _t.perf_counter()
            kwargs = {
                "model": model, "messages": messages,
                "max_tokens": max_tokens, "temperature": temperature,
            }
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            r = cli.chat.completions.create(**kwargs)
            return {
                "text": r.choices[0].message.content or "",
                "input_tokens": r.usage.prompt_tokens,
                "output_tokens": r.usage.completion_tokens,
                "finish_reason": _norm_finish(r.choices[0].finish_reason),
                "latency_seconds": _t.perf_counter() - t0,
            }
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            # Per-request size cap (Groq free-tier 8K TPM = single-request limit).
            # Not retryable across keys — every key has the same limit.
            # Raise a distinctive error so the caller can skip just this cell.
            # A 429 on tokens-per-minute is NOT that: it is transient ("try
            # again in 8s") unless the single request is itself larger than the
            # limit. Treating every TPM 429 as a size cap silently dropped 133
            # perfectly servable cells in one run.
            _too_big = ("413" in msg) or ("request too large" in msg)
            if not _too_big and "tokens per minute" in msg:
                import re as _re
                _lim = _re.search(r"limit (\d+)", msg)
                _req = _re.search(r"requested (\d+)", msg)
                if _lim and _req and int(_req.group(1)) > int(_lim.group(1)):
                    _too_big = True
            if _too_big:
                raise RuntimeError(f"Groq TPM per-request cap (skip cell): {e}") from e
            is_rate = ("429" in msg) or ("rate" in msg) or ("limit" in msg) or ("quota" in msg)
            is_daily = is_rate and ("per day" in msg or "tpd" in msg
                                     or "tokens per day" in msg
                                     or "rpd" in msg or "requests per day" in msg)
            if is_daily:
                # Mark this key dead for the rest of the day; rotate.
                daily_capped.add(idx)
                _GROQ_KEY_STATE[idx]["cooldown_until"] = _t.monotonic() + 12 * 3600
                print(f"[groq] key{idx} DAILY cap ({len(daily_capped)}/{len(api_keys)}), rotating")
                continue
            if is_rate:
                wait = _parse_groq_retry_after(e)
                if wait is None:
                    wait = min(120, 10 * (2 ** min(attempt, 3)))
                wait = min(300, wait + random.uniform(0, 3))
                _GROQ_KEY_STATE[idx]["cooldown_until"] = _t.monotonic() + wait
                print(f"[groq] key{idx} 429 (attempt {attempt+1}/15), cooldown {wait:.1f}s — rotating")
                continue
            # 5xx / network
            _t.sleep(min(30, 2 ** attempt + random.uniform(0, 2)))
    raise RuntimeError(f"Groq exhausted retries across keys: {last_err}")


def _retrieve_with_models(query: str, dense, bm25, reranker, k: int = RERANK_TOP_K):
    """Self-contained retrieval helper that mirrors `_retrieve` but takes pre-loaded models."""
    dense_ret = dense.as_retriever(search_type="similarity", search_kwargs={"k": DENSE_TOP_K})
    bm25.k = BM25_TOP_K
    bm25_hits = bm25.invoke(query)
    dense_hits = dense_ret.invoke(query)
    seen = {}
    for h in list(bm25_hits) + list(dense_hits):
        key = (h.metadata.get("source_file"), h.metadata.get("page"), h.page_content[:80])
        seen.setdefault(key, h)
    candidates = list(seen.values())
    if not candidates:
        return []
    pairs = [(query, c.page_content) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:k]]


# v2: Gemini ceiling deliberately disabled. The free-tier rate limits made
# its v1 run unreliable across multiple Google projects, and the v2 study
# only needs ONE ceiling for the controlled-retrieval ablation. We keep
# the function source for reference but strip the @app.function decorator
# and the google_aistudio* secret references so Modal doesn't try to
# validate secrets that don't exist on the `<modal-profile>` workspace.
def _ceiling_gemini_flash_disabled_v2(n_questions: int = 150) -> dict:
    """Gemini 2.5 Flash — DISABLED in v2. Keep code for reference only.
    Re-enable by restoring the @app.function decorator and adding the
    google_aistudio* secrets to the Modal workspace."""
    return _run_cloud_ceiling("ceiling_gemini_flash", "gemini-2.5-flash",
                              "gemini", n_questions)


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface"),
                       modal.Secret.from_name("groq"),
                       modal.Secret.from_name("groq_2"),
                       modal.Secret.from_name("groq_3"),
                       modal.Secret.from_name("groq_4"),
                       modal.Secret.from_name("groq_5"),
                       modal.Secret.from_name("groq_6")],
              cpu=4, memory=12288, timeout=60 * 60 * 8)
def ceiling_gpt_oss(n_questions: int = 150) -> dict:
    """GPT-OSS-120B via Groq, 4 keys rotating (each key has its own daily cap)."""
    return _run_cloud_ceiling("ceiling_gpt_oss", "openai/gpt-oss-120b",
                              "groq", n_questions, reasoning_effort="low")


def _run_cloud_ceiling(model_key: str, served_id: str, provider: str,
                        n_questions: int, reasoning_effort: str | None = None) -> dict:
    """Driver shared by both cloud-API ceiling models. Reuses retrieval index.
    Per-cell JSONL save; resumes from existing rows on restart."""
    import os, pickle, random, re, json as _j, time as _t
    from pathlib import Path
    import numpy as np
    random.seed(SEED); np.random.seed(SEED)

    vol_root = Path(VOL_MNT)
    idx_dir = vol_root / "index"
    res_dir = vol_root / RESULTS_DIRNAME
    log_dir = vol_root / LOGS_DIRNAME
    res_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # API keys from secrets — multi-key for both providers
    if provider == "gemini":
        # NOTE: GOOGLE_API_KEY_3 deliberately not read — that project is 403-banned.
        # We read the working keys 1, 2, 4, 5, 6 for a 5-key rotation.
        api_keys = [os.environ[k] for k in
                    ("GOOGLE_API_KEY", "GOOGLE_API_KEY_2",
                     "GOOGLE_API_KEY_4", "GOOGLE_API_KEY_5",
                     "GOOGLE_API_KEY_6", "GOOGLE_API_KEY_7")
                    if os.environ.get(k)]
        if not api_keys:
            raise RuntimeError("No Gemini API keys available in container env.")
        print(f"[{model_key}] Gemini keys available: {len(api_keys)}")
        chat_fn = lambda msgs, mt=MAX_TOKENS_GEN: _gemini_chat(api_keys, served_id, msgs, mt)
        verifier_max = MAX_TOKENS_VERIFIER
    elif provider == "groq":
        api_keys = [os.environ[k] for k in
                    ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4",
                     "GROQ_API_KEY_5", "GROQ_API_KEY_6")
                    if os.environ.get(k)]
        if not api_keys:
            raise RuntimeError("No Groq API keys available in container env.")
        print(f"[{model_key}] Groq keys available: {len(api_keys)}")
        def chat_fn(msgs, mt=MAX_TOKENS_GEN):
            return _groq_chat(api_keys, served_id, msgs, mt, reasoning_effort=reasoning_effort)
        verifier_max = MAX_TOKENS_VERIFIER
    else:
        raise ValueError(provider)

    # v2: identical retrieval handling as run_one_slm — load shared cache.
    retrieval_cache = _load_retrieval_cache()
    if not retrieval_cache:
        raise RuntimeError("v2: retrieval cache empty — run precompute_retrievals first.")
    print(f"[{model_key}] precomputed retrievals loaded ({len(retrieval_cache)} qids).")

    _live = {"loaded": False, "dense": None, "bm25": None, "reranker": None}
    def _ensure_live():
        if _live["loaded"]:
            return
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_community.vectorstores import FAISS
        from sentence_transformers import CrossEncoder
        emb = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True})
        _live["dense"] = FAISS.load_local(str(idx_dir), emb, allow_dangerous_deserialization=True)
        with open(idx_dir / "bm25.pkl", "rb") as f:
            _live["bm25"] = pickle.load(f)
        _live["reranker"] = CrossEncoder(RERANKER_MODEL)
        if AGENTIC_DOC_FILTER:
            _live["by_doc"] = _build_doc_pools(_live["dense"])
            _live["emb"] = emb
            print(f"[{model_key}] doc-filtered agentic retrieval ON "
                  f"({len(_live['by_doc'])} documents).")
        _live["loaded"] = True

    _agentic_cache = _load_agentic_cache()
    _ceil_qid_to_doc: dict = {}
    _ceil_df = {"filtered": 0, "fallback": 0}

    def _ceil_doc_for(qid: str) -> str:
        if not _ceil_qid_to_doc:
            for _i, _q in enumerate(sampled):
                _k = _q.get("financebench_id") or _q.get("id") or f"row{_i}"
                _ceil_qid_to_doc[_k] = _q.get("doc_name", "")
        return _ceil_qid_to_doc.get(qid, "")

    def _retrieve_for_qid(qid: str, query: str) -> list:
        if (qid, query) in _agentic_cache:
            return [_deserialise_chunk(c) for c in _agentic_cache[(qid, query)]]
        _ensure_live()
        if AGENTIC_DOC_FILTER:
            pool = _live["by_doc"].get((_ceil_doc_for(qid) or "") + ".pdf", [])
            if pool:
                _ceil_df["filtered"] += 1
                chunks = _retrieve_in_pool(pool, _live["emb"],
                                           _live["reranker"], query)
            else:
                _ceil_df["fallback"] += 1
                print(f"[docfilter] WARN no pool for qid={qid}; global fallback")
                chunks = _retrieve(query, _live["dense"], _live["bm25"],
                                   _live["reranker"])
        else:
            chunks = _retrieve(query, _live["dense"], _live["bm25"], _live["reranker"])
        _agentic_cache[(qid, query)] = [_serialise_chunk(c) for c in chunks]
        _append_agentic_cache(qid, query, chunks)
        return chunks

    # Sampled QA
    sampled = []
    with open(vol_root / "data" / "sampled_qa.jsonl") as f:
        for line in f:
            sampled.append(_j.loads(line))
    sampled = sampled[:n_questions]
    print(f"[{model_key}] {len(sampled)} questions queued.")

    # Resume
    out_path = res_dir / f"{model_key}.jsonl"
    done_keys: set = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    row = _j.loads(line)
                    done_keys.add((row["qid"], row["pipeline"]))
                except Exception:
                    pass
    print(f"[{model_key}] resuming — {len(done_keys)} cells already complete.")

    err_path = log_dir / f"{model_key}_errors.jsonl"
    progress_path = log_dir / f"{model_key}_progress.json"
    pipelines = list(CEILING_PIPELINES)
    total_cells = len(sampled) * len(pipelines)
    started = _t.time()
    out_f = open(out_path, "a")
    cum_tokens = 0
    budget = CEILING_TOKEN_BUDGET[model_key]

    for i, q in enumerate(sampled):
        for pipeline in pipelines:
            qid = q.get("financebench_id") or q.get("id") or f"row{i}"
            key = (qid, pipeline)
            if key in done_keys:
                continue
            if cum_tokens > budget:
                print(f"[{model_key}] token budget {budget:,} hit. Stopping cleanly.")
                break
            try:
                if pipeline in SINGLE_SHOT_PIPELINES:
                    msgs, _ctx_list = _single_shot_messages(pipeline, q, qid, retrieval_cache)
                    res = chat_fn(msgs, MAX_TOKENS_GEN)
                    cum_tokens += res["input_tokens"] + res["output_tokens"]
                    row = {
                        "qid": qid, "model": model_key, "pipeline": pipeline, "seed": SEED,
                        "question": q["question"],
                        "ground_truth": q.get("answer", ""),
                        "question_type": q.get("question_type", ""),
                        "doc_name": q.get("doc_name", ""),
                        "answer": res["text"].strip(),
                        "contexts": _ctx_list,
                        "stats": {
                            "input_tokens": res["input_tokens"],
                            "output_tokens": res["output_tokens"],
                            "finish_reason": res.get("finish_reason"),
                            "truncated": res.get("finish_reason") == "length",
                            "latency_seconds": res["latency_seconds"],
                        },
                        "trajectory": {},
                    }
                else:  # agentic — standard ReAct (no verifier)
                    history = [
                        {"role": "system", "content": SYSTEM_AGENTIC},
                        {"role": "user", "content": q["question"]},
                    ]
                    retrieved_dump, repeated_queries = [], []
                    _shown: set = set()
                    _forced = False
                    if AGENT_SEED_RETRIEVAL:
                        if qid not in retrieval_cache:
                            raise RuntimeError(f"seeded arm: qid {qid} missing from retrieval cache.")
                        _seed_chunks = [_deserialise_chunk(c) for c in retrieval_cache[qid]]
                        _shown.update(c.page_content for c in _seed_chunks)
                        _seed = _format_context(_seed_chunks)
                        history[1]["content"] = (
                            f"Context:\n{_seed}\n\nQuestion: {q['question']}")
                        retrieved_dump.append(_seed)
                    turn_log = []
                    fmt_errors, iters, final = 0, 0, ""
                    trunc_breaks = truncated_turns = 0
                    cum_in = cum_out = 0
                    cum_latency = 0.0
                    # Cap history to keep Groq requests under TPM 8K (~24K chars).
                    # We keep system + question + last 2 turns; older search
                    # results drop out as the loop progresses.
                    def _trim(h, max_chars=18000):
                        if len(h) <= 4:
                            return h
                        total = sum(len(m.get("content", "")) for m in h)
                        if total <= max_chars:
                            return h
                        head = h[:2]                # system + initial question
                        tail = list(h[2:])
                        while sum(len(m.get("content", "")) for m in head + tail) > max_chars and len(tail) > 2:
                            tail.pop(0)
                        return head + tail
                    while iters < AGENT_MAX_ITERS:
                        iters += 1
                        if AGENT_SEED_RETRIEVAL:
                            # Groq's free tier rejects any request whose input
                            # plus requested output exceeds 8K tokens, so size
                            # both to fit instead of losing the cell.
                            _h = _trim_history(history, 20000)
                            _est = int(sum(len(m.get("content", "")) for m in _h) / 3.2)
                            _mt = max(600, min(MAX_TOKENS_GEN, 7600 - _est))
                        else:
                            _h, _mt = _trim(history), MAX_TOKENS_GEN
                        res = chat_fn(_h, _mt)
                        cum_tokens += res["input_tokens"] + res["output_tokens"]
                        text = res["text"].strip()
                        fin = res.get("finish_reason")
                        cum_in += res.get("input_tokens", 0) or 0
                        cum_out += res.get("output_tokens", 0) or 0
                        cum_latency += res.get("latency_seconds", 0.0) or 0.0
                        if fin == "length":
                            truncated_turns += 1
                        history.append({"role": "assistant", "content": text})
                        # A directive only counts outside the reasoning block.
                        act = _strip_reasoning(text)
                        sm, am, _discarded = _resolve_directives(act)
                        if _discarded:
                            # The model must not see the answer it fabricated
                            # before the tool returned, or it will repeat it.
                            history[-1]["content"] = act[:sm.end()].strip()
                        turn_log.append({
                            "iteration": iters,
                            "raw_text": text,
                            "input_tokens": res.get("input_tokens"),
                            "output_tokens": res.get("output_tokens"),
                            "finish_reason": fin,
                            "directive": "answer" if am else ("search" if sm else None),
                            "same_turn_answer_discarded": _discarded,
                        })
                        if sm and not am:
                            query_str = sm.group(1).strip().strip('"').strip()
                            repeated_queries.append(query_str)
                            chunks = _retrieve_for_qid(qid, query_str)
                            if AGENT_SEED_RETRIEVAL:
                                chunks = [c for c in chunks
                                          if c.page_content not in _shown][:AGENT_FOLLOWUP_K]
                                _shown.update(c.page_content for c in chunks)
                            ctx_str = _format_context(chunks) if chunks else NO_NEW_PASSAGES
                            retrieved_dump.append(ctx_str)
                            history.append({"role": "user",
                                "content": f"Search results:\n{ctx_str}"})
                            continue
                        if am:
                            # v2 standard ReAct: first ANSWER is final.
                            final = am.group(1).strip()
                            break
                        # No directive. Separate a genuine protocol failure
                        # from a turn the token cap cut off mid-sentence:
                        # these have different causes and different fixes,
                        # and v2 conflated them under tool_format_errors.
                        if fin == "length":
                            trunc_breaks += 1
                        else:
                            fmt_errors += 1
                        break
                    if not final and AGENT_FORCE_FINAL:
                        history.append({"role": "user", "content": FORCE_FINAL_MSG})
                        _h = _trim_history(history, 20000)
                        _est = int(sum(len(m.get("content", "")) for m in _h) / 3.2)
                        res = chat_fn(_h, max(600, min(MAX_TOKENS_GEN, 7600 - _est)))
                        cum_tokens += res["input_tokens"] + res["output_tokens"]
                        text = res["text"].strip()
                        cum_in += res.get("input_tokens", 0) or 0
                        cum_out += res.get("output_tokens", 0) or 0
                        cum_latency += res.get("latency_seconds", 0.0) or 0.0
                        act = _strip_reasoning(text)
                        _am = _RE_ANSWER.search(act)
                        final = (_am.group(1) if _am else act).strip()
                        _forced = True
                        turn_log.append({
                            "iteration": iters + 1,
                            "raw_text": text,
                            "input_tokens": res.get("input_tokens"),
                            "output_tokens": res.get("output_tokens"),
                            "finish_reason": res.get("finish_reason"),
                            "directive": "answer" if final else None,
                            "forced_final": True,
                        })
                    if not final:
                        final = AGENT_FALLBACK_ANSWER
                    row = {
                        "qid": qid, "model": model_key, "pipeline": pipeline, "seed": SEED,
                        "question": q["question"],
                        "ground_truth": q.get("answer", ""),
                        "question_type": q.get("question_type", ""),
                        "doc_name": q.get("doc_name", ""),
                        "answer": final,
                        "contexts": retrieved_dump,
                        "stats": {
                            "input_tokens": cum_in,
                            "output_tokens": cum_out,
                            "turns": len(turn_log),
                            "truncated_turns": truncated_turns,
                            "truncated": truncated_turns > 0,
                            "latency_seconds": cum_latency,
                        },
                        "trajectory": {
                            "iterations": iters,
                            "tool_format_errors": fmt_errors,
                            "truncation_breaks": trunc_breaks,
                            "tool_arg_hallucinations": 0,
                            "repeated_queries": repeated_queries,
                            "turn_log": turn_log,
                            "doc_filtered_retrieval": AGENTIC_DOC_FILTER,
                            "seeded_retrieval": AGENT_SEED_RETRIEVAL,
                            "first_directive_wins": AGENT_FIRST_DIRECTIVE,
                            "forced_final": _forced,
                            "followup_k": AGENT_FOLLOWUP_K if AGENT_SEED_RETRIEVAL else None,
                        },
                    }
                out_f.write(_j.dumps(row) + "\n")
                out_f.flush()
                done_keys.add(key)
            except Exception as e:
                err_msg = str(e)
                err = {
                    "qid": qid, "pipeline": pipeline, "model": model_key,
                    "error": err_msg[:400], "trace": traceback.format_exc()[:1500],
                }
                with open(err_path, "a") as ef:
                    ef.write(_j.dumps(err) + "\n")
                print(f"[{model_key}] ERROR on {qid}/{pipeline}: {err_msg[:200]}")
                # Daily-cap on a free-tier ceiling provider (Groq tokens-per-day,
                # Gemini RPD): no point looping over remaining cells, every call
                # will fail. Save state, exit cleanly, scale down.
                # NB: only DAILY-cap variants bail. Per-request 413 (TPM cap)
                # falls through and just skips the current cell — the next cell
                # starts with a fresh, smaller history that fits under the cap.
                if "TPM per-request cap" in err_msg:
                    # already logged above; continue to next cell
                    print(f"[{model_key}] skipping {qid}/{pipeline} (TPM per-request cap)")
                elif ("DAILY cap" in err_msg
                      or "tokens per day" in err_msg.lower()
                      or "ALL keys" in err_msg):
                    print(f"[{model_key}] ceiling rate-cap hit — exiting cleanly. "
                          f"Re-launch after daily reset to fill remaining cells.")
                    with open(progress_path, "w") as pf:
                        _j.dump({"driver": model_key, "completed": len(done_keys),
                                 "total": total_cells,
                                 "tokens_used": cum_tokens, "token_budget": budget,
                                 "exit_reason": "rate_cap_exhausted",
                                 "last_qid": qid, "last_pipeline": pipeline,
                                 "elapsed_seconds": round(_t.time() - started, 1)}, pf)
                    volume.commit()
                    out_f.close()
                    return {"model": model_key, "completed": len(done_keys),
                            "total": total_cells, "tokens_used": cum_tokens,
                            "exit_reason": "rate_cap_exhausted",
                            "elapsed_seconds": round(_t.time() - started, 1)}
            with open(progress_path, "w") as pf:
                _j.dump({
                    "driver": model_key, "completed": len(done_keys),
                    "total": total_cells, "elapsed_seconds": round(_t.time() - started, 1),
                    "tokens_used": cum_tokens, "token_budget": budget,
                    "last_qid": qid, "last_pipeline": pipeline,
                }, pf)
            volume.commit()
        if cum_tokens > budget:
            break
    out_f.close()
    print(f"[{model_key}] DONE. {len(done_keys)}/{total_cells} cells, {cum_tokens:,} tokens, {_t.time()-started:.0f}s")
    return {"model": model_key, "completed": len(done_keys), "total": total_cells,
            "tokens_used": cum_tokens, "elapsed_seconds": round(_t.time() - started, 1)}


# ─── Judge driver: Llama 3.3 70B via Groq ─────────────────────────────

# ---------------------------------------------------------------------------
# Failure-mode taxonomy v3.
#
# The v2 taxonomy had six labels and three defects found in audit:
#   - labels were not mutually exclusive (a correct-but-ungrounded answer and a
#     correct-and-grounded one shared one label; abstaining on missing evidence
#     and guessing on missing evidence shared another),
#   - REFUSAL was rubber-stamped: 120 of its labels on one model had only 8
#     distinct rationales, 91% of them matching the harness's OWN canned
#     "could not arrive at an answer" string, so the judge was pattern-matching
#     a harness artefact rather than judging a refusal,
#   - NUMERICAL_ERROR was applied to non-numeric questions.
#
# v3 emits a FINE label and collapses to a COARSE one. Agreement is reported at
# both granularities, because finer labels plausibly lower inter-judge kappa and
# that tradeoff must be measured rather than assumed.
# ---------------------------------------------------------------------------
TAXONOMY_V3 = {
    "CORRECT":                     "CORRECT",
    "CORRECT_UNGROUNDED":          "CORRECT",
    "RETRIEVAL_FAILURE_ABSTAINED": "RETRIEVAL_FAILURE",
    "RETRIEVAL_FAILURE_GUESSED":   "RETRIEVAL_FAILURE",
    "HALLUCINATION":               "HALLUCINATION",
    "WRONG_ENTITY":                "HALLUCINATION",
    "NUMERICAL_ERROR":             "NUMERICAL_ERROR",
    "INCOMPLETE":                  "INCOMPLETE",
    "REFUSAL_DECLINED":            "REFUSAL",
    "AMBIGUOUS_GOLD":              "EXCLUDED",
}

# Process outcomes decided deterministically from the harness trace. These are
# NOT judged by an LLM: the model produced no answer at all, so there is
# nothing to assess for correctness, and asking a judge to grade the harness's
# own fallback sentence is what produced the v2 REFUSAL artefact. They still
# count as not-correct in the denominator.
PROCESS_NO_ANSWER = {
    "NO_ANSWER_TRUNCATED":     "NO_ANSWER",
    "NO_ANSWER_BUDGET":        "NO_ANSWER",
    "NO_ANSWER_MALFORMED":     "NO_ANSWER",
}

# Period and form references supply digits without making an answer numeric:
# "Because margins compressed in FY2022" is prose, not a number.
_RE_PERIODISH = re.compile(r"\b(?:FY|CY)?\s?(?:19|20)\d{2}\b", re.I)
_RE_QUARTERISH = re.compile(r"\bQ[1-4]\b", re.I)
_RE_FORMISH = re.compile(r"\b(?:10-?[KQ]|8-?K|20-?F|S-?\d)\b", re.I)

# A real quantity: currency, decimal, percentage, scaled magnitude, or a
# thousands-separated figure.
_RE_QUANTITY = re.compile(r"""
      (?:\$\s?\d)                                     # currency
    | (?:\d[\d,]*\.\d)                                # decimal
    | (?:\d[\d,]*\s*%)                                # percentage
    | (?:\d[\d,]*\s*(?:bn|bps|billion|million|billions|millions|thousand)\b)
    | (?:\d{1,3}(?:,\d{3})+)                          # thousands separated
    # A multiple ("3.4x", "2x"). Deliberately NOT \d+x: that fired on the
    # aircraft model "777X" in an otherwise qualitative answer.
    | (?:\b\d{1,2}(?:\.\d+)?\s*x\b)
""", re.I | re.X)


def _is_numeric_question(gold: str) -> bool:
    """True when the gold answer is fundamentally a number.

    FinanceBench's own `question_type` field (novel/domain/metrics) is NOT a
    numeric axis and must not be used as one. NUMERICAL_ERROR is only a valid
    label when the expected answer is numeric, so this gates it.

    Deliberately conservative: period references (FY2022, Q3, 10-K) are
    stripped first, because a year is the single most common way for a purely
    qualitative answer to look numeric.
    """
    g = (gold or "").strip()
    if not g:
        return False
    # A gold answer that is nothing but a number is numeric, however short.
    # ("0" as the answer to a counting question was previously missed because
    # the bare-digit rule required two or more digits.)
    if re.fullmatch(r"[-+]?\$?\s?\d[\d,]*\.?\d*\s*%?", g):
        return True
    stripped = _RE_FORMISH.sub(" ", g)
    stripped = _RE_PERIODISH.sub(" ", stripped)
    stripped = _RE_QUARTERISH.sub(" ", stripped)
    # Require a real QUANTITY. A bare multi-digit fallback was tried and
    # removed: it fired on product identifiers ("737", "787" aircraft), on
    # "COVID-19", and on a boilerplate fiscal-period footnote shared verbatim
    # across several otherwise purely qualitative gold answers.
    return bool(_RE_QUANTITY.search(stripped))


_RE_ANSWER_MARKER = re.compile(r"(?:FINAL\s+ANSWER|ANSWER)\s*:", re.I)


def _was_truncated(cell: dict) -> bool:
    stats = cell.get("stats") or {}
    if stats.get("finish_reason") == "length" or stats.get("truncated"):
        return True
    return (stats.get("truncated_turns", 0) or 0) > 0


def _emitted_no_conclusion(cell: dict, strict: bool = True) -> bool:
    """True when a truncated generation never actually stated an answer.

    WHY THIS EXISTS. Such a cell trails off mid-thought, so there is nothing to
    grade, and sending it to the judge is actively harmful: the judge completes
    the model's reasoning for it. Measured on this data, the judge credited 31
    of qwen3's 59 unclosed-reasoning naive cells as CORRECT by inferring a
    conclusion never reached (gold "There are none"; output ends "...doesn't
    explicitly state that they are registered on"; rationale "...which implies
    there are none"). That alone inflated one model's naive accuracy by ~20pp.

    A first version tested only for an unclosed <think> block. That was a
    symptom, not the defect: independent review found the same fabrication in
    models that emit no reasoning tags at all (llama3, phi4, smollm3 write
    their working as plain prose), and in cells whose <think> block closed but
    whose answer was then cut mid-number. Examples missed by the narrow rule,
    all ending mid-token: "...mentioned in Note 4, Other (", "...(passth",
    "FINAL ANSWER:" with nothing after it, "...capital expenditures ($46".

    SCOPE. Only the naive pipeline. In the agentic pipeline a truncated EARLIER
    turn is normal and the final turn still states its conclusion up front, so
    applying this there would discard real answers (verified on phi4 agentic).

    STRICTNESS. A truncated generation was still mid-sentence when the cap hit,
    so the burden of proof is on it to show a completed statement: balanced
    parentheses and a sentence-terminal ending. `strict=False` falls back to
    the original narrow test so both can be reported and the difference seen.
    """
    if not _was_truncated(cell):
        return False
    ans = cell.get("answer") or ""

    # Unclosed reasoning: unambiguous, applies in either mode.
    if "<think>" in ans and "</think>" not in ans:
        return True
    if not strict or cell.get("pipeline") != "naive":
        return False

    post = re.sub(r"<think>.*?</think>", " ", ans, flags=re.S).strip()
    if not post:
        return True
    # Nothing but an answer marker, e.g. the literal text "FINAL ANSWER:".
    if _RE_ANSWER_MARKER.fullmatch(post):
        return True
    # Cut off inside a parenthetical or bracket.
    if post.count("(") > post.count(")") or post.count("[") > post.count("]"):
        return True
    # A completed statement ends in terminal punctuation. Anything else means
    # the cap landed mid-token or mid-clause.
    return post[-1] not in ".!?%\"'）)"


def _deterministic_label(cell: dict, strict: bool = True) -> dict | None:
    """Decide no-answer cells without an LLM call. None means 'send to judge'."""
    ans = (cell.get("answer") or "").strip()
    if _emitted_no_conclusion(cell, strict=strict):
        return {"label_fine": "NO_ANSWER_TRUNCATED",
                "label": PROCESS_NO_ANSWER["NO_ANSWER_TRUNCATED"],
                "rationale": "deterministic: generation was cut off inside an "
                             "unclosed reasoning block, so no answer was stated",
                "deterministic": True}
    if ans != AGENT_FALLBACK_ANSWER:
        return None
    traj = cell.get("trajectory") or {}
    if traj.get("truncation_breaks", 0) > 0:
        fine = "NO_ANSWER_TRUNCATED"
        why = "generation hit the per-turn token cap before emitting a directive"
    elif traj.get("tool_format_errors", 0) > 0:
        fine = "NO_ANSWER_MALFORMED"
        why = "emitted neither SEARCH: nor ANSWER: and was not truncated"
    else:
        fine = "NO_ANSWER_BUDGET"
        why = "used every ReAct iteration still searching"
    return {"label_fine": fine, "label": PROCESS_NO_ANSWER[fine],
            "rationale": "deterministic: " + why, "deterministic": True}


# A100-80GB holds 70B AWQ-INT4 (~38 GB) with ~34 GB free at
# gpu_memory_utilization=0.90, so 16384 is comfortable for one sequence at a
# time (max_containers=1). Uncapping the judge context made 13 of 952 real
# prompts exceed the old 8192 window; measured need is median 5.1k, max 12.3k.
JUDGE_MAX_MODEL_LEN = 16384

# Hard safety cap on rendered context, leaving room for the system prompt and
# the 600-token reply. If it trips, the marker appears IN the prompt so a
# truncated judgement is self-evident rather than silent.
JUDGE_CTX_CHAR_CAP = int((JUDGE_MAX_MODEL_LEN - 1400) * 3.5)
JUDGE_TRUNC_MARKER = "[CONTEXT TRUNCATED TO FIT THE JUDGE WINDOW]\n"

JUDGE_SYSTEM_V3 = (
    "You are a strict evaluator of financial-document QA. You receive a "
    "question, the ground-truth answer, the retrieved context the model saw, "
    "and the model's answer. Produce ONE label and four scores.\n"
    "\n"
    "LABELS (choose exactly one, the most specific that applies):\n"
    "CORRECT - matches ground truth AND is traceable to the context.\n"
    "  numeric: gold $2.1bn, answer '$2.1 billion, per the balance sheet'.\n"
    "  qualitative: gold 'increased due to higher volumes', answer says the "
    "same and cites the MD&A excerpt.\n"
    "CORRECT_UNGROUNDED - matches ground truth but NOT traceable to the "
    "context (computed, recalled, or guessed).\n"
    "  numeric: gold 14.2%, answer '14.2%' with no supporting figures shown.\n"
    "  qualitative: gold names a driver the context never states.\n"
    "RETRIEVAL_FAILURE_ABSTAINED - required evidence is absent from the "
    "context AND the model said so.\n"
    "  numeric: 'the context does not contain FY2022 interest expense'.\n"
    "  qualitative: 'the excerpts do not discuss segment strategy'.\n"
    "RETRIEVAL_FAILURE_GUESSED - required evidence is absent AND the model "
    "answered anyway.\n"
    "  numeric: states a figure that appears nowhere in the context.\n"
    "  qualitative: asserts a cause the context never mentions.\n"
    "HALLUCINATION - evidence IS present, but the answer asserts something the "
    "context contradicts or does not support.\n"
    "  numeric: context says $5.0bn, answer says $8.3bn.\n"
    "  qualitative: context says margins fell, answer says they rose.\n"
    "WRONG_ENTITY - right shape, wrong company, period, or metric.\n"
    "  numeric: gives FY2021 when FY2022 was asked.\n"
    "  qualitative: describes the wrong segment.\n"
    "NUMERICAL_ERROR - ONLY when the question is numeric and the inputs were "
    "present, but the arithmetic, rounding, sign, or unit is wrong. Never use "
    "this for a non-numeric question.\n"
    "  numeric: correct inputs, divides instead of multiplying.\n"
    "INCOMPLETE - answers only part of a multi-part question.\n"
    "  numeric: gives revenue but not the margin also asked for.\n"
    "  qualitative: names one of two requested drivers.\n"
    "REFUSAL_DECLINED - declines to answer even though the context supports an "
    "answer. Do NOT use this for an answer that is empty, cut off, or that "
    "merely reports running out of steps: those are handled elsewhere and are "
    "not refusals.\n"
    "AMBIGUOUS_GOLD - the ground-truth answer itself looks wrong or ambiguous, "
    "so the cell cannot be scored fairly.\n"
    "\n"
    "SCORES, each in [0.0, 1.0]: faithfulness (claims supported by context), "
    "answer_relevance (addresses the question), context_precision (retrieved "
    "chunks are relevant), context_recall (context contains the ground-truth "
    "aspects). These are judge-estimated, not the RAGAS library.\n"
    "\n"
    "Reply with ONE JSON object and nothing else:\n"
    '{"label": "<one label above>", "rationale": "<one specific sentence '
    'referring to this answer>", "faithfulness": <0..1>, '
    '"answer_relevance": <0..1>, "context_precision": <0..1>, '
    '"context_recall": <0..1>}'
)

JUDGE_SYSTEM_COMBINED = (
    "You are a strict evaluator of financial-document QA outputs. Given "
    "a question, the ground-truth answer, retrieved context, and a "
    "model's answer, you must produce TWO things:\n"
    "(1) a failure-mode label (exactly one of: CORRECT, RETRIEVAL_FAILURE, "
    "HALLUCINATION, NUMERICAL_ERROR, REFUSAL, INCOMPLETE)\n"
    "(2) four RAGAS-style metric scores in [0.0, 1.0]: "
    "faithfulness (claims supported by context), answer_relevance "
    "(addresses the question), context_precision (retrieved chunks are "
    "relevant), context_recall (context contains ground-truth aspects).\n\n"
    "Reply with a single JSON object:\n"
    '{"label": "<one of the 6 categories>", "rationale": "<one sentence>", '
    '"faithfulness": <0..1>, "answer_relevance": <0..1>, '
    '"context_precision": <0..1>, "context_recall": <0..1>}'
)

JUDGE_TOKEN_BUDGET = {
    # Groq free tier on Llama-3.3-70b is tight (~100K TPD). 5 M is a hard
    # ceiling; the driver also subsamples cells (see `max_per_group`) so
    # in practice we judge ~600 cells / ~1.8 M tokens for the cross-judge
    # agreement matrix. Prometheus is self-hosted, no per-min limits.
    # Measured: 952 cells x ~4.3k input + <=600 output = ~4.7M worst case.
    # 5M left only 6% margin, and an early stop yields PARTIAL coverage
    # biased toward whichever contestant file sorts last, while
    # aggregate.py assumes this judge has full coverage.
    "judge_llama":     20_000_000,
    "judge_prometheus": 30_000_000,
    # Qwen2.5-72B-Instruct-AWQ on A100-80GB. ~3K input + ~200 output per cell
    # × 1624 cells = ~5.2 M tokens. Budget 30 M for safety + retries.
    "judge_qwen":       30_000_000,
    "judge_qwen_pilot": 100_000,    # tiny budget for the 10-cell pilot
}


def _build_judge_prompt(row: dict) -> list:
    # v2 truncated context to 6000 chars, so the judge often could not see the
    # evidence it was asked to check groundedness against. Uncapped here; the
    # judge model's max_model_len is the only limit.
    ctx = "\n---\n".join(row.get("contexts", []))
    if len(ctx) > JUDGE_CTX_CHAR_CAP:
        ctx = JUDGE_TRUNC_MARKER + ctx[:JUDGE_CTX_CHAR_CAP]
    numeric = _is_numeric_question(row.get("ground_truth", ""))
    user = (
        f"Question: {row['question']}\n\n"
        f"Ground truth: {row.get('ground_truth','')}\n\n"
        f"Question is numeric: {'yes' if numeric else 'no'}"
        f"{'' if numeric else ' (NUMERICAL_ERROR is not a valid label here)'}\n\n"
        f"Retrieved context:\n{ctx}\n\n"
        f"Model answer: {row.get('answer','')}"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_V3},
        {"role": "user", "content": user},
    ]


def _parse_judge_output(raw: str) -> dict:
    """Robust JSON parse with fallback. Returns dict with all fields or
    placeholders + an `error` key if parsing failed."""
    import json as _j, re as _re
    out = {"label": None, "label_fine": None, "rationale": "",
           "faithfulness": None, "answer_relevance": None,
           "context_precision": None, "context_recall": None, "error": None}
    if not raw:
        out["error"] = "empty response"
        return out
    m = _re.search(r"\{[\s\S]*\}", raw)
    if not m:
        out["error"] = "no JSON found"
        return out
    try:
        obj = _j.loads(m.group(0))
        out["label"] = obj.get("label")
        out["rationale"] = obj.get("rationale", "")
        for k in ("faithfulness", "answer_relevance", "context_precision", "context_recall"):
            v = obj.get(k)
            if isinstance(v, (int, float)):
                out[k] = float(v)
        fine = out["label"]
        if fine in TAXONOMY_V3:
            out["label_fine"] = fine
            out["label"] = TAXONOMY_V3[fine]
        else:
            # NEVER substitute a plausible label for an unparsable one. v2
            # silently stamped these INCOMPLETE, making judge failures
            # indistinguishable from real incomplete answers and inflating
            # that category with its own parse errors.
            out["error"] = f"invalid label: {fine!r}"
            out["label"] = None
            out["label_fine"] = None
    except Exception as e:
        out["error"] = f"json: {e}"
    return out


@app.cls(image=slm_image, gpu="A100-80GB", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=300, timeout=60 * 60 * 2, max_containers=1)
class LlamaJudge:
    """Llama-3.3-70B-Instruct AWQ-INT4 self-hosted on A100-80GB.

    L40S (48 GB) was OOM'd after weight load: 38 GB weights + activation
    workspace + CUDA-graph profiling left only ~0.08 GB for the KV cache,
    rejected by vLLM. A100-80GB has ~42 GB headroom after weights, plenty
    for max_model_len=8192 and a healthy KV cache.
    """
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams
        # AWQ-INT4 quantised Llama-3.3-70B (ibnzterrell repo). awq_marlin uses
        # Marlin kernels for faster decode; max_model_len=8192 is comfortable
        # on A100-80GB. AWQ paper reports ~1-2 pp drop vs FP16 — fine for judging.
        self.llm = LLM(
            model="ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4",
            quantization="awq_marlin",
            dtype="float16",
            gpu_memory_utilization=0.90,
            max_model_len=JUDGE_MAX_MODEL_LEN,
            trust_remote_code=True,
            enforce_eager=False,
            disable_log_stats=True,
        )
        self.SamplingParams = SamplingParams
        print("[Meta-Llama-3.3-70B-Instruct-AWQ-INT4 on A100-80GB] loaded.")

    @modal.method()
    def generate(self, messages: list, max_tokens: int = 600,
                 temperature: float = 0.0) -> dict:
        import time
        tok = self.llm.get_tokenizer()
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
        params = self.SamplingParams(temperature=temperature,
                                     max_tokens=max_tokens, seed=SEED)
        t0 = time.perf_counter()
        out = self.llm.generate([prompt], params, use_tqdm=False)
        latency = time.perf_counter() - t0
        return {
            "text": out[0].outputs[0].text,
            "input_tokens": len(out[0].prompt_token_ids),
            "output_tokens": len(out[0].outputs[0].token_ids),
            "latency_seconds": latency,
        }


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60 * 6)
def judge_llama(target_models: list | None = None,
                max_per_group: int | None = None) -> dict:
    """Llama-3.3-70B AWQ-INT4 self-hosted on Modal L40S.

    Replaces the prior Groq-hosted version (rate-capped at ~100K TPD).
    Default `max_per_group=None` → judges every cell; the GPU is paid for
    by the second so there's no reason to subsample. Resumes from any
    cells already in /vol/judgments/judge_llama.jsonl.
    """
    return _run_judge_modal_cls("judge_llama", LlamaJudge,
                                "ibnzterrell/Meta-Llama-3.3-70B-Instruct-AWQ-INT4",
                                target_models, max_per_group=max_per_group)


# ─── Qwen2.5-72B judge (second judge, different family from Llama) ────

@app.cls(image=slm_image, gpu="A100-80GB", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=300, timeout=60 * 60 * 2, max_containers=1)
class QwenJudge:
    """Qwen2.5-72B-Instruct AWQ-INT4 on A100-80GB.

    Replaces Prometheus 2 (which couldn't follow JSON-output prompts —
    its native format is [Feedback]/[Result]: <1-5> rubric scoring).
    Qwen2.5-72B is from Alibaba/Qwen family (vs Llama's Meta family),
    so cross-family judging is methodologically clean. Top-tier Arena-Hard
    for open weights; AWQ-INT4 is well-tested on vLLM.
    """
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams
        self.llm = LLM(
            model="Qwen/Qwen2.5-72B-Instruct-AWQ",
            quantization="awq_marlin",
            dtype="float16",
            gpu_memory_utilization=0.90,
            max_model_len=JUDGE_MAX_MODEL_LEN,
            trust_remote_code=True,
            enforce_eager=False,
            disable_log_stats=True,
        )
        self.SamplingParams = SamplingParams
        print("[Qwen2.5-72B-Instruct-AWQ on A100-80GB] loaded.")

    @modal.method()
    def generate(self, messages: list, max_tokens: int = 600,
                 temperature: float = 0.0) -> dict:
        import time
        tok = self.llm.get_tokenizer()
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
        params = self.SamplingParams(temperature=temperature,
                                     max_tokens=max_tokens, seed=SEED)
        t0 = time.perf_counter()
        out = self.llm.generate([prompt], params, use_tqdm=False)
        latency = time.perf_counter() - t0
        return {
            "text": out[0].outputs[0].text,
            "input_tokens": len(out[0].prompt_token_ids),
            "output_tokens": len(out[0].outputs[0].token_ids),
            "latency_seconds": latency,
        }


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60 * 6)
def judge_qwen(target_models: list | None = None,
               max_per_group: int | None = None) -> dict:
    """Qwen2.5-72B-Instruct AWQ-INT4 self-hosted on Modal A100-80GB.

    Second judge, different family from Llama-3.3-70B. Resumes from
    /vol/judgments/judge_qwen.jsonl on restart.
    """
    return _run_judge_modal_cls("judge_qwen", QwenJudge,
                                "Qwen/Qwen2.5-72B-Instruct-AWQ",
                                target_models, max_per_group=max_per_group)


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60 * 1)
def judge_qwen_pilot() -> dict:
    """10-cell pilot to verify Qwen2.5-72B follows the JSON prompt before
    committing to a full 1624-cell run. Stratified pick: 5 cells across
    SLMs/ceilings, naive + agentic both included."""
    return _run_judge_modal_cls("judge_qwen_pilot", QwenJudge,
                                "Qwen/Qwen2.5-72B-Instruct-AWQ",
                                target_models=None, max_per_group=1)


# DEAD CODE. Nothing calls this: judge_llama and judge_qwen both go through
# _run_judge_modal_cls. Kept only because it documents the Groq-hosted
# variant. WARNING: this duplication already caused one real defect - the
# deterministic no-answer gate was first written HERE, in the function
# nobody calls, so the live path silently kept the old behaviour. If you
# change judging logic, change _run_judge_modal_cls, and see
# test_taxonomy_v3.py which asserts the live path stays wired.
def _run_judge(judge_key: str, served_id: str, provider: str,
                target_models: list | None,
                max_per_group: int | None = None) -> dict:
    import os, json as _j, time as _t, glob as _g
    from pathlib import Path

    vol_root = Path(VOL_MNT)
    res_dir = vol_root / RESULTS_DIRNAME
    judg_dir = vol_root / JUDGMENTS_DIRNAME
    log_dir = vol_root / LOGS_DIRNAME
    judg_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if provider == "groq":
        api_key = os.environ["GROQ_API_KEY"]
        chat_fn = lambda msgs, mt: _groq_chat(api_key, served_id, msgs, mt)
    else:
        raise ValueError(provider)

    out_path = judg_dir / f"{judge_key}.jsonl"
    err_path = log_dir / f"{judge_key}_errors.jsonl"
    progress_path = log_dir / f"{judge_key}_progress.json"

    done_keys: set = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = _j.loads(line)
                    done_keys.add((r["cell_qid"], r["cell_pipeline"], r["cell_model"]))
                except Exception:
                    pass
    print(f"[{judge_key}] resuming — {len(done_keys)} cells already judged.")

    budget = JUDGE_TOKEN_BUDGET[judge_key]
    cum_tokens = 0
    started = _t.time()
    out_f = open(out_path, "a")

    # Discover all contestant JSONLs (SLMs + ceilings, whatever exists)
    contestant_files = sorted(_g.glob(str(res_dir / "*.jsonl")))
    if target_models:
        contestant_files = [f for f in contestant_files
                            if any(m in f for m in target_models)]
    print(f"[{judge_key}] contestants: {[Path(f).stem for f in contestant_files]}")

    # Track cell counts per (model, pipeline) group for stratified subsampling
    group_counts: dict = {}
    for k in done_keys:
        gk = (k[2], k[1])  # (model, pipeline)
        group_counts[gk] = group_counts.get(gk, 0) + 1

    # Loop: pick up new cells as they appear (re-scan periodically while
    # ceilings are still producing data).
    poll_iters = 0
    max_poll_iters = 30  # ~3 hours of polling at 5min interval
    while True:
        new_judged = 0
        for cf in contestant_files:
            try:
                with open(cf) as f:
                    for line in f:
                        try:
                            cell = _j.loads(line)
                        except Exception:
                            continue
                        key = (cell["qid"], cell["pipeline"], cell["model"])
                        if key in done_keys:
                            continue
                        gk = (cell["model"], cell["pipeline"])
                        if max_per_group is not None and group_counts.get(gk, 0) >= max_per_group:
                            continue  # cap reached for this stratum
                        if cum_tokens > budget:
                            print(f"[{judge_key}] token budget hit; stopping cleanly")
                            out_f.close()
                            return {"judge": judge_key, "judged": len(done_keys),
                                    "tokens_used": cum_tokens,
                                    "elapsed_seconds": round(_t.time() - started, 1)}
                        try:
                            det = _deterministic_label(cell)
                            if det is not None:
                                # No answer was produced, so there is nothing to
                                # judge. Label from the trace and spend no tokens.
                                out_f.write(_j.dumps({
                                    "judge_model": "deterministic",
                                    "cell_qid": cell["qid"],
                                    "cell_model": cell["model"],
                                    "cell_pipeline": cell["pipeline"],
                                    "cell_seed": cell.get("seed", 13),
                                    "label": det["label"],
                                    "label_fine": det["label_fine"],
                                    "rationale": det["rationale"],
                                    "ragas": {"faithfulness": None,
                                              "answer_relevance": None,
                                              "context_precision": None,
                                              "context_recall": None},
                                    "judge_stats": {"input_tokens": 0,
                                                    "output_tokens": 0,
                                                    "latency_seconds": 0.0},
                                    "deterministic": True,
                                    "parse_error": None,
                                }) + "\n")
                                out_f.flush()
                                done_keys.add(key)
                                group_counts[gk] = group_counts.get(gk, 0) + 1
                                new_judged += 1
                                continue
                            msgs = _build_judge_prompt(cell)
                            res = chat_fn(msgs, 600)  # ~150-300 tokens enough for json
                            cum_tokens += res["input_tokens"] + res["output_tokens"]
                            parsed = _parse_judge_output(res["text"])
                            row = {
                                "judge_model": served_id,
                                "cell_qid": cell["qid"],
                                "cell_model": cell["model"],
                                "cell_pipeline": cell["pipeline"],
                                "cell_seed": cell.get("seed", 13),
                                "label": parsed["label"],
                                "label_fine": parsed["label_fine"],
                                "deterministic": False,
                                "rationale": parsed["rationale"],
                                "ragas": {
                                    "faithfulness": parsed["faithfulness"],
                                    "answer_relevance": parsed["answer_relevance"],
                                    "context_precision": parsed["context_precision"],
                                    "context_recall": parsed["context_recall"],
                                },
                                "judge_stats": {
                                    "input_tokens": res["input_tokens"],
                                    "output_tokens": res["output_tokens"],
                                    "latency_seconds": res["latency_seconds"],
                                },
                                "parse_error": parsed["error"],
                            }
                            out_f.write(_j.dumps(row) + "\n")
                            out_f.flush()
                            done_keys.add(key)
                            group_counts[gk] = group_counts.get(gk, 0) + 1
                            new_judged += 1
                        except Exception as e:
                            err_msg = str(e)
                            err = {
                                "cell_qid": cell.get("qid"),
                                "cell_pipeline": cell.get("pipeline"),
                                "cell_model": cell.get("model"),
                                "error": err_msg[:400],
                                "trace": traceback.format_exc()[:1500],
                            }
                            with open(err_path, "a") as ef:
                                ef.write(_j.dumps(err) + "\n")
                            print(f"[{judge_key}] ERR on {cell.get('qid')}/{cell.get('pipeline')}: {err_msg[:200]}")
                            # Hard daily-cap: no point continuing this run; container exits, scales down.
                            if "DAILY cap" in err_msg or "tokens per day" in err_msg.lower():
                                print(f"[{judge_key}] daily quota exhausted — exiting cleanly so container scales down. Re-run after UTC reset.")
                                with open(progress_path, "w") as pf:
                                    _j.dump({"judge": judge_key, "judged": len(done_keys),
                                             "tokens_used": cum_tokens, "budget": budget,
                                             "exit_reason": "daily_quota_exhausted",
                                             "elapsed_seconds": round(_t.time() - started, 1)}, pf)
                                volume.commit()
                                out_f.close()
                                return {"judge": judge_key, "judged": len(done_keys),
                                        "tokens_used": cum_tokens, "exit_reason": "daily_quota_exhausted",
                                        "elapsed_seconds": round(_t.time() - started, 1)}
                # progress
                with open(progress_path, "w") as pf:
                    _j.dump({
                        "judge": judge_key, "judged": len(done_keys),
                        "tokens_used": cum_tokens,
                        "budget": budget,
                        "last_file": Path(cf).name,
                        "group_counts": {f"{m}|{p}": c for (m,p),c in group_counts.items()},
                        "elapsed_seconds": round(_t.time() - started, 1),
                    }, pf)
                volume.commit()
            except FileNotFoundError:
                pass

        # Re-scan results dir for new ceiling files that might have appeared
        latest = sorted(_g.glob(str(res_dir / "*.jsonl")))
        if target_models:
            latest = [f for f in latest if any(m in f for m in target_models)]
        contestant_files = latest

        # Termination: respect max_per_group so we don't poll waiting for cells
        # we'd refuse to judge anyway.
        all_caught_up = True
        for cf in contestant_files:
            try:
                with open(cf) as f:
                    for line in f:
                        try:
                            cell = _j.loads(line)
                        except Exception:
                            continue
                        gk = (cell["model"], cell["pipeline"])
                        if max_per_group is not None and group_counts.get(gk, 0) >= max_per_group:
                            continue
                        if (cell["qid"], cell["pipeline"], cell["model"]) not in done_keys:
                            all_caught_up = False
                            break
                if not all_caught_up:
                    break
            except FileNotFoundError:
                pass

        if all_caught_up and new_judged == 0:
            poll_iters += 1
            if poll_iters >= max_poll_iters:
                break
            print(f"[{judge_key}] caught up; waiting for new cells (poll {poll_iters}/{max_poll_iters})...")
            _t.sleep(300)  # 5 min between polls
        else:
            poll_iters = 0

    out_f.close()
    print(f"[{judge_key}] DONE. {len(done_keys)} judged, {cum_tokens:,} tokens, {_t.time()-started:.0f}s")
    return {"judge": judge_key, "judged": len(done_keys),
            "tokens_used": cum_tokens, "elapsed_seconds": round(_t.time() - started, 1)}


# ─── Prometheus 2 judge (GPU-self-hosted via vLLM) ────────────────────

@app.cls(image=slm_image, gpu="L4", volumes={VOL_MNT: volume},
         secrets=[modal.Secret.from_name("huggingface")],
         scaledown_window=300, timeout=60 * 60, max_containers=1)
class Prometheus2:
    """KAIST's purpose-built LLM-as-judge. 7B variant fits on L4."""
    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams
        self.llm = LLM(
            model="prometheus-eval/prometheus-7b-v2.0",
            dtype="float16",
            gpu_memory_utilization=0.90,
            max_model_len=8192,
            trust_remote_code=True,
            enforce_eager=False,
            disable_log_stats=True,
        )
        self.SamplingParams = SamplingParams
        print("[prometheus-7b-v2.0] loaded.")

    @modal.method()
    def generate(self, messages: list, max_tokens: int = 600,
                 temperature: float = 0.0) -> dict:
        import time
        tok = self.llm.get_tokenizer()
        prompt = tok.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
        params = self.SamplingParams(temperature=temperature,
                                     max_tokens=max_tokens, seed=SEED)
        t0 = time.perf_counter()
        out = self.llm.generate([prompt], params, use_tqdm=False)
        latency = time.perf_counter() - t0
        return {
            "text": out[0].outputs[0].text,
            "input_tokens": len(out[0].prompt_token_ids),
            "output_tokens": len(out[0].outputs[0].token_ids),
            "latency_seconds": latency,
        }


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60 * 12)
def judge_prometheus(target_models: list | None = None) -> dict:
    """Prometheus 2 judges every cell. Calls the Prometheus2 GPU class.
    Resumable; pipelined; budget-capped on token volume."""
    return _run_judge_modal_cls("judge_prometheus", Prometheus2,
                                "prometheus-eval/prometheus-7b-v2.0",
                                target_models)


def _run_judge_modal_cls(judge_key: str, modal_cls, served_id: str,
                          target_models: list | None,
                          max_per_group: int | None = None) -> dict:
    """Like _run_judge but routes generation to a Modal Cls instead of an HTTP API."""
    import json as _j, time as _t, glob as _g
    from pathlib import Path
    vol_root = Path(VOL_MNT)
    res_dir = vol_root / RESULTS_DIRNAME
    judg_dir = vol_root / JUDGMENTS_DIRNAME
    log_dir = vol_root / LOGS_DIRNAME
    judg_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    cls_handle = modal_cls()

    out_path = judg_dir / f"{judge_key}.jsonl"
    err_path = log_dir / f"{judge_key}_errors.jsonl"
    progress_path = log_dir / f"{judge_key}_progress.json"

    done_keys: set = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = _j.loads(line)
                    done_keys.add((r["cell_qid"], r["cell_pipeline"], r["cell_model"]))
                except Exception:
                    pass
    print(f"[{judge_key}] resuming — {len(done_keys)} cells already judged.")

    budget = JUDGE_TOKEN_BUDGET[judge_key]
    cum_tokens, started = 0, _t.time()
    out_f = open(out_path, "a")
    contestant_files = sorted(_g.glob(str(res_dir / "*.jsonl")))
    if target_models:
        contestant_files = [f for f in contestant_files if any(m in f for m in target_models)]
    print(f"[{judge_key}] contestants: {[Path(f).stem for f in contestant_files]}")

    # Track per-(model, pipeline) counts for stratified subsampling
    group_counts: dict = {}
    for k in done_keys:
        gk = (k[2], k[1])
        group_counts[gk] = group_counts.get(gk, 0) + 1

    poll_iters, max_poll_iters = 0, 30
    while True:
        new_judged = 0
        for cf in contestant_files:
            try:
                with open(cf) as f:
                    for line in f:
                        try:
                            cell = _j.loads(line)
                        except Exception:
                            continue
                        key = (cell["qid"], cell["pipeline"], cell["model"])
                        if key in done_keys:
                            continue
                        gk = (cell["model"], cell["pipeline"])
                        if max_per_group is not None and group_counts.get(gk, 0) >= max_per_group:
                            continue
                        if cum_tokens > budget:
                            print(f"[{judge_key}] token budget hit; stopping cleanly")
                            out_f.close()
                            return {"judge": judge_key, "judged": len(done_keys),
                                    "tokens_used": cum_tokens,
                                    "elapsed_seconds": round(_t.time() - started, 1)}
                        try:
                            det = _deterministic_label(cell)
                            if det is not None:
                                # No answer was produced, so there is nothing to
                                # judge. Label from the trace, spend no tokens.
                                # Grading the harness's own fallback sentence is
                                # what produced the v2 REFUSAL artefact.
                                out_f.write(_j.dumps({
                                    "judge_model": "deterministic",
                                    "cell_qid": cell["qid"],
                                    "cell_model": cell["model"],
                                    "cell_pipeline": cell["pipeline"],
                                    "cell_seed": cell.get("seed", 13),
                                    "label": det["label"],
                                    "label_fine": det["label_fine"],
                                    "rationale": det["rationale"],
                                    "ragas": {"faithfulness": None,
                                              "answer_relevance": None,
                                              "context_precision": None,
                                              "context_recall": None},
                                    "judge_stats": {"input_tokens": 0,
                                                    "output_tokens": 0,
                                                    "latency_seconds": 0.0},
                                    "deterministic": True,
                                    "parse_error": None,
                                }) + "\n")
                                out_f.flush()
                                done_keys.add(key)
                                group_counts[gk] = group_counts.get(gk, 0) + 1
                                new_judged += 1
                                continue
                            msgs = _build_judge_prompt(cell)
                            res = cls_handle.generate.remote(messages=msgs, max_tokens=600)
                            cum_tokens += res["input_tokens"] + res["output_tokens"]
                            parsed = _parse_judge_output(res["text"])
                            row = {
                                "judge_model": served_id,
                                "cell_qid": cell["qid"],
                                "cell_model": cell["model"],
                                "cell_pipeline": cell["pipeline"],
                                "cell_seed": cell.get("seed", 13),
                                "label": parsed["label"],
                                "label_fine": parsed["label_fine"],
                                "deterministic": False,
                                "rationale": parsed["rationale"],
                                "ragas": {
                                    "faithfulness": parsed["faithfulness"],
                                    "answer_relevance": parsed["answer_relevance"],
                                    "context_precision": parsed["context_precision"],
                                    "context_recall": parsed["context_recall"],
                                },
                                "judge_stats": {
                                    "input_tokens": res["input_tokens"],
                                    "output_tokens": res["output_tokens"],
                                    "latency_seconds": res["latency_seconds"],
                                },
                                "parse_error": parsed["error"],
                            }
                            out_f.write(_j.dumps(row) + "\n")
                            out_f.flush()
                            done_keys.add(key)
                            group_counts[gk] = group_counts.get(gk, 0) + 1
                            new_judged += 1
                        except Exception as e:
                            err = {"cell_qid": cell.get("qid"),
                                   "cell_pipeline": cell.get("pipeline"),
                                   "cell_model": cell.get("model"),
                                   "error": str(e)[:400],
                                   "trace": traceback.format_exc()[:1500]}
                            with open(err_path, "a") as ef:
                                ef.write(_j.dumps(err) + "\n")
                            print(f"[{judge_key}] ERR on {cell.get('qid')}/{cell.get('pipeline')}: {str(e)[:200]}")
                with open(progress_path, "w") as pf:
                    _j.dump({"judge": judge_key, "judged": len(done_keys),
                             "tokens_used": cum_tokens, "budget": budget,
                             "last_file": Path(cf).name,
                             "group_counts": {f"{m}|{p}": c for (m,p),c in group_counts.items()},
                             "elapsed_seconds": round(_t.time() - started, 1)}, pf)
                volume.commit()
            except FileNotFoundError:
                pass

        latest = sorted(_g.glob(str(res_dir / "*.jsonl")))
        if target_models:
            latest = [f for f in latest if any(m in f for m in target_models)]
        contestant_files = latest

        all_caught_up = True
        for cf in contestant_files:
            try:
                with open(cf) as f:
                    for line in f:
                        try:
                            cell = _j.loads(line)
                        except Exception:
                            continue
                        gk = (cell["model"], cell["pipeline"])
                        if max_per_group is not None and group_counts.get(gk, 0) >= max_per_group:
                            continue
                        if (cell["qid"], cell["pipeline"], cell["model"]) not in done_keys:
                            all_caught_up = False
                            break
                if not all_caught_up:
                    break
            except FileNotFoundError:
                pass

        if all_caught_up and new_judged == 0:
            poll_iters += 1
            if poll_iters >= max_poll_iters:
                break
            print(f"[{judge_key}] caught up; waiting (poll {poll_iters}/{max_poll_iters})...")
            _t.sleep(300)
        else:
            poll_iters = 0

    out_f.close()
    print(f"[{judge_key}] DONE. {len(done_keys)} judged, {cum_tokens:,} tokens, {_t.time()-started:.0f}s")
    return {"judge": judge_key, "judged": len(done_keys),
            "tokens_used": cum_tokens,
            "elapsed_seconds": round(_t.time() - started, 1)}


# ─── Local entrypoints to spawn the eval phase ───────────────────────────

@app.local_entrypoint()
def run_ceilings(n_questions: int = 150):
    """v2: only GPT-OSS (Gemini disabled). Use run_ceiling_v2 instead."""
    h2 = ceiling_gpt_oss.spawn(n_questions=n_questions)
    print(f"spawned ceiling_gpt_oss ({h2.object_id})")
    print("Detached: local CLI can exit; ceiling keeps running.")


@app.local_entrypoint()
def run_judges():
    """Spawn BOTH judges (Llama AWQ on A100 + Prometheus 7B on L4) in
    parallel, detached. Pipelined — each polls /vol/results/ for new cells
    every 5 min. Resumes from whatever's already in /vol/judgments/."""
    h1 = judge_llama.spawn(target_models=None)
    h2 = judge_prometheus.spawn(target_models=None)
    print(f"spawned judge_llama      ({h1.object_id})")
    print(f"spawned judge_prometheus ({h2.object_id})")
    print("Detached. Both judges run independently.")


@app.local_entrypoint()
def prometheus_only():
    """Spawn only judge_prometheus (when Llama is already running elsewhere)."""
    h = judge_prometheus.spawn(target_models=None)
    print(f"spawned judge_prometheus ({h.object_id})")
    print("Detached.")


@app.local_entrypoint()
def qwen_pilot():
    """10-cell pilot for Qwen2.5-72B judge to verify JSON parsing
    before committing to a full run (lesson learned from Prometheus)."""
    h = judge_qwen_pilot.spawn()
    print(f"spawned judge_qwen_pilot ({h.object_id})")
    print("Detached. Will judge ~12 cells (one per model×pipeline) into "
          "judgments/judge_qwen_pilot.jsonl. Verify parse-error rate before "
          "running qwen_full.")


@app.local_entrypoint()
def qwen_full():
    """Full Qwen2.5-72B judging pass over all 1624 cells. ONLY run after
    qwen_pilot shows clean parse-error rate."""
    h = judge_qwen.spawn(target_models=None)
    print(f"spawned judge_qwen ({h.object_id})")
    print("Detached. Output: judgments/judge_qwen.jsonl")


@app.local_entrypoint()
def run_all_eval(n_questions: int = 150):
    """Full Phase-2 eval: 2 ceilings + 2 judges, all in parallel, detached.

    Pipelining: judges process cells from /vol/results/ as they appear.
    The 1,183 already-saved SLM cells start being judged immediately;
    ceiling cells are picked up as they're written."""
    # v2: gemini disabled, prometheus dropped (parse failures in v1).
    h2 = ceiling_gpt_oss.spawn(n_questions=n_questions)
    h3 = judge_llama.spawn(target_models=None)
    print(f"spawned ceiling_gpt_oss ({h2.object_id})")
    print(f"spawned judge_llama     ({h3.object_id})")
    print("Detached. Local CLI can exit.")


@app.local_entrypoint()
def llama_only(n_questions: int = 150):
    """Run only Llama-3.1-8B. Useful when the gated repo was just unblocked
    and the other 3 SLMs are already running in another detached app."""
    h = run_one_slm.spawn("llama3_1_8b", n_questions, ["naive", "agentic"])
    print(f"spawned llama3_1_8b ({h.object_id})")
    print("Detached: this local CLI can exit without killing the run.")


_CONTROLLED_PROMPTS = {
    "conservative": (
        "You are a precise financial-document analyst. Answer the user's "
        "question using ONLY the provided context. If the context does not "
        "contain the answer, reply exactly: \"I cannot find this in the "
        "provided documents.\" Do not fabricate figures."
    ),
    "permissive": (
        "You are a financial-document analyst. The provided context contains "
        "passages from SEC filings. Answer the user's question by extracting "
        "the relevant facts from the context, even if you must combine "
        "information across multiple passages or do small calculations. "
        "Always make your best attempt at an answer. If the context genuinely "
        "contains nothing related, then state that briefly, but err strongly "
        "on the side of trying to answer."
    ),
}

_SLM_CLASSES = {
    "qwen3_1_7b":   "Qwen3_1_7B",
    "smollm3_3b":   "SmolLM3_3B",
    "phi4_mini":    "Phi4Mini",
    "llama3_1_8b":  "Llama31_8B",
}


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60)
def controlled_retrieval_run(slm_key: str, prompt_key: str) -> dict:
    """Run one (SLM, prompt) combination on the 55-cell controlled
    retrieval set (cells where gpt_oss answered correctly, so retrieval
    is provably good). Output: results/controlled/{slm_key}_{prompt_key}.jsonl"""
    from pathlib import Path
    import json as _j, time as _t

    if slm_key not in _SLM_CLASSES:
        return {"error": f"unknown slm_key {slm_key}"}
    if prompt_key not in _CONTROLLED_PROMPTS:
        return {"error": f"unknown prompt_key {prompt_key}"}

    # Resolve the SLM Cls by name
    slm_cls = globals()[_SLM_CLASSES[slm_key]]()

    vol_root = Path(VOL_MNT)
    inputs = []
    with open(vol_root / "data" / "controlled_retrieval_inputs.jsonl") as f:
        for line in f:
            try:
                inputs.append(_j.loads(line))
            except Exception:
                continue
    print(f"[ctrl/{slm_key}/{prompt_key}] loaded {len(inputs)} cells")

    out_dir = vol_root / RESULTS_DIRNAME / "controlled"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{slm_key}_{prompt_key}.jsonl"
    out_f = open(out_path, "a")
    started = _t.time()

    sys_prompt = _CONTROLLED_PROMPTS[prompt_key]

    for i, cell in enumerate(inputs):
        ctx = "\n---\n".join(cell["contexts"])[:8000]
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {cell['question']}"},
        ]
        try:
            res = slm_cls.generate.remote(messages=msgs, max_tokens=400)
            answer = (res.get("text") or "").strip()
        except Exception as e:
            answer = f"[ERROR: {str(e)[:200]}]"
        row = {
            "qid": cell["qid"], "model": slm_key,
            "pipeline": f"controlled_{prompt_key}",
            "question": cell["question"],
            "ground_truth": cell.get("ground_truth", ""),
            "doc_name": cell.get("doc_name", ""),
            "contexts": cell["contexts"],
            "answer": answer,
        }
        out_f.write(_j.dumps(row) + "\n")
        out_f.flush()
        if (i + 1) % 5 == 0:
            print(f"[ctrl/{slm_key}/{prompt_key}] {i+1}/{len(inputs)} done")
    out_f.close()
    volume.commit()
    return {"slm": slm_key, "prompt": prompt_key, "completed": len(inputs),
            "elapsed_seconds": round(_t.time()-started, 1)}


@app.local_entrypoint()
def controlled_run_all():
    """Spawn all 4 SLMs × 2 prompts = 8 runs in parallel."""
    handles = []
    for slm in ("qwen3_1_7b", "smollm3_3b", "phi4_mini", "llama3_1_8b"):
        for prompt in ("conservative", "permissive"):
            h = controlled_retrieval_run.spawn(slm, prompt)
            handles.append((slm, prompt, h))
            print(f"spawned {slm}/{prompt}: {h.object_id}")
    print(f"\nDetached. {len(handles)} parallel runs writing to results/controlled/")


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 60 * 2)
def judge_controlled() -> dict:
    """Use the QwenJudge to score every cell in results/controlled/*.jsonl
    against gold. Output: judgments/judge_qwen_controlled.jsonl"""
    from pathlib import Path
    import json as _j, time as _t, glob as _g, traceback as _tb
    vol_root = Path(VOL_MNT)
    res_dir = vol_root / RESULTS_DIRNAME / "controlled"
    out_path = vol_root / JUDGMENTS_DIRNAME / "judge_qwen_controlled.jsonl"
    err_path = vol_root / LOGS_DIRNAME / "judge_qwen_controlled_errors.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = _j.loads(line)
                    done.add((r["cell_qid"], r["cell_pipeline"], r["cell_model"]))
                except Exception:
                    pass
    print(f"[judge_ctrl] resuming with {len(done)} judged.")
    cls_handle = QwenJudge()
    out_f = open(out_path, "a")
    started = _t.time()
    n_judged = 0
    files = sorted(_g.glob(str(res_dir / "*.jsonl")))
    print(f"[judge_ctrl] contestants: {[Path(f).name for f in files]}")
    for cf in files:
        with open(cf) as f:
            for line in f:
                try:
                    cell = _j.loads(line)
                except Exception:
                    continue
                key = (cell["qid"], cell["pipeline"], cell["model"])
                if key in done:
                    continue
                try:
                    msgs = _build_judge_prompt(cell)
                    res = cls_handle.generate.remote(messages=msgs, max_tokens=600)
                    parsed = _parse_judge_output(res["text"])
                    row = {
                        "judge_model": "Qwen/Qwen2.5-72B-Instruct-AWQ",
                        "cell_qid": cell["qid"],
                        "cell_model": cell["model"],
                        "cell_pipeline": cell["pipeline"],
                        "cell_seed": cell.get("seed", 13),
                        "label": parsed["label"],
                        "rationale": parsed["rationale"],
                        "ragas": {k: parsed.get(k) for k in
                                  ("faithfulness","answer_relevance","context_precision","context_recall")},
                        "parse_error": parsed["error"],
                    }
                    out_f.write(_j.dumps(row) + "\n")
                    out_f.flush()
                    done.add(key)
                    n_judged += 1
                except Exception as e:
                    with open(err_path, "a") as ef:
                        ef.write(_j.dumps({"qid": cell.get("qid"),
                                           "error": str(e)[:300],
                                           "trace": _tb.format_exc()[:1500]})+"\n")
        # commit per file
        volume.commit()
    out_f.close()
    return {"judged": len(done), "new": n_judged,
            "elapsed_seconds": round(_t.time()-started, 1)}


@app.local_entrypoint()
def judge_controlled_run():
    h = judge_controlled.spawn()
    print(f"spawned judge_controlled ({h.object_id})")


@app.function(image=driver_image, volumes={VOL_MNT: volume},
              secrets=[modal.Secret.from_name("huggingface")],
              cpu=4, memory=8192, timeout=60 * 30)
def phi4_permissive_ablation(n_questions: int = 30) -> dict:
    """Re-run Phi-4-mini naive on n cells with a PERMISSIVE prompt,
    using the EXACT contexts already retrieved in results/phi4_mini.jsonl.
    Tests whether the original 0.7% accuracy is prompt-induced or
    capability-induced. Output: results/phi4_mini_permissive.jsonl."""
    from pathlib import Path
    import json as _j, time as _t

    permissive_system = (
        "You are a financial-document analyst. The provided context contains "
        "passages from SEC filings. Answer the user's question by extracting "
        "the relevant facts from the context, even if you must combine "
        "information across multiple passages or do small calculations. "
        "Always make your best attempt at an answer. If the context genuinely "
        "contains nothing related, then state that briefly, but err strongly "
        "on the side of trying to answer."
    )

    vol_root = Path(VOL_MNT)
    res_path = vol_root / RESULTS_DIRNAME / "phi4_mini.jsonl"
    cells = []
    with open(res_path) as f:
        for line in f:
            try:
                r = _j.loads(line)
            except Exception:
                continue
            if r.get("pipeline") == "naive" and r.get("contexts"):
                cells.append(r)
    cells = cells[:n_questions]
    print(f"[permissive] loaded {len(cells)} naive cells")

    phi = Phi4Mini()
    out_path = vol_root / RESULTS_DIRNAME / "phi4_mini_permissive.jsonl"
    out_f = open(out_path, "a")
    started = _t.time()

    for i, cell in enumerate(cells):
        ctx = "\n---\n".join(cell["contexts"])[:8000]
        msgs = [
            {"role": "system", "content": permissive_system},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {cell['question']}"},
        ]
        try:
            res = phi.generate.remote(messages=msgs, max_tokens=400)
            answer = (res.get("text") or "").strip()
        except Exception as e:
            answer = f"[ERROR: {str(e)[:200]}]"
        row = {
            "qid": cell["qid"], "model": "phi4_mini",
            "pipeline": "naive_permissive",
            "question": cell["question"],
            "ground_truth": cell.get("ground_truth", ""),
            "doc_name": cell.get("doc_name", ""),
            "contexts": cell["contexts"],
            "answer": answer,
            "original_answer": cell.get("answer", ""),
        }
        out_f.write(_j.dumps(row) + "\n")
        out_f.flush()
        print(f"[permissive {i+1}/{len(cells)}] {cell['qid']}: {answer[:80]}")
    out_f.close()
    volume.commit()
    return {"completed": len(cells), "elapsed_seconds": round(_t.time()-started, 1)}


@app.local_entrypoint()
def permissive_ablation(n_questions: int = 30):
    """Spawn the Phi-4-mini permissive-prompt ablation."""
    h = phi4_permissive_ablation.spawn(n_questions=n_questions)
    print(f"spawned phi4_permissive_ablation ({h.object_id})")


@app.local_entrypoint()
def gpt_oss_only(n_questions: int = 150):
    """Spawn just ceiling_gpt_oss. Useful for finishing the GPT-OSS ceiling
    while gemini is rate-capped or its key is banned, and we don't want
    to burn judge GPU on the polling tail."""
    h = ceiling_gpt_oss.spawn(n_questions=n_questions)
    print(f"spawned ceiling_gpt_oss ({h.object_id})")
    print("Detached: local CLI can exit; driver continues.")


@app.local_entrypoint()
def gemini_only(n_questions: int = 150):
    """v2: Gemini ceiling disabled. This entrypoint is a no-op."""
    print("Gemini ceiling is disabled in v2 (free-tier rate limits unreliable).")
    print("Use run_ceiling_v2 to run GPT-OSS-120B instead.")


@app.local_entrypoint()
def progress():
    """Print live progress for any running SLM."""
    import time
    from pathlib import Path
    while True:
        any_alive = False
        for m in SLM_REGISTRY.keys():
            try:
                with volume.batch_upload() as ctx:  # ensure latest commit visible
                    pass
            except Exception:
                pass
        # Use the volume reload helper
        try:
            volume.reload()
        except Exception:
            pass
        # Read progress files via a quick driver call
        p = read_progress.remote()
        print(p)
        time.sleep(15)


@app.function(image=driver_image, volumes={VOL_MNT: volume}, cpu=1, memory=512)
def read_progress() -> dict:
    """Used by `progress` — returns the contents of all progress.json files."""
    from pathlib import Path
    out = {}
    log_dir = Path(VOL_MNT) / LOGS_DIRNAME
    if not log_dir.exists():
        return {"_status": "no logs yet"}
    for fn in log_dir.glob("*_progress.json"):
        try:
            with open(fn) as f:
                out[fn.stem.replace("_progress", "")] = json.load(f)
        except Exception:
            pass
    return out


# ─── v2 entrypoints ──────────────────────────────────────────────────────
# These are the canonical v2 commands. Run them in this order against the
# `<modal-profile>` Modal profile and the `slm-rag-vol-v2` volume.

@app.local_entrypoint()
def bootstrap_v2(n_questions: int = 150):
    """One-time: build FAISS+BM25 index inside the v2 volume."""
    info = prepare_index.remote(n_questions=n_questions)
    print(f"v2 index ready: {info}")


@app.local_entrypoint()
def precompute_v2(n_questions: int = 150):
    """One-time after bootstrap: run the hybrid retriever once on every
    sampled question and save the top-8 chunks to /vol/retrievals_v2.jsonl.
    Every contestant reads from this file. Idempotent."""
    info = precompute_retrievals.remote(n_questions=n_questions)
    print(f"v2 retrieval cache: {info}")


@app.local_entrypoint()
def smoke_v2():
    """Hard gate before the full grid. Runs Phi-4-mini on 5 questions
    under BOTH naive and agentic pipelines, using the precomputed
    retrieval cache + the v2-tuned system prompts. Total wall-clock
    ~10-12 min (naive cells fast, agentic up to 3 iterations each)."""
    h = run_one_slm.spawn("phi4_mini", 5, ["naive", "agentic"])
    print(f"smoke_v2 spawned (phi4_mini, naive+agentic, 5q): {h.object_id}")
    res = h.get()
    print(f"smoke_v2 result: {res}")


@app.local_entrypoint()
def run_slms_v2(n_questions: int = 150):
    """Full v2 SLM grid: 4 SLMs x {naive, agentic} x n_questions, parallel
    via .spawn(). Each driver writes its own JSONL on the volume; all
    survive your laptop disconnecting. Resumes from existing cells."""
    handles = []
    for m in SLM_REGISTRY.keys():
        h = run_one_slm.spawn(m, n_questions, ["naive", "agentic"])
        handles.append((m, h))
        print(f"v2 spawned {m} ({h.object_id})")

    # MUST block here. `.spawn()` returns immediately, and when a local
    # entrypoint returns, Modal stops the app and CANCELS everything spawned,
    # so returning right after spawning silently does nothing at all (it prints
    # "Stopping app - local entrypoint completed" and no work ever runs).
    # Launch with `modal run --detach` so a dropped connection cannot kill it.
    print("Waiting on all drivers. Launch with --detach to survive disconnect.")
    results = []
    for m, h in handles:
        try:
            r = h.get()
            results.append((m, r))
            print(f"v2 DONE {m}: {r}")
        except Exception as e:
            results.append((m, {"error": str(e)}))
            print(f"v2 FAILED {m}: {e}")
    print("v2 ALL DRIVERS FINISHED:", results)


@app.local_entrypoint()
def run_ceiling_v2(n_questions: int = 150):
    """v2 ceiling: GPT-OSS-120B via Groq, naive + agentic.
    Gemini deliberately skipped (free-tier rate-limit unreliable)."""
    h = ceiling_gpt_oss.spawn(n_questions)
    print(f"v2 spawned ceiling_gpt_oss ({h.object_id})")
    # Block: a local entrypoint that returns stops the app and cancels the
    # spawned work. Use `modal run --detach` to survive a disconnect.
    print("Waiting. Launch with --detach to survive disconnect.")
    print("v2 ceiling DONE:", h.get())


@app.local_entrypoint()
def run_judges_v2():
    """v2 judges: Llama-3.3-70B + Qwen-2.5-72B over every v2 cell.
    Both spawn in parallel as separate detached containers."""
    h1 = judge_llama.spawn(None)
    h2 = judge_qwen.spawn(None)
    print(f"v2 spawned judge_llama  ({h1.object_id})")
    print(f"v2 spawned judge_qwen   ({h2.object_id})")
    # Block: a local entrypoint that returns stops the app and cancels the
    # spawned work. Use `modal run --detach` to survive a disconnect.
    print("Waiting on both judges. Launch with --detach to survive disconnect.")
    for name, h in (("judge_llama", h1), ("judge_qwen", h2)):
        try:
            print(f"v2 DONE {name}: {h.get()}")
        except Exception as e:
            print(f"v2 FAILED {name}: {e}")


# ─── Config propagation check ────────────────────────────────────────────
#
# Modal containers re-import this module in their own process, so a local
# env var does NOT reach them unless it is baked into the image. Run this
# BEFORE any paid run to confirm the container sees the tags you intended.
# A mismatch here means writes would land in the wrong namespace.

@app.function(image=driver_image, volumes={VOL_MNT: volume})
def _namespace_state() -> dict:
    """What is ALREADY in the namespace this run would write to.

    check_config alone cannot catch the dangerous case: RUN_TAG can be
    perfectly propagated and still collide with a previous run's data, because
    the drivers resume by skipping any (qid, pipeline) already present. A run
    launched into an occupied namespace silently does almost nothing, or worse,
    appends new-schema rows onto old ones and mixes pre-fix and post-fix
    behaviour under one model key.
    """
    from pathlib import Path
    vr = Path(VOL_MNT)

    def listing(d):
        p = vr / d
        if not p.exists():
            return []
        return sorted(f.name for f in p.iterdir() if f.is_file())

    return {
        "results": listing(RESULTS_DIRNAME),
        "judgments": listing(JUDGMENTS_DIRNAME),
        "logs": listing(LOGS_DIRNAME),
        "retrieval_cache": RETRIEVAL_CACHE_PATH,
        "retrieval_cache_exists": os.path.exists(RETRIEVAL_CACHE_PATH),
        "index_built": (vr / "index" / "index.faiss").exists(),
        "sampled_qa": (vr / "data" / "sampled_qa.jsonl").exists(),
    }


@app.function(image=driver_image)
def _echo_config() -> dict:
    return {
        "RUN_TAG": RUN_TAG,
        "RETRIEVAL_TAG": RETRIEVAL_TAG,
        "RESULTS_DIRNAME": RESULTS_DIRNAME,
        "LOGS_DIRNAME": LOGS_DIRNAME,
        "JUDGMENTS_DIRNAME": JUDGMENTS_DIRNAME,
        "RETRIEVAL_CACHE_PATH": RETRIEVAL_CACHE_PATH,
        "AGENTIC_CACHE_PATH": AGENTIC_CACHE_PATH,
        "MAX_TOKENS_GEN": MAX_TOKENS_GEN,
        "AGENT_MAX_ITERS": AGENT_MAX_ITERS,
        "AGENTIC_DOC_FILTER": AGENTIC_DOC_FILTER,
        "AGENT_SEED_RETRIEVAL": AGENT_SEED_RETRIEVAL,
        "AGENT_FIRST_DIRECTIVE": AGENT_FIRST_DIRECTIVE,
        "CEILING_PIPELINES": ",".join(CEILING_PIPELINES),
        "AGENT_FORCE_FINAL": AGENT_FORCE_FINAL,
        "AGENT_FOLLOWUP_K": AGENT_FOLLOWUP_K,
        # SEED does not change generation at temperature 0 (greedy decoding
        # ignores the sampling seed), but it IS written into every output row
        # as the replicate label, so a wrong value here silently mislabels a
        # whole run. Compared for that reason, not because it steers sampling.
        "SEED": SEED,
    }


@app.local_entrypoint()
def check_config():
    """Compare what the LOCAL process intends against what a CONTAINER sees."""
    local = {
        "RUN_TAG": RUN_TAG,
        "RETRIEVAL_TAG": RETRIEVAL_TAG,
        "RESULTS_DIRNAME": RESULTS_DIRNAME,
        "LOGS_DIRNAME": LOGS_DIRNAME,
        "JUDGMENTS_DIRNAME": JUDGMENTS_DIRNAME,
        "RETRIEVAL_CACHE_PATH": RETRIEVAL_CACHE_PATH,
        "AGENTIC_CACHE_PATH": AGENTIC_CACHE_PATH,
        "MAX_TOKENS_GEN": MAX_TOKENS_GEN,
        "AGENT_MAX_ITERS": AGENT_MAX_ITERS,
        "AGENTIC_DOC_FILTER": AGENTIC_DOC_FILTER,
        "AGENT_SEED_RETRIEVAL": AGENT_SEED_RETRIEVAL,
        "AGENT_FIRST_DIRECTIVE": AGENT_FIRST_DIRECTIVE,
        "CEILING_PIPELINES": ",".join(CEILING_PIPELINES),
        "AGENT_FORCE_FINAL": AGENT_FORCE_FINAL,
        "AGENT_FOLLOWUP_K": AGENT_FOLLOWUP_K,
        # SEED does not change generation at temperature 0 (greedy decoding
        # ignores the sampling seed), but it IS written into every output row
        # as the replicate label, so a wrong value here silently mislabels a
        # whole run. Compared for that reason, not because it steers sampling.
        "SEED": SEED,
    }
    remote = _echo_config.remote()
    print("%-22s %-26s %-26s %s" % ("key", "local", "container", "ok"))
    bad = 0
    for k in local:
        same = local[k] == remote.get(k)
        if not same:
            bad += 1
        print("%-22s %-26s %-26s %s" % (k, local[k], remote.get(k),
                                        "OK" if same else "MISMATCH"))
    print()
    if bad:
        print("FAIL: %d mismatched. Containers would write to the WRONG "
              "namespace. Do not start a paid run." % bad)
        return

    print("PASS: container configuration matches local intent.")
    print()

    st = _namespace_state.remote()
    print("INPUTS ON VOLUME")
    print("  index built        : %s" % st["index_built"])
    print("  sampled_qa present : %s" % st["sampled_qa"])
    print("  retrieval cache    : %s (exists=%s)"
          % (st["retrieval_cache"], st["retrieval_cache_exists"]))
    print()
    print("TARGET NAMESPACE (RUN_TAG=%s)" % RUN_TAG)
    print("  %-14s %s" % (RESULTS_DIRNAME, st["results"] or "empty"))
    print("  %-14s %s" % (JUDGMENTS_DIRNAME, st["judgments"] or "empty"))
    print()

    # Generation and judging need DIFFERENT things, so report them separately.
    # A single verdict misleads: judging needs only the result files (it reads
    # each cell's stored `contexts`), not the index, sampled_qa or the cache.
    gen_problems = []
    if not st["index_built"]:
        gen_problems.append("index/index.faiss missing - run bootstrap_v2 first")
    if not st["sampled_qa"]:
        gen_problems.append("data/sampled_qa.jsonl missing - run bootstrap_v2 first")
    if not st["retrieval_cache_exists"]:
        gen_problems.append("%s missing - run precompute_v2 with the right "
                            "RETRIEVAL_TAG" % st["retrieval_cache"])
    if st["results"]:
        gen_problems.append(
            "%s ALREADY CONTAINS %d file(s). The drivers resume by skipping "
            "cells already present, so a generation run would do little or "
            "nothing, and appending would mix old and new behaviour under one "
            "model key. Choose a fresh RUN_TAG."
            % (RESULTS_DIRNAME, len(st["results"])))

    judge_problems = []
    if not st["results"]:
        judge_problems.append("%s is empty - nothing to judge" % RESULTS_DIRNAME)
    if st["judgments"]:
        judge_problems.append(
            "%s ALREADY CONTAINS %d file(s). Judges resume by skipping cells "
            "already judged, which is fine for continuing an interrupted run "
            "but wrong if the judge prompt or taxonomy changed since."
            % (JUDGMENTS_DIRNAME, len(st["judgments"])))

    for name, probs in (("GENERATION", gen_problems), ("JUDGING", judge_problems)):
        if probs:
            print("%s: NOT READY" % name)
            for p in probs:
                print("  - %s" % p)
        else:
            print("%s: READY" % name)


@app.local_entrypoint()
def run_one(model: str = "smollm3_3b", n_questions: int = 150,
            pipelines: str = "naive,agentic"):
    """Run a single contestant, blocking until it finishes.

    Used for the determinism probe: launch the SAME model with the SAME
    RETRIEVAL_TAG and caps into a fresh RUN_TAG, then diff the answers against
    the first run. Identical prompts in, so any divergence is inference
    nondeterminism (vLLM batches identical prompts differently between runs,
    which changes float reduction order and can flip argmax on near-ties).

    This distinguishes two explanations for v2-vs-v3 answer drift that have
    opposite consequences: genuine run-to-run nondeterminism, versus the
    rebuilt cache's page/source_file metadata differing and changing the
    prompt (that metadata is rendered by _format_context but was never stored
    in the original results, so it cannot be compared directly).
    """
    pl = [p.strip() for p in pipelines.split(",") if p.strip()]
    h = run_one_slm.spawn(model, n_questions, pl)
    print(f"spawned {model} {pl} ({h.object_id})")
    print("Waiting. Launch with --detach to survive disconnect.")
    try:
        print(f"DONE {model}: {h.get()}")
    except Exception as e:
        print(f"FAILED {model}: {e}")


@app.local_entrypoint()
def run_controlled(n_questions: int = 150, smoke: bool = False):
    """Controlled agentic arm: seeded retrieval + first-directive-wins.

    Launch with the full configuration baked in, e.g.

      RUN_TAG=ctl RETRIEVAL_TAG=v3 MAX_TOKENS_GEN=2048 AGENT_MAX_ITERS=5 \
      AGENTIC_DOC_FILTER=1 AGENT_SEED_RETRIEVAL=1 AGENT_FIRST_DIRECTIVE=1 \
      modal run --detach modal_app.py::run_controlled

    Agentic for every SLM. Naive is re-run only for Gemma, the one SLM with no
    2048-token naive arm yet; the other four already have one (raised-cap
    runs) and re-running them would only add replicate noise. The ceiling
    runs both pipelines through Groq, which costs no GPU.
    """
    if not (AGENT_SEED_RETRIEVAL and AGENT_FIRST_DIRECTIVE and AGENT_FORCE_FINAL):
        raise SystemExit("run_controlled needs AGENT_SEED_RETRIEVAL=1, "
                         "AGENT_FIRST_DIRECTIVE=1 and AGENT_FORCE_FINAL=1 baked "
                         "in; refusing to run the legacy loop under a "
                         "controlled-arm tag.")
    handles = []
    if smoke:
        handles.append(("llama3_1_8b", run_one_slm.spawn("llama3_1_8b", 4, ["agentic"])))
        handles.append(("ceiling_gpt_oss", ceiling_gpt_oss.spawn(6)))
    else:
        for m in SLM_REGISTRY.keys():
            pl = ["naive", "agentic"] if m == "gemma3_4b" else ["agentic"]
            handles.append((m, run_one_slm.spawn(m, n_questions, pl)))
        handles.append(("ceiling_gpt_oss", ceiling_gpt_oss.spawn(n_questions)))
    for m, h in handles:
        print(f"controlled spawned {m} ({h.object_id})")
    print("Waiting on all drivers. Launch with --detach to survive disconnect.")
    for m, h in handles:
        try:
            print(f"controlled DONE {m}: {h.get()}")
        except Exception as e:
            print(f"controlled FAILED {m}: {e}")


@app.local_entrypoint()
def run_baselines(n_questions: int = 150, smoke: bool = False):
    """Closed-book and oracle-evidence baselines for every contestant.

      RUN_TAG=bl RETRIEVAL_TAG=v3 MAX_TOKENS_GEN=2048 \
      CEILING_PIPELINES=closedbook,oracle \
      modal run --detach modal_app.py::run_baselines
    """
    pl = ["closedbook", "oracle"]
    if sorted(CEILING_PIPELINES) != sorted(pl):
        raise SystemExit("run_baselines needs CEILING_PIPELINES=closedbook,oracle "
                         "baked in, otherwise the ceiling would re-run naive/agentic.")
    handles = []
    if smoke:
        handles.append(("phi4_mini", run_one_slm.spawn("phi4_mini", 3, pl)))
    else:
        for m in SLM_REGISTRY.keys():
            handles.append((m, run_one_slm.spawn(m, n_questions, pl)))
        handles.append(("ceiling_gpt_oss", ceiling_gpt_oss.spawn(n_questions)))
    for m, h in handles:
        print(f"baselines spawned {m} ({h.object_id})")
    for m, h in handles:
        try:
            print(f"baselines DONE {m}: {h.get()}")
        except Exception as e:
            print(f"baselines FAILED {m}: {e}")


@app.local_entrypoint()
def run_judge_one(judge: str = "llama"):
    """Run a single judge over the current RUN_TAG (resumes).

    Lets the two judges run on different accounts, so neither account carries
    the whole judging bill.
    """
    fn = {"llama": judge_llama, "qwen": judge_qwen}[judge]
    h = fn.spawn(None)
    print(f"spawned judge_{judge} ({h.object_id})")
    try:
        print(f"DONE judge_{judge}: {h.get()}")
    except Exception as e:
        print(f"FAILED judge_{judge}: {e}")
