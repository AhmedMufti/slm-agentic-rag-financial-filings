# -*- coding: utf-8 -*-
"""Shared loading, evidence scoring and outcome resolution for every table.

One place defines which run directory is which experimental arm and how a cell
is resolved to an outcome, so no two analysis scripts can disagree about
either. Everything downstream imports from here.

ARMS (all on the same 150 FinanceBench questions, same retrieval cache v3)
  base  768-token cap, 3 iterations, original loop, unfiltered agent search
  rc    2048-token cap, 5 iterations, original loop  (four SLMs)
  df    768/3, original loop, document-filtered agent search (three models)
  ctl   2048/5, CONTROLLED loop: document-filtered, seeded with the naive
        arm's own top-8 context at turn 0, first directive in a turn wins
  bl    2048, single turn: closed-book (question only) and oracle (gold
        evidence pages in place of retrieval)

THE OUTCOME HIERARCHY ("deterministic first")
Resolved in order; the first level that fires is terminal. Only L1 and L4
consult a judge, and L4 is asked only where its precondition already holds.

  L0  was an answer stated?            run trace      -> NO_ANSWER
  L1  does the answer match gold?      judge          -> correct / incorrect
  L2  correct: was evidence served?    containment    -> CORRECT_GROUNDED
                                                         CORRECT_UNGROUNDED
  L3  incorrect: was evidence served?  trace +        -> EVIDENCE_ABSENT_GUESSED
                                       containment       EVIDENCE_ABSENT_ABSTAINED
  L4  evidence served and wrong:       judge          -> FABRICATION
      what kind of wrong?                                WRONG_ENTITY
                                                         NUMERICAL_ERROR
                                                         INCOMPLETE
                                                         FALSE_ABSTENTION

"Evidence served" is character 5-gram containment of FinanceBench's gold
evidence span in the union of chunks the generator saw, at threshold TAU. No
language model is involved in L0, L2 or L3.
"""
import io, json, glob, os, re, sys, math, collections

HERE = os.path.dirname(os.path.abspath(__file__))
MR = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
sys.path.insert(0, MR)
from modal_app import _deterministic_label  # noqa: E402

QA = os.path.join(MR, "data", "financebench_open_source.jsonl")
TAU = 0.5
NGRAM = 5

ARMS = {
    "base": (["results_final", "results_gemma"], ["judgments_v3", "judgments_gemma"]),
    "rc":   (["results_raisedcap", "results_raisedcap2"],
             ["judgments_raisedcap", "judgments_raisedcap2"]),
    "df":   (["results_docfilter"], ["judgments_docfilter"]),
    "ctl":  (["results_ctl"], ["judgments_ctl"]),
    "bl":   (["results_bl"], ["judgments_bl"]),
}

MODELS = ["qwen3_1_7b", "smollm3_3b", "phi4_mini", "gemma3_4b", "llama3_1_8b",
          "ceiling_gpt_oss"]
NICE = {"qwen3_1_7b": "Qwen3-1.7B", "smollm3_3b": "SmolLM3-3B",
        "phi4_mini": "Phi-4-mini", "gemma3_4b": "Gemma-3-4B",
        "llama3_1_8b": "Llama-3.1-8B", "ceiling_gpt_oss": "GPT-OSS-120B"}
JUDGES = ["judge_llama", "judge_qwen"]

OUTCOMES = ["CORRECT_GROUNDED", "CORRECT_UNGROUNDED", "NO_ANSWER",
            "EVIDENCE_ABSENT_GUESSED", "EVIDENCE_ABSENT_ABSTAINED",
            "FABRICATION", "WRONG_ENTITY", "NUMERICAL_ERROR", "INCOMPLETE",
            "FALSE_ABSTENTION", "AMBIGUOUS_GOLD", "UNJUDGED"]

ABSTAIN = re.compile(
    r"\b(?:i (?:do not|don't) (?:have|know)"
    r"|cannot (?:be )?(?:determin|answer|comput|calculat|verif|find)"
    r"|can(?:not|'t) be (?:determined|answered|computed|found)"
    r"|not (?:available|provided|possible to determine)"
    r"|no (?:relevant )?(?:information|context|data|excerpts?)"
    r"|(?:context|excerpts?) (?:do(?:es)? not|don't) (?:contain|provide|include|mention)"
    r"|insufficient (?:information|context|data)"
    r"|unable to (?:determine|answer|compute|find))", re.I)


# ------------------------------------------------------------------ loading
def _read(path):
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            yield json.loads(line)


def load_arm(arm):
    """-> (cells, {judge: judgments}); keys are (model, pipeline, qid)."""
    rdirs, jdirs = ARMS[arm]
    cells = {}
    for d in rdirs:
        for f in sorted(glob.glob(os.path.join(MR, d, "*.jsonl"))):
            for r in _read(f):
                cells[(r["model"], r["pipeline"], r["qid"])] = r
    judg = {j: {} for j in JUDGES}
    for d in jdirs:
        for j in JUDGES:
            p = os.path.join(MR, d, j + ".jsonl")
            if os.path.exists(p):
                for r in _read(p):
                    if r.get("parse_error"):
                        continue
                    judg[j][(r["cell_model"], r["cell_pipeline"], r["cell_qid"])] = r
    return cells, judg


def load_gold():
    gold = {}
    for r in _read(QA):
        ev = r.get("evidence") or []
        gold[r["financebench_id"]] = dict(
            texts=[e.get("evidence_text", "") for e in ev if e.get("evidence_text")],
            qtype=r.get("question_type", "unknown"),
            answer=r.get("answer", ""))
    return gold


# ------------------------------------------------------- evidence containment
def _norm(s):
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9.%$()-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grams(s):
    s = _norm(s)
    if len(s) < NGRAM:
        return set()
    return {s[i:i + NGRAM] for i in range(len(s) - NGRAM + 1)}


_GOLD_GRAMS = {}


def containment_of(cell, gold):
    """Mean containment of the gold evidence spans in the union of contexts."""
    g = gold.get(cell["qid"])
    if not g or not g["texts"]:
        return None
    ctxs = cell.get("contexts") or []
    if not ctxs:
        return 0.0
    union = set()
    for c in ctxs:
        union |= grams(c)
    vals = []
    for i, t in enumerate(g["texts"]):
        k = (cell["qid"], i)
        if k not in _GOLD_GRAMS:
            _GOLD_GRAMS[k] = grams(t)
        gg = _GOLD_GRAMS[k]
        vals.append(len(gg & union) / len(gg) if gg else 0.0)
    return sum(vals) / len(vals)


_NUM = re.compile(r"\d[\d,]*\.?\d*")
_WORD = re.compile(r"[A-Za-z]{5,}")
_STOP = set("""which their there these those would could should about after before
between during other under while where because through against being having
company companies year years ended total including related""".split())


def _numbers(t):
    out = set()
    for m in _NUM.findall(t or ""):
        d = m.replace(",", "").rstrip(".")
        if len(re.sub(r"\D", "", d)) >= 3:
            out.add(d)
    return out


def _words(t):
    return {w.lower() for w in _WORD.findall(t or "") if w.lower() not in _STOP}


def fact_containment_of(cell, gold):
    """PRIMARY evidence measure: does the served text carry the gold span's facts?

    For each gold evidence span: the share of its numbers (three or more digits,
    commas stripped) found in the served text, when the span has at least three
    such numbers; otherwise the share of its content words (five or more
    letters, short stop list removed). Averaged over spans.

    Why not character 5-grams: they credit generic overlap with the rest of the
    page, and their score rises with the AMOUNT of text served, so they
    overstated evidence presence by 14 points for naive cells and 25 for
    agentic ones against two blind annotators (kappa 0.44). This measure
    targets the specific facts and over-credits by 9.5 and 8 points (kappa
    0.70 and 0.75). Chosen on the same 102 items it was validated on, so that
    agreement is optimistic; see validation_v3/compare_evidence_measures.py,
    which reports every candidate.
    """
    g = gold.get(cell["qid"])
    if not g or not g["texts"]:
        return None
    ctxs = cell.get("contexts") or []
    if not ctxs:
        return 0.0
    served = "\n".join(ctxs)
    sn, sw = _numbers(served), _words(served)
    vals = []
    for t in g["texts"]:
        nn, ww = _numbers(t), _words(t)
        w_ = len(ww & sw) / len(ww) if ww else 0.0
        vals.append(len(nn & sn) / len(nn) if len(nn) >= 3 else w_)
    return sum(vals) / len(vals)


MEASURES = {"fact": fact_containment_of, "ngram": containment_of}


def containment_table(arm, cells, gold, measure="fact"):
    """Cached per-cell evidence score; recomputed only if the cell count changed.

    measure 'fact' (default, primary) or 'ngram' (the earlier 5-gram union
    containment, kept as a secondary).
    """
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "evidence_%s_%s.json" % (measure, arm))
    if os.path.exists(p):
        d = json.load(io.open(p, encoding="utf-8"))
        if d.get("n") == len(cells):
            return {tuple(k.split("|")): v for k, v in d["c"].items()}
    fn = MEASURES[measure]
    c = {k: fn(cell, gold) for k, cell in cells.items()}
    json.dump({"n": len(cells), "c": {"|".join(k): v for k, v in c.items()}},
              io.open(p, "w", encoding="utf-8"))
    return c


# ------------------------------------------------------------- trace features
def served_nothing(cell):
    return len(cell.get("contexts") or []) == 0


def same_turn_answer(cell):
    """Agentic cell whose FIRST turn held both a SEARCH: and an ANSWER:.

    Under the original loop the ANSWER was taken and the search discarded, so
    the model was never shown the results it had asked for.
    """
    tl = (cell.get("trajectory") or {}).get("turn_log") or []
    if not tl:
        return False
    t = tl[0].get("raw_text") or ""
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return bool(re.search(r"^[ \t]*SEARCH:", t, re.M)
                and re.search(r"^[ \t]*ANSWER:", t, re.M))


def n_searches(cell):
    tl = (cell.get("trajectory") or {}).get("turn_log") or []
    return sum(1 for t in tl if t.get("directive") == "search")


# --------------------------------------------------------- outcome resolution
def is_correct(cell, judgment):
    """L0 + L1 only: the binary every accuracy number rests on."""
    if _deterministic_label(cell, strict=True) is not None:
        return False
    if judgment is None:
        return None
    return (judgment.get("label_fine") or judgment.get("label")) in (
        "CORRECT", "CORRECT_UNGROUNDED")


def resolve(cell, judgment, cont, tau=TAU):
    """Full hierarchical outcome for one cell under one judge."""
    if _deterministic_label(cell, strict=True) is not None:          # L0
        return "NO_ANSWER"
    if judgment is None:
        return "UNJUDGED"
    fine = judgment.get("label_fine") or judgment.get("label")
    if fine == "AMBIGUOUS_GOLD":
        return "AMBIGUOUS_GOLD"
    present = (cont is not None) and (cont >= tau) and not served_nothing(cell)
    if fine in ("CORRECT", "CORRECT_UNGROUNDED"):                    # L1 -> L2
        return "CORRECT_GROUNDED" if present else "CORRECT_UNGROUNDED"
    if not present:                                                  # L3
        if ABSTAIN.search(cell.get("answer") or "") or fine in (
                "RETRIEVAL_FAILURE_ABSTAINED", "REFUSAL_DECLINED"):
            return "EVIDENCE_ABSENT_ABSTAINED"
        return "EVIDENCE_ABSENT_GUESSED"
    # L4: evidence was served and the answer is wrong
    if fine in ("HALLUCINATION", "RETRIEVAL_FAILURE_GUESSED"):
        return "FABRICATION"
    if fine in ("REFUSAL_DECLINED", "RETRIEVAL_FAILURE_ABSTAINED"):
        return "FALSE_ABSTENTION"
    if fine in ("WRONG_ENTITY", "NUMERICAL_ERROR", "INCOMPLETE"):
        return fine
    return "FABRICATION"


# ------------------------------------------------------------------ statistics
def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired_diff_ci(a, b, n_boot=10000, seed=20261114):
    """Paired difference in proportions (b - a) with a question-level
    bootstrap CI. `a` and `b` are equal-length lists of 0/1 over the SAME
    questions in the same order, so resampling indices resamples questions."""
    import random
    rng = random.Random(seed)
    n = len(a)
    d = [y - x for x, y in zip(a, b)]
    point = 100.0 * sum(d) / n
    boots = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += d[rng.randrange(n)]
        boots.append(100.0 * s / n)
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def clustered_diff_ci(pairs_by_q, n_boot=10000, seed=20261114):
    """Pooled paired difference across contestants, resampling QUESTIONS as
    clusters. pairs_by_q: {qid: [(a, b), ...]} with one pair per contestant."""
    import random
    rng = random.Random(seed)
    qs = sorted(pairs_by_q)
    tot = sum(len(v) for v in pairs_by_q.values())
    point = 100.0 * sum(b - a for v in pairs_by_q.values() for a, b in v) / tot
    boots = []
    for _ in range(n_boot):
        s = m = 0
        for _ in range(len(qs)):
            v = pairs_by_q[qs[rng.randrange(len(qs))]]
            s += sum(b - a for a, b in v)
            m += len(v)
        boots.append(100.0 * s / m)
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
