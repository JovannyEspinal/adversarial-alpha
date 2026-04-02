"""Generation evaluation: Groundedness, Completeness, Answer Relevance.
   Runs debates for each ticker, scores with LLM-as-Judge, averages over N runs.
   Run from backend/:
   python3 eval/generation_eval.py
"""
import json
import sys
import os
sys.path.insert(0, ".")

from openai import OpenAI
from tabulate import tabulate
from app.ingestion import load_vector_index
from eval.eval_utils import TICKERS

client = OpenAI()

MODELS = ["openai:gpt-4o-mini", "openai:gpt-4o"]
NUM_SCORING_RUNS = 5

JUDGE_PROMPT = """You are evaluating an AI-generated investment argument against its source SEC filing documents.

First, analyze the argument claim by claim. For each factual claim (numbers, percentages, dates, statements), check if the source documents support it.

Then score the following three metrics on a scale of 1 to 10:

1. GROUNDEDNESS (1-10): How well are the factual claims supported by the source documents?
   - 10 = every single number and claim is directly found in the source text
   - 7-9 = most claims are supported, 1-2 minor claims lack direct support
   - 4-6 = roughly half the claims are supported, half are inferred or unsupported
   - 1-3 = most claims cannot be verified from the source text

2. COMPLETENESS (1-10): How many major financial topics does the argument cover?
   For a bull case: revenue growth, margins, competitive advantages, cash flow, shareholder returns, market opportunity, innovation
   For a bear case: slowing growth, margin pressure, regulatory risks, competition, debt, market saturation, cost concerns
   - 10 = covers 6+ topics with specific evidence
   - 7-9 = covers 4-5 topics well
   - 4-6 = covers 2-3 topics
   - 1-3 = covers 1 or no topics

3. ANSWER RELEVANCE (1-10): Is this a well-structured, professional investment argument citing SEC filings?
   - 10 = reads like a professional analyst report with inline citations to specific filings
   - 7-9 = solid argument structure with some citations, minor issues
   - 4-6 = generic argument with few specific filing references
   - 1-3 = off-topic or not recognizable as an investment argument

Respond with ONLY JSON, no other text:
{"groundedness": <integer 1-10>, "completeness": <integer 1-10>, "relevance": <integer 1-10>}
"""


def score_argument(argument: str, source_text: str, side: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"SIDE: {side}\n\nARGUMENT:\n{argument}\n\nSOURCE DOCUMENTS:\n{source_text[:50000]}"}
        ]
    )
    raw = json.loads(response.choices[0].message.content)
    return {
        "groundedness": raw["groundedness"] / 10,
        "completeness": raw["completeness"] / 10,
        "relevance": raw["relevance"] / 10,
    }


def run_and_collect_debate(ticker: str) -> dict:
    from app.orchestrator import run_debate
    result = None
    for event in run_debate(ticker, limit=12):
        if event.get("event") == "complete":
            result = json.loads(event["data"])
    return result


def ensure_debates_cached(model: str):
    """Run debates for any tickers not yet cached for this model."""
    from app.config import config
    config["models"]["bull_bear"] = model
    model_label = model.split(":")[-1]
    cache_dir = f"eval/debate_cache/{model_label}"
    os.makedirs(cache_dir, exist_ok=True)

    for ticker in TICKERS:
        cache_path = os.path.join(cache_dir, f"{ticker}.json")
        if os.path.exists(cache_path):
            print(f"  [{ticker}] Cached")
        else:
            print(f"  [{ticker}] Running debate...")
            debate = run_and_collect_debate(ticker)
            if debate:
                with open(cache_path, "w") as f:
                    json.dump(debate, f)
                print(f"  [{ticker}] Done")
            else:
                print(f"  [{ticker}] FAILED")


def load_cached_debate(model: str, ticker: str) -> dict:
    model_label = model.split(":")[-1]
    cache_path = f"eval/debate_cache/{model_label}/{ticker}.json"
    with open(cache_path) as f:
        return json.load(f)


def score_model(model: str, num_runs: int) -> dict:
    """Score all tickers for a model, averaged over num_runs scoring passes."""
    model_label = model.split(":")[-1]

    # Accumulate scores across runs
    accumulated = {}
    for ticker in TICKERS:
        accumulated[ticker] = {
            "bull": {"groundedness": [], "completeness": [], "relevance": []},
            "bear": {"groundedness": [], "completeness": [], "relevance": []},
        }

    for run in range(num_runs):
        print(f"  Scoring run {run + 1}/{num_runs}...")

        for ticker in TICKERS:
            debate = load_cached_debate(model, ticker)
            index = load_vector_index(ticker)
            retriever = index.as_retriever(similarity_top_k=10)

            # Score bull
            bull_chunks = retriever.retrieve(debate["bull_argument"][:1000])
            bull_source = "\n\n---\n\n".join([c.node.text for c in bull_chunks])
            bull_scores = score_argument(debate["bull_argument"], bull_source, "BULL")

            for metric in ["groundedness", "completeness", "relevance"]:
                accumulated[ticker]["bull"][metric].append(bull_scores[metric])

            # Score bear
            bear_chunks = retriever.retrieve(debate["bear_argument"][:1000])
            bear_source = "\n\n---\n\n".join([c.node.text for c in bear_chunks])
            bear_scores = score_argument(debate["bear_argument"], bear_source, "BEAR")

            for metric in ["groundedness", "completeness", "relevance"]:
                accumulated[ticker]["bear"][metric].append(bear_scores[metric])

            print(f"    [{ticker}] Bull G={bull_scores['groundedness']:.2f} | Bear G={bear_scores['groundedness']:.2f}")

    # Average across runs
    results = {}
    for ticker in TICKERS:
        results[ticker] = {}
        for side in ["bull", "bear"]:
            results[ticker][side] = {}
            for metric in ["groundedness", "completeness", "relevance"]:
                vals = accumulated[ticker][side][metric]
                results[ticker][side][metric] = sum(vals) / len(vals)

    return results


# =========================================================
# MAIN
# =========================================================
all_model_results = {}

for model in MODELS:
    model_label = model.split(":")[-1]
    print(f"\n{'='*60}")
    print(f"MODEL: {model_label}")
    print(f"{'='*60}")

    print("Ensuring debates are cached...")
    ensure_debates_cached(model)

    print(f"Scoring ({NUM_SCORING_RUNS} runs)...")
    all_model_results[model_label] = score_model(model, NUM_SCORING_RUNS)


# =========================================================
# SUMMARY TABLE
# =========================================================
for model_label, results in all_model_results.items():
    rows = []
    all_g, all_c, all_r = [], [], []

    for ticker in TICKERS:
        for side in ["Bull", "Bear"]:
            s = results[ticker][side.lower()]
            rows.append([ticker, side, f"{s['groundedness']:.2f}", f"{s['completeness']:.2f}", f"{s['relevance']:.2f}"])
            all_g.append(s["groundedness"])
            all_c.append(s["completeness"])
            all_r.append(s["relevance"])

    avg_g = sum(all_g) / len(all_g)
    avg_c = sum(all_c) / len(all_c)
    avg_r = sum(all_r) / len(all_r)
    rows.append(["", "", "---", "---", "---"])
    rows.append(["", "AVG", f"{avg_g:.2f}", f"{avg_c:.2f}", f"{avg_r:.2f}"])

    print(f"\n{'='*60}")
    print(f"GENERATION EVAL: {model_label} (avg of {NUM_SCORING_RUNS} runs)")
    print(f"{'='*60}")
    print(f"Judge: GPT-4o | {len(TICKERS)} tickers\n")
    print(tabulate(rows, headers=["Ticker", "Side", "Ground.", "Compl.", "Relev."],
                   tablefmt="simple", colalign=("left", "left", "right", "right", "right")))

# =========================================================
# COMPARISON TABLE
# =========================================================
print(f"\n\n{'='*60}")
print("MODEL COMPARISON (averaged across all tickers & runs)")
print(f"{'='*60}\n")

comp_rows = []
for model_label, results in all_model_results.items():
    all_g, all_c, all_r = [], [], []
    for ticker in TICKERS:
        for side in ["bull", "bear"]:
            all_g.append(results[ticker][side]["groundedness"])
            all_c.append(results[ticker][side]["completeness"])
            all_r.append(results[ticker][side]["relevance"])
    comp_rows.append([model_label, f"{sum(all_g)/len(all_g):.2f}", f"{sum(all_c)/len(all_c):.2f}", f"{sum(all_r)/len(all_r):.2f}"])

print(tabulate(comp_rows, headers=["Model", "Ground.", "Compl.", "Relev."],
               tablefmt="simple", colalign=("left", "right", "right", "right")))
