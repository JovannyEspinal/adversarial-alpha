# Adversarial Alpha

A multi-agent system that reads SEC filings and produces an adversarial investment debate — bull vs. bear — with a judge that verifies claims and delivers a structured verdict.

The purpose of this project was to build a real agentic RAG system and then **manually evaluate it** — measuring retrieval quality (Precision, Recall, F1) and generation quality (Groundedness, Completeness, Relevance) using a custom evaluation harness.

![Verdict Page](docs/verdict_judge.png)

## How It Works

You select a stock ticker. The system:

1. **Ingests SEC filings** — fetches 10-K and 10-Q filings from EDGAR, parses HTML, strips XBRL noise, chunks the text, and builds a vector index (ChromaDB) + keyword index
2. **Runs two adversarial agents in parallel** — a bull agent builds the strongest investment case, a bear agent builds the case against. Both use agentic RAG to autonomously search filings and pull XBRL financial data
3. **Runs a judge agent** — evaluates both arguments, verifies claims against the source filings, and produces a structured verdict with a fact matrix showing how both sides interpreted the same data points
4. **Streams everything live** — SSE streaming shows the full pipeline in a terminal-style UI

No chatbot. No user questions. The agents decide what to research.

![Ingestion Terminal](docs/ingestion_terminal.png)

![Debate Page](docs/debate.png)

![Fact Matrix](docs/verdict_facts_matrix.png)

## Architecture

```
Ticker
  │
  ▼
Ingestion Pipeline
  │  Ticker → CIK → Fetch Filings → Parse HTML → Chunk → Build Indexes
  │
  ▼
┌─────────────┐     ┌─────────────┐
│  Bull Agent  │     │  Bear Agent  │  ← Run in parallel
│  (GPT-4o-mini)    │  (GPT-4o-mini)
│              │     │              │
│  Tools:      │     │  Tools:      │
│  • search    │     │  • search    │
│  • xbrl data │     │  • xbrl data │
└──────┬───────┘     └──────┬───────┘
       │                     │
       ▼                     ▼
    ┌─────────────────────────┐
    │      Judge Agent        │  ← GPT-4o
    │  (verifies claims,      │
    │   produces verdict)     │
    │                         │
    │  Tools:                 │
    │  • verify_claim         │
    │  • search               │
    │  • xbrl data            │
    └────────┬────────────────┘
             │
             ▼
          Verdict
    (score, summary, fact matrix)
```

The bull and bear agents run a ReAct loop — they reason about what data they need, call tools, observe results, and decide whether to search more or synthesize their argument. The judge independently verifies every claim against the source filings.

## Evaluation

The core of this project. Two evaluation layers, run independently.

### Retrieval Evaluation

Tested across **18 configurations** (3 chunk sizes × 2 overlaps × 3 K values) using 20 ground truth queries across 4 tickers (AAPL, TSLA, PLTR, META).

| Chunk | Overlap | K | P@K | R@K | F1 |
|-------|---------|---|-----|-----|----|
| 300 | 50 | 3 | 0.82 | 0.95 | 0.86 |
| 300 | 100 | 3 | 0.85 | 0.90 | **0.87** |
| 500 | 50 | 3 | 0.82 | 0.95 | 0.86 |
| 500 | 100 | 3 | 0.83 | 0.95 | **0.87** |
| 800 | 50 | 3 | 0.78 | 0.90 | 0.82 |
| 800 | 100 | 3 | 0.78 | 0.85 | 0.81 |

**Best config:** chunk_size=300, overlap=100, K=3 (F1=0.87)

Key findings:
- K=3 consistently outperformed K=5 and K=7 — additional retrieval added noise without improving recall
- Smaller chunks (300) with higher overlap (100) produced the best precision
- Larger chunks (800) degraded both precision and recall

### Generation Evaluation

Scored with **GPT-4o as judge**, averaged over **5 scoring runs** per model to account for LLM non-determinism.

| Model | Groundedness | Completeness | Relevance |
|-------|-------------|--------------|-----------|
| GPT-4o-mini | **0.75** | **0.90** | **0.85** |
| GPT-4o | 0.70 | 0.88 | 0.79 |

Key findings:
- GPT-4o-mini outperformed GPT-4o across all metrics while costing 15x less per token
- Completeness was consistently high (0.88-0.90) — agents covered major financial topics
- Groundedness was the weakest metric — bull agents hallucinated more than bear agents, likely because optimistic claims require more inference from the data

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Agent orchestration | LangChain | ReAct agents with tool calling |
| Indexing | LlamaIndex | Vector + keyword index over filing text |
| Vector store | ChromaDB | Persistent embeddings, skip re-ingestion |
| Embeddings | text-embedding-3-small | Cost-effective, 1536 dimensions |
| Agent LLM | GPT-4o-mini | Best cost/performance for this task |
| Judge LLM | GPT-4o | Higher reasoning for claim verification |
| Financial data | SEC EDGAR + XBRL API | Real 10-K/10-Q filings and structured financial facts |
| Backend | FastAPI + SSE | Streaming pipeline progress to frontend |
| Frontend | HTML + Tailwind CSS | No build step, 4 pages |

## Project Structure

```
adversarial-alpha/
├── backend/
│   ├── app/
│   │   ├── agents.py          # Bull, bear, judge agent creation
│   │   ├── config.py          # Config loading, LlamaIndex settings
│   │   ├── ingestion.py       # EDGAR fetch, parse, chunk, index
│   │   ├── main.py            # FastAPI app + SSE endpoint
│   │   ├── models.py          # Filing, FilingIndexes, JudgeVerdict
│   │   ├── orchestrator.py    # Full pipeline: ingest → agents → verdict
│   │   ├── prompts.py         # Prompt loader
│   │   ├── prompts/           # System + task prompts as text files
│   │   └── tools.py           # Agent tools (search, XBRL, verify)
│   ├── eval/
│   │   ├── eval_utils.py      # Shared eval functions
│   │   ├── ground_truth.json  # 20 retrieval eval queries
│   │   ├── retrieval_eval.py  # Single-config retrieval eval
│   │   ├── full_retrieval_eval.py  # Full config matrix eval
│   │   └── generation_eval.py # Generation eval with model comparison
│   └── scripts/
│       └── preindex.py        # Pre-index tickers for demo
├── frontend/
│   ├── index.html             # Ticker selection
│   ├── ingestion.html         # Live terminal with SSE
│   ├── debate.html            # Bull vs bear side-by-side
│   └── verdict.html           # Judge verdict + fact matrix
├── config.yaml
├── .env.example
└── requirements.txt
```

## Setup

**Requirements:** Python 3.12+, OpenAI API key

```bash
git clone https://github.com/JovannyEspinal/adversarial-alpha.git
cd adversarial-alpha

# Backend
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Environment
cp .env.example .env
# Add your OpenAI API key and EDGAR user agent to .env

# Download CIK mapping
curl -o data/company_tickers.json -H "User-Agent: YourName your-email@example.com" "https://www.sec.gov/files/company_tickers.json"
python3 -c "
import json
with open('data/company_tickers.json') as f:
    data = json.load(f)
mapping = {v['ticker']: v['cik_str'] for v in data.values()}
with open('data/ticker_to_cik.json', 'w') as f:
    json.dump(mapping, f)
"

# Pre-index tickers
python3 scripts/preindex.py

# Start backend
uvicorn app.main:app --reload --port 8000
```

In a separate terminal:
```bash
# Start frontend
cd frontend
python3 -m http.server 8080
```

Open http://localhost:8080

## Running Evaluations

```bash
cd backend

# Single retrieval eval
python3 eval/retrieval_eval.py --k 3

# Full retrieval eval (all configs)
python3 eval/full_retrieval_eval.py

# Generation eval (both models, 5 runs each)
python3 eval/generation_eval.py
```

## Known Limitations

- Filing fetch is sequential — could be parallelized with async httpx
- Bull agent tends to hallucinate more than bear agent (groundedness gap)
- LLM-as-Judge scores vary between runs — averaged over 5 to mitigate
- Keyword index rebuilds on every run (not persisted)
- No similarity threshold filtering on retrieval
