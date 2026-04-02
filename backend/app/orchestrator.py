import json

from app.ingestion import ingest, cik_number
from app.agents import create_bear_agent, create_bull_agent, create_judge_agent
from app.prompts import BULL_TASK, BEAR_TASK, JUDGE_TASK
from concurrent.futures import ThreadPoolExecutor


def _sse(agent: str, message: str, type: str = "info") -> dict:
    return {
        "event": "log",
        "data": json.dumps({"agent": agent, "message": message, "type": type})
    }


def _progress(percent: int, status_text: str = "") -> dict:
    return {
        "event": "progress",
        "data": json.dumps({"percent": percent, "status_text": status_text})
    }


def run_debate(ticker: str, limit: int = 12):
    cik = str(cik_number(ticker))
    yield _sse("System", f"Initializing adversarial pipeline for {ticker}...")
    yield _sse("System", f"Resolved {ticker} to CIK {cik}", "sub")

    # Ingestion phase
    result = {}
    yield from ingest(ticker, result, limit)
    indexes = result["indexes"]

    # Agent phase
    yield _progress(92, "Running debate agents...")
    yield _sse("Bull_Agent", "Building the bull case...")
    yield _sse("Bear_Agent", "Building the bear case...")

    bull_agent = create_bull_agent(indexes, cik)
    bear_agent = create_bear_agent(indexes, cik)

    with ThreadPoolExecutor() as executor:
        bull_future = executor.submit(
            bull_agent.invoke,
            {"messages": [{"role": "user", "content": BULL_TASK.format(ticker=ticker)}]}
        )
        bear_future = executor.submit(
            bear_agent.invoke,
            {"messages": [{"role": "user", "content": BEAR_TASK.format(ticker=ticker)}]}
        )

        bull_result = bull_future.result()
        bear_result = bear_future.result()

    bull_message = bull_result["messages"][-1].content
    bear_message = bear_result["messages"][-1].content

    yield _sse("Bull_Agent", "Bull case complete", "sub")
    yield _sse("Bear_Agent", "Bear case complete", "sub")
    yield _progress(96, "Running judge agent...")

    # Judge phase
    yield _sse("Judge_Agent", "Evaluating arguments and verifying claims...")

    judge_agent = create_judge_agent(indexes, cik)
    judge_result = judge_agent.invoke(
        {"messages": [{"role": "user", "content": JUDGE_TASK.format(ticker=ticker, bull_message=bull_message, bear_message=bear_message)}]}
    )
    judge_verdict = judge_result["structured_response"]

    yield _sse("Judge_Agent", "Verdict delivered", "sub")
    yield _progress(100, "Complete")
    yield _sse("System", "Debate structure generated successfully")

    # Final event with all data
    yield {
        "event": "complete",
        "data": json.dumps({
            "bull_argument": bull_message,
            "bear_argument": bear_message,
            "judge_verdict": judge_verdict.model_dump()
        })
    }
