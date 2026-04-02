import json
import os

GROUND_TRUTH_PATH = os.path.join(os.path.dirname(__file__), "ground_truth.json")
TICKERS = ["AAPL", "TSLA", "PLTR", "META"]


def load_ground_truth() -> list[dict]:
    with open(GROUND_TRUTH_PATH) as f:
        return json.load(f)


def is_chunk_relevant(node, expected_forms: list[str], expected_keywords: list[str]) -> bool:
    form = node.metadata.get("form", "")
    text = node.text.lower()
    form_match = form in expected_forms
    keyword_match = any(kw.lower() in text for kw in expected_keywords)
    return form_match and keyword_match


def compute_scores(relevant_count: int, k: int, min_relevant_docs: int) -> tuple[float, float, float]:
    precision = relevant_count / k
    recall = min(relevant_count / min_relevant_docs, 1.0) if min_relevant_docs > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1


def eval_retrieval(ground_truth: list[dict], load_index_fn, k: int = 3) -> tuple[list, float, float, float]:
    all_precision = []
    all_recall = []
    all_f1 = []

    for case in ground_truth:
        index = load_index_fn(case["ticker"])
        retriever = index.as_retriever(similarity_top_k=k)
        results = retriever.retrieve(case["query"])

        relevant_count = sum(
            1 for r in results
            if is_chunk_relevant(r.node, case["expected_forms"], case["expected_keywords"])
        )

        p, r, f1 = compute_scores(relevant_count, k, case["min_relevant_docs"])
        all_precision.append(p)
        all_recall.append(r)
        all_f1.append(f1)

    avg_p = sum(all_precision) / len(all_precision)
    avg_r = sum(all_recall) / len(all_recall)
    avg_f1 = sum(all_f1) / len(all_f1)

    per_case = list(zip(all_precision, all_recall, all_f1))
    return per_case, avg_p, avg_r, avg_f1
