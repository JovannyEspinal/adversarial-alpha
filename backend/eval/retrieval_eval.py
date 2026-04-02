"""Single-config retrieval evaluation. Run from backend/:
   python3 eval/retrieval_eval.py [--k 3]
"""
import sys
import argparse
sys.path.insert(0, ".")

from tabulate import tabulate
from app.ingestion import load_vector_index
from eval.eval_utils import load_ground_truth, eval_retrieval

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=3)
args = parser.parse_args()

ground_truth = load_ground_truth()
per_case, avg_p, avg_r, avg_f1 = eval_retrieval(ground_truth, load_vector_index, k=args.k)

rows = []
for i, case in enumerate(ground_truth):
    p, r, f1 = per_case[i]
    rows.append([case["id"], case["ticker"], f"{p:.2f}", f"{r:.2f}", f"{f1:.2f}"])

rows.append(["", "", "---", "---", "---"])
rows.append(["", "AVG", f"{avg_p:.2f}", f"{avg_r:.2f}", f"{avg_f1:.2f}"])

print(f"\nRetrieval Evaluation (K={args.k})")
print(f"{'='*45}")
print(tabulate(rows, headers=["#", "Ticker", f"P@{args.k}", f"R@{args.k}", "F1"],
               tablefmt="simple", colalign=("right", "left", "right", "right", "right")))
