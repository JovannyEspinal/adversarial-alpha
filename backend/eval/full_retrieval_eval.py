"""Full retrieval evaluation across chunk sizes, overlaps, and K values.
   Re-indexes for each config. Run from backend/:
   python3 eval/full_retrieval_eval.py
"""
import sys
import os
sys.path.insert(0, ".")

import chromadb
from tabulate import tabulate
from llama_index.core import Settings
from app.config import config
from app.ingestion import load_vector_index, vector_store_index, _load_documents, _has_cached_docs
from eval.eval_utils import load_ground_truth, eval_retrieval, TICKERS

CHUNK_SIZES = [300, 500, 800]
OVERLAPS = [50, 100]
K_VALUES = [3, 5, 7]

ground_truth = load_ground_truth()
chroma_path = config["paths"]["chroma_db"]
all_results = []
total_configs = len(CHUNK_SIZES) * len(OVERLAPS)
config_num = 0

for chunk_size in CHUNK_SIZES:
    for overlap in OVERLAPS:
        config_num += 1
        print(f"\n[{config_num}/{total_configs}] chunk_size={chunk_size}, overlap={overlap}")

        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = overlap

        # Clear vector collections
        client = chromadb.PersistentClient(path=chroma_path)
        for ticker in TICKERS:
            try:
                client.delete_collection(f"{ticker}_vector")
            except:
                pass
        del client

        # Re-index
        for ticker in TICKERS:
            if _has_cached_docs(ticker):
                docs = _load_documents(ticker)
                vector_store_index(docs, ticker)
                print(f"  {ticker} indexed ({len(docs)} docs)")
            else:
                print(f"  WARNING: No cached docs for {ticker}")

        # Eval at each K
        for k in K_VALUES:
            _, avg_p, avg_r, avg_f1 = eval_retrieval(ground_truth, load_vector_index, k=k)
            all_results.append([chunk_size, overlap, k, f"{avg_p:.2f}", f"{avg_r:.2f}", f"{avg_f1:.2f}"])
            print(f"  K={k}: P={avg_p:.2f} R={avg_r:.2f} F1={avg_f1:.2f}")

# Summary
best = max(all_results, key=lambda x: float(x[5]))

print(f"\n\n{'='*60}")
print("RETRIEVAL EVALUATION SUMMARY")
print(f"{'='*60}")
print(f"Embedding: text-embedding-3-small | {len(ground_truth)} queries | {len(TICKERS)} tickers\n")
print(tabulate(all_results, headers=["Chunk", "Overlap", "K", "P@K", "R@K", "F1"],
               tablefmt="simple", colalign=("right", "right", "right", "right", "right", "right")))
print(f"\nBest config: chunk_size={best[0]}, overlap={best[1]}, K={best[2]} (F1={best[5]})")
