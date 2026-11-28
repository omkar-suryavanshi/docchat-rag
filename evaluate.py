"""Benchmark the three retrieval modes on SQuAD v1.1 (validation set).

Every unique Wikipedia paragraph becomes one document. For each question we check
whether the paragraph that actually contains the answer is retrieved.

Metrics
  Recall@k : share of questions whose gold paragraph is in the top-k results
  MRR@10   : mean of 1/rank of the gold paragraph (0 if not in the top 10)

Usage:  python evaluate.py --questions 3000
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from docchat.retrieval import HybridRetriever, DenseIndex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = load_dataset("rajpurkar/squad", split="validation")
    contexts = sorted(set(ds["context"]))
    ctx_id = {c: i for i, c in enumerate(contexts)}
    pairs = [(q, ctx_id[c]) for q, c in zip(ds["question"], ds["context"])]
    random.Random(args.seed).shuffle(pairs)
    pairs = pairs[: args.questions]
    print(f"{len(contexts)} paragraphs, {len(pairs)} questions")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    retriever = HybridRetriever(contexts, DenseIndex(device=device))
    print(f"Indexed in {time.time() - t0:.1f}s on {device}")

    results = {}
    for mode in ["bm25", "dense", "hybrid"]:
        ranks, t0 = [], time.time()
        for q, gold in pairs:
            top = retriever.search(q, k=10, mode=mode)
            ranks.append(top.index(gold) + 1 if gold in top else None)
        ms = (time.time() - t0) / len(pairs) * 1000
        r = lambda k: float(np.mean([x is not None and x <= k for x in ranks]))
        mrr = float(np.mean([1 / x if x else 0 for x in ranks]))
        results[mode] = {"recall@1": r(1), "recall@3": r(3), "recall@5": r(5), "recall@10": r(10),
                         "mrr@10": mrr, "ms_per_query": ms}
        print(f"{mode:7s}  R@1={r(1):.3f}  R@5={r(5):.3f}  R@10={r(10):.3f}  MRR={mrr:.3f}  ({ms:.1f} ms/query)")

    out = Path("results") / "retrieval_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"dataset": "SQuAD v1.1 validation", "paragraphs": len(contexts),
                               "questions": len(pairs), "results": results}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
