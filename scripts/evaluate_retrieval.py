"""Evaluate cMedQA2 candidate retrieval over the complete answer corpus."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Iterator, List


ROOT = Path(__file__).resolve().parents[1]


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        default=str(ROOT / "data" / "processed" / "cMedQA2"),
    )
    parser.add_argument(
        "--index-dir",
        default=str(ROOT / "artifacts" / "cmedqa2"),
    )
    parser.add_argument(
        "--model-path",
        default=os.getenv(
            "BGE_MODEL_PATH", "D:/Medical_Models/bge-small-zh-v1.5"
        ),
    )
    parser.add_argument(
        "--query-prefix",
        default="为这个句子生成表示以用于检索相关文章：",
    )
    parser.add_argument("--device", default=os.getenv("BGE_DEVICE", "cpu"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument(
        "--output", default=str(ROOT / "reports" / "v1.1_retrieval_metrics.json")
    )
    parser.add_argument(
        "--details-output",
        default=None,
        help="Optional JSONL path for per-query retrieval details",
    )
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    questions = {
        item["question_id"]: item["content"]
        for item in iter_jsonl(processed_dir / "questions.jsonl")
    }
    relevant_by_question: Dict[str, set[str]] = {}
    for label in iter_jsonl(processed_dir / f"{args.split}_candidate_labels.jsonl"):
        if label["label"] == 1:
            relevant_by_question.setdefault(label["question_id"], set()).add(
                label["answer_id"]
            )
    queries = [
        {
            "question_id": question_id,
            "query": questions[question_id],
            "relevant_answer_ids": sorted(answer_ids),
        }
        for question_id, answer_ids in relevant_by_question.items()
        if question_id in questions and answer_ids
    ]

    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Install faiss-cpu, numpy, and sentence-transformers first."
        ) from exc

    connection = sqlite3.connect(index_dir / "cmedqa2.eval_answers.sqlite")
    try:
        answer_ids = [
            row[0]
            for row in connection.execute(
                "SELECT answer_id FROM answers ORDER BY row_id"
            )
        ]
    finally:
        connection.close()

    model_source = Path(args.model_path)
    model = SentenceTransformer(
        str(model_source),
        device=args.device,
        local_files_only=model_source.exists(),
    )
    index = faiss.read_index(str(index_dir / "cmedqa2.eval_answers.faiss"))
    if index.ntotal != len(answer_ids):
        raise RuntimeError(
            f"Answer metadata rows {len(answer_ids)} != index {index.ntotal}"
        )

    top_k = 10
    recalls = {1: [], 5: [], 10: []}
    reciprocal_ranks: List[float] = []
    details = []
    started = time.perf_counter()

    for start in range(0, len(queries), args.batch_size):
        batch = queries[start : start + args.batch_size]
        texts = [f"{args.query_prefix}{item['query']}" for item in batch]
        vectors = model.encode(
            texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32", copy=False)
        query_started = time.perf_counter()
        scores, positions = index.search(vectors, top_k)
        query_elapsed = time.perf_counter() - query_started

        for item, row_scores, row_positions in zip(batch, scores, positions):
            relevant = set(item["relevant_answer_ids"])
            ranked_answer_ids = [
                answer_ids[int(position)]
                for position in row_positions
                if int(position) >= 0
            ]
            first_rank = next(
                (
                    rank
                    for rank, answer_id in enumerate(ranked_answer_ids, start=1)
                    if answer_id in relevant
                ),
                None,
            )
            for k in recalls:
                recalls[k].append(
                    float(
                        any(
                            answer_id in relevant
                            for answer_id in ranked_answer_ids[:k]
                        )
                    )
                )
            reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
            details.append(
                {
                    "question_id": item["question_id"],
                    "query": item["query"],
                    "relevant_answer_ids": item["relevant_answer_ids"],
                    "top_answer_ids": ranked_answer_ids,
                    "top_scores": [float(score) for score in row_scores],
                    "first_relevant_rank": first_rank,
                    "latency_seconds": query_elapsed / max(1, len(batch)),
                }
            )

        completed = min(len(queries), start + len(batch))
        if completed % 400 == 0 or completed == len(queries):
            print(f"evaluated={completed}/{len(queries)}", flush=True)

    metrics = {
        "version": "v1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "cMedQA2",
        "split": args.split,
        "n_queries": len(queries),
        "corpus_rows": int(index.ntotal),
        "embedding_model": args.model_path,
        "metric_scope": "full_answer_corpus",
        "top_k": top_k,
        "recall_at_1": sum(recalls[1]) / len(recalls[1]),
        "recall_at_5": sum(recalls[5]) / len(recalls[5]),
        "recall_at_10": sum(recalls[10]) / len(recalls[10]),
        "mrr_at_10": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "avg_query_latency_seconds": (
            sum(item["latency_seconds"] for item in details) / len(details)
        ),
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"metrics": metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.details_output:
        details_output = Path(args.details_output).resolve()
        details_output.parent.mkdir(parents=True, exist_ok=True)
        with details_output.open("w", encoding="utf-8", newline="\n") as handle:
            for detail in details:
                handle.write(
                    json.dumps(detail, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
        print(f"details={details_output}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"report={output}")


if __name__ == "__main__":
    main()

