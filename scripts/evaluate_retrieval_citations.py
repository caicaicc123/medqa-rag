"""Compute citation Precision/Recall/F1 for retrieval-only v1.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterator


ROOT = Path(__file__).resolve().parents[1]


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--details",
        default=str(ROOT / "artifacts" / "cmedqa2" / "retrieval_test_details.jsonl"),
    )
    parser.add_argument(
        "--metrics",
        default=str(ROOT / "reports" / "v1.1_retrieval_test_metrics.json"),
    )
    parser.add_argument(
        "--output", default=str(ROOT / "reports" / "metrics" / "v1.1.0.json")
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retrieval_report = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    precision_values = []
    recall_values = []
    f1_values = []
    total_predicted = 0
    total_relevant = 0
    total_true_positive = 0

    for row in iter_jsonl(Path(args.details)):
        predicted = set(row["top_answer_ids"][: args.top_k])
        relevant = set(row["relevant_answer_ids"])
        true_positive = predicted & relevant
        precision = len(true_positive) / len(predicted) if predicted else 0.0
        recall = len(true_positive) / len(relevant) if relevant else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        total_predicted += len(predicted)
        total_relevant += len(relevant)
        total_true_positive += len(true_positive)

    n = len(f1_values)
    micro_precision = total_true_positive / total_predicted if total_predicted else 0.0
    micro_recall = total_true_positive / total_relevant if total_relevant else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    metrics = retrieval_report["metrics"]
    report = {
        "version": "v1.1.0",
        "configuration": "bge_small_faiss_retrieval_only",
        "code_tag": "v1.1.0",
        "test_set": "cMedQA2 official test",
        "n_samples": n,
        "generation": {
            "available": False,
            "reason": "v1.1 only provides retrieval and does not generate answers",
        },
        "metrics": {
            "accuracy": None,
            "citation_precision": sum(precision_values) / n,
            "citation_recall": sum(recall_values) / n,
            "citation_f1": sum(f1_values) / n,
            "citation_precision_micro": micro_precision,
            "citation_recall_micro": micro_recall,
            "citation_f1_micro": micro_f1,
            "hallucination_rate": None,
            "refusal_accuracy": None,
            "recall_at_1": metrics["recall_at_1"],
            "recall_at_5": metrics["recall_at_5"],
            "recall_at_10": metrics["recall_at_10"],
            "mrr_at_10": metrics["mrr_at_10"],
            "avg_query_latency_seconds": metrics["avg_query_latency_seconds"],
            "avg_latency_seconds": metrics["avg_query_latency_seconds"],
        },
        "metric_scope": {
            "citation": f"top-{args.top_k} retrieved answer IDs",
            "accuracy": "N/A: no generated answers in v1.1",
            "hallucination_rate": "N/A: no generated answers in v1.1",
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

