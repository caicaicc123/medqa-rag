"""Validate cMedQA2 v1.1 artifacts and search split integrity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def positive_answer_ids(path: Path) -> set[str]:
    ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row.get("label", 0)) == 1:
                ids.add(row["answer_id"])
    return ids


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
        "--output", default=str(ROOT / "reports" / "v1.1_validation.json")
    )
    args = parser.parse_args()
    processed_dir = Path(args.processed_dir).resolve()
    index_dir = Path(args.index_dir).resolve()

    import faiss
    import numpy as np

    chunks_path = processed_dir / "chunks.jsonl"
    chunk_count = count_lines(chunks_path)

    connection = sqlite3.connect(index_dir / "cmedqa2.sqlite")
    try:
        sqlite_rows = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        unique_chunk_ids = connection.execute(
            "SELECT COUNT(DISTINCT chunk_id) FROM chunks"
        ).fetchone()[0]
    finally:
        connection.close()

    embeddings = np.load(index_dir / "cmedqa2.embeddings.npy", mmap_mode="r")
    full_index = faiss.read_index(str(index_dir / "cmedqa2.faiss"))
    answer_index = faiss.read_index(str(index_dir / "cmedqa2.eval_answers.faiss"))
    test_positive_answers = positive_answer_ids(
        processed_dir / "test_candidate_labels.jsonl"
    )
    answer_connection = sqlite3.connect(index_dir / "cmedqa2.eval_answers.sqlite")
    try:
        indexed_answer_ids = {
            row[0] for row in answer_connection.execute("SELECT answer_id FROM answers")
        }
    finally:
        answer_connection.close()
    missing_test_positive_answers = sorted(
        test_positive_answers - indexed_answer_ids
    )

    checks = {
        "chunk_count_matches_sqlite": chunk_count == sqlite_rows,
        "chunk_ids_unique": chunk_count == unique_chunk_ids,
        "embeddings_cover_all_chunks": embeddings.shape[0] == chunk_count,
        "full_index_contains_all_chunks": full_index.ntotal == chunk_count,
        "test_positive_answers_present": len(missing_test_positive_answers) == 0,
        "answer_index_matches_metadata": answer_index.ntotal
        == len(indexed_answer_ids),
    }
    report = {
        "version": "v1.1.0",
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "chunks": chunk_count,
            "sqlite_rows": sqlite_rows,
            "embedding_rows": int(embeddings.shape[0]),
            "embedding_dimension": int(embeddings.shape[1]),
            "full_index_rows": int(full_index.ntotal),
            "answer_eval_index_rows": int(answer_index.ntotal),
            "test_positive_answers": len(test_positive_answers),
            "missing_test_positive_answers": len(missing_test_positive_answers),
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

