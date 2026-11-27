"""Prepare the complete cMedQA2 dataset for retrieval and evaluation."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.cmedqa import build_chunks, clean_text, is_valid_qa  # noqa: E402


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
            count += 1
    return count


def iter_csv_member(zip_path: Path, member: str) -> Iterator[Dict[str, str]]:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            yield from csv.DictReader(text)


def iter_candidate_member(
    zip_path: Path, member: str, train: bool = False
) -> Iterator[Dict[str, str]]:
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.reader(text)
            header = next(reader)
            expected = (
                ["question_id", "pos_ans_id", "neg_ans_id"]
                if train
                else ["question_id", "ans_id", "cnt", "label"]
            )
            if header != expected:
                raise ValueError(f"Unexpected candidate header in {member}: {header}")
            for values in reader:
                if len(values) == len(expected):
                    yield dict(zip(expected, values))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_database(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        """
        CREATE TABLE chunks (
            row_id INTEGER PRIMARY KEY,
            doc_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL UNIQUE,
            question_id TEXT NOT NULL,
            answer_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            text TEXT NOT NULL,
            source TEXT NOT NULL,
            chunk_index INTEGER NOT NULL
        )
        """
    )
    connection.execute("CREATE INDEX idx_chunks_question_id ON chunks(question_id)")
    return connection


def load_questions_and_answers(
    raw_dir: Path,
    output_dir: Path,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Any]]:
    questions: Dict[str, str] = {}
    answers: Dict[str, str] = {}
    duplicate_questions = 0
    duplicate_answers = 0

    def question_rows() -> Iterator[Dict[str, Any]]:
        nonlocal duplicate_questions
        for row in iter_csv_member(raw_dir / "question.zip", "question.csv"):
            question_id = row["question_id"].strip()
            question = clean_text(row["content"])
            if question_id in questions:
                duplicate_questions += 1
                continue
            questions[question_id] = question
            yield {"question_id": question_id, "content": question}

    def answer_rows() -> Iterator[Dict[str, Any]]:
        nonlocal duplicate_answers
        for row in iter_csv_member(raw_dir / "answer.zip", "answer.csv"):
            answer_id = row["ans_id"].strip()
            question_id = row["question_id"].strip()
            answer = clean_text(row["content"])
            if answer_id in answers:
                duplicate_answers += 1
                continue
            answers[answer_id] = answer
            yield {
                "answer_id": answer_id,
                "question_id": question_id,
                "content": answer,
            }

    question_count = write_jsonl(output_dir / "questions.jsonl", question_rows())
    answer_count = write_jsonl(output_dir / "answers.jsonl", answer_rows())
    return questions, answers, {
        "questions_written": question_count,
        "answers_written": answer_count,
        "duplicate_question_ids": duplicate_questions,
        "duplicate_answer_ids": duplicate_answers,
    }


def load_positive_pairs(raw_dir: Path, output_dir: Path) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    positive_pairs = set()
    candidate_rows = 0
    invalid_rows = 0
    for row in iter_candidate_member(
        raw_dir / "train_candidates.zip", "train_candidates.txt", train=True
    ):
        candidate_rows += 1
        question_id = row["question_id"].strip()
        answer_id = row["pos_ans_id"].strip()
        if question_id and answer_id:
            positive_pairs.add((question_id, answer_id))
        else:
            invalid_rows += 1

    ordered = sorted(positive_pairs, key=lambda pair: (int(pair[0]), int(pair[1])))
    write_jsonl(
        output_dir / "train_positive_pairs.jsonl",
        (
            {"question_id": question_id, "answer_id": answer_id}
            for question_id, answer_id in ordered
        ),
    )
    return ordered, {
        "train_candidate_rows": candidate_rows,
        "invalid_candidate_rows": invalid_rows,
        "unique_positive_pairs": len(ordered),
        "unique_questions": len({question_id for question_id, _ in ordered}),
    }


def export_candidate_labels(
    raw_dir: Path,
    output_dir: Path,
    split: str,
) -> Dict[str, int]:
    rows = 0
    positive_rows = 0
    questions = set()
    path = output_dir / f"{split}_candidate_labels.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in iter_candidate_member(
            raw_dir / f"{split}_candidates.zip", f"{split}_candidates.txt"
        ):
            rows += 1
            positive_rows += int(row["label"]) == 1
            questions.add(row["question_id"])
            record = {
                "question_id": row["question_id"],
                "answer_id": row["ans_id"],
                "candidate_index": int(row["cnt"]),
                "label": int(row["label"]),
            }
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    return {
        "candidate_rows": rows,
        "positive_candidate_rows": positive_rows,
        "unique_questions": len(questions),
    }


def write_documents_and_chunks(
    positive_pairs: Sequence[Tuple[str, str]],
    questions: Dict[str, str],
    answers: Dict[str, str],
    output_dir: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    min_question_chars: int,
    min_answer_chars: int,
) -> Dict[str, Any]:
    stats = {
        "input_positive_pairs": len(positive_pairs),
        "missing_question_or_answer": 0,
        "invalid_qa": 0,
        "duplicate_normalized_qa": 0,
        "documents": 0,
        "chunks": 0,
    }
    seen_qa = set()
    valid_documents: List[Tuple[str, str, str, str, str]] = []
    for question_id, answer_id in positive_pairs:
        question = questions.get(question_id, "")
        answer = answers.get(answer_id, "")
        if not question or not answer:
            stats["missing_question_or_answer"] += 1
            continue
        if not is_valid_qa(question, answer, min_question_chars, min_answer_chars):
            stats["invalid_qa"] += 1
            continue
        dedup_key = (question, answer)
        if dedup_key in seen_qa:
            stats["duplicate_normalized_qa"] += 1
            continue
        seen_qa.add(dedup_key)
        valid_documents.append(
            (
                f"cmedqa-{question_id}-{answer_id}",
                question_id,
                answer_id,
                question,
                answer,
            )
        )

    sqlite_path = output_dir / "cmedqa2.sqlite"
    connection = prepare_database(sqlite_path)
    insert_sql = (
        "INSERT INTO chunks(row_id, doc_id, chunk_id, question_id, answer_id, "
        "question, answer, text, source, chunk_index) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    row_id = 0
    started = time.perf_counter()

    documents_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    with (
        documents_path.open("w", encoding="utf-8", newline="\n") as docs_handle,
        chunks_path.open("w", encoding="utf-8", newline="\n") as chunks_handle,
    ):
        for doc_id, question_id, answer_id, question, answer in valid_documents:
            doc = {
                "doc_id": doc_id,
                "question_id": question_id,
                "answer_id": answer_id,
                "question": question,
                "answer": answer,
                "source": "cMedQA2",
            }
            docs_handle.write(
                json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stats["documents"] += 1

            for chunk_index, answer_excerpt, retrieval_text in build_chunks(
                question,
                answer,
                max_chars=chunk_size,
                overlap=chunk_overlap,
            ):
                chunk_id = f"{doc_id}-c{chunk_index:02d}"
                record = {
                    "row_id": row_id,
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "question_id": question_id,
                    "answer_id": answer_id,
                    "question": question,
                    "answer": answer_excerpt,
                    "text": retrieval_text,
                    "source": "cMedQA2",
                    "chunk_index": chunk_index,
                }
                connection.execute(
                    insert_sql,
                    (
                        row_id,
                        doc_id,
                        chunk_id,
                        question_id,
                        answer_id,
                        question,
                        answer_excerpt,
                        retrieval_text,
                        "cMedQA2",
                        chunk_index,
                    ),
                )
                chunks_handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                stats["chunks"] += 1
                row_id += 1

            if stats["documents"] % 10000 == 0:
                connection.commit()
                elapsed = time.perf_counter() - started
                print(
                    f"processed_docs={stats['documents']} chunks={stats['chunks']} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

    connection.commit()
    connection.close()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "cMedQA2"))
    parser.add_argument(
        "--output-dir", default=str(ROOT / "data" / "processed" / "cMedQA2")
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--min-question-chars", type=int, default=2)
    parser.add_argument("--min-answer-chars", type=int, default=10)
    parser.add_argument(
        "--stats-output", default=str(ROOT / "reports" / "v1.1_data_stats.json")
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    stats_output = Path(args.stats_output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    questions, answers, qa_stats = load_questions_and_answers(raw_dir, output_dir)
    positive_pairs, pair_stats = load_positive_pairs(raw_dir, output_dir)
    dev_stats = export_candidate_labels(raw_dir, output_dir, "dev")
    test_stats = export_candidate_labels(raw_dir, output_dir, "test")
    document_stats = write_documents_and_chunks(
        positive_pairs,
        questions,
        answers,
        output_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_question_chars=args.min_question_chars,
        min_answer_chars=args.min_answer_chars,
    )

    raw_files = {}
    for path in sorted(raw_dir.glob("*.zip")):
        raw_files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }

    report = {
        "version": "v1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "dataset": "cMedQA2",
        "raw_files": raw_files,
        "qa": qa_stats,
        "pairs": pair_stats,
        "dev": dev_stats,
        "test": test_stats,
        "processing": {
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            "min_question_chars": args.min_question_chars,
            "min_answer_chars": args.min_answer_chars,
            **document_stats,
        },
        "outputs": {
            "documents": str(output_dir / "documents.jsonl"),
            "chunks": str(output_dir / "chunks.jsonl"),
            "metadata": str(output_dir / "cmedqa2.sqlite"),
        },
    }
    stats_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["processing"], ensure_ascii=False, indent=2))
    print(f"stats={stats_output}")


if __name__ == "__main__":
    main()

