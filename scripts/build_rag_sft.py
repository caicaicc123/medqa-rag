"""Build RAG-aware SFT records from the official cMedQA2 training split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, Iterator, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.bge import BGEEncoder  # noqa: E402
from app.rag.lexical import LexicalRetriever  # noqa: E402
from app.rag.multi_channel import reciprocal_rank_fusion  # noqa: E402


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
        "--bge-model-path",
        default="D:/Medical_Models/bge-small-zh-v1.5",
    )
    parser.add_argument("--bge-device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--retrieval-mode",
        choices=["dense", "multi_channel"],
        default="dense",
    )
    parser.add_argument("--dense-candidates", type=int, default=50)
    parser.add_argument("--lexical-candidates", type=int, default=50)
    parser.add_argument("--evidence-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--limit-questions", type=int, default=None)
    parser.add_argument(
        "--output",
        default=str(
            ROOT
            / "data"
            / "processed"
            / "cMedQA2"
            / "rag_sft_train.jsonl"
        ),
    )
    parser.add_argument(
        "--stats",
        default=str(
            ROOT
            / "artifacts"
            / "experiments"
            / "v1.6_rag_lora"
            / "rag_sft_stats.json"
        ),
    )
    args = parser.parse_args()

    try:
        import faiss
    except ImportError as exc:
        raise SystemExit("Install faiss-cpu first.") from exc

    processed = Path(args.processed_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    output_path = Path(args.output).resolve()
    stats_path = Path(args.stats).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    questions = {
        str(row["question_id"]): row["content"]
        for row in iter_jsonl(processed / "questions.jsonl")
    }
    answers = {
        str(row["answer_id"]): row["content"]
        for row in iter_jsonl(processed / "answers.jsonl")
    }
    positives: Dict[str, List[str]] = {}
    for row in iter_jsonl(processed / "train_positive_pairs.jsonl"):
        question_id = str(row.get("question_id", ""))
        answer_id = str(row.get("answer_id", ""))
        if (
            question_id in questions
            and answer_id in answers
            and answer_id not in positives.setdefault(question_id, [])
        ):
            positives[question_id].append(answer_id)
    question_ids = sorted(positives, key=int)
    if args.limit_questions is not None:
        question_ids = question_ids[: args.limit_questions]

    encoder = BGEEncoder(args.bge_model_path, device=args.bge_device)
    dense_index = faiss.read_index(str(index_dir / "cmedqa2.faiss"))
    lexical = (
        LexicalRetriever(index_dir / "cmedqa2.lexical.sqlite")
        if args.retrieval_mode == "multi_channel"
        else None
    )
    metadata = sqlite3.connect(index_dir / "cmedqa2.sqlite")
    metadata.row_factory = sqlite3.Row
    chunk_rows = {
        int(row["row_id"]): {
            "answer_id": str(row["answer_id"]),
            "question_id": str(row["question_id"]),
            "question": row["question"],
            "answer": row["answer"],
        }
        for row in metadata.execute(
            "SELECT row_id, answer_id, question_id, question, answer FROM chunks"
        )
    }
    query_prefix = "为这个句子生成表示以用于检索相关文章："
    written = 0
    try:
        with output_path.open("w", encoding="utf-8", newline="\n") as output:
            for start in range(0, len(question_ids), args.batch_size):
                batch_ids = question_ids[start : start + args.batch_size]
                vectors = np.asarray(
                    encoder.encode(
                        [
                            f"{query_prefix}{questions[question_id]}"
                            for question_id in batch_ids
                        ]
                    ),
                    dtype="float32",
                )
                scores, positions = dense_index.search(
                    vectors,
                    args.dense_candidates,
                )
                for row_index, question_id in enumerate(batch_ids):
                    dense_ids = [
                        int(position)
                        for position in positions[row_index]
                        if int(position) >= 0
                    ]
                    if lexical is not None:
                        lexical_hits = lexical.search(
                            questions[question_id],
                            args.lexical_candidates,
                        )
                        lexical_ids = [
                            int(hit["row_id"]) for hit in lexical_hits
                        ]
                        fused = reciprocal_rank_fusion(
                            {
                                "dense": dense_ids,
                                "lexical": lexical_ids,
                            },
                            limit=max(20, args.evidence_k * 4),
                            rrf_k=args.rrf_k,
                        )
                    else:
                        fused = [
                            {"row_id": row_id} for row_id in dense_ids
                        ]
                    contexts = []
                    seen_answer_ids = set()
                    for hit in fused:
                        record = chunk_rows.get(int(hit["row_id"]))
                        if record is None:
                            continue
                        source_question_id = record["question_id"]
                        answer_id = record["answer_id"]
                        if source_question_id == question_id:
                            continue
                        if answer_id in seen_answer_ids:
                            continue
                        seen_answer_ids.add(answer_id)
                        contexts.append(
                            {
                                "answer_id": answer_id,
                                "question": record["question"],
                                "answer": record["answer"],
                            }
                        )
                        if len(contexts) >= args.evidence_k - 1:
                            break

                    for answer_id in positives[question_id]:
                        evidence = [
                            {
                                "answer_id": answer_id,
                                "question": questions[question_id],
                                "answer": answers[answer_id],
                            },
                            *contexts,
                        ]
                        output.write(
                            json.dumps(
                                {
                                    "question_id": question_id,
                                    "question": questions[question_id],
                                    "answer_id": answer_id,
                                    "answer": answers[answer_id],
                                    "evidence": evidence,
                                },
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        written += 1
                print(
                    f"questions={min(start + len(batch_ids), len(question_ids))}"
                    f"/{len(question_ids)} records={written}",
                    flush=True,
                )
    finally:
        metadata.close()
        if lexical is not None:
            lexical.close()

    stats = {
        "version": "v1.6.0",
        "source_split": "train",
        "questions": len(question_ids),
        "records": written,
        "evidence_k": args.evidence_k,
        "retrieval_mode": args.retrieval_mode,
        "output": str(output_path),
        "bytes": output_path.stat().st_size,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
