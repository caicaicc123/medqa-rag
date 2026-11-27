"""Build an answer-only corpus index for cMedQA2 candidate retrieval evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, Iterator, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_progress(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        return int(json.loads(path.read_text(encoding="utf-8"))["completed"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return 0


def save_progress(path: Path, completed: int, total: int) -> None:
    payload = json.dumps({"completed": completed, "total": total})
    for attempt in range(5):
        try:
            path.write_text(payload, encoding="utf-8")
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2)


def main() -> None:
    import argparse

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
    parser.add_argument("--device", default=os.getenv("BGE_DEVICE", "cuda"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--stats-output",
        default=str(ROOT / "reports" / "v1.1_answer_index_stats.json"),
    )
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    stats_output = Path(args.stats_output).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    try:
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Install faiss-cpu and sentence-transformers first."
        ) from exc

    answers = [
        item
        for item in iter_jsonl(processed_dir / "answers.jsonl")
        if item.get("content") and len(item["content"]) >= 10
    ]
    metadata_path = index_dir / "cmedqa2.eval_answers.sqlite"
    if metadata_path.exists():
        metadata_path.unlink()
    connection = sqlite3.connect(metadata_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(
        """
        CREATE TABLE answers (
            row_id INTEGER PRIMARY KEY,
            answer_id TEXT NOT NULL UNIQUE,
            question_id TEXT NOT NULL,
            answer TEXT NOT NULL
        )
        """
    )
    connection.executemany(
        "INSERT INTO answers(row_id, answer_id, question_id, answer) VALUES (?, ?, ?, ?)",
        [
            (row_id, item["answer_id"], item["question_id"], item["content"])
            for row_id, item in enumerate(answers)
        ],
    )
    connection.commit()
    connection.close()

    torch.set_num_threads(max(1, args.threads))
    model_source = Path(args.model_path)
    model = SentenceTransformer(
        str(model_source),
        device=args.device,
        local_files_only=model_source.exists(),
    )
    dimension = model.get_sentence_embedding_dimension()
    total = len(answers)
    embeddings_path = index_dir / "cmedqa2.eval_answers.embeddings.npy"
    progress_path = index_dir / "eval_answer_embedding_progress.json"
    completed = load_progress(progress_path)

    reusable = False
    if embeddings_path.is_file() and completed > 0:
        try:
            existing = np.load(embeddings_path, mmap_mode="r")
            reusable = existing.shape == (total, dimension)
        except (OSError, ValueError):
            reusable = False

    if reusable and completed >= total:
        print(f"Reusing completed answer embeddings: rows={total} dim={dimension}")
    else:
        if not reusable:
            completed = 0
        embeddings = np.lib.format.open_memmap(
            embeddings_path,
            mode="r+" if reusable else "w+",
            dtype="float32",
            shape=(total, dimension),
        )
        started = time.perf_counter()
        pending: List[int] = []
        for position in range(completed, total):
            pending.append(position)
            if len(pending) < args.batch_size and position != total - 1:
                continue
            texts = [answers[index]["content"] for index in pending]
            vectors = model.encode(
                texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32", copy=False)
            embeddings[pending, :] = vectors
            completed = pending[-1] + 1
            embeddings.flush()
            save_progress(progress_path, completed, total)
            if completed % 10000 < args.batch_size or completed == total:
                print(
                    f"embedded={completed}/{total} "
                    f"({completed * 100 / total:.2f}%) "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
            pending.clear()
        embeddings.flush()
        del embeddings

    embeddings = np.load(embeddings_path, mmap_mode="r")
    index = faiss.IndexFlatIP(dimension)
    for start in range(0, total, 10000):
        index.add(np.asarray(embeddings[start : start + 10000], dtype="float32"))
    index_path = index_dir / "cmedqa2.eval_answers.faiss"
    faiss.write_index(index, str(index_path))
    report = {
        "version": "v1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": args.model_path,
        "dimension": dimension,
        "rows": int(index.ntotal),
        "index_bytes": index_path.stat().st_size,
        "metadata_bytes": metadata_path.stat().st_size,
        "embeddings_bytes": embeddings_path.stat().st_size,
    }
    stats_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

