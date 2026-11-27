"""Build full and leakage-free evaluation FAISS indexes for cMedQA2."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, Iterator, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def count_lines(path: Path) -> int:
    count = 0
    with path.open("rb") as handle:
        for _ in handle:
            count += 1
    return count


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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--stats-output", default=str(ROOT / "reports" / "v1.1_index_stats.json")
    )
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    chunks_path = processed_dir / "chunks.jsonl"
    stats_output = Path(args.stats_output).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)
    stats_output.parent.mkdir(parents=True, exist_ok=True)

    if not chunks_path.is_file():
        raise FileNotFoundError(
            "Missing processed chunks. Run scripts/prepare_cmedqa.py first."
        )

    try:
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "Install faiss-cpu and sentence-transformers first."
        ) from exc

    torch.set_num_threads(max(1, args.threads))
    model_source = Path(args.model_path)
    model = SentenceTransformer(
        str(model_source),
        device=args.device,
        local_files_only=model_source.exists(),
    )
    dimension = model.get_sentence_embedding_dimension()
    if not dimension:
        raise RuntimeError("Embedding model did not report an embedding dimension")

    total = count_lines(chunks_path)
    embeddings_path = index_dir / "cmedqa2.embeddings.npy"
    progress_path = index_dir / "embedding_progress.json"
    completed = 0 if args.no_resume else load_progress(progress_path)

    reusable = False
    if embeddings_path.is_file() and completed > 0:
        try:
            existing = np.load(embeddings_path, mmap_mode="r")
            reusable = existing.shape == (total, dimension)
        except (OSError, ValueError):
            reusable = False

    if reusable and completed >= total:
        print(f"Reusing completed embeddings: rows={total} dim={dimension}")
    else:
        if not reusable:
            completed = 0
        embeddings = np.lib.format.open_memmap(
            embeddings_path,
            mode="r+" if reusable else "w+",
            dtype="float32",
            shape=(total, dimension),
        )
        print(
            f"Embedding {total} chunks with {args.model_path} "
            f"device={args.device} batch={args.batch_size} resume={completed}"
        )
        started = time.perf_counter()
        pending_texts: List[str] = []
        pending_positions: List[int] = []
        batches_since_checkpoint = 0
        checkpoint_batches = max(1, 2560 // args.batch_size)

        for position, record in enumerate(iter_jsonl(chunks_path)):
            if position < completed:
                continue
            pending_texts.append(record["text"])
            pending_positions.append(position)
            if len(pending_texts) < args.batch_size and position != total - 1:
                continue

            vectors = model.encode(
                pending_texts,
                batch_size=args.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype("float32", copy=False)
            embeddings[pending_positions, :] = vectors
            completed = pending_positions[-1] + 1
            batches_since_checkpoint += 1
            if batches_since_checkpoint >= checkpoint_batches or completed == total:
                embeddings.flush()
                save_progress(progress_path, completed, total)
                batches_since_checkpoint = 0

            elapsed = time.perf_counter() - started
            if (
                completed % 10000 < args.batch_size
                or completed == total
            ):
                print(
                    f"embedded={completed}/{total} "
                    f"({completed * 100 / total:.2f}%) elapsed={elapsed:.1f}s",
                    flush=True,
                )
            pending_texts.clear()
            pending_positions.clear()

        save_progress(progress_path, total, total)
        embeddings.flush()
        del embeddings
        print("Embedding complete")

    embeddings = np.load(embeddings_path, mmap_mode="r")
    index = faiss.IndexFlatIP(dimension)
    add_batch_size = 10000
    for start in range(0, total, add_batch_size):
        end = min(total, start + add_batch_size)
        index.add(np.asarray(embeddings[start:end], dtype="float32"))
    if index.ntotal != total:
        raise RuntimeError(f"Full index rows {index.ntotal} != embeddings {total}")

    full_index_path = index_dir / "cmedqa2.faiss"
    faiss.write_index(index, str(full_index_path))

    metadata_path = index_dir / "cmedqa2.sqlite"
    processed_metadata = processed_dir / "cmedqa2.sqlite"
    if not processed_metadata.is_file():
        raise FileNotFoundError(f"Missing metadata database: {processed_metadata}")
    shutil.copy2(processed_metadata, metadata_path)

    report = {
        "version": "v1.1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": args.model_path,
        "device": args.device,
        "dimension": dimension,
        "normalized": True,
        "metric": "inner_product",
        "query_prefix": args.query_prefix,
        "full_index": {
            "path": str(full_index_path),
            "rows": int(index.ntotal),
            "bytes": full_index_path.stat().st_size,
        },
        "metadata": {
            "path": str(metadata_path),
            "bytes": metadata_path.stat().st_size,
        },
        "embeddings": {
            "path": str(embeddings_path),
            "bytes": embeddings_path.stat().st_size,
        },
    }
    stats_output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"stats={stats_output}")


if __name__ == "__main__":
    main()

