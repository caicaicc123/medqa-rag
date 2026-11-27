"""FAISS-backed cMedQA2 retriever."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from app.config import RetrievalOptions


class RetrievalUnavailable(RuntimeError):
    """Raised when index artifacts or the embedding model are unavailable."""


class MedicalRetriever:
    def __init__(self, config: RetrievalOptions) -> None:
        self.config = config
        self.index_dir = Path(config.index_dir)
        self.index_path = self.index_dir / "cmedqa2.faiss"
        self.metadata_path = self.index_dir / "cmedqa2.sqlite"
        self._model: Any = None
        self._index: Any = None
        self._lock = threading.RLock()

    @property
    def ready(self) -> bool:
        return (
            self.config.enabled
            and self.index_path.is_file()
            and self.metadata_path.is_file()
            and (
                Path(self.config.embedding_model_path).exists()
                or "/" in self.config.embedding_model_path
            )
        )

    def _load(self) -> None:
        if self._model is not None and self._index is not None:
            return
        if not self.config.enabled:
            raise RetrievalUnavailable("RAG retrieval is disabled")
        if not self.index_path.is_file() or not self.metadata_path.is_file():
            raise RetrievalUnavailable(
                "FAISS index is missing; run scripts/build_index.py first"
            )
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RetrievalUnavailable(
                "Install faiss-cpu and sentence-transformers"
            ) from exc

        try:
            model = SentenceTransformer(
                self.config.embedding_model_path,
                device=self.config.device,
                local_files_only=Path(self.config.embedding_model_path).exists(),
            )
            index = faiss.read_index(str(self.index_path))
        except Exception as exc:
            raise RetrievalUnavailable(f"Failed to load retrieval index: {exc}") from exc
        self._model = model
        self._index = index

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        top_k = max(1, min(top_k or self.config.top_k, 20))
        with self._lock:
            self._load()
            query_text = f"{self.config.query_prefix}{query.strip()}"
            vector = self._model.encode(
                [query_text],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            scores, positions = self._index.search(vector, top_k)

            connection = sqlite3.connect(self.metadata_path)
            connection.row_factory = sqlite3.Row
            try:
                rows = []
                for score, position in zip(scores[0], positions[0]):
                    if int(position) < 0:
                        continue
                    record = connection.execute(
                        "SELECT * FROM chunks WHERE row_id = ?", (int(position),)
                    ).fetchone()
                    if record is None:
                        continue
                    rows.append(
                        {
                            "score": float(score),
                            "doc_id": record["doc_id"],
                            "chunk_id": record["chunk_id"],
                            "question_id": record["question_id"],
                            "answer_id": record["answer_id"],
                            "question": record["question"],
                            "answer": record["answer"],
                            "text": record["text"],
                            "source": record["source"],
                        }
                    )
                return rows
            finally:
                connection.close()


_retriever: Optional[MedicalRetriever] = None


def get_retriever(config: RetrievalOptions) -> MedicalRetriever:
    global _retriever
    if _retriever is None:
        _retriever = MedicalRetriever(config)
    return _retriever

