"""FAISS-backed cMedQA2 retriever."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from app.config import RetrievalOptions
from app.rag.lexical import LexicalRetriever
from app.rag.multi_channel import reciprocal_rank_fusion


class RetrievalUnavailable(RuntimeError):
    """Raised when index artifacts or the embedding model are unavailable."""


class MedicalRetriever:
    def __init__(self, config: RetrievalOptions) -> None:
        self.config = config
        self.index_dir = Path(config.index_dir)
        self.index_path = self.index_dir / "cmedqa2.faiss"
        self.metadata_path = self.index_dir / "cmedqa2.sqlite"
        self.lexical_path = self.index_dir / "cmedqa2.lexical.sqlite"
        self._model: Any = None
        self._index: Any = None
        self._lexical: LexicalRetriever | None = None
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
            from app.rag.bge import BGEEncoder
        except ImportError as exc:
            raise RetrievalUnavailable("Install faiss-cpu") from exc

        try:
            model = BGEEncoder(self.config.embedding_model_path, self.config.device)
            index = faiss.read_index(str(self.index_path))
        except Exception as exc:
            raise RetrievalUnavailable(f"Failed to load retrieval index: {exc}") from exc
        self._model = model
        self._index = index
        if self.config.multi_channel and self.lexical_path.is_file():
            self._lexical = LexicalRetriever(self.lexical_path)

    def search(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        top_k = max(1, min(top_k or self.config.top_k, 20))
        with self._lock:
            self._load()
            query_text = f"{self.config.query_prefix}{query.strip()}"
            import numpy as np

            vector = np.asarray(self._model.encode([query_text]), dtype="float32")
            candidate_k = top_k
            if self.config.multi_channel and self._lexical is not None:
                candidate_k = max(
                    top_k,
                    self.config.dense_candidates,
                    self.config.lexical_candidates,
                )
            scores, positions = self._index.search(vector, candidate_k)
            dense_ids = [
                int(position)
                for position in positions[0]
                if int(position) >= 0
            ]
            dense_scores = {
                int(position): float(score)
                for score, position in zip(scores[0], positions[0])
                if int(position) >= 0
            }
            lexical_hits = []
            lexical_scores: Dict[int, float] = {}
            if self.config.multi_channel and self._lexical is not None:
                lexical_hits = self._lexical.search(
                    query.strip(),
                    self.config.lexical_candidates,
                )
                lexical_scores = {
                    int(hit["row_id"]): float(hit["score"])
                    for hit in lexical_hits
                }

            selected_ids = dense_ids[:top_k]
            fused_records: Dict[int, dict] = {}
            if lexical_hits:
                fused = reciprocal_rank_fusion(
                    {
                        "dense": dense_ids,
                        "lexical": [
                            int(hit["row_id"]) for hit in lexical_hits
                        ],
                    },
                    limit=top_k,
                    rrf_k=self.config.rrf_k,
                    weights={
                        "dense": self.config.dense_weight,
                        "lexical": self.config.lexical_weight,
                    },
                )
                selected_ids = [int(item["row_id"]) for item in fused]
                fused_records = {
                    int(item["row_id"]): item for item in fused
                }

            connection = sqlite3.connect(self.metadata_path)
            connection.row_factory = sqlite3.Row
            try:
                rows = []
                for position in selected_ids:
                    record = connection.execute(
                        "SELECT * FROM chunks WHERE row_id = ?", (position,)
                    ).fetchone()
                    if record is None:
                        continue
                    fused = fused_records.get(position)
                    rows.append(
                        {
                            "score": (
                                float(fused["score"])
                                if fused is not None
                                else dense_scores.get(position, 0.0)
                            ),
                            "fusion_score": (
                                float(fused["score"]) if fused is not None else None
                            ),
                            "dense_score": dense_scores.get(position),
                            "lexical_score": lexical_scores.get(position),
                            "retrieval_channels": (
                                fused["retrieval_channels"]
                                if fused is not None
                                else ["dense"]
                            ),
                            "channel_ranks": (
                                fused["channel_ranks"]
                                if fused is not None
                                else {"dense": dense_ids.index(position) + 1}
                            ),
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

