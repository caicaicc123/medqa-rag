"""Medical retrieval components with lazy optional dependencies."""

from typing import Any

__all__ = ["MedicalRetriever", "RetrievalUnavailable", "get_retriever"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from app.rag import retriever

        return getattr(retriever, name)
    raise AttributeError(name)

