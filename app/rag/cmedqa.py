"""Text normalization and Chinese-aware chunking for cMedQA2."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Iterator


_HTML_TAG = re.compile(r"<[^>]+>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")
_SENTENCE_BOUNDARY = set("。！？；!?;\n")


def clean_text(value: str) -> str:
    """Normalize public QA text while preserving meaningful Chinese punctuation."""
    text = html.unescape(value or "")
    text = unicodedata.normalize("NFKC", text)
    text = _HTML_TAG.sub(" ", text)
    text = _CONTROL.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def is_valid_qa(
    question: str,
    answer: str,
    min_question_chars: int = 2,
    min_answer_chars: int = 10,
) -> bool:
    return (
        len(question) >= min_question_chars
        and len(answer) >= min_answer_chars
        and question != answer
    )


def chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Split text near sentence boundaries with a character-level overlap."""
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < max_chars")

    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    minimum_boundary = max_chars * 3 // 5

    while start < len(normalized):
        hard_end = min(len(normalized), start + max_chars)
        end = hard_end
        if hard_end < len(normalized):
            for index in range(hard_end - 1, start + minimum_boundary - 1, -1):
                if normalized[index] in _SENTENCE_BOUNDARY:
                    end = index + 1
                    break

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)

    return chunks


def build_chunks(
    question: str,
    answer: str,
    max_chars: int = 500,
    overlap: int = 80,
) -> Iterator[tuple[int, str, str]]:
    """Yield chunk index, answer excerpt, and retrieval text."""
    for chunk_index, answer_excerpt in enumerate(
        chunk_text(answer, max_chars=max_chars, overlap=overlap)
    ):
        retrieval_text = f"问题：{question}\n回答：{answer_excerpt}"
        yield chunk_index, answer_excerpt, retrieval_text

