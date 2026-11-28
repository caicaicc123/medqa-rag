"""Prompt and response helpers for the Naive RAG baseline."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Set


RAG_SYSTEM_PROMPT = """你是中文医疗问答助手。
只能依据下方编号证据回答。每个支持回答的结论后必须使用 [1]、[2] 形式标注证据。
若证据不足，必须明确说明现有证据不足，不能编造诊断、药物剂量或检查结果。
回答简洁、准确，不要声称使用了未提供的资料。"""


def format_evidence(
    hits: Sequence[Dict[str, Any]],
    max_evidence_chars: int = 1800,
) -> str:
    blocks = []
    used_chars = 0
    for number, hit in enumerate(hits, start=1):
        text = str(hit.get("text") or hit.get("answer") or "").strip()
        if not text:
            continue
        remaining = max_evidence_chars - used_chars
        if remaining <= 0:
            break
        excerpt = text[:remaining]
        used_chars += len(excerpt)
        blocks.append(
            f"[{number}] answer_id={hit.get('answer_id', '')}\n{excerpt}"
        )
    return "\n\n".join(blocks)


def build_rag_messages(
    messages: Sequence[Dict[str, str]],
    hits: Sequence[Dict[str, Any]],
) -> List[Dict[str, str]]:
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("RAG request requires a final user message")
    question = messages[-1]["content"]
    evidence = format_evidence(hits)
    if not evidence:
        evidence = "（未检索到可用证据）"
    user_content = (
        f"问题：\n{question}\n\n"
        f"检索证据：\n{evidence}\n\n"
        "请严格依据证据作答，并在关键结论后标注引用编号。"
    )
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in messages[:-1]
        if item.get("role") in {"user", "assistant"}
    ]
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": user_content},
    ]


def extract_citation_numbers(answer: str, evidence_count: int) -> Set[int]:
    numbers = set()
    for value in re.findall(r"\[(\d+)\]", answer):
        number = int(value)
        if 1 <= number <= evidence_count:
            numbers.add(number)
    return numbers


def cited_answer_ids(
    answer: str,
    hits: Sequence[Dict[str, Any]],
) -> List[str]:
    numbers = extract_citation_numbers(answer, len(hits))
    return sorted(
        {
            str(hits[number - 1].get("answer_id"))
            for number in numbers
            if hits[number - 1].get("answer_id")
        }
    )
