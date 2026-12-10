"""Prompt and response helpers for the Naive RAG baseline."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Sequence, Set


RAG_SYSTEM_PROMPT = """你是中文医疗问答助手，系统已经完成检索并提供了编号证据。
你必须先检查并使用与问题直接相关的证据回答，不能声称“没有提供资料”。
只有当所有编号证据都与问题无关时，才说明现有证据不足。
每个支持回答的结论后必须使用 [1]、[2] 形式标注证据。
只能依据证据回答，不编造诊断、药物剂量或检查结果。
对于药物问题，可以总结证据中的适用场景、注意事项和就医提示，但不能给个体化处方。
禁止输出“每天几次、每次几片、连续几天”等用药频次、剂量或疗程方案。
回答简洁、准确，不要把引用编号单独作为回答正文。
只输出答案正文，不要重复用户问题、检索证据、“用户问题：”或“回答：”等标签。"""

COMPACT_RAG_SYSTEM_PROMPT = (
    "你是中文医疗问答助手。只依据编号证据回答；"
    "关键结论后必须标注 [n]；证据不足时明确说明。"
)


def clean_generated_answer(answer: str, question: str | None = None) -> str:
    """Remove prompt labels and echoed question text from generated output."""
    text = html.unescape(answer or "").replace("\r\n", "\n").strip()
    if re.match(r"^用户问题\s*[:：]", text):
        markers = list(
            re.finditer(r"(?:^|\n)\s*(?:回答|答复)\s*[:：]\s*", text)
        )
        if markers:
            text = text[markers[-1].end() :]
        else:
            text = re.sub(
                r"^用户问题\s*[:：][^\n]*\n?",
                "",
                text,
                count=1,
            )
            text = re.sub(r"^\s*(?:回答|答复)\s*[:：]\s*", "", text)
    else:
        text = re.sub(r"^\s*(?:回答|答复)\s*[:：]\s*", "", text)

    if question:
        escaped_question = re.escape(question.strip())
        text = re.sub(
            rf"^\s*{escaped_question}\s*(?:\n\s*)?",
            "",
            text,
            count=1,
        )
    return text.strip()


def format_evidence(
    hits: Sequence[Dict[str, Any]],
    max_evidence_chars: int = 1800,
    max_chars_per_hit: int | None = None,
) -> str:
    blocks = []
    used_chars = 0
    for number, hit in enumerate(hits, start=1):
        question = str(hit.get("question") or "").strip()
        answer = str(hit.get("answer") or hit.get("text") or "").strip()
        if max_chars_per_hit is not None and answer:
            text = (
                f"问：{question[:24]}\n答：{answer}"
                if question
                else f"答：{answer}"
            )
        else:
            text = (
                f"问题：{question}\n回答：{answer}"
                if question and answer
                else answer
            )
        if not text:
            continue
        remaining = max_evidence_chars - used_chars
        if remaining <= 0:
            break
        limit = remaining
        if max_chars_per_hit is not None:
            limit = min(limit, max_chars_per_hit)
        excerpt = text[:limit]
        used_chars += len(excerpt)
        if max_chars_per_hit is None:
            blocks.append(f"[{number}]\n{excerpt}")
        else:
            blocks.append(f"[{number}] {excerpt}")
    return "\n\n".join(blocks)


def build_rag_messages(
    messages: Sequence[Dict[str, str]],
    hits: Sequence[Dict[str, Any]],
    *,
    compact: bool = False,
    max_chars_per_hit: int = 80,
) -> List[Dict[str, str]]:
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("RAG request requires a final user message")
    question = messages[-1]["content"]
    evidence = format_evidence(
        hits,
        max_evidence_chars=500 if compact else 1800,
        max_chars_per_hit=max_chars_per_hit if compact else None,
    )
    if not evidence:
        evidence = "（未检索到可用证据）"
    if compact:
        user_content = (
            f"候选证据：\n{evidence}\n\n"
            f"问题：{question}\n"
            "依据证据简答，关键结论后标 [n]；证据不足时明确说明。"
        )
    else:
        user_content = (
            f"系统已经检索到以下候选证据：\n{evidence}\n\n"
            f"用户问题：\n{question}\n\n"
            "请先提取与问题直接相关的证据并作答；只有所有证据均无关时才说明证据不足。"
            "不得给出具体的服药次数、片数或疗程。"
            "只输出答案正文，不要重复问题或输出“用户问题：”“回答：”标签。"
            "关键结论后标注对应的 [n] 引用编号。"
        )
    history = [
        {"role": item["role"], "content": item["content"]}
        for item in messages[:-1]
        if item.get("role") in {"user", "assistant"}
    ]
    return [
        {
            "role": "system",
            "content": COMPACT_RAG_SYSTEM_PROMPT if compact else RAG_SYSTEM_PROMPT,
        },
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
