from app.rag.naive_rag import (
    build_rag_messages,
    cited_answer_ids,
    extract_citation_numbers,
    format_evidence,
)
from fastapi.testclient import TestClient

from app.main import app, inference, retriever


HITS = [
    {
        "answer_id": "101",
        "text": "问题：普通感冒。\n回答：多由病毒引起。",
        "score": 0.8,
    },
    {
        "answer_id": "202",
        "text": "问题：高血压。\n回答：需要监测血压。",
        "score": 0.7,
    },
]


def test_format_evidence_includes_ids():
    evidence = format_evidence(HITS)
    assert "[1] answer_id=101" in evidence
    assert "[2] answer_id=202" in evidence


def test_build_rag_messages_adds_evidence():
    messages = build_rag_messages(
        [{"role": "user", "content": "普通感冒怎么办？"}],
        HITS,
    )
    assert messages[0]["role"] == "system"
    assert "[1] answer_id=101" in messages[-1]["content"]


def test_extract_citations_and_map_answer_ids():
    answer = "普通感冒多由病毒引起[1]，但应结合医生意见[2]。"
    assert extract_citation_numbers(answer, 2) == {1, 2}
    assert cited_answer_ids(answer, HITS) == ["101", "202"]


def test_out_of_range_citation_is_ignored():
    assert extract_citation_numbers("结论[3]", 2) == set()


def test_rag_chat_streams_sources_and_used_citations(monkeypatch):
    def fake_search(query, top_k=None):
        return HITS[:top_k]

    async def fake_stream_chat(**kwargs):
        yield {"type": "start", "model": "local"}
        yield {"type": "delta", "content": "证据支持的结论[1]"}
        yield {"type": "done", "model": "local"}

    monkeypatch.setattr(retriever, "search", fake_search)
    monkeypatch.setattr(inference, "stream_chat", fake_stream_chat)
    response = TestClient(app).post(
        "/api/chat/stream",
        json={
            "messages": [{"role": "user", "content": "感冒怎么办？"}],
            "use_rag": True,
        },
    )
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.strip()]
    assert any('"type": "sources"' in line for line in lines)
    done = next(line for line in lines if '"type": "done"' in line)
    assert '"used_citation_ids": ["101"]' in done
