from fastapi.testclient import TestClient

from app.main import app, retriever


def test_retrieve_rejects_blank_query():
    client = TestClient(app)
    response = client.post("/api/retrieve", json={"query": "   "})
    assert response.status_code == 422


def test_retrieve_returns_search_results(monkeypatch):
    def fake_search(query, top_k=None):
        return [
            {
                "score": 0.82,
                "doc_id": "cmedqa-1-1",
                "chunk_id": "cmedqa-1-1-c00",
                "question_id": "1",
                "answer_id": "1",
                "question": "普通感冒需要使用抗生素吗？",
                "answer": "普通感冒通常由病毒引起。",
                "text": "问题：普通感冒需要使用抗生素吗？\n回答：普通感冒通常由病毒引起。",
                "source": "cMedQA2",
            }
        ][: top_k or 5]

    monkeypatch.setattr(retriever, "search", fake_search)
    client = TestClient(app)
    response = client.post(
        "/api/retrieve",
        json={"query": "感冒需要抗生素吗", "top_k": 1},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["results"][0]["doc_id"] == "cmedqa-1-1"

