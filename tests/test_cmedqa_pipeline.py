from app.rag.cmedqa import build_chunks, chunk_text, clean_text, is_valid_qa


def test_clean_text_removes_markup_and_normalizes_space():
    raw = "<p>头痛&nbsp;  恶心</p>\r\n\r\n请就医。"
    assert clean_text(raw) == "头痛 恶心\n请就医。"


def test_short_text_is_one_chunk():
    assert chunk_text("问题很短。回答也很短。", max_chars=500, overlap=80) == [
        "问题很短。回答也很短。"
    ]


def test_long_text_chunks_respect_limit_and_overlap():
    text = "".join(f"第{index}句用于测试分块。" for index in range(100))
    chunks = chunk_text(text, max_chars=100, overlap=20)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 100 for chunk in chunks)


def test_build_chunks_keeps_question_with_answer():
    chunks = list(build_chunks("头痛怎么办？", "建议先观察。", max_chars=500))
    assert chunks == [(0, "建议先观察。", "问题：头痛怎么办？\n回答：建议先观察。")]


def test_invalid_qa_rejects_empty_answer():
    assert not is_valid_qa("头痛怎么办", "")

