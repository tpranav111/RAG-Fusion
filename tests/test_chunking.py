from rag_fusion.data import chunk_text


def test_chunk_text_overlap():
    text = "abcdefghij"
    chunks = chunk_text(text, chunk_size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij"]


def test_chunk_text_exact_size():
    text = "abcd"
    chunks = chunk_text(text, chunk_size=4, overlap=0)
    assert chunks == ["abcd"]
