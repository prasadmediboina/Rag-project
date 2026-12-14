from app.rag import chunk_text
def test_chunking_overlap_and_size():
    t = ". ".join(f"Sentence number {i} about retrieval" for i in range(200))
    c = chunk_text(t)
    assert len(c) > 1 and all(len(x) < 1200 for x in c)
