from rag_qa.models import LoadedDocument
from rag_qa.splitter import split_document


def test_splits_text_with_overlap(tmp_path):
    document = LoadedDocument(
        source_path=tmp_path / "sample.txt",
        file_name="sample.txt",
        text="abcdefghij",
    )

    chunks = split_document(document, chunk_size=4, overlap_size=1, doc_id="doc-1")

    assert [chunk.text for chunk in chunks] == ["abcd", "defg", "ghij"]
    assert chunks[0].id == "doc-1:0"
    assert chunks[1].chunk_index == 1


def test_rejects_overlap_not_smaller_than_chunk_size(tmp_path):
    document = LoadedDocument(
        source_path=tmp_path / "sample.txt",
        file_name="sample.txt",
        text="abcdef",
    )

    try:
        split_document(document, chunk_size=4, overlap_size=4, doc_id="doc-1")
    except ValueError as exc:
        assert "overlap_size 必须小于 chunk_size" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
