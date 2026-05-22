from pathlib import Path

from rag_qa.metadata_store import MetadataStore, hash_file


def test_hash_file_changes_with_content(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("first", encoding="utf-8")
    first_hash = hash_file(path)

    path.write_text("second", encoding="utf-8")
    second_hash = hash_file(path)

    assert first_hash != second_hash


def test_registers_and_lists_document(tmp_path):
    db_path = tmp_path / "app.db"
    store = MetadataStore(db_path)
    doc_id = store.upsert_document(
        file_name="doc.txt",
        source_path=Path("data/documents/doc.txt"),
        file_hash="abc123",
        chunk_count=3,
        status="success",
        error_message=None,
    )

    documents = store.list_documents()

    assert documents == [
        {
            "id": doc_id,
            "file_name": "doc.txt",
            "source_path": "data/documents/doc.txt",
            "file_hash": "abc123",
            "chunk_count": 3,
            "status": "success",
            "error_message": None,
        }
    ]


def test_detects_existing_hash(tmp_path):
    db_path = tmp_path / "app.db"
    store = MetadataStore(db_path)
    store.upsert_document(
        file_name="doc.txt",
        source_path=Path("data/documents/doc.txt"),
        file_hash="abc123",
        chunk_count=1,
        status="success",
        error_message=None,
    )

    assert store.find_success_by_hash("abc123") is not None
    assert store.find_success_by_hash("missing") is None
