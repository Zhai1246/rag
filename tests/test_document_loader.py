from pathlib import Path

import pytest

from rag_qa.document_loader import load_document


def test_loads_markdown_file():
    document = load_document(Path("tests/fixtures/sample.md"))

    assert document.file_name == "sample.md"
    assert "星河知识库" in document.text


def test_loads_text_file():
    document = load_document(Path("tests/fixtures/sample.txt"))

    assert document.file_name == "sample.txt"
    assert "玉兰项目" in document.text


def test_rejects_unsupported_file(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"not an image")

    with pytest.raises(ValueError, match="不支持的文件类型"):
        load_document(path)
