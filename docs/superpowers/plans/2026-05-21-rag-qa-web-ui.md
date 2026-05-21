# RAG QA Web UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local-first Gradio RAG question-answering app where users upload `.txt`, `.md`, and `.pdf` documents, index them into Chroma, ask questions in a browser, and receive grounded answers with source snippets.

**Architecture:** The app uses focused Python modules for configuration, document loading, chunking, metadata persistence, embeddings, Chroma storage, retrieval, LLM calls, and Gradio UI. The UI calls stable service functions and does not contain RAG internals, so the same core can later support FastAPI, Streamlit, or CLI entry points.

**Tech Stack:** Python, Gradio, ChromaDB, SQLite, pypdf, sentence-transformers, OpenAI SDK, requests for Ollama, pytest.

---

## File Structure

Create these files:

- `pyproject.toml`: project metadata, dependencies, and pytest configuration.
- `.env.example`: safe example configuration without secrets.
- `.gitignore`: ignore local data, environment files, caches, and virtual environments.
- `rag_qa/__init__.py`: package marker.
- `rag_qa/config.py`: typed runtime configuration loaded from environment variables.
- `rag_qa/models.py`: shared dataclasses for loaded documents, chunks, retrieval results, and generated answers.
- `rag_qa/document_loader.py`: text extraction for `.txt`, `.md`, and `.pdf`.
- `rag_qa/splitter.py`: deterministic text chunking with overlap.
- `rag_qa/metadata_store.py`: SQLite document metadata storage and hash-based deduplication.
- `rag_qa/embeddings.py`: local sentence-transformers embedding wrapper.
- `rag_qa/vector_store.py`: Chroma persistence and similarity search.
- `rag_qa/indexer.py`: orchestration for saving uploaded files, loading text, chunking, embedding, and writing stores.
- `rag_qa/retriever.py`: question embedding and top-k retrieval service.
- `rag_qa/llm.py`: OpenAI and Ollama provider implementations.
- `rag_qa/qa_chain.py`: prompt construction and answer generation with sources.
- `rag_qa/app.py`: Gradio Web UI.
- `tests/fixtures/sample.md`: small Markdown document fixture.
- `tests/fixtures/sample.txt`: small text document fixture.
- `tests/test_document_loader.py`: loader behavior tests.
- `tests/test_splitter.py`: chunking behavior tests.
- `tests/test_metadata_store.py`: SQLite metadata tests.
- `tests/test_qa_chain.py`: prompt and insufficient-context behavior tests.
- `eval/questions.yaml`: manual evaluation question set.

---

### Task 1: Project Skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `rag_qa/__init__.py`
- Create: `tests/fixtures/sample.md`
- Create: `tests/fixtures/sample.txt`
- Create: `eval/questions.yaml`

- [ ] **Step 1: Create project metadata**

Create `pyproject.toml` with this content:

```toml
[project]
name = "rag-qa"
version = "0.1.0"
description = "Local-first RAG QA app with Gradio and Chroma"
requires-python = ">=3.10"
dependencies = [
  "chromadb>=0.5.0",
  "gradio>=4.44.0",
  "openai>=1.40.0",
  "pypdf>=4.2.0",
  "python-dotenv>=1.0.1",
  "pyyaml>=6.0.2",
  "requests>=2.32.0",
  "sentence-transformers>=3.0.0"
]

[project.optional-dependencies]
dev = [
  "pytest>=8.2.0"
]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

- [ ] **Step 2: Create safe environment example**

Create `.env.example` with this content:

```bash
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
LLM_PROVIDER=ollama
OPENAI_API_KEY=
OPENAI_MODEL=gpt-3.5-turbo
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
CHUNK_SIZE=700
OVERLAP_SIZE=100
TOP_K=4
CHROMA_PATH=data/chroma
SQLITE_PATH=data/app.db
DOCUMENTS_PATH=data/documents
```

- [ ] **Step 3: Create git ignore rules**

Create `.gitignore` with this content:

```gitignore
.env
.venv/
__pycache__/
.pytest_cache/
*.pyc
data/
```

- [ ] **Step 4: Create package marker**

Create `rag_qa/__init__.py` with this content:

```python
__all__ = []
```

- [ ] **Step 5: Create test fixtures**

Create `tests/fixtures/sample.md` with this content:

```markdown
# 产品说明

星河知识库支持上传 PDF、Markdown 和纯文本文件。
系统会基于用户上传的文档回答问题，并在答案中展示来源。
```

Create `tests/fixtures/sample.txt` with this content:

```text
玉兰项目的上线时间是 2026 年 6 月。
项目负责人是林晓。
```

- [ ] **Step 6: Create manual evaluation set**

Create `eval/questions.yaml` with this content:

```yaml
questions:
  - question: "星河知识库支持哪些文件类型？"
    expected_source: "sample.md"
    expected_basis: "PDF、Markdown 和纯文本文件"
  - question: "玉兰项目什么时候上线？"
    expected_source: "sample.txt"
    expected_basis: "2026 年 6 月"
  - question: "文档里有没有提到财务预算？"
    expected_source: null
    expected_basis: "根据已导入文档无法确定"
```

- [ ] **Step 7: Install dependencies**

Run:

```bash
python -m pip install -e ".[dev]"
```

Expected: command exits with code 0 and installs the package plus pytest.

- [ ] **Step 8: Commit**

Run:

```bash
git add pyproject.toml .env.example .gitignore rag_qa/__init__.py tests/fixtures/sample.md tests/fixtures/sample.txt eval/questions.yaml
git commit -m "chore: scaffold rag qa project"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 2: Configuration and Shared Models

**Files:**
- Create: `rag_qa/config.py`
- Create: `rag_qa/models.py`
- Test: no dedicated test; these are exercised by later tests.

- [ ] **Step 1: Create shared dataclasses**

Create `rag_qa/models.py` with this content:

```python
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoadedDocument:
    source_path: Path
    file_name: str
    text: str


@dataclass(frozen=True)
class TextChunk:
    id: str
    doc_id: str
    text: str
    chunk_index: int
    source_name: str


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source_name: str
    chunk_index: int
    distance: float | None = None


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[RetrievedChunk]
```

- [ ] **Step 2: Create environment configuration loader**

Create `rag_qa/config.py` with this content:

```python
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    embedding_model: str
    llm_provider: str
    openai_api_key: str | None
    openai_model: str
    ollama_base_url: str
    ollama_model: str
    chunk_size: int
    overlap_size: int
    top_k: int
    chroma_path: Path
    sqlite_path: Path
    documents_path: Path


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"),
        llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        chunk_size=_get_int("CHUNK_SIZE", 700),
        overlap_size=_get_int("OVERLAP_SIZE", 100),
        top_k=_get_int("TOP_K", 4),
        chroma_path=Path(os.getenv("CHROMA_PATH", "data/chroma")),
        sqlite_path=Path(os.getenv("SQLITE_PATH", "data/app.db")),
        documents_path=Path(os.getenv("DOCUMENTS_PATH", "data/documents")),
    )
```

- [ ] **Step 3: Run syntax check**

Run:

```bash
python -m compileall rag_qa
```

Expected: command exits with code 0.

- [ ] **Step 4: Commit**

Run:

```bash
git add rag_qa/config.py rag_qa/models.py
git commit -m "feat: add configuration and shared models"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 3: Document Loader

**Files:**
- Create: `rag_qa/document_loader.py`
- Create: `tests/test_document_loader.py`

- [ ] **Step 1: Write failing loader tests**

Create `tests/test_document_loader.py` with this content:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_document_loader.py -v
```

Expected: FAIL because `rag_qa.document_loader` does not exist.

- [ ] **Step 3: Implement document loader**

Create `rag_qa/document_loader.py` with this content:

```python
from pathlib import Path

from pypdf import PdfReader

from rag_qa.models import LoadedDocument


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document(path: Path) -> LoadedDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型: {suffix}")

    if suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8")

    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"文档没有可读取文本: {path.name}")

    return LoadedDocument(source_path=path, file_name=path.name, text=cleaned)


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)
```

- [ ] **Step 4: Run loader tests**

Run:

```bash
pytest tests/test_document_loader.py -v
```

Expected: PASS for all three tests.

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_qa/document_loader.py tests/test_document_loader.py
git commit -m "feat: load supported document files"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 4: Text Splitter

**Files:**
- Create: `rag_qa/splitter.py`
- Create: `tests/test_splitter.py`

- [ ] **Step 1: Write failing splitter tests**

Create `tests/test_splitter.py` with this content:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_splitter.py -v
```

Expected: FAIL because `rag_qa.splitter` does not exist.

- [ ] **Step 3: Implement splitter**

Create `rag_qa/splitter.py` with this content:

```python
from rag_qa.models import LoadedDocument, TextChunk


def split_document(
    document: LoadedDocument,
    chunk_size: int,
    overlap_size: int,
    doc_id: str,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap_size < 0:
        raise ValueError("overlap_size 不能小于 0")
    if overlap_size >= chunk_size:
        raise ValueError("overlap_size 必须小于 chunk_size")

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    step = chunk_size - overlap_size
    text = document.text

    while start < len(text):
        chunk_text = text[start : start + chunk_size].strip()
        if chunk_text:
            chunks.append(
                TextChunk(
                    id=f"{doc_id}:{index}",
                    doc_id=doc_id,
                    text=chunk_text,
                    chunk_index=index,
                    source_name=document.file_name,
                )
            )
            index += 1
        start += step

    return chunks
```

- [ ] **Step 4: Run splitter tests**

Run:

```bash
pytest tests/test_splitter.py -v
```

Expected: PASS for both tests.

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_qa/splitter.py tests/test_splitter.py
git commit -m "feat: split documents into overlapping chunks"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 5: SQLite Metadata Store

**Files:**
- Create: `rag_qa/metadata_store.py`
- Create: `tests/test_metadata_store.py`

- [ ] **Step 1: Write failing metadata tests**

Create `tests/test_metadata_store.py` with this content:

```python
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
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_metadata_store.py -v
```

Expected: FAIL because `rag_qa.metadata_store` does not exist.

- [ ] **Step 3: Implement metadata store**

Create `rag_qa/metadata_store.py` with this content:

```python
import hashlib
import sqlite3
from pathlib import Path
from uuid import uuid4


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MetadataStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash)"
            )

    def upsert_document(
        self,
        file_name: str,
        source_path: Path,
        file_hash: str,
        chunk_count: int,
        status: str,
        error_message: str | None,
    ) -> str:
        existing = self.find_by_hash(file_hash)
        doc_id = existing["id"] if existing else str(uuid4())
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, file_name, source_path, file_hash, chunk_count, status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    file_name = excluded.file_name,
                    source_path = excluded.source_path,
                    file_hash = excluded.file_hash,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    error_message = excluded.error_message
                """,
                (
                    doc_id,
                    file_name,
                    str(source_path),
                    file_hash,
                    chunk_count,
                    status,
                    error_message,
                ),
            )
        return doc_id

    def find_by_hash(self, file_hash: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
        return dict(row) if row else None

    def find_success_by_hash(self, file_hash: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status = 'success' LIMIT 1",
                (file_hash,),
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, file_name, source_path, file_hash, chunk_count, status, error_message
                FROM documents
                ORDER BY file_name
                """
            ).fetchall()
        return [dict(row) for row in rows]
```

- [ ] **Step 4: Run metadata tests**

Run:

```bash
pytest tests/test_metadata_store.py -v
```

Expected: PASS for all three tests.

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_qa/metadata_store.py tests/test_metadata_store.py
git commit -m "feat: store document metadata in sqlite"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 6: Embeddings and Chroma Vector Store

**Files:**
- Create: `rag_qa/embeddings.py`
- Create: `rag_qa/vector_store.py`

- [ ] **Step 1: Implement embeddings wrapper**

Create `rag_qa/embeddings.py` with this content:

```python
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
```

- [ ] **Step 2: Implement Chroma vector store**

Create `rag_qa/vector_store.py` with this content:

```python
from pathlib import Path

import chromadb

from rag_qa.models import RetrievedChunk, TextChunk


class ChromaVectorStore:
    def __init__(self, persist_path: Path, collection_name: str = "documents") -> None:
        persist_path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_path))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "doc_id": chunk.doc_id,
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        retrieved: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            retrieved.append(
                RetrievedChunk(
                    text=text,
                    source_name=str(metadata.get("source_name", "未知来源")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    distance=float(distance) if distance is not None else None,
                )
            )
        return retrieved

    def count(self) -> int:
        return self.collection.count()
```

- [ ] **Step 3: Run syntax check**

Run:

```bash
python -m compileall rag_qa
```

Expected: command exits with code 0.

- [ ] **Step 4: Commit**

Run:

```bash
git add rag_qa/embeddings.py rag_qa/vector_store.py
git commit -m "feat: add embeddings and chroma vector store"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 7: Indexing and Retrieval Services

**Files:**
- Create: `rag_qa/indexer.py`
- Create: `rag_qa/retriever.py`

- [ ] **Step 1: Implement document indexer**

Create `rag_qa/indexer.py` with this content:

```python
from pathlib import Path
from shutil import copy2

from rag_qa.config import Settings
from rag_qa.document_loader import SUPPORTED_EXTENSIONS, load_document
from rag_qa.embeddings import EmbeddingModel
from rag_qa.metadata_store import MetadataStore, hash_file
from rag_qa.splitter import split_document
from rag_qa.vector_store import ChromaVectorStore


class IndexResult:
    def __init__(self) -> None:
        self.imported = 0
        self.skipped = 0
        self.failed: list[str] = []

    def summary(self) -> str:
        lines = [f"导入成功: {self.imported}", f"跳过: {self.skipped}"]
        if self.failed:
            lines.append("失败:")
            lines.extend(f"- {message}" for message in self.failed)
        return "\n".join(lines)


class DocumentIndexer:
    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        vector_store: ChromaVectorStore,
        embedding_model: EmbeddingModel,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.settings.documents_path.mkdir(parents=True, exist_ok=True)

    def ingest_paths(self, paths: list[Path]) -> IndexResult:
        result = IndexResult()
        files = self._expand_files(paths)
        for path in files:
            try:
                self._ingest_file(path, result)
            except Exception as exc:
                result.failed.append(f"{path.name}: {exc}")
        return result

    def _expand_files(self, paths: list[Path]) -> list[Path]:
        files: list[Path] = []
        for path in paths:
            if path.is_dir():
                files.extend(
                    child for child in sorted(path.rglob("*")) if child.suffix.lower() in SUPPORTED_EXTENSIONS
                )
            elif path.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(path)
        return files

    def _ingest_file(self, path: Path, result: IndexResult) -> None:
        file_hash = hash_file(path)
        if self.metadata_store.find_success_by_hash(file_hash):
            result.skipped += 1
            return

        target_path = self.settings.documents_path / path.name
        if path.resolve() != target_path.resolve():
            copy2(path, target_path)

        document = load_document(target_path)
        doc_id = self.metadata_store.upsert_document(
            file_name=document.file_name,
            source_path=target_path,
            file_hash=file_hash,
            chunk_count=0,
            status="indexing",
            error_message=None,
        )
        chunks = split_document(
            document,
            chunk_size=self.settings.chunk_size,
            overlap_size=self.settings.overlap_size,
            doc_id=doc_id,
        )
        embeddings = self.embedding_model.embed_texts([chunk.text for chunk in chunks])
        self.vector_store.add_chunks(chunks, embeddings)
        self.metadata_store.upsert_document(
            file_name=document.file_name,
            source_path=target_path,
            file_hash=file_hash,
            chunk_count=len(chunks),
            status="success",
            error_message=None,
        )
        result.imported += 1
```

- [ ] **Step 2: Implement retriever service**

Create `rag_qa/retriever.py` with this content:

```python
from rag_qa.embeddings import EmbeddingModel
from rag_qa.models import RetrievedChunk
from rag_qa.vector_store import ChromaVectorStore


class Retriever:
    def __init__(self, embedding_model: EmbeddingModel, vector_store: ChromaVectorStore, top_k: int) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        if self.vector_store.count() == 0:
            return []
        query_embedding = self.embedding_model.embed_query(question)
        return self.vector_store.search(query_embedding, self.top_k)
```

- [ ] **Step 3: Run syntax check**

Run:

```bash
python -m compileall rag_qa
```

Expected: command exits with code 0.

- [ ] **Step 4: Commit**

Run:

```bash
git add rag_qa/indexer.py rag_qa/retriever.py
git commit -m "feat: add indexing and retrieval services"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 8: LLM Providers and QA Chain

**Files:**
- Create: `rag_qa/llm.py`
- Create: `rag_qa/qa_chain.py`
- Create: `tests/test_qa_chain.py`

- [ ] **Step 1: Write failing QA chain tests**

Create `tests/test_qa_chain.py` with this content:

```python
from rag_qa.models import RetrievedChunk
from rag_qa.qa_chain import QAChain


class FakeLLM:
    def __init__(self) -> None:
        self.prompt = ""

    def generate(self, prompt: str) -> str:
        self.prompt = prompt
        return "答案来自文档。"


def test_returns_unknown_when_no_context():
    chain = QAChain(llm=FakeLLM())

    answer = chain.answer("项目预算是多少？", [])

    assert answer.text == "根据已导入文档无法确定。"
    assert answer.sources == []


def test_builds_prompt_with_context_and_sources():
    llm = FakeLLM()
    chain = QAChain(llm=llm)
    chunk = RetrievedChunk(
        text="玉兰项目的上线时间是 2026 年 6 月。",
        source_name="sample.txt",
        chunk_index=0,
    )

    answer = chain.answer("玉兰项目什么时候上线？", [chunk])

    assert answer.text == "答案来自文档。"
    assert answer.sources == [chunk]
    assert "只依据以下上下文回答" in llm.prompt
    assert "sample.txt" in llm.prompt
    assert "2026 年 6 月" in llm.prompt
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/test_qa_chain.py -v
```

Expected: FAIL because `rag_qa.qa_chain` does not exist.

- [ ] **Step 3: Implement LLM providers**

Create `rag_qa/llm.py` with this content:

```python
from typing import Protocol

import requests
from openai import OpenAI

from rag_qa.config import Settings


class LLM(Protocol):
    def generate(self, prompt: str) -> str:
        pass


class OpenAILLM:
    def __init__(self, api_key: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""


class OllamaLLM:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return str(response.json().get("response", "")).strip()


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("缺少 OPENAI_API_KEY")
        return OpenAILLM(settings.openai_api_key, settings.openai_model)
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings.ollama_base_url, settings.ollama_model)
    raise ValueError(f"不支持的 LLM provider: {settings.llm_provider}")
```

- [ ] **Step 4: Implement QA chain**

Create `rag_qa/qa_chain.py` with this content:

```python
from rag_qa.llm import LLM
from rag_qa.models import Answer, RetrievedChunk


class QAChain:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        if not chunks:
            return Answer(text="根据已导入文档无法确定。", sources=[])
        prompt = self._build_prompt(question, chunks)
        return Answer(text=self.llm.generate(prompt), sources=chunks)

    def _build_prompt(self, question: str, chunks: list[RetrievedChunk]) -> str:
        context = "\n\n".join(
            f"[来源: {chunk.source_name}，片段: {chunk.chunk_index}]\n{chunk.text}"
            for chunk in chunks
        )
        return f"""你是一个基于文档回答问题的助手。
请只依据以下上下文回答用户问题。
如果上下文不足以回答，请回答“根据已导入文档无法确定”。

上下文：
{context}

用户问题：
{question}

答案："""
```

- [ ] **Step 5: Run QA chain tests**

Run:

```bash
pytest tests/test_qa_chain.py -v
```

Expected: PASS for both tests.

- [ ] **Step 6: Commit**

Run:

```bash
git add rag_qa/llm.py rag_qa/qa_chain.py tests/test_qa_chain.py
git commit -m "feat: generate grounded answers with llm providers"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

### Task 9: Gradio Web App

**Files:**
- Create: `rag_qa/app.py`

- [ ] **Step 1: Implement Gradio app**

Create `rag_qa/app.py` with this content:

```python
from pathlib import Path

import gradio as gr

from rag_qa.config import load_settings
from rag_qa.embeddings import EmbeddingModel
from rag_qa.indexer import DocumentIndexer
from rag_qa.llm import build_llm
from rag_qa.metadata_store import MetadataStore
from rag_qa.qa_chain import QAChain
from rag_qa.retriever import Retriever
from rag_qa.vector_store import ChromaVectorStore


settings = load_settings()
metadata_store = MetadataStore(settings.sqlite_path)
embedding_model = EmbeddingModel(settings.embedding_model)
vector_store = ChromaVectorStore(settings.chroma_path)
indexer = DocumentIndexer(settings, metadata_store, vector_store, embedding_model)
retriever = Retriever(embedding_model, vector_store, settings.top_k)
qa_chain = QAChain(build_llm(settings))


def ingest_files(files: list[str] | None) -> tuple[str, list[list[str]]]:
    if not files:
        return "请先上传文档。", list_documents()
    paths = [Path(file) for file in files]
    result = indexer.ingest_paths(paths)
    return result.summary(), list_documents()


def ask_question(question: str) -> tuple[str, str]:
    cleaned = question.strip()
    if not cleaned:
        return "请输入问题。", ""
    chunks = retriever.retrieve(cleaned)
    answer = qa_chain.answer(cleaned, chunks)
    sources = "\n\n".join(
        f"来源: {chunk.source_name}，片段: {chunk.chunk_index}\n{chunk.text[:300]}"
        for chunk in answer.sources
    )
    return answer.text, sources


def list_documents() -> list[list[str]]:
    return [
        [
            document["file_name"],
            str(document["chunk_count"]),
            document["status"],
            document["error_message"] or "",
        ]
        for document in metadata_store.list_documents()
    ]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="RAG 问答系统") as app:
        gr.Markdown("# RAG 问答系统")
        gr.Markdown("上传 txt、md 或 pdf 文档，然后基于文档内容提问。")

        with gr.Tab("文档"):
            upload = gr.File(
                label="上传文档",
                file_count="multiple",
                file_types=[".txt", ".md", ".pdf"],
            )
            ingest_button = gr.Button("导入文档")
            ingest_output = gr.Textbox(label="导入结果", lines=6)
            document_table = gr.Dataframe(
                headers=["文件名", "Chunk 数量", "状态", "错误"],
                label="已导入文档",
                value=list_documents,
            )
            ingest_button.click(
                ingest_files,
                inputs=[upload],
                outputs=[ingest_output, document_table],
            )

        with gr.Tab("问答"):
            question = gr.Textbox(label="问题", placeholder="请输入你的问题")
            ask_button = gr.Button("提问")
            answer = gr.Textbox(label="答案", lines=8)
            sources = gr.Textbox(label="来源片段", lines=10)
            ask_button.click(ask_question, inputs=[question], outputs=[answer, sources])

    return app


if __name__ == "__main__":
    build_app().launch()
```

- [ ] **Step 2: Run syntax check**

Run:

```bash
python -m compileall rag_qa
```

Expected: command exits with code 0.

- [ ] **Step 3: Run full test suite**

Run:

```bash
pytest -v
```

Expected: all tests pass.

- [ ] **Step 4: Launch app manually**

Run:

```bash
python -m rag_qa.app
```

Expected: Gradio prints a local URL and the browser page has two tabs: “文档” and “问答”. Stop the process after confirming startup.

- [ ] **Step 5: Commit**

Run:

```bash
git add rag_qa/app.py
git commit -m "feat: add gradio rag qa interface"
```

Expected: a commit is created. If this directory is not a git repository, skip the commit and record that version control is not initialized.

---

## Self-Review

Spec coverage:

- Web upload and question answering are covered by Task 9.
- `.txt`, `.md`, and `.pdf` loading are covered by Task 3.
- Chunking and overlap are covered by Task 4.
- SQLite metadata, file hash deduplication, and document listing are covered by Task 5 and Task 9.
- Chroma vector persistence and top-k retrieval are covered by Task 6 and Task 7.
- OpenAI and Ollama provider switching are covered by Task 2 and Task 8.
- Source display and unknown-answer behavior are covered by Task 8 and Task 9.
- Manual evaluation questions are covered by Task 1.

Placeholder scan: the plan contains no TBD, TODO, "implement later", or unspecified test-writing steps.

Type consistency: shared dataclasses are introduced in Task 2 and referenced consistently by later tasks. `RetrievedChunk`, `TextChunk`, `Settings`, `EmbeddingModel`, `ChromaVectorStore`, `Retriever`, and `QAChain` method names are consistent across tasks.
