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
