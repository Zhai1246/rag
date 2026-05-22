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
                    source_path.as_posix(),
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
