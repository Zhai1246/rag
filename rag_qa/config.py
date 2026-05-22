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
