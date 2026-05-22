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
