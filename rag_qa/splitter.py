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
        if start + chunk_size >= len(text):
            break
        start += step

    return chunks
