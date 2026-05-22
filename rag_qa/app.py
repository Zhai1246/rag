from pathlib import Path

import gradio as gr

from rag_qa.config import Settings, load_settings
from rag_qa.embeddings import EmbeddingModel
from rag_qa.indexer import DocumentIndexer
from rag_qa.llm import build_llm
from rag_qa.metadata_store import MetadataStore
from rag_qa.qa_chain import QAChain
from rag_qa.retriever import Retriever
from rag_qa.vector_store import ChromaVectorStore


settings = load_settings()
metadata_store = MetadataStore(settings.sqlite_path)
_services = None


class AppServices:
    def __init__(self, settings: Settings, metadata_store: MetadataStore) -> None:
        embedding_model = EmbeddingModel(settings.embedding_model)
        vector_store = ChromaVectorStore(settings.chroma_path)
        self.indexer = DocumentIndexer(settings, metadata_store, vector_store, embedding_model)
        self.retriever = Retriever(embedding_model, vector_store, settings.top_k)
        self.qa_chain = QAChain(build_llm(settings))


def get_services() -> AppServices:
    global _services
    if _services is None:
        _services = AppServices(settings, metadata_store)
    return _services


def ingest_files(files: list[str] | None) -> tuple[str, list[list[str]]]:
    if not files:
        return "请先上传文档。", list_documents()
    paths = [Path(file) for file in files]
    result = get_services().indexer.ingest_paths(paths)
    return result.summary(), list_documents()


def ask_question(question: str) -> tuple[str, str]:
    cleaned = question.strip()
    if not cleaned:
        return "请输入问题。", ""
    services = get_services()
    chunks = services.retriever.retrieve(cleaned)
    answer = services.qa_chain.answer(cleaned, chunks)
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
