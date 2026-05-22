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
