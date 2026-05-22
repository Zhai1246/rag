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
