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
