import importlib
import sys


def test_importing_app_does_not_initialize_embedding_model(monkeypatch):
    sys.modules.pop("rag_qa.app", None)

    def fail_if_initialized(model_name):
        raise AssertionError("EmbeddingModel should not be initialized during import")

    monkeypatch.setattr("rag_qa.embeddings.EmbeddingModel", fail_if_initialized)

    importlib.import_module("rag_qa.app")
