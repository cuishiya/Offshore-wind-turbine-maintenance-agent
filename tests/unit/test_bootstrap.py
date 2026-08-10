from pathlib import Path
from types import SimpleNamespace

from pydantic import SecretStr

from wind_agent.application import AgentApplication


def test_build_application_composes_configured_dependencies(monkeypatch):
    """Fails if bootstrap loads the wrong sources or wires any configured dependency wrong."""
    from wind_agent import bootstrap

    settings = SimpleNamespace(
        manual_path=Path("manual.md"),
        regulation_path=Path("regulation.md"),
        embedding_model="BAAI/bge-small-zh-v1.5",
        rag_index_dir=Path("data/rag_index"),
        database_path=Path("Related_files/maintenance.db"),
        deepseek_model="deepseek-v4-flash",
        deepseek_api_key=SecretStr("test-only-key"),
    )
    documents = [object(), object()]
    captured = {}

    class FakeEmbedder:
        def __init__(self, model_name):
            captured["embedding_model"] = model_name

    class FakeRetriever:
        def __init__(self, loaded_documents, embedder, index_dir):
            self.embedder = embedder
            captured["documents"] = loaded_documents
            captured["embedder"] = embedder
            captured["rag_index_dir"] = index_dir

        def ensure_index(self):
            captured["index_ensured"] = True

    class FakeRepository:
        def __init__(self, database_path):
            self.database_path = database_path
            captured["database_path"] = database_path

    model = object()

    monkeypatch.setattr(
        bootstrap,
        "load_source_documents",
        lambda manual_path, regulation_path: captured.update(
            manual_path=manual_path, regulation_path=regulation_path
        )
        or documents,
    )
    monkeypatch.setattr(bootstrap, "BgeEmbedder", FakeEmbedder)
    monkeypatch.setattr(bootstrap, "KnowledgeRetriever", FakeRetriever)
    monkeypatch.setattr(bootstrap, "SQLiteRepository", FakeRepository)
    monkeypatch.setattr(
        bootstrap,
        "build_model",
        lambda model_name, api_key: captured.update(
            deepseek_model=model_name, deepseek_api_key=api_key
        )
        or model,
    )

    application = bootstrap.build_application(settings)

    assert isinstance(application, AgentApplication)
    assert captured == {
        "manual_path": Path("manual.md"),
        "regulation_path": Path("regulation.md"),
        "documents": documents,
        "embedding_model": "BAAI/bge-small-zh-v1.5",
        "rag_index_dir": Path("data/rag_index"),
        "index_ensured": True,
        "database_path": Path("Related_files/maintenance.db"),
        "deepseek_model": "deepseek-v4-flash",
        "deepseek_api_key": SecretStr("test-only-key"),
        "embedder": application.retriever.embedder,
    }
    assert application.model is model
    assert application.repository.database_path == Path("Related_files/maintenance.db")
