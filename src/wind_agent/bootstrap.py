from wind_agent.agent.factory import build_model
from wind_agent.application import AgentApplication
from wind_agent.config import Settings, get_settings
from wind_agent.database.repository import SQLiteRepository
from wind_agent.rag.embedder import BgeEmbedder
from wind_agent.rag.loader import load_source_documents
from wind_agent.rag.retriever import KnowledgeRetriever


def build_application(settings: Settings | None = None) -> AgentApplication:
    """Compose the configured read-only data, retrieval, and model services."""
    settings = settings or get_settings()
    documents = load_source_documents(settings.manual_path, settings.regulation_path)
    retriever = KnowledgeRetriever(
        documents,
        BgeEmbedder(settings.embedding_model),
        settings.rag_index_dir,
    )
    retriever.ensure_index()
    repository = SQLiteRepository(settings.database_path)
    model = build_model(settings.deepseek_model, settings.deepseek_api_key)
    return AgentApplication(repository, retriever, model)
