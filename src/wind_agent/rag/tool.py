from typing import Any

from langchain.tools import BaseTool, tool

from wind_agent.agent.events import EvidenceCollector
from wind_agent.rag.retriever import KnowledgeRetriever
from wind_agent.schemas import SearchKnowledgeInput


def build_rag_tool(retriever: KnowledgeRetriever, collector: EvidenceCollector) -> BaseTool:
    """Build the local knowledge-base search tool for one agent run."""

    @tool("search_knowledge_base", args_schema=SearchKnowledgeInput)
    def search_knowledge_base(**kwargs: Any) -> str:
        """Search local RAG; an empty search returns citable no-match evidence."""
        request = SearchKnowledgeInput(**kwargs)
        collector.emit("rag", "正在检索故障手册与安全规程")
        hits = retriever.search(request)
        evidence = [collector.add_document(hit, request.query) for hit in hits]
        if not evidence:
            evidence = [collector.add_no_match_document(request.query)]
        return "[" + ",".join(item.model_dump_json() for item in evidence) + "]"

    return search_knowledge_base
