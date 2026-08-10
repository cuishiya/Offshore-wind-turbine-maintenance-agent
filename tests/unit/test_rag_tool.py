import json

from wind_agent.agent.events import EvidenceCollector
from wind_agent.rag.tool import build_rag_tool


class EmptyRetriever:
    def search(self, request):
        return []


def test_empty_rag_search_records_structured_negative_evidence():
    collector = EvidenceCollector()
    tool = build_rag_tool(EmptyRetriever(), collector)

    payload = json.loads(
        tool.invoke(
            {
                "query": "巧克力蛋糕配方",
                "document_filter": "all",
            }
        )
    )

    assert len(payload) == 1
    assert payload[0]["matched"] is False
    assert payload[0]["query"] == "巧克力蛋糕配方"
    assert payload[0]["document"] == "知识库检索结果"
    assert payload[0]["chunk_id"] == "no-match"
    assert payload[0]["score"] == 0
    assert collector.document_evidence[0].matched is False
