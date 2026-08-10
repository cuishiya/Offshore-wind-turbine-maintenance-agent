from importlib import import_module

from wind_agent.schemas import DocumentEvidence


def test_no_match_document_is_labeled_as_search_result_not_source_chunk():
    presentation = import_module("wind_agent.ui.evidence")
    evidence = DocumentEvidence(
        evidence_id="doc-001",
        chunk_id="no-match",
        document="知识库检索结果",
        heading_path=[],
        text="未找到达到相关性阈值的文档片段。",
        score=0,
        matched=False,
        query="巧克力蛋糕配方",
    )

    title = presentation.document_evidence_title(evidence)

    assert title == "doc-001 · 知识库检索结果 · 未找到匹配片段"
    assert "来源" not in title
