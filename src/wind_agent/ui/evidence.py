from wind_agent.schemas import DocumentEvidence


def document_evidence_title(evidence: DocumentEvidence) -> str:
    if not evidence.matched:
        return f"{evidence.evidence_id} · 知识库检索结果 · 未找到匹配片段"
    heading = " / ".join(evidence.heading_path)
    return f"{evidence.evidence_id} · {evidence.document} · {heading}"
