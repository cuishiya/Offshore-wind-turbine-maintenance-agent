from collections.abc import Callable
from threading import Lock
from typing import Any

from wind_agent.schemas import DatabaseEvidence, DocumentEvidence, RunEvent


class EvidenceCollector:
    """Collect the database and document evidence produced during one agent run."""

    def __init__(self, on_event: Callable[[RunEvent], None] | None = None):
        self.database_evidence: list[DatabaseEvidence] = []
        self.document_evidence: list[DocumentEvidence] = []
        self.on_event = on_event
        self._counter = 0
        self._lock = Lock()

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:03d}"

    def emit(self, kind: str, message: str) -> None:
        if self.on_event:
            self.on_event(RunEvent(kind=kind, message=message))

    def add_database(
        self,
        source_table: str,
        operation: str,
        filters: dict[str, Any],
        rows: list[dict[str, Any]],
    ) -> DatabaseEvidence:
        with self._lock:
            evidence = DatabaseEvidence(
                evidence_id=self._next_id("db"),
                source_table=source_table,
                operation=operation,
                filters=filters,
                rows=rows,
            )
            self.database_evidence.append(evidence)
            return evidence

    def add_document(self, hit: Any, query: str | None = None) -> DocumentEvidence:
        with self._lock:
            evidence = DocumentEvidence(
                evidence_id=self._next_id("doc"),
                chunk_id=hit.chunk.chunk_id,
                document=hit.chunk.document,
                heading_path=hit.chunk.heading_path,
                fault_code=hit.chunk.fault_code,
                text=hit.chunk.text,
                score=hit.score,
                query=query,
            )
            self.document_evidence.append(evidence)
            return evidence

    def add_no_match_document(self, query: str) -> DocumentEvidence:
        with self._lock:
            evidence = DocumentEvidence(
                evidence_id=self._next_id("doc"),
                chunk_id="no-match",
                document="知识库检索结果",
                heading_path=[],
                text="未找到达到相关性阈值的文档片段。",
                score=0,
                matched=False,
                query=query,
            )
            self.document_evidence.append(evidence)
            return evidence

    @property
    def evidence_ids(self) -> set[str]:
        return {
            evidence.evidence_id
            for evidence in [*self.database_evidence, *self.document_evidence]
        }
