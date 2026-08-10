from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError

from wind_agent.agent.events import EvidenceCollector
from wind_agent.rag.index import SearchHit
from wind_agent.schemas import KnowledgeChunk


class CoordinatedCounter:
    """Force concurrent increments to read the same pre-increment value."""

    def __init__(self, participants: int):
        self.barrier = Barrier(participants)

    def __add__(self, value: int) -> int:
        try:
            self.barrier.wait(timeout=1)
        except BrokenBarrierError:
            pass
        return value


def _search_hit(index: int) -> SearchHit:
    return SearchHit(
        chunk=KnowledgeChunk(
            chunk_id=f"chunk-{index}",
            document="manual.md",
            document_kind="manual",
            heading_path=["Fault handling"],
            section="1",
            text=f"document evidence {index}",
        ),
        score=float(index),
    )


def test_concurrent_evidence_additions_keep_ids_unique_and_records_complete():
    database_count = 16
    document_count = 16
    collector = EvidenceCollector()
    collector._counter = CoordinatedCounter(database_count + document_count)

    def add_database(index: int):
        return collector.add_database(
            "alarm_records",
            "query_alarm_records",
            {"index": index},
            [{"alarm_id": index}],
        )

    with ThreadPoolExecutor(max_workers=database_count + document_count) as executor:
        database_futures = [executor.submit(add_database, index) for index in range(database_count)]
        document_futures = [
            executor.submit(collector.add_document, _search_hit(index))
            for index in range(document_count)
        ]
        returned = [future.result() for future in [*database_futures, *document_futures]]

    assert len(collector.database_evidence) == database_count
    assert len(collector.document_evidence) == document_count
    assert len(collector.evidence_ids) == database_count + document_count
    assert {evidence.evidence_id for evidence in returned} == collector.evidence_ids
    assert {row["alarm_id"] for evidence in collector.database_evidence for row in evidence.rows} == set(
        range(database_count)
    )
    assert {evidence.chunk_id for evidence in collector.document_evidence} == {
        f"chunk-{index}" for index in range(document_count)
    }
