from hashlib import sha256

from wind_agent.rag.chunker import chunk_document
from wind_agent.rag.loader import load_source_documents


def test_manual_chunks_keep_fault_and_subsection(related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    manual = next(document for document in documents if document.kind == "manual")

    chunks = chunk_document(manual)
    safety = next(
        chunk
        for chunk in chunks
        if chunk.fault_code == "24002" and chunk.section == "故障处理注意事项"
    )

    assert safety.heading_path[-2:] == ["24002_SC_变流器心跳", "故障处理注意事项"]
    assert "母线电压降至约 20 V" in safety.text
    assert "Q6、Q13、Q7、Q8 和 Q41" in safety.text


def test_regulation_clause_is_not_split_from_numbered_list(related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    regulation = next(document for document in documents if document.kind == "regulation")

    chunks = chunk_document(regulation)
    clause = next(chunk for chunk in chunks if chunk.section == "第 4.1 条 禁止情形")

    assert "急停或安全链故障" in clause.text
    assert "涉及母线电压或功率回路的故障" in clause.text
    assert clause.document_kind == "regulation"


def test_loader_uses_utf8_content_and_sha256(related_files_dir):
    manual_path = related_files_dir / "故障处理手册.md"

    manual, _ = load_source_documents(
        manual_path,
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )

    assert manual.content.startswith("# 故障处理手册")
    expected_content = manual_path.read_text(encoding="utf-8")
    assert manual.sha256 == sha256(expected_content.encode("utf-8")).hexdigest()


def test_chunk_ids_are_stable_for_the_same_document(related_files_dir):
    manual, _ = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )

    first = chunk_document(manual)
    second = chunk_document(manual)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(len(chunk.chunk_id) == 16 for chunk in first)
