import json

import numpy as np
import pytest

from wind_agent.rag.index import LocalVectorIndex
from wind_agent.schemas import KnowledgeChunk


def make_chunk(chunk_id, kind, section, text, fault_code=None):
    return KnowledgeChunk(
        chunk_id=chunk_id,
        document="doc.md",
        document_kind=kind,
        heading_path=[section],
        section=section,
        fault_code=fault_code,
        text=text,
    )


def test_exact_fault_code_boosts_matching_chunk():
    chunks = [
        make_chunk("a", "manual", "24002 心跳", "通讯检查", "24002"),
        make_chunk("b", "manual", "24012 转矩", "参数检查", "24012"),
    ]
    vectors = np.asarray([[0.7, 0.7], [1.0, 0.0]], dtype=np.float32)
    index = LocalVectorIndex(chunks, vectors)

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query="24002 心跳检查",
        fault_code="24002",
        document_filter="manual",
        top_k=2,
    )

    assert hits[0].chunk.fault_code == "24002"


def test_save_and_load_preserve_chunks_and_vectors(tmp_path):
    chunks = [make_chunk("a", "regulation", "第 4.1 条", "禁止远程复位")]
    index = LocalVectorIndex(chunks, np.asarray([[1.0, 0.0]], dtype=np.float32))

    index.save(tmp_path, model_name="fake", source_hashes={"doc.md": "abc"})
    loaded, manifest = LocalVectorIndex.load(tmp_path)

    assert loaded.chunks == chunks
    assert np.allclose(loaded.vectors, [[1.0, 0.0]])
    assert manifest["model_name"] == "fake"
    assert manifest["source_hashes"] == {"doc.md": "abc"}


def test_search_filters_documents_before_ranking():
    chunks = [
        make_chunk("manual", "manual", "故障", "手册"),
        make_chunk("regulation", "regulation", "第 4.1 条", "规程"),
    ]
    index = LocalVectorIndex(chunks, np.asarray([[0.5, 0.5], [1.0, 0.0]], dtype=np.float32))

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query="复位",
        fault_code=None,
        document_filter="manual",
        top_k=2,
    )

    assert [hit.chunk.chunk_id for hit in hits] == ["manual"]


def test_requested_clause_boosts_matching_section():
    chunks = [
        make_chunk("a", "regulation", "第 4.1 条 禁止情形", "禁止远程复位"),
        make_chunk("b", "regulation", "第 4.2 条 作业要求", "许可后作业"),
    ]
    index = LocalVectorIndex(chunks, np.asarray([[0.7, 0.7], [0.8, 0.6]], dtype=np.float32))

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query="请说明第 4.1 条",
        fault_code=None,
        document_filter="regulation",
        top_k=2,
    )

    assert hits[0].chunk.chunk_id == "a"


@pytest.mark.parametrize("clause", ["3.3", "7.3"])
def test_explicit_clause_query_routes_exact_section_before_semantic_score(clause):
    chunks = [
        make_chunk("exact", "regulation", f"第 {clause} 条 目标条款", "直接证据"),
        make_chunk("semantic", "regulation", "第 4.1 条 高相似条款", "语义近似证据"),
    ]
    index = LocalVectorIndex(
        chunks,
        np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query=f"请检索第 {clause} 条",
        fault_code=None,
        document_filter="regulation",
        top_k=1,
    )

    assert [hit.chunk.chunk_id for hit in hits] == ["exact"]


def test_requested_clause_does_not_boost_section_with_containing_number():
    chunks = [
        make_chunk("wrong", "regulation", "第 14.1 条 其他情形", "其他规定"),
        make_chunk("other", "regulation", "第 4.2 条 作业要求", "许可后作业"),
    ]
    index = LocalVectorIndex(chunks, np.asarray([[0.7, 0.7], [0.8, 0.6]], dtype=np.float32))

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query="请说明第 4.1 条",
        fault_code=None,
        document_filter="regulation",
        top_k=2,
    )

    assert hits[0].chunk.chunk_id == "other"


def test_equal_scores_break_ties_by_chunk_id():
    chunks = [
        make_chunk("z", "manual", "后", "内容"),
        make_chunk("a", "manual", "前", "内容"),
    ]
    index = LocalVectorIndex(chunks, np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32))

    hits = index.search(
        np.asarray([1.0, 0.0], dtype=np.float32),
        query="检查",
        fault_code=None,
        document_filter="all",
        top_k=2,
    )

    assert [hit.chunk.chunk_id for hit in hits] == ["a", "z"]


def test_semantic_threshold_filters_irrelevant_but_keeps_exact_metadata_matches():
    chunks = [
        make_chunk("ordinary", "manual", "普通检查", "无关内容"),
        make_chunk("fault", "manual", "24002 心跳", "故障章节", "24002"),
        make_chunk("clause", "regulation", "第 7.3 条 备件规则", "精确条款"),
    ]
    index = LocalVectorIndex(
        chunks,
        np.asarray([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
    )
    query_vector = np.asarray([1.0, 0.0], dtype=np.float32)

    fault_hits = index.search(
        query_vector,
        query="24002 故障处理",
        fault_code="24002",
        document_filter="manual",
        top_k=2,
    )
    clause_hits = index.search(
        query_vector,
        query="请检索第 7.3 条",
        fault_code=None,
        document_filter="regulation",
        top_k=2,
    )
    irrelevant_hits = index.search(
        query_vector,
        query="巧克力蛋糕配方",
        fault_code=None,
        document_filter="manual",
        top_k=2,
    )

    assert [hit.chunk.chunk_id for hit in fault_hits] == ["fault"]
    assert [hit.chunk.chunk_id for hit in clause_hits] == ["clause"]
    assert irrelevant_hits == []


def test_load_rejects_manifest_embedding_dimension_mismatch(tmp_path):
    chunks = [make_chunk("a", "manual", "故障", "内容")]
    LocalVectorIndex(
        chunks, np.asarray([[1.0, 0.0]], dtype=np.float32)
    ).save(tmp_path, model_name="fake", source_hashes={"doc.md": "abc"})
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["embedding_dim"] = 3
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="embedding_dim"):
        LocalVectorIndex.load(tmp_path)


def test_load_rejects_zero_width_vectors(tmp_path):
    chunks = [make_chunk("a", "manual", "故障", "内容")]
    LocalVectorIndex(chunks, np.empty((1, 0), dtype=np.float32)).save(
        tmp_path,
        model_name="fake",
        source_hashes={"doc.md": "abc"},
    )

    with pytest.raises(ValueError, match="nonzero"):
        LocalVectorIndex.load(tmp_path)


def test_search_rejects_query_vector_width_mismatch():
    index = LocalVectorIndex(
        [make_chunk("a", "manual", "故障", "内容")],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="query vector width"):
        index.search(
            np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
            query="检查",
            fault_code=None,
            document_filter="all",
            top_k=1,
        )
