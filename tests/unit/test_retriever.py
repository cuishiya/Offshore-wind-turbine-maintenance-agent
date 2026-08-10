import json

import pytest

from wind_agent.rag.loader import load_source_documents
from wind_agent.rag.retriever import KnowledgeRetriever
from wind_agent.schemas import SearchKnowledgeInput


class CountingEmbedder:
    model_name = "fake-model"

    def __init__(self):
        self.document_calls = 0

    def embed_documents(self, texts):
        import numpy as np

        self.document_calls += 1
        return np.asarray(
            [[1.0, float(index + 1)] for index, _ in enumerate(texts)],
            dtype="float32",
        )

    def embed_query(self, text):
        import numpy as np

        return np.asarray([1.0, 1.0], dtype="float32")


class KeywordEmbedder:
    model_name = "keyword-test-model"
    keywords = (
        "远程复位",
        "重复故障",
        "EEPROM",
        "观察时间",
        "终端电阻",
        "通讯时间",
        "发电机参数",
        "母线电压",
    )

    def _encode(self, text):
        import numpy as np

        vector = np.asarray(
            [float(keyword in text) for keyword in self.keywords], dtype="float32"
        )
        return vector if vector.any() else np.full(len(self.keywords), 0.01, dtype="float32")

    def embed_documents(self, texts):
        import numpy as np

        return np.asarray([self._encode(text) for text in texts], dtype="float32")

    def embed_query(self, text):
        return self._encode(text)


def test_unchanged_sources_load_cached_index(tmp_path, related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    embedder = CountingEmbedder()
    first = KnowledgeRetriever(documents, embedder, tmp_path)
    first.ensure_index()
    second = KnowledgeRetriever(documents, embedder, tmp_path)
    second.ensure_index()

    assert embedder.document_calls == 1


def test_index_version_mismatch_rebuilds_cached_index(tmp_path, related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    embedder = CountingEmbedder()
    KnowledgeRetriever(documents, embedder, tmp_path).ensure_index()
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index_version"] = 0
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    KnowledgeRetriever(documents, embedder, tmp_path).ensure_index()

    assert embedder.document_calls == 2


def test_24002_search_returns_manual_metadata(tmp_path, related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    retriever = KnowledgeRetriever(documents, CountingEmbedder(), tmp_path)
    retriever.ensure_index()

    hits = retriever.search(
        SearchKnowledgeInput(
            query="24002_SC_变流器心跳的安全注意事项",
            document_filter="manual",
            fault_code="24002",
            top_k=4,
        )
    )

    assert hits
    assert all(hit.chunk.document_kind == "manual" for hit in hits)
    assert any(hit.chunk.fault_code == "24002" for hit in hits)


@pytest.mark.parametrize(
    ("search_request", "expected_heading"),
    [
        (SearchKnowledgeInput(query="哪些情况禁止远程复位", document_filter="regulation"), "第 4.1 条"),
        (SearchKnowledgeInput(query="重复故障定义", document_filter="regulation"), "第 3.1 条"),
        (SearchKnowledgeInput(query="EEPROM 最低观察时间", document_filter="regulation"), "第 6.4 条"),
        (
            SearchKnowledgeInput(
                query="24012 终端电阻、通讯时间和发电机参数检查",
                document_filter="manual",
                fault_code="24012",
            ),
            "原因分析及解决方案",
        ),
    ],
)
def test_required_business_topics_are_retrievable(
    tmp_path, related_files_dir, search_request, expected_heading
):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    index_dir = tmp_path / expected_heading.replace(" ", "-")
    retriever = KnowledgeRetriever(documents, KeywordEmbedder(), index_dir)
    retriever.ensure_index()

    hits = retriever.search(search_request)

    heading_text = "\n".join(" / ".join(hit.chunk.heading_path) for hit in hits)
    assert expected_heading in heading_text
