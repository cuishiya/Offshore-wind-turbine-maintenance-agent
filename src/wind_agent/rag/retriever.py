from pathlib import Path
from typing import Protocol

import numpy as np

from wind_agent.rag.chunker import chunk_document
from wind_agent.rag.index import INDEX_VERSION, LocalVectorIndex, SearchHit
from wind_agent.rag.loader import SourceDocument
from wind_agent.schemas import SearchKnowledgeInput


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class KnowledgeRetriever:
    def __init__(
        self, documents: list[SourceDocument], embedder: Embedder, index_dir: Path
    ):
        self.documents = documents
        self.embedder = embedder
        self.index_dir = index_dir
        self.index: LocalVectorIndex | None = None

    def _source_hashes(self) -> dict[str, str]:
        return {document.name: document.sha256 for document in self.documents}

    @staticmethod
    def _embedding_text(chunk) -> str:
        return "\n".join([*chunk.heading_path, chunk.text])

    def ensure_index(self) -> None:
        try:
            loaded, manifest = LocalVectorIndex.load(self.index_dir)
            if (
                manifest["model_name"] == self.embedder.model_name
                and manifest["source_hashes"] == self._source_hashes()
                and manifest.get("index_version") == INDEX_VERSION
            ):
                self.index = loaded
                return
        except (FileNotFoundError, KeyError, ValueError):
            pass

        chunks = [
            chunk
            for document in self.documents
            for chunk in chunk_document(document)
        ]
        vectors = self.embedder.embed_documents(
            [self._embedding_text(chunk) for chunk in chunks]
        )
        self.index = LocalVectorIndex(chunks, vectors)
        self.index.save(
            self.index_dir,
            model_name=self.embedder.model_name,
            source_hashes=self._source_hashes(),
        )

    def search(self, request: SearchKnowledgeInput) -> list[SearchHit]:
        if self.index is None:
            self.ensure_index()
        assert self.index is not None
        vector = self.embedder.embed_query(request.query)
        return self.index.search(
            vector,
            query=request.query,
            fault_code=request.fault_code,
            document_filter=request.document_filter,
            top_k=request.top_k,
        )
