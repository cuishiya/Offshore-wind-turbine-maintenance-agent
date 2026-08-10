import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from wind_agent.schemas import KnowledgeChunk


CLAUSE_RE = re.compile(r"第\s*(\d+\.\d+)\s*条")
INDEX_VERSION = 2
MIN_SEMANTIC_SCORE = 0.45


@dataclass(frozen=True)
class SearchHit:
    chunk: KnowledgeChunk
    score: float


class LocalVectorIndex:
    def __init__(self, chunks: list[KnowledgeChunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunk and vector counts differ")
        self.chunks = chunks
        self.vectors = self._normalize(np.asarray(vectors, dtype=np.float32))

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        matrix = vectors if vectors.ndim == 2 else vectors.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    def search(
        self,
        query_vector: np.ndarray,
        *,
        query: str,
        fault_code: str | None,
        document_filter: Literal["manual", "regulation", "all"],
        top_k: int,
    ) -> list[SearchHit]:
        normalized_query = self._normalize(query_vector)[0]
        if normalized_query.shape[0] != self.vectors.shape[1]:
            raise ValueError(
                "query vector width does not match index embedding dimension"
            )
        cosine = self.vectors @ normalized_query
        requested_clause = CLAUSE_RE.search(query)
        exact_clause_hits: list[SearchHit] = []
        other_hits: list[SearchHit] = []
        for chunk, base_score in zip(self.chunks, cosine, strict=True):
            if document_filter != "all" and chunk.document_kind != document_filter:
                continue
            score = float(base_score)
            is_exact_fault = bool(fault_code and chunk.fault_code == fault_code)
            if is_exact_fault:
                score += 0.35
            section_clause = CLAUSE_RE.search(chunk.section)
            is_exact_clause = bool(
                requested_clause
                and section_clause
                and section_clause.group(1) == requested_clause.group(1)
            )
            if is_exact_clause:
                score += 0.20
            if (
                float(base_score) < MIN_SEMANTIC_SCORE
                and not is_exact_fault
                and not is_exact_clause
            ):
                continue
            hit = SearchHit(chunk=chunk, score=score)
            (exact_clause_hits if is_exact_clause else other_hits).append(hit)
        sort_key = lambda hit: (-hit.score, hit.chunk.chunk_id)
        ranked = [
            *sorted(exact_clause_hits, key=sort_key),
            *sorted(other_hits, key=sort_key),
        ]
        return ranked[:top_k]

    def save(self, directory: Path, *, model_name: str, source_hashes: dict[str, str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps(
                [chunk.model_dump(mode="json") for chunk in self.chunks],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest = {
            "model_name": model_name,
            "embedding_dim": int(self.vectors.shape[1]),
            "source_hashes": source_hashes,
            "index_version": INDEX_VERSION,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> tuple["LocalVectorIndex", dict]:
        chunks = [
            KnowledgeChunk.model_validate(item)
            for item in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        ]
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise ValueError("loaded vectors must have a nonzero two-dimensional width")
        embedding_dim = manifest.get("embedding_dim")
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("manifest embedding_dim must be a positive integer")
        if embedding_dim != vectors.shape[1]:
            raise ValueError("manifest embedding_dim does not match vector width")
        return cls(chunks, vectors), manifest
