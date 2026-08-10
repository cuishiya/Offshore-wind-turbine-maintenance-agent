import re
from hashlib import sha1

from wind_agent.rag.loader import SourceDocument
from wind_agent.schemas import KnowledgeChunk


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FAULT_RE = re.compile(r"\b(\d{5})_SC_")


def _chunk_id(document: str, heading_path: list[str]) -> str:
    raw = f"{document}|{'|'.join(heading_path)}".encode("utf-8")
    return sha1(raw).hexdigest()[:16]


def chunk_document(document: SourceDocument) -> list[KnowledgeChunk]:
    headings: dict[int, str] = {}
    active_path: list[str] = []
    active_level: int | None = None
    body: list[str] = []
    chunks: list[KnowledgeChunk] = []

    def flush() -> None:
        nonlocal body
        text = "\n".join(body).strip()
        if not active_path or active_level is None or active_level < 3 or not text:
            body = []
            return
        fault_match = next(
            (
                FAULT_RE.search(title)
                for title in reversed(active_path)
                if FAULT_RE.search(title)
            ),
            None,
        )
        chunks.append(
            KnowledgeChunk(
                chunk_id=_chunk_id(document.name, active_path),
                document=document.name,
                document_kind=document.kind,
                heading_path=list(active_path),
                section=active_path[-1],
                fault_code=fault_match.group(1) if fault_match else None,
                text=text,
            )
        )
        body = []

    for line in document.content.splitlines():
        match = HEADING_RE.match(line)
        if not match:
            body.append(line)
            continue
        level = len(match.group(1))
        title = match.group(2)
        if active_level is not None and active_level >= 3:
            flush()
        else:
            body = []
        headings = {key: value for key, value in headings.items() if key < level}
        headings[level] = title
        active_path = [headings[key] for key in sorted(headings)]
        active_level = level
    flush()
    return chunks
