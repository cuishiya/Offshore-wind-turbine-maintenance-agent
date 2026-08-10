from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class SourceDocument(BaseModel):
    name: str
    path: Path
    kind: Literal["manual", "regulation"]
    content: str
    sha256: str


def _load(path: Path, kind: Literal["manual", "regulation"]) -> SourceDocument:
    content = path.read_text(encoding="utf-8")
    return SourceDocument(
        name=path.name,
        path=path,
        kind=kind,
        content=content,
        sha256=sha256(content.encode("utf-8")).hexdigest(),
    )


def load_source_documents(
    manual_path: Path, regulation_path: Path
) -> list[SourceDocument]:
    return [_load(manual_path, "manual"), _load(regulation_path, "regulation")]
