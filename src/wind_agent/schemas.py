from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def normalize_fault_code(value: str | None) -> str | None:
    if value is None:
        return None
    prefix = value.strip().split("_", 1)[0]
    if len(prefix) != 5 or not prefix.isdigit():
        raise ValueError("fault_code must begin with five digits")
    return prefix


class ClosedTimeRange(BaseModel):
    start_at: datetime | None = None
    end_at: datetime | None = None

    @model_validator(mode="after")
    def validate_order(self):
        if self.start_at and self.end_at and self.start_at > self.end_at:
            raise ValueError("start_at must not be after end_at")
        return self


class AlarmQuery(ClosedTimeRange):
    turbine_id: str = Field(pattern=r"^T0[1-9]$")
    fault_code: str | None = None
    alarm_status: Literal["ACTIVE", "CLEARED"] | None = None
    ascending: bool = True
    limit: int = Field(default=50, ge=1, le=50)

    _normalize_code = field_validator("fault_code", mode="before")(normalize_fault_code)


class LatestAlarmQuery(BaseModel):
    turbine_id: str = Field(pattern=r"^T0[1-9]$")


class WorkOrderQuery(BaseModel):
    turbine_id: str | None = Field(default=None, pattern=r"^T0[1-9]$")
    fault_code: str | None = None
    status: Literal["OPEN", "PLANNED", "IN_PROGRESS", "COMPLETED", "CANCELLED"] | None = None
    limit: int = Field(default=50, ge=1, le=50)

    _normalize_code = field_validator("fault_code", mode="before")(normalize_fault_code)

    @model_validator(mode="after")
    def require_business_filter(self):
        if not self.turbine_id and not self.fault_code:
            raise ValueError("turbine_id or fault_code is required")
        return self


class RepeatFaultQuery(ClosedTimeRange):
    turbine_id: str = Field(pattern=r"^T0[1-9]$")
    fault_code: str

    _normalize_code = field_validator("fault_code", mode="before")(normalize_fault_code)


class SearchKnowledgeInput(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    document_filter: Literal["manual", "regulation", "all"] = "all"
    fault_code: str | None = None
    top_k: int = Field(default=4, ge=1, le=6)

    _normalize_code = field_validator("fault_code", mode="before")(normalize_fault_code)


class KnowledgeChunk(BaseModel):
    chunk_id: str
    document: str
    document_kind: Literal["manual", "regulation"]
    heading_path: list[str]
    section: str
    fault_code: str | None = None
    text: str


class DatabaseEvidence(BaseModel):
    evidence_id: str
    source_table: str
    operation: str
    filters: dict[str, Any]
    rows: list[dict[str, Any]]


class DocumentEvidence(BaseModel):
    evidence_id: str
    chunk_id: str
    document: str
    heading_path: list[str]
    fault_code: str | None = None
    text: str
    score: float
    matched: bool = True
    query: str | None = None


class RepeatFaultResult(BaseModel):
    total_count: int
    max_window_count: int
    is_repeat: bool
    window_start: datetime | None
    window_end: datetime | None
    records: list[dict[str, Any]]


class RunEvent(BaseModel):
    kind: Literal["database", "rag", "agent", "error"]
    message: str


class AgentDraft(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)


class AgentAnswer(AgentDraft):
    database_evidence: list[DatabaseEvidence] = Field(default_factory=list)
    document_evidence: list[DocumentEvidence] = Field(default_factory=list)
    error: str | None = None
