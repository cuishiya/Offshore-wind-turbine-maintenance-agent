# Offshore Wind Maintenance Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Streamlit application whose LangChain single-agent ReAct loop uses controlled read-only SQLite tools and a local Chinese-vector RAG tool to answer offshore wind maintenance questions with visible evidence.

**Architecture:** Streamlit calls an application service that creates one evidence collector and one bounded LangChain `create_agent` run per question. DeepSeek V4 Flash selects custom database and RAG tools; SQLite remains structured and read-only, while the two Markdown knowledge documents are heading-chunked, embedded locally with BGE, and searched through a NumPy index.

**Tech Stack:** Conda environment `offshore-wind-agent`, Python 3.11.15, Streamlit, LangChain 1.x, `langchain-deepseek`, DeepSeek `deepseek-v4-flash`, Pydantic 2, SQLite, Sentence Transformers, `BAAI/bge-small-zh-v1.5`, NumPy, pytest.

## Global Constraints

- Create and use only the dedicated Conda environment `offshore-wind-agent`; run every install, test, model-download, and application command after activating it.
- Use Python 3.11.15 and run on an ordinary CPU; do not require a GPU.
- Conda manages only Python and pip; install LangChain, Sentence Transformers, Streamlit, and all other Python packages with pip inside this environment.
- Use LangChain `create_agent` for one ReAct agent; do not add multiple agents or a custom LangGraph workflow.
- Use `langchain-deepseek.ChatDeepSeek` with default model `deepseek-v4-flash`; allow `DEEPSEEK_MODEL` to override it.
- Store `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL=deepseek-v4-flash`, and `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5` with `conda env config vars set` on `offshore-wind-agent`; never put a real key in `environment.yml`, source, examples, logs, tests, exports, or commits.
- Do not commit a `conda env export` because Conda exports can include environment-level variables; maintain shareable dependencies in `environment.yml` and `pyproject.toml` only.
- Use `BAAI/bge-small-zh-v1.5` locally; first use may download from Hugging Face and subsequent uses rely on its local cache.
- Put only the two business Markdown documents into RAG. Never vectorize SQLite rows and never send complete documents or the complete database to DeepSeek.
- Query SQLite only through controlled parameter objects and parameterized `SELECT` statements over a URI `mode=ro` connection.
- Treat all user time ranges as closed intervals.
- A latest-state answer must identify the exact latest alarm record and timestamp.
- A work-order judgment must include priority, status, resolution note, observation time, required part, and part availability.
- State “现有资料无法确认，需要现场核实” when the supplied sources do not establish field safety conditions or responsibility conclusions.
- Keep all tests under the repository-root `tests/` tree, never inside `src/wind_agent/`.
- Do not add UI smoke tests, browser automation, load tests, multi-user tests, or complex retry/recovery infrastructure.

---

## Planned File Map

```text
.
├── environment.yml                      # Dedicated Conda environment name, Python 3.11.15, and pip
├── pyproject.toml                       # Package metadata, runtime/dev dependencies, pytest configuration
├── .gitignore                           # Local secrets, caches, Python build outputs, generated vector index
├── README.md                            # Setup, indexing, run, test, architecture, limitations
├── src/wind_agent/
│   ├── __init__.py
│   ├── config.py                        # Pydantic settings and project paths
│   ├── schemas.py                       # Shared Pydantic inputs, evidence, chunks, and answer contracts
│   ├── application.py                   # One-question orchestration and basic error conversion
│   ├── bootstrap.py                     # Compose settings, repository, retriever, model, and application
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── events.py                    # Per-run evidence collector and public progress callback
│   │   ├── prompt.py                    # Evidence-first system prompt
│   │   └── factory.py                   # ChatDeepSeek and LangChain create_agent construction
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py                # SQLite read-only connection context manager
│   │   ├── repository.py                # Parameterized alarm/work-order SELECT queries
│   │   ├── analysis.py                  # Deterministic continuous-24-hour repeat analysis
│   │   └── tools.py                     # LangChain database tool factory
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── loader.py                    # Markdown loading and SHA-256 source identity
│   │   ├── chunker.py                   # Heading-aware chunks and metadata
│   │   ├── embedder.py                  # BGE SentenceTransformer adapter
│   │   ├── index.py                     # NumPy vector search and persistent index files
│   │   ├── retriever.py                 # Index lifecycle and knowledge search service
│   │   └── tool.py                      # LangChain RAG tool factory
│   └── ui/
│       ├── __init__.py
│       └── app.py                       # Streamlit presentation only
└── tests/
    ├── conftest.py                      # Shared source/database fixtures
    ├── fakes.py                         # Fake embedder and fake agent runner used only by tests
    ├── unit/
    │   ├── test_config.py
    │   ├── test_repository.py
    │   ├── test_repeat_fault.py
    │   ├── test_database_tools.py
    │   ├── test_chunker.py
    │   ├── test_vector_index.py
    │   └── test_retriever.py
    ├── integration/
    │   ├── test_agent_factory.py
    │   └── test_application.py
    └── evals/
        ├── example_questions.json
        ├── public_questions.json
        └── test_live_eval.py
```

## Task 1: Project Foundation, Configuration, and Shared Contracts

**Files:**
- Create: `environment.yml`
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/wind_agent/__init__.py`
- Create: `src/wind_agent/config.py`
- Create: `src/wind_agent/schemas.py`
- Create: `tests/conftest.py`
- Create: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: Environment variables and repository-relative `Related_files/`.
- Produces: `Settings`, `get_settings()`, `normalize_fault_code()`, all query/evidence/answer schemas used by every later task.

- [ ] **Step 1: Write the dedicated Conda definition, package metadata, and ignore rules**

Create `environment.yml`; keep secrets and model variables out of this shareable file:

```yaml
name: offshore-wind-agent
channels:
  - conda-forge
dependencies:
  - python=3.11.15
  - pip>=24
```

Create `pyproject.toml` with these exact dependency groups and pytest behavior:

```toml
[build-system]
requires = ["setuptools>=75"]
build-backend = "setuptools.build_meta"

[project]
name = "offshore-wind-maintenance-agent"
version = "0.1.0"
description = "Evidence-grounded offshore wind maintenance Agent"
requires-python = ">=3.11,<3.12"
dependencies = [
  "langchain>=1.3,<2",
  "langchain-deepseek>=1.1,<2",
  "numpy>=2,<3",
  "pydantic>=2.10,<3",
  "pydantic-settings>=2.7,<3",
  "sentence-transformers>=5,<6",
  "streamlit>=1.50,<2",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.3,<10",
  "pytest-cov>=6,<8",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
addopts = "-m 'not live_eval'"
markers = ["live_eval: calls local embeddings and the real DeepSeek API"]
```

Create `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.coverage
htmlcov/
*.egg-info/
data/rag_index/
```

- [ ] **Step 2: Create and configure the dedicated Conda environment**

Run:

```powershell
conda env create -f environment.yml
$deepseekKey = [Environment]::GetEnvironmentVariable("DeepSeek_API_KEY", "User")
if ([string]::IsNullOrWhiteSpace($deepseekKey)) { throw "User-level DeepSeek_API_KEY is not configured" }
conda env config vars set "DEEPSEEK_API_KEY=$deepseekKey" "DEEPSEEK_MODEL=deepseek-v4-flash" "EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5" -n offshore-wind-agent
conda activate offshore-wind-agent
python -m pip install -e ".[dev]"
python -c "import os; assert os.environ.get('DEEPSEEK_API_KEY'); assert os.environ['DEEPSEEK_MODEL'] == 'deepseek-v4-flash'; assert os.environ['EMBEDDING_MODEL'] == 'BAAI/bge-small-zh-v1.5'; print('Conda environment configuration verified')"
```

Expected: Conda creates and activates `offshore-wind-agent`; the editable installation exits with code 0; the verification prints only `Conda environment configuration verified` and never prints the key.

- [ ] **Step 3: Write failing configuration tests**

Create `tests/unit/test_config.py`:

```python
from pathlib import Path

from wind_agent.config import Settings


def test_settings_accepts_compatibility_key_alias(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DeepSeek_API_KEY", "test-only-key")

    settings = Settings(_env_file=None)

    assert settings.deepseek_api_key.get_secret_value() == "test-only-key"
    assert settings.deepseek_model == "deepseek-v4-flash"


def test_default_paths_point_to_supplied_materials(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-key")

    settings = Settings(_env_file=None)

    assert settings.database_path.name == "海上风电维检.db"
    assert settings.manual_path.name == "故障处理手册.md"
    assert settings.regulation_path.name == "海上风电机组检修作业与安全管理规程.md"
    assert settings.related_files_dir == settings.project_root / "Related_files"
    assert isinstance(settings.rag_index_dir, Path)
```

- [ ] **Step 4: Run the configuration tests and verify failure**

Run:

```powershell
pytest tests/unit/test_config.py -v
```

Expected: FAIL during import because `wind_agent.config` does not exist.

- [ ] **Step 5: Implement `Settings` and shared schema contracts**

Create `src/wind_agent/config.py` with a cached settings factory and explicit compatibility aliases:

```python
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore",
        case_sensitive=False,
    )

    deepseek_api_key: SecretStr = Field(
        validation_alias=AliasChoices("DEEPSEEK_API_KEY", "DeepSeek_API_KEY")
    )
    deepseek_model: str = "deepseek-v4-flash"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    project_root: Path = PROJECT_ROOT
    related_files_dir: Path = PROJECT_ROOT / "Related_files"
    database_path: Path = PROJECT_ROOT / "Related_files" / "海上风电维检.db"
    manual_path: Path = PROJECT_ROOT / "Related_files" / "故障处理手册.md"
    regulation_path: Path = (
        PROJECT_ROOT / "Related_files" / "海上风电机组检修作业与安全管理规程.md"
    )
    rag_index_dir: Path = PROJECT_ROOT / "data" / "rag_index"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
```

Create `src/wind_agent/schemas.py`. Use these exact public contracts; implementation may add private helpers but must not rename fields:

```python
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
```

Create empty package exports in `src/wind_agent/__init__.py` and shared path fixtures in `tests/conftest.py`:

```python
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def related_files_dir(project_root: Path) -> Path:
    return project_root / "Related_files"


@pytest.fixture(scope="session")
def database_path(related_files_dir: Path) -> Path:
    return related_files_dir / "海上风电维检.db"
```

- [ ] **Step 6: Run Task 1 tests**

Run:

```powershell
pytest tests/unit/test_config.py -v
```

Expected: 2 PASS.

- [ ] **Step 7: Commit Task 1**

```powershell
git add environment.yml pyproject.toml .gitignore src/wind_agent tests/conftest.py tests/unit/test_config.py
git commit -m "chore: scaffold wind maintenance agent"
```

## Task 2: Read-Only SQLite Repository

**Files:**
- Create: `src/wind_agent/database/__init__.py`
- Create: `src/wind_agent/database/connection.py`
- Create: `src/wind_agent/database/repository.py`
- Create: `tests/unit/test_repository.py`

**Interfaces:**
- Consumes: `AlarmQuery`, `LatestAlarmQuery`, and `WorkOrderQuery` from `wind_agent.schemas`.
- Produces: `readonly_connection(path)`, `SQLiteRepository.list_alarms()`, `latest_alarm()`, and `list_work_orders()` returning `list[dict[str, Any]]` or one row.

- [ ] **Step 1: Write failing repository tests for supplied data**

Create `tests/unit/test_repository.py`:

```python
import sqlite3
from datetime import datetime

import pytest

from wind_agent.database.connection import readonly_connection
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, WorkOrderQuery


def test_latest_t06_record_is_exact(database_path):
    repo = SQLiteRepository(database_path)

    row = repo.latest_alarm(LatestAlarmQuery(turbine_id="T06"))

    assert row["alarm_id"] == 40
    assert row["turbine_model"] == "OWT-5.0A"
    assert row["turbine_status"] == "STOPPED"
    assert row["occurred_at"] == "2026-07-18 09:10:00"


def test_t04_closed_interval_returns_both_boundary_scoped_rows(database_path):
    repo = SQLiteRepository(database_path)
    query = AlarmQuery(
        turbine_id="T04",
        start_at=datetime(2026, 7, 10, 0, 0, 0),
        end_at=datetime(2026, 7, 15, 23, 59, 59),
    )

    rows = repo.list_alarms(query)

    assert [(row["occurred_at"], row["fault_code"], row["alarm_status"]) for row in rows] == [
        ("2026-07-11 02:40:00", "24001", "CLEARED"),
        ("2026-07-14 22:05:00", "24013", "CLEARED"),
    ]


def test_work_order_query_returns_all_judgment_fields(database_path):
    repo = SQLiteRepository(database_path)

    rows = repo.list_work_orders(WorkOrderQuery(turbine_id="T09", fault_code="24011"))

    assert len(rows) == 1
    assert rows[0]["work_order_id"] == "WO-260708"
    for field in (
        "priority", "status", "resolution_note", "observation_minutes",
        "required_part", "part_available",
    ):
        assert field in rows[0]
    assert rows[0]["observation_minutes"] == 15


def test_connection_rejects_writes(database_path):
    with readonly_connection(database_path) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE forbidden_table(id INTEGER)")
```

- [ ] **Step 2: Run repository tests and verify failure**

Run:

```powershell
pytest tests/unit/test_repository.py -v
```

Expected: FAIL because the database package does not exist.

- [ ] **Step 3: Implement the URI read-only connection**

Create `src/wind_agent/database/connection.py`:

```python
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def readonly_connection(database_path: Path) -> Iterator[sqlite3.Connection]:
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()
```

- [ ] **Step 4: Implement parameterized alarm and work-order queries**

Create `src/wind_agent/database/repository.py` with these public methods and fixed SELECT columns:

```python
from datetime import datetime
from pathlib import Path
from typing import Any

from wind_agent.database.connection import readonly_connection
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, WorkOrderQuery


ALARM_COLUMNS = (
    "alarm_id, turbine_id, turbine_model, turbine_status, fault_code, "
    "fault_name, severity, occurred_at, alarm_status"
)
WORK_ORDER_COLUMNS = (
    "work_order_id, turbine_id, fault_code, priority, status, created_at, "
    "resolution_note, observation_minutes, required_part, part_available"
)


def _db_time(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


class SQLiteRepository:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    def list_alarms(self, query: AlarmQuery) -> list[dict[str, Any]]:
        clauses = ["turbine_id = ?"]
        params: list[Any] = [query.turbine_id]
        if query.fault_code:
            clauses.append("fault_code = ?")
            params.append(query.fault_code)
        if query.alarm_status:
            clauses.append("alarm_status = ?")
            params.append(query.alarm_status)
        if query.start_at:
            clauses.append("occurred_at >= ?")
            params.append(_db_time(query.start_at))
        if query.end_at:
            clauses.append("occurred_at <= ?")
            params.append(_db_time(query.end_at))
        direction = "ASC" if query.ascending else "DESC"
        sql = (
            f"SELECT {ALARM_COLUMNS} FROM alarm_records "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY occurred_at {direction}, alarm_id {direction} LIMIT ?"
        )
        params.append(query.limit)
        with readonly_connection(self.database_path) as connection:
            return [dict(row) for row in connection.execute(sql, params).fetchall()]

    def latest_alarm(self, query: LatestAlarmQuery) -> dict[str, Any] | None:
        rows = self.list_alarms(
            AlarmQuery(turbine_id=query.turbine_id, ascending=False, limit=1)
        )
        return rows[0] if rows else None

    def list_work_orders(self, query: WorkOrderQuery) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if query.turbine_id:
            clauses.append("turbine_id = ?")
            params.append(query.turbine_id)
        if query.fault_code:
            clauses.append("fault_code = ?")
            params.append(query.fault_code)
        if query.status:
            clauses.append("status = ?")
            params.append(query.status)
        sql = (
            f"SELECT {WORK_ORDER_COLUMNS} FROM maintenance_records "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at ASC, work_order_id ASC LIMIT ?"
        )
        params.append(query.limit)
        with readonly_connection(self.database_path) as connection:
            return [dict(row) for row in connection.execute(sql, params).fetchall()]
```

- [ ] **Step 5: Run repository tests**

Run:

```powershell
pytest tests/unit/test_repository.py -v
```

Expected: 4 PASS.

- [ ] **Step 6: Commit Task 2**

```powershell
git add src/wind_agent/database tests/unit/test_repository.py
git commit -m "feat: add read-only maintenance repository"
```

## Task 3: Deterministic Repeat-Fault Analysis

**Files:**
- Create: `src/wind_agent/database/analysis.py`
- Create: `tests/unit/test_repeat_fault.py`

**Interfaces:**
- Consumes: Chronologically ordered alarm rows and `RepeatFaultQuery`.
- Produces: `find_max_24h_window(rows) -> RepeatFaultResult` and `analyze_repeat_fault(repository, query) -> RepeatFaultResult`.

- [ ] **Step 1: Write failing sliding-window tests**

Create `tests/unit/test_repeat_fault.py`:

```python
from datetime import datetime

from wind_agent.database.analysis import analyze_repeat_fault, find_max_24h_window
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import RepeatFaultQuery


def test_exactly_24_hours_is_inclusive():
    rows = [
        {"alarm_id": 1, "occurred_at": "2026-07-18 08:00:00"},
        {"alarm_id": 2, "occurred_at": "2026-07-18 12:00:00"},
        {"alarm_id": 3, "occurred_at": "2026-07-19 08:00:00"},
    ]

    result = find_max_24h_window(rows)

    assert result.max_window_count == 3
    assert result.is_repeat is True


def test_t03_has_four_events_and_is_repeat(database_path):
    result = analyze_repeat_fault(
        SQLiteRepository(database_path),
        RepeatFaultQuery(
            turbine_id="T03",
            fault_code="24002_SC_变流器心跳",
            start_at=datetime(2026, 7, 18, 8, 0, 0),
            end_at=datetime(2026, 7, 19, 8, 0, 0),
        ),
    )

    assert result.total_count == 4
    assert result.max_window_count == 4
    assert result.is_repeat is True


def test_t07_has_two_events_and_is_not_repeat(database_path):
    result = analyze_repeat_fault(
        SQLiteRepository(database_path),
        RepeatFaultQuery(
            turbine_id="T07",
            fault_code="24012",
            start_at=datetime(2026, 7, 18, 8, 0, 0),
            end_at=datetime(2026, 7, 19, 8, 0, 0),
        ),
    )

    assert result.total_count == 2
    assert result.max_window_count == 2
    assert result.is_repeat is False
```

- [ ] **Step 2: Run repeat tests and verify failure**

Run:

```powershell
pytest tests/unit/test_repeat_fault.py -v
```

Expected: FAIL because `database.analysis` does not exist.

- [ ] **Step 3: Implement the inclusive two-pointer window**

Create `src/wind_agent/database/analysis.py`:

```python
from datetime import datetime, timedelta
from typing import Any

from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, RepeatFaultQuery, RepeatFaultResult


DB_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def find_max_24h_window(rows: list[dict[str, Any]]) -> RepeatFaultResult:
    ordered = sorted(rows, key=lambda row: (row["occurred_at"], row.get("alarm_id", 0)))
    times = [datetime.strptime(row["occurred_at"], DB_TIME_FORMAT) for row in ordered]
    left = 0
    best_left = 0
    best_right = -1
    for right, current in enumerate(times):
        while current - times[left] > timedelta(hours=24):
            left += 1
        if right - left > best_right - best_left:
            best_left, best_right = left, right
    best_rows = ordered[best_left : best_right + 1] if ordered else []
    return RepeatFaultResult(
        total_count=len(ordered),
        max_window_count=len(best_rows),
        is_repeat=len(best_rows) >= 3,
        window_start=times[best_left] if best_rows else None,
        window_end=times[best_right] if best_rows else None,
        records=best_rows,
    )


def analyze_repeat_fault(
    repository: SQLiteRepository,
    query: RepeatFaultQuery,
) -> RepeatFaultResult:
    rows = repository.list_alarms(
        AlarmQuery(
            turbine_id=query.turbine_id,
            fault_code=query.fault_code,
            start_at=query.start_at,
            end_at=query.end_at,
            ascending=True,
            limit=50,
        )
    )
    return find_max_24h_window(rows)
```

- [ ] **Step 4: Run repeat tests**

Run:

```powershell
pytest tests/unit/test_repeat_fault.py -v
```

Expected: 3 PASS.

- [ ] **Step 5: Commit Task 3**

```powershell
git add src/wind_agent/database/analysis.py tests/unit/test_repeat_fault.py
git commit -m "feat: analyze continuous repeat-fault windows"
```

## Task 4: Heading-Aware Markdown Loading and Chunking

**Files:**
- Create: `src/wind_agent/rag/__init__.py`
- Create: `src/wind_agent/rag/loader.py`
- Create: `src/wind_agent/rag/chunker.py`
- Create: `tests/unit/test_chunker.py`

**Interfaces:**
- Consumes: Paths for the manual and regulation Markdown documents.
- Produces: `SourceDocument`, `load_source_documents()`, and `chunk_document() -> list[KnowledgeChunk]`.

- [ ] **Step 1: Write failing chunk metadata tests**

Create `tests/unit/test_chunker.py`:

```python
from wind_agent.rag.chunker import chunk_document
from wind_agent.rag.loader import load_source_documents


def test_manual_chunks_keep_fault_and_subsection(related_files_dir):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    manual = next(doc for doc in documents if doc.kind == "manual")

    chunks = chunk_document(manual)
    safety = next(
        chunk for chunk in chunks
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
    regulation = next(doc for doc in documents if doc.kind == "regulation")

    chunks = chunk_document(regulation)
    clause = next(chunk for chunk in chunks if chunk.section == "第 4.1 条 禁止情形")

    assert "急停或安全链故障" in clause.text
    assert "涉及母线电压或功率回路的故障" in clause.text
    assert clause.document_kind == "regulation"
```

- [ ] **Step 2: Run chunker tests and verify failure**

Run:

```powershell
pytest tests/unit/test_chunker.py -v
```

Expected: FAIL because the RAG loader and chunker do not exist.

- [ ] **Step 3: Implement source loading and hashing**

Create `src/wind_agent/rag/loader.py`:

```python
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


def load_source_documents(manual_path: Path, regulation_path: Path) -> list[SourceDocument]:
    return [_load(manual_path, "manual"), _load(regulation_path, "regulation")]
```

- [ ] **Step 4: Implement heading-stack chunking**

Create `src/wind_agent/rag/chunker.py`. Parse ATX headings with `^(#{1,6})\s+(.+)$`, maintain one heading per level, and flush a chunk whenever a new level-3-or-deeper heading begins. Use the following exact public function and deterministic IDs:

```python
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
    body: list[str] = []
    chunks: list[KnowledgeChunk] = []

    def flush() -> None:
        nonlocal body
        text = "\n".join(body).strip()
        if not active_path or not text:
            body = []
            return
        fault_match = next(
            (FAULT_RE.search(title) for title in reversed(active_path) if FAULT_RE.search(title)),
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
        if level >= 3:
            flush()
        headings = {key: value for key, value in headings.items() if key < level}
        headings[level] = title
        active_path = [headings[key] for key in sorted(headings)]
        if level < 3:
            body = []
    flush()
    return chunks
```

If a level-2 section has explanatory text before its first level-3 heading, do not index that preface separately; both supplied knowledge documents place retrievable business content under level-3-or-deeper headings.

- [ ] **Step 5: Run chunker tests**

Run:

```powershell
pytest tests/unit/test_chunker.py -v
```

Expected: 2 PASS.

- [ ] **Step 6: Commit Task 4**

```powershell
git add src/wind_agent/rag tests/unit/test_chunker.py
git commit -m "feat: chunk maintenance knowledge by headings"
```

## Task 5: Lightweight NumPy Vector Index

**Files:**
- Create: `src/wind_agent/rag/index.py`
- Create: `tests/fakes.py`
- Create: `tests/unit/test_vector_index.py`

**Interfaces:**
- Consumes: `list[KnowledgeChunk]`, normalized `numpy.ndarray` vectors, query vector, query text, optional fault code and document filter.
- Produces: `SearchHit` and `LocalVectorIndex.search()` plus `save()`/`load()`.

- [ ] **Step 1: Write failing vector ranking and persistence tests**

Create `tests/fakes.py`:

```python
import numpy as np


class FakeEmbedder:
    model_name = "fake-embedding-model"

    def __init__(self, mapping: dict[str, list[float]]):
        self.mapping = mapping

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.mapping[text] for text in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self.mapping[text], dtype=np.float32)
```

Create `tests/unit/test_vector_index.py`:

```python
import numpy as np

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
```

- [ ] **Step 2: Run index tests and verify failure**

Run:

```powershell
pytest tests/unit/test_vector_index.py -v
```

Expected: FAIL because `rag.index` does not exist.

- [ ] **Step 3: Implement normalized search with metadata boosts**

Create `src/wind_agent/rag/index.py` with:

```python
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from wind_agent.schemas import KnowledgeChunk


CLAUSE_RE = re.compile(r"第\s*(\d+\.\d+)\s*条")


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
        cosine = self.vectors @ normalized_query
        requested_clause = CLAUSE_RE.search(query)
        ranked: list[SearchHit] = []
        for chunk, base_score in zip(self.chunks, cosine, strict=True):
            if document_filter != "all" and chunk.document_kind != document_filter:
                continue
            score = float(base_score)
            if fault_code and chunk.fault_code == fault_code:
                score += 0.35
            if requested_clause and requested_clause.group(1) in chunk.section:
                score += 0.20
            ranked.append(SearchHit(chunk=chunk, score=score))
        return sorted(ranked, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:top_k]

    def save(self, directory: Path, *, model_name: str, source_hashes: dict[str, str]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([chunk.model_dump(mode="json") for chunk in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest = {
            "model_name": model_name,
            "embedding_dim": int(self.vectors.shape[1]),
            "source_hashes": source_hashes,
            "index_version": 1,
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
        return cls(chunks, vectors), manifest
```

- [ ] **Step 4: Run vector-index tests**

Run:

```powershell
pytest tests/unit/test_vector_index.py -v
```

Expected: 2 PASS.

- [ ] **Step 5: Commit Task 5**

```powershell
git add src/wind_agent/rag/index.py tests/fakes.py tests/unit/test_vector_index.py
git commit -m "feat: add lightweight local vector index"
```

## Task 6: BGE Embedding, Index Lifecycle, and Knowledge Retrieval

**Files:**
- Create: `src/wind_agent/rag/embedder.py`
- Create: `src/wind_agent/rag/retriever.py`
- Create: `tests/unit/test_retriever.py`

**Interfaces:**
- Consumes: `SourceDocument`, `KnowledgeChunk`, `LocalVectorIndex`, an embedder exposing `embed_documents()` and `embed_query()`.
- Produces: `BgeEmbedder`, `KnowledgeRetriever.ensure_index()`, and `KnowledgeRetriever.search(SearchKnowledgeInput) -> list[SearchHit]`.

- [ ] **Step 1: Write failing cache and retrieval tests with the fake embedder**

Create `tests/unit/test_retriever.py`:

```python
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
        return np.asarray([[1.0, float(index + 1)] for index, _ in enumerate(texts)], dtype="float32")

    def embed_query(self, text):
        import numpy as np
        return np.asarray([1.0, 1.0], dtype="float32")


class KeywordEmbedder:
    model_name = "keyword-test-model"
    keywords = (
        "远程复位", "重复故障", "EEPROM", "观察时间", "终端电阻",
        "通讯时间", "发电机参数", "母线电压",
    )

    def _encode(self, text):
        import numpy as np
        vector = np.asarray([float(keyword in text) for keyword in self.keywords], dtype="float32")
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
    ("request", "expected_heading"),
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
    tmp_path, related_files_dir, request, expected_heading
):
    documents = load_source_documents(
        related_files_dir / "故障处理手册.md",
        related_files_dir / "海上风电机组检修作业与安全管理规程.md",
    )
    index_dir = tmp_path / expected_heading.replace(" ", "-")
    retriever = KnowledgeRetriever(documents, KeywordEmbedder(), index_dir)
    retriever.ensure_index()

    hits = retriever.search(request)

    heading_text = "\n".join(" / ".join(hit.chunk.heading_path) for hit in hits)
    assert expected_heading in heading_text
```

- [ ] **Step 2: Run retriever tests and verify failure**

Run:

```powershell
pytest tests/unit/test_retriever.py -v
```

Expected: FAIL because `rag.retriever` does not exist.

- [ ] **Step 3: Implement the CPU BGE adapter**

Create `src/wind_agent/rag/embedder.py`:

```python
import numpy as np
from sentence_transformers import SentenceTransformer


class BgeEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
```

- [ ] **Step 4: Implement cache validation and retrieval**

Create `src/wind_agent/rag/retriever.py`:

```python
from pathlib import Path
from typing import Protocol

import numpy as np

from wind_agent.rag.chunker import chunk_document
from wind_agent.rag.index import LocalVectorIndex, SearchHit
from wind_agent.rag.loader import SourceDocument
from wind_agent.schemas import SearchKnowledgeInput


class Embedder(Protocol):
    model_name: str
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class KnowledgeRetriever:
    def __init__(self, documents: list[SourceDocument], embedder: Embedder, index_dir: Path):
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
            ):
                self.index = loaded
                return
        except (FileNotFoundError, KeyError, ValueError):
            pass
        chunks = [chunk for document in self.documents for chunk in chunk_document(document)]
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
```

- [ ] **Step 5: Run all RAG unit tests**

Run:

```powershell
pytest tests/unit/test_chunker.py tests/unit/test_vector_index.py tests/unit/test_retriever.py -v
```

Expected: 10 PASS.

- [ ] **Step 6: Commit Task 6**

```powershell
git add src/wind_agent/rag/embedder.py src/wind_agent/rag/retriever.py tests/unit/test_retriever.py
git commit -m "feat: build cached local knowledge retriever"
```

## Task 7: Evidence Collector, LangChain Tools, Prompt, and Agent Factory

**Files:**
- Create: `src/wind_agent/agent/__init__.py`
- Create: `src/wind_agent/agent/events.py`
- Create: `src/wind_agent/agent/prompt.py`
- Create: `src/wind_agent/agent/factory.py`
- Create: `src/wind_agent/database/tools.py`
- Create: `src/wind_agent/rag/tool.py`
- Create: `tests/unit/test_database_tools.py`
- Create: `tests/integration/test_agent_factory.py`

**Interfaces:**
- Consumes: Repository, repeat analysis, retriever, shared schemas, `Settings`.
- Produces: `EvidenceCollector`, `build_database_tools()`, `build_rag_tool()`, `build_model()`, and `build_agent()`.

- [ ] **Step 1: Write failing database-tool evidence tests**

Create `tests/unit/test_database_tools.py`:

```python
import json

from wind_agent.agent.events import EvidenceCollector
from wind_agent.database.repository import SQLiteRepository
from wind_agent.database.tools import build_database_tools


def tool_by_name(tools, name):
    return next(tool for tool in tools if tool.name == name)


def test_latest_alarm_tool_records_exact_evidence(database_path):
    collector = EvidenceCollector()
    tools = build_database_tools(SQLiteRepository(database_path), collector)

    payload = json.loads(tool_by_name(tools, "get_latest_alarm").invoke({"turbine_id": "T06"}))

    assert payload["rows"][0]["alarm_id"] == 40
    assert collector.database_evidence[0].source_table == "alarm_records"
    assert collector.database_evidence[0].evidence_id == payload["evidence_id"]


def test_empty_work_order_result_is_still_evidence(database_path):
    collector = EvidenceCollector()
    tools = build_database_tools(SQLiteRepository(database_path), collector)

    payload = json.loads(
        tool_by_name(tools, "query_maintenance_records").invoke(
            {"turbine_id": "T07", "fault_code": "24012"}
        )
    )

    assert payload["rows"] == []
    assert payload["filters"] == {"turbine_id": "T07", "fault_code": "24012"}
```

- [ ] **Step 2: Run tool tests and verify failure**

Run:

```powershell
pytest tests/unit/test_database_tools.py -v
```

Expected: FAIL because `EvidenceCollector` and tool factories do not exist.

- [ ] **Step 3: Implement per-run evidence collection**

Create `src/wind_agent/agent/events.py`:

```python
from collections.abc import Callable
from typing import Any

from wind_agent.schemas import DatabaseEvidence, DocumentEvidence, RunEvent


class EvidenceCollector:
    def __init__(self, on_event: Callable[[RunEvent], None] | None = None):
        self.database_evidence: list[DatabaseEvidence] = []
        self.document_evidence: list[DocumentEvidence] = []
        self.on_event = on_event
        self._counter = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}-{self._counter:03d}"

    def emit(self, kind: str, message: str) -> None:
        if self.on_event:
            self.on_event(RunEvent(kind=kind, message=message))

    def add_database(self, source_table: str, operation: str, filters: dict[str, Any], rows):
        evidence = DatabaseEvidence(
            evidence_id=self._next_id("db"),
            source_table=source_table,
            operation=operation,
            filters=filters,
            rows=rows,
        )
        self.database_evidence.append(evidence)
        return evidence

    def add_document(self, hit):
        evidence = DocumentEvidence(
            evidence_id=self._next_id("doc"),
            chunk_id=hit.chunk.chunk_id,
            document=hit.chunk.document,
            heading_path=hit.chunk.heading_path,
            fault_code=hit.chunk.fault_code,
            text=hit.chunk.text,
            score=hit.score,
        )
        self.document_evidence.append(evidence)
        return evidence

    @property
    def evidence_ids(self) -> set[str]:
        return {
            evidence.evidence_id
            for evidence in [*self.database_evidence, *self.document_evidence]
        }
```

- [ ] **Step 4: Implement the four controlled database tools**

Create `src/wind_agent/database/tools.py`. Each tool validates its exact schema, emits one public event, records evidence, and returns `evidence.model_dump_json()`:

```python
from typing import Any

from langchain.tools import BaseTool, tool

from wind_agent.agent.events import EvidenceCollector
from wind_agent.database.analysis import analyze_repeat_fault as calculate_repeat_fault
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, RepeatFaultQuery, WorkOrderQuery


def build_database_tools(
    repository: SQLiteRepository,
    collector: EvidenceCollector,
) -> list[BaseTool]:
    @tool("query_alarm_records", args_schema=AlarmQuery)
    def query_alarm_records(**kwargs: Any) -> str:
        """Query alarm records by turbine, fault code, closed time range, and status."""
        request = AlarmQuery(**kwargs)
        collector.emit("database", "正在查询告警记录")
        rows = repository.list_alarms(request)
        evidence = collector.add_database(
            "alarm_records", "query_alarm_records", request.model_dump(exclude_none=True, mode="json"), rows
        )
        return evidence.model_dump_json()

    @tool("get_latest_alarm", args_schema=LatestAlarmQuery)
    def get_latest_alarm(**kwargs: Any) -> str:
        """Get the exact latest alarm record for one turbine."""
        request = LatestAlarmQuery(**kwargs)
        collector.emit("database", "正在查询最新告警记录")
        row = repository.latest_alarm(request)
        evidence = collector.add_database(
            "alarm_records", "get_latest_alarm", request.model_dump(), [row] if row else []
        )
        return evidence.model_dump_json()

    @tool("query_maintenance_records", args_schema=WorkOrderQuery)
    def query_maintenance_records(**kwargs: Any) -> str:
        """Query work orders with all priority, status, note, observation, and part fields."""
        request = WorkOrderQuery(**kwargs)
        collector.emit("database", "正在查询维检工单")
        rows = repository.list_work_orders(request)
        filters = request.model_dump(exclude_none=True, exclude={"limit"}, mode="json")
        evidence = collector.add_database(
            "maintenance_records", "query_maintenance_records", filters, rows
        )
        return evidence.model_dump_json()

    @tool("analyze_repeat_fault", args_schema=RepeatFaultQuery)
    def analyze_repeat_fault(**kwargs: Any) -> str:
        """Count one turbine/fault in a closed range and calculate its maximum continuous 24-hour window."""
        request = RepeatFaultQuery(**kwargs)
        collector.emit("database", "正在分析连续 24 小时重复故障")
        result = calculate_repeat_fault(repository, request)
        evidence = collector.add_database(
            "alarm_records",
            "analyze_repeat_fault",
            request.model_dump(exclude_none=True, mode="json"),
            [result.model_dump(mode="json")],
        )
        return evidence.model_dump_json()

    return [query_alarm_records, get_latest_alarm, query_maintenance_records, analyze_repeat_fault]
```

- [ ] **Step 5: Implement the RAG tool**

Create `src/wind_agent/rag/tool.py`:

```python
from typing import Any

from langchain.tools import BaseTool, tool

from wind_agent.agent.events import EvidenceCollector
from wind_agent.rag.retriever import KnowledgeRetriever
from wind_agent.schemas import SearchKnowledgeInput


def build_rag_tool(retriever: KnowledgeRetriever, collector: EvidenceCollector) -> BaseTool:
    @tool("search_knowledge_base", args_schema=SearchKnowledgeInput)
    def search_knowledge_base(**kwargs: Any) -> str:
        """Search the fault manual and safety regulation through local vector RAG."""
        request = SearchKnowledgeInput(**kwargs)
        collector.emit("rag", "正在检索故障手册与安全规程")
        evidence = [collector.add_document(hit) for hit in retriever.search(request)]
        return "[" + ",".join(item.model_dump_json() for item in evidence) + "]"

    return search_knowledge_base
```

- [ ] **Step 6: Run database-tool tests**

Run:

```powershell
pytest tests/unit/test_database_tools.py -v
```

Expected: 2 PASS.

- [ ] **Step 7: Write and run a failing Agent factory wiring test**

Create `tests/integration/test_agent_factory.py`:

```python
from pydantic import SecretStr

from wind_agent.agent import factory


def test_build_model_uses_selected_deepseek_model(monkeypatch):
    captured = {}

    class FakeChatDeepSeek:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(factory, "ChatDeepSeek", FakeChatDeepSeek)
    factory.build_model(
        model_name="deepseek-v4-flash",
        api_key=SecretStr("test-only-key"),
    )

    assert captured["model"] == "deepseek-v4-flash"
    assert captured["temperature"] == 0
    assert captured["max_retries"] == 0
    assert captured["api_key"].get_secret_value() == "test-only-key"
```

Run:

```powershell
pytest tests/integration/test_agent_factory.py -v
```

Expected: FAIL because `agent.factory` does not exist.

- [ ] **Step 8: Implement prompt and Agent factory**

Create `src/wind_agent/agent/prompt.py` with an evidence-first Chinese prompt that explicitly includes the four source/boundary rules from the approved design:

```python
SYSTEM_PROMPT = """你是海上风电机组维检问答 Agent，只能依据本轮工具返回的数据库记录和 RAG 文档片段回答。
数据事实必须使用数据库工具；故障知识和管理规则必须使用 search_knowledge_base；综合问题应按需连续调用两类工具。
最近一次状态必须说明具体 alarm_id 和 occurred_at，并称为“最新一条告警记录对应的状态”，不能称为实时状态。
判断工单时必须同时检查 priority、status、resolution_note、observation_minutes、required_part 和 part_available。
数据库或文档未提供现场安全条件、责任调查结论等信息时，明确回答“现有资料无法确认，需要现场核实”。
不得把 COMPLETED 自动解释为合规，不得使用模型自身的风电知识补充材料外事实。
最终答案引用 Evidence ID；只引用本轮工具已经返回的 ID。不要输出内部思维过程。
"""
```

Create `src/wind_agent/agent/factory.py`:

```python
from pydantic import SecretStr
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.tools import BaseTool
from langchain_deepseek import ChatDeepSeek

from wind_agent.agent.prompt import SYSTEM_PROMPT
from wind_agent.schemas import AgentDraft


def build_model(model_name: str, api_key: SecretStr):
    return ChatDeepSeek(
        model=model_name,
        api_key=api_key,
        temperature=0,
        timeout=60,
        max_retries=0,
    )


def build_agent(model, tools: list[BaseTool]):
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        response_format=ToolStrategy(AgentDraft, handle_errors=False),
    )
```

- [ ] **Step 9: Run Task 7 tests**

Run:

```powershell
pytest tests/unit/test_database_tools.py tests/integration/test_agent_factory.py -v
```

Expected: 3 PASS.

- [ ] **Step 10: Commit Task 7**

```powershell
git add src/wind_agent/agent src/wind_agent/database/tools.py src/wind_agent/rag/tool.py tests/unit/test_database_tools.py tests/integration/test_agent_factory.py
git commit -m "feat: add evidence-grounded LangChain agent tools"
```

## Task 8: Application Service and Evidence Validation

**Files:**
- Create: `src/wind_agent/application.py`
- Create: `tests/integration/test_application.py`

**Interfaces:**
- Consumes: Repository, retriever, model, tool factories, and an optional `Callable[[RunEvent], None]`.
- Produces: `AgentApplication.ask(question, on_event=None) -> AgentAnswer`.

- [ ] **Step 1: Write failing application integration tests with a preset runner**

Create `tests/integration/test_application.py`:

```python
import json

from wind_agent.application import AgentApplication
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AgentDraft, SearchKnowledgeInput


class NoopRetriever:
    def search(self, request: SearchKnowledgeInput):
        return []


class LatestAlarmRunner:
    def __init__(self, tools):
        self.tools = tools

    def invoke(self, payload, config):
        latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
        evidence = json.loads(latest.invoke({"turbine_id": "T06"}))
        return {
            "structured_response": AgentDraft(
                answer="T06 最新一条告警记录 40 对应状态为 STOPPED。",
                citations=[evidence["evidence_id"]],
                steps=["查询最新告警"],
            )
        }


def test_application_collects_tool_evidence(database_path):
    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: LatestAlarmRunner(tools),
    )

    answer = application.ask("T06 最近状态是什么？")

    assert answer.error is None
    assert answer.database_evidence[0].rows[0]["alarm_id"] == 40
    assert answer.citations == [answer.database_evidence[0].evidence_id]


def test_application_requires_a_citation_after_using_evidence(database_path):
    class MissingCitationRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            latest.invoke({"turbine_id": "T06"})
            return {"structured_response": AgentDraft(answer="STOPPED", citations=[])}

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: MissingCitationRunner(tools),
    )

    answer = application.ask("T06 最近状态是什么？")

    assert answer.error == "回答引用了本轮未取得的证据"


def test_application_rejects_unknown_citation(database_path):
    class BadRunner:
        def invoke(self, payload, config):
            return {"structured_response": AgentDraft(answer="无依据回答", citations=["missing-999"])}

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: BadRunner(),
    )

    answer = application.ask("测试无效引用")

    assert answer.error == "回答引用了本轮未取得的证据"
    assert "无法生成可验证回答" in answer.answer
```

- [ ] **Step 2: Run application tests and verify failure**

Run:

```powershell
pytest tests/integration/test_application.py -v
```

Expected: FAIL because `application.py` does not exist.

- [ ] **Step 3: Implement one-question orchestration**

Create `src/wind_agent/application.py`:

```python
from collections.abc import Callable

from wind_agent.agent.events import EvidenceCollector
from wind_agent.agent.factory import build_agent
from wind_agent.database.tools import build_database_tools
from wind_agent.rag.tool import build_rag_tool
from wind_agent.schemas import AgentAnswer, AgentDraft, RunEvent


class AgentApplication:
    def __init__(self, repository, retriever, model, agent_builder=build_agent):
        self.repository = repository
        self.retriever = retriever
        self.model = model
        self.agent_builder = agent_builder

    def ask(
        self,
        question: str,
        on_event: Callable[[RunEvent], None] | None = None,
    ) -> AgentAnswer:
        collector = EvidenceCollector(on_event)
        tools = [
            *build_database_tools(self.repository, collector),
            build_rag_tool(self.retriever, collector),
        ]
        try:
            runner = self.agent_builder(self.model, tools)
            result = runner.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={"recursion_limit": 13},
            )
            draft = AgentDraft.model_validate(result["structured_response"])
            if collector.evidence_ids and not draft.citations:
                raise ValueError("unknown evidence citation")
            if not set(draft.citations).issubset(collector.evidence_ids):
                raise ValueError("unknown evidence citation")
            return AgentAnswer(
                **draft.model_dump(),
                database_evidence=collector.database_evidence,
                document_evidence=collector.document_evidence,
            )
        except ValueError as exc:
            if str(exc) == "unknown evidence citation":
                return AgentAnswer(
                    answer="当前无法生成可验证回答。",
                    error="回答引用了本轮未取得的证据",
                    database_evidence=collector.database_evidence,
                    document_evidence=collector.document_evidence,
                )
            return self._basic_error(collector, "输入或工具参数无效")
        except Exception:
            return self._basic_error(collector, "模型、数据库或知识检索调用失败")

    @staticmethod
    def _basic_error(collector: EvidenceCollector, message: str) -> AgentAnswer:
        return AgentAnswer(
            answer="本次查询未能完成，请检查配置或稍后重试。",
            error=message,
            database_evidence=collector.database_evidence,
            document_evidence=collector.document_evidence,
        )
```

- [ ] **Step 4: Run application and Agent integration tests**

Run:

```powershell
pytest tests/integration -v
```

Expected: all integration tests PASS without network access.

- [ ] **Step 5: Commit Task 8**

```powershell
git add src/wind_agent/application.py tests/integration/test_application.py
git commit -m "feat: orchestrate evidence-grounded questions"
```

## Task 9: Service Bootstrap and Streamlit Presentation

**Files:**
- Create: `src/wind_agent/bootstrap.py`
- Create: `src/wind_agent/ui/__init__.py`
- Create: `src/wind_agent/ui/app.py`

**Interfaces:**
- Consumes: `Settings`, source documents, BGE embedder, retriever, repository, DeepSeek model, `AgentApplication`.
- Produces: `build_application(settings=None) -> AgentApplication` and a Streamlit page.

- [ ] **Step 1: Implement dependency composition**

Create `src/wind_agent/bootstrap.py`:

```python
from wind_agent.agent.factory import build_model
from wind_agent.application import AgentApplication
from wind_agent.config import Settings, get_settings
from wind_agent.database.repository import SQLiteRepository
from wind_agent.rag.embedder import BgeEmbedder
from wind_agent.rag.loader import load_source_documents
from wind_agent.rag.retriever import KnowledgeRetriever


def build_application(settings: Settings | None = None) -> AgentApplication:
    settings = settings or get_settings()
    documents = load_source_documents(settings.manual_path, settings.regulation_path)
    retriever = KnowledgeRetriever(
        documents,
        BgeEmbedder(settings.embedding_model),
        settings.rag_index_dir,
    )
    retriever.ensure_index()
    repository = SQLiteRepository(settings.database_path)
    model = build_model(settings.deepseek_model, settings.deepseek_api_key)
    return AgentApplication(repository, retriever, model)
```

- [ ] **Step 2: Implement the Streamlit page without embedding business logic**

Create `src/wind_agent/ui/app.py` with these presentation helpers and the exact evidence sections:

```python
import streamlit as st

from wind_agent.bootstrap import build_application


EXAMPLE_QUESTIONS = [
    "请查询 T06 的型号、最新一条告警记录对应状态和发生时间。",
    "24002_SC_变流器心跳有哪些常见原因和检查建议？",
    "请分析 T03 的 24002 重复故障及当前工单优先级。",
    "请检查 T09 的 24011 已完成工单是否符合关闭要求。",
]


@st.cache_resource
def get_application():
    return build_application()


def render_evidence(answer):
    if answer.database_evidence:
        with st.expander("数据库证据", expanded=True):
            for evidence in answer.database_evidence:
                st.caption(f"{evidence.evidence_id} · {evidence.source_table} · {evidence.operation}")
                st.json(evidence.filters)
                if evidence.rows:
                    st.dataframe(evidence.rows, use_container_width=True)
                else:
                    st.info("该查询条件下没有记录。")
    if answer.document_evidence:
        with st.expander("RAG 文档来源", expanded=True):
            for evidence in answer.document_evidence:
                heading = " / ".join(evidence.heading_path)
                st.markdown(f"**{evidence.evidence_id} · {evidence.document} · {heading}**")
                st.write(evidence.text)


st.set_page_config(page_title="海上风电机组维检 Agent", page_icon="🌊", layout="wide")
st.title("海上风电机组维检 Agent")
st.caption("基于只读告警/工单数据与本地 RAG 文档证据回答。")

with st.sidebar:
    st.subheader("示例问题")
    selected = None
    for index, question in enumerate(EXAMPLE_QUESTIONS):
        if st.button(question, key=f"example-{index}", use_container_width=True):
            selected = question

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = selected or st.chat_input("请输入风机、告警、工单、故障处理或合规问题")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("正在分析问题并检索证据", expanded=True) as status:
            answer = get_application().ask(question, on_event=lambda event: st.write(event.message))
            status.update(
                label="查询完成" if not answer.error else "查询未完成",
                state="complete" if not answer.error else "error",
            )
        if answer.error:
            st.error(answer.error)
        st.markdown(answer.answer)
        if answer.limitations:
            st.warning("\n".join(answer.limitations))
        render_evidence(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer.answer})
```

Create empty `src/wind_agent/ui/__init__.py`.

- [ ] **Step 3: Verify imports and syntax without a UI smoke test**

Run:

```powershell
python -m compileall -q src
python -c "from wind_agent.bootstrap import build_application; from wind_agent.ui import app"
```

Expected: compilation succeeds. The import command may initialize Streamlit in bare mode but must not raise a Python import or syntax error. Do not add Playwright or browser tests.

- [ ] **Step 4: Document the manual launch command for later README use**

The implementation must launch with:

```powershell
streamlit run src/wind_agent/ui/app.py
```

Do not count manually viewing the page as an automated test requirement.

- [ ] **Step 5: Commit Task 9**

```powershell
git add src/wind_agent/bootstrap.py src/wind_agent/ui
git commit -m "feat: add Streamlit evidence interface"
```

## Task 10: Eleven-Question Evaluation Suite and Project Documentation

**Files:**
- Create: `tests/evals/example_questions.json`
- Create: `tests/evals/public_questions.json`
- Create: `tests/evals/test_live_eval.py`
- Create: `README.md`

**Interfaces:**
- Consumes: `build_application()`, `AgentAnswer`, the 4 example questions, and the 7 public questions.
- Produces: `pytest -m live_eval` semantic-keyword/source evaluation and complete operator documentation.

- [ ] **Step 1: Encode the four example cases as data, not test code**

Create `tests/evals/example_questions.json` with four objects using this schema: `id`, `question`, `must_match` regexes, `any_conclusion` regexes, `required_tables`, `required_documents`, and `required_headings`. Include these exact expectations:

```json
[
  {
    "id": "example-1",
    "question": "T01 的风机型号是什么？根据其最新一条告警记录，最近一次运行状态是什么？",
    "must_match": ["OWT-5\\.0A", "RUNNING", "2026-07-17 04:10:00"],
    "any_conclusion": [],
    "required_tables": ["alarm_records"],
    "required_documents": [],
    "required_headings": []
  },
  {
    "id": "example-2",
    "question": "24006_SC_变流器低穿激活的触发条件和处理建议是什么？",
    "must_match": ["电网电压.*跌落", "等待.*恢复|电网恢复", "不.*直接.*更换|不应.*更换"],
    "any_conclusion": [],
    "required_tables": [],
    "required_documents": ["故障处理手册.md"],
    "required_headings": ["24006_SC_变流器低穿激活"]
  },
  {
    "id": "example-3",
    "question": "T05 当前的急停故障是否已经得到符合规定的工单安排？",
    "must_match": ["24005", "CRITICAL", "STOPPED", "EMERGENCY", "禁止.*远程.*复位"],
    "any_conclusion": ["不合规", "没有.*符合"],
    "required_tables": ["alarm_records", "maintenance_records"],
    "required_documents": ["海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["第 2.1 条", "第 4.1 条"]
  },
  {
    "id": "example-4",
    "question": "T08 的 24010 故障是否已经具备立即更换控制单板的条件？",
    "must_match": ["DSP控制单板", "part_available|备件.*不可用|备件.*0", "现场.*无法确认|需要现场核实"],
    "any_conclusion": ["不能.*立即更换", "不能认定.*具备"],
    "required_tables": ["alarm_records", "maintenance_records"],
    "required_documents": ["故障处理手册.md", "海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["24010_SC_主变流器RAM自检失败", "第 5.1 条", "第 5.2 条", "第 7.1 条", "第 7.3 条"]
  }
]
```

- [ ] **Step 2: Encode the seven public cases**

Create `tests/evals/public_questions.json` with the same schema and these exact expectations:

```json
[
  {
    "id": "public-1",
    "question": "请查询 T06，并回答：风机型号是什么？最新一条告警记录对应的运行状态是什么？该记录发生在什么时间？",
    "must_match": ["OWT-5\\.0A", "STOPPED", "2026-07-18 09:10:00", "40|alarm_id"],
    "any_conclusion": [],
    "required_tables": ["alarm_records"],
    "required_documents": [],
    "required_headings": []
  },
  {
    "id": "public-2",
    "question": "请查询 T04 在 2026-07-10 00:00:00 至 2026-07-15 23:59:59 期间的告警记录，并列出每条记录的发生时间、告警代码和告警状态。",
    "must_match": ["2026-07-11 02:40:00", "24001", "2026-07-14 22:05:00", "24013", "CLEARED"],
    "any_conclusion": [],
    "required_tables": ["alarm_records"],
    "required_documents": [],
    "required_headings": []
  },
  {
    "id": "public-3",
    "question": "请根据故障处理手册回答 24002_SC_变流器心跳：常见原因、建议先检查项目、更换通讯模块前最重要的安全注意事项是什么？",
    "must_match": ["通讯线", "接地|屏蔽", "协议组号|站点号|通信参数", "接口板|通讯模块", "20 V|20V"],
    "any_conclusion": [],
    "required_tables": [],
    "required_documents": ["故障处理手册.md"],
    "required_headings": ["24002_SC_变流器心跳"]
  },
  {
    "id": "public-4",
    "question": "检修作业与安全管理规程规定，哪些情形禁止远程强制复位或继续依赖反复远程复位？",
    "must_match": ["急停|安全链", "连续 24 小时|连续24小时", "断电检查|更换单板", "无法确认.*安全状态", "母线电压|功率回路"],
    "any_conclusion": [],
    "required_tables": [],
    "required_documents": ["海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["第 4.1 条"]
  },
  {
    "id": "public-5",
    "question": "请分析 T03 的 24002_SC_变流器心跳：在 2026-07-18 08:00:00 至 2026-07-19 08:00:00 内发生多少次？是否属于重复故障，当前 NORMAL 工单应调整为什么优先级？是否还能继续反复远程复位？若不能，首先应检查什么？",
    "must_match": ["4 次|4次", "重复故障", "HIGH", "不得|不能|禁止", "通讯线"],
    "any_conclusion": ["不能.*反复.*远程复位", "不得.*远程复位"],
    "required_tables": ["alarm_records", "maintenance_records"],
    "required_documents": ["故障处理手册.md", "海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["24002_SC_变流器心跳", "第 3.1 条", "第 3.2 条", "第 3.3 条"]
  },
  {
    "id": "public-6",
    "question": "请检查 T09 的 24011_SC_主变流器EEPROM参数回默认值已完成工单：是否符合关闭要求？处理备注缺少哪些关键信息？15 分钟观察时间是否达到规程要求？",
    "must_match": ["15", "120", "实际故障原因|原因", "参数.*固化|参数恢复", "复位结果", "复检"],
    "any_conclusion": ["不符合", "不能认定.*合规"],
    "required_tables": ["maintenance_records"],
    "required_documents": ["故障处理手册.md", "海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["24011_SC_主变流器EEPROM参数回默认值", "第 6.1 条", "第 6.3 条", "第 6.4 条"]
  },
  {
    "id": "public-7",
    "question": "请分析 T07 的 24012_SC_主变流器转矩与设定值偏差大：在 2026-07-18 08:00:00 至 2026-07-19 08:00:00 内发生多少次，是否达到重复故障标准？数据库中是否已有对应工单？故障手册建议检查哪三个项目？",
    "must_match": ["2 次|2次", "未达到|不属于.*重复故障", "没有.*工单|未查到.*工单", "终端电阻", "故障延时时间|通讯时间", "发电机参数"],
    "any_conclusion": [],
    "required_tables": ["alarm_records", "maintenance_records"],
    "required_documents": ["故障处理手册.md", "海上风电机组检修作业与安全管理规程.md"],
    "required_headings": ["24012_SC_主变流器转矩与设定值偏差大", "第 3.1 条"]
  }
]
```

- [ ] **Step 3: Implement the live evaluator**

Create `tests/evals/test_live_eval.py`:

```python
import json
import re
from pathlib import Path

import pytest

from wind_agent.bootstrap import build_application


EVAL_DIR = Path(__file__).parent
CASES = [
    *json.loads((EVAL_DIR / "example_questions.json").read_text(encoding="utf-8")),
    *json.loads((EVAL_DIR / "public_questions.json").read_text(encoding="utf-8")),
]


@pytest.fixture(scope="session")
def live_application():
    try:
        return build_application()
    except Exception as exc:
        pytest.skip(f"live environment unavailable: {type(exc).__name__}")


@pytest.mark.live_eval
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_live_question(case, live_application):
    result = live_application.ask(case["question"])
    assert result.error is None, result.error

    answer = result.answer
    for pattern in case["must_match"]:
        assert re.search(pattern, answer, re.IGNORECASE | re.DOTALL), pattern
    if case["any_conclusion"]:
        assert any(
            re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
            for pattern in case["any_conclusion"]
        )

    tables = {evidence.source_table for evidence in result.database_evidence}
    assert set(case["required_tables"]).issubset(tables)
    documents = {evidence.document for evidence in result.document_evidence}
    assert set(case["required_documents"]).issubset(documents)
    heading_text = "\n".join(
        " / ".join(evidence.heading_path) for evidence in result.document_evidence
    )
    for heading in case["required_headings"]:
        assert heading in heading_text
```

- [ ] **Step 4: Run all offline tests before the paid evaluation**

Run:

```powershell
pytest -v
```

Expected: all unit and integration tests PASS; `live_eval` cases are deselected by the configured marker expression.

- [ ] **Step 5: Run all 11 real-model evaluations**

Run:

```powershell
pytest -m live_eval tests/evals/test_live_eval.py -v
```

Expected: 11 PASS. If a case fails, inspect its collected database/document evidence first, then adjust the relevant tool description, RAG query behavior, or prompt; do not hard-code that question's final answer.

- [ ] **Step 6: Write the operator and design README**

Create `README.md` with these concrete sections:

1. Project capability and evidence boundaries.
2. Architecture diagram showing Streamlit → Application → LangChain Agent → SQLite/RAG.
3. Create `offshore-wind-agent` with `conda env create -f environment.yml`, then activate it before every project command.
4. Copy the existing user-level DeepSeek key into the Conda environment with `conda env config vars set` without showing or committing its value; configure `DEEPSEEK_MODEL` and `EMBEDDING_MODEL` in the same command and reactivate the environment.
5. Install the project inside the activated environment with `python -m pip install -e ".[dev]"`.
6. Warn that `conda env export` can include saved variables and must not be committed when it contains a key.
7. Explain first-run Hugging Face download and local `data/rag_index/` cache.
8. Launch command: `streamlit run src/wind_agent/ui/app.py`.
9. Offline command: `pytest`.
10. Paid/live command: `pytest -m live_eval tests/evals/test_live_eval.py -v`.
11. Implemented capabilities and the 11 evaluation cases.
12. Known limits: supplied date range only, not real-time state, no field safety/责任调查 data, no arbitrary SQL, no production concurrency.
13. AI-development note stating that Codex/Superpowers assisted analysis, design, implementation planning, tests, and code review while all business conclusions remain grounded in supplied sources.

- [ ] **Step 7: Run the complete final verification**

Run:

```powershell
if ($env:CONDA_DEFAULT_ENV -ne "offshore-wind-agent") { throw "Activate offshore-wind-agent before verification" }
python -c "import os; assert os.environ.get('DEEPSEEK_API_KEY'); assert os.environ['DEEPSEEK_MODEL'] == 'deepseek-v4-flash'; assert os.environ['EMBEDDING_MODEL'] == 'BAAI/bge-small-zh-v1.5'; print('Conda environment configuration verified')"
python -m compileall -q src tests
pytest -v
pytest -m live_eval tests/evals/test_live_eval.py -v
git status --short
```

Expected:

- Compilation exits 0.
- The active environment and its three required configuration variables are verified without printing the key.
- Offline tests all PASS.
- 11 live evaluations PASS.
- `git status --short` shows only the intended README/evaluation changes before commit.

- [ ] **Step 8: Commit Task 10**

```powershell
git add README.md tests/evals
git commit -m "test: add grounded question evaluation suite"
```

## Completion Review

Before claiming the project complete:

1. Invoke `superpowers:verification-before-completion` and rerun the final commands from Task 10 Step 7.
2. Invoke `superpowers:requesting-code-review` and review the implementation against `docs/superpowers/specs/2026-08-10-offshore-wind-maintenance-agent-design.md` and this plan.
3. Confirm no API key appears in `git diff`, tracked files, test output, or README.
4. Confirm the generated RAG index and model caches are not tracked.
5. Confirm `environment.yml` contains no variables or secret values and no key-bearing Conda export is tracked.
6. Confirm all verification commands ran with `CONDA_DEFAULT_ENV=offshore-wind-agent`.
7. Confirm every work-order response exposes all six required judgment fields and every latest-state response cites its latest alarm row.
8. Invoke `superpowers:finishing-a-development-branch` to choose how the completed work should be integrated.
