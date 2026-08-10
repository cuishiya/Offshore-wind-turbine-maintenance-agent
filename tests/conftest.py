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
    return related_files_dir / "娴蜂笂椋庣數缁存.db"
