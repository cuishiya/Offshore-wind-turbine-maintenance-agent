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
    database_path: Path = PROJECT_ROOT / "Related_files" / "娴蜂笂椋庣數缁存.db"
    manual_path: Path = PROJECT_ROOT / "Related_files" / "鏁呴殰澶勭悊鎵嬪唽.md"
    regulation_path: Path = (
        PROJECT_ROOT / "Related_files" / "娴蜂笂椋庣數鏈虹粍妫€淇綔涓氫笌瀹夊叏绠＄悊瑙勭▼.md"
    )
    rag_index_dir: Path = PROJECT_ROOT / "data" / "rag_index"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
