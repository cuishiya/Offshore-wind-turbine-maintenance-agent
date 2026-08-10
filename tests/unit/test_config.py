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

    assert settings.database_path.name == "娴蜂笂椋庣數缁存.db"
    assert settings.manual_path.name == "鏁呴殰澶勭悊鎵嬪唽.md"
    assert settings.regulation_path.name == "娴蜂笂椋庣數鏈虹粍妫€淇綔涓氫笌瀹夊叏绠＄悊瑙勭▼.md"
    assert settings.related_files_dir == settings.project_root / "Related_files"
    assert isinstance(settings.rag_index_dir, Path)
