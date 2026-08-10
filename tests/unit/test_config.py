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
    assert settings.database_path.exists()
    assert settings.manual_path.exists()
    assert settings.regulation_path.exists()
    assert settings.related_files_dir == settings.project_root / "Related_files"
    assert isinstance(settings.rag_index_dir, Path)
