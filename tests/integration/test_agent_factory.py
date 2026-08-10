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
