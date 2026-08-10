from pydantic import SecretStr

from wind_agent.agent import factory
from wind_agent.agent.prompt import SYSTEM_PROMPT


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
    assert captured["extra_body"] == {"thinking": {"type": "disabled"}}
    assert captured["api_key"].get_secret_value() == "test-only-key"


def test_system_prompt_requires_direct_evidence_for_compound_judgments():
    assert "把问题中的每个判断拆成独立证据主题" in SYSTEM_PROMPT
    assert "每个判断都必须有直接支持它的文档片段" in SYSTEM_PROMPT
    assert "急停或安全链的工单合规" in SYSTEM_PROMPT
    assert "单板或模块能否立即更换" in SYSTEM_PROMPT
    assert "重复故障定义、工单优先级和处理要求分别检索" in SYSTEM_PROMPT


def test_system_prompt_routes_required_regulation_sections_separately():
    assert "第 2.1 条和第 4.1 条" in SYSTEM_PROMPT
    assert "第 5.1、5.2、7.1 和 7.3 条" in SYSTEM_PROMPT
    assert "第 3.1、3.2 和 3.3 条" in SYSTEM_PROMPT
    assert "每个条款分别调用一次 search_knowledge_base" in SYSTEM_PROMPT
    assert "条款号只是检索路由，不是业务结论" in SYSTEM_PROMPT


def test_system_prompt_routes_completed_eeprom_work_order_sources():
    assert "已完成工单或 EEPROM 参数异常的关闭合规" in SYSTEM_PROMPT
    assert "故障手册中的对应故障代码章节" in SYSTEM_PROMPT
    assert "规程第 6.1、6.3 和 6.4 条" in SYSTEM_PROMPT
    assert "每个来源分别调用 search_knowledge_base" in SYSTEM_PROMPT


def test_system_prompt_requires_all_work_order_fields_rendered_in_answer():
    assert "回答中逐项明确报告这六个工单字段" in SYSTEM_PROMPT
    assert "字段为空也必须明确写出未填写或无法确认" in SYSTEM_PROMPT


def test_system_prompt_keeps_structured_and_rendered_citations_aligned():
    assert "citations 列表与答案正文使用相同的 Evidence ID" in SYSTEM_PROMPT
