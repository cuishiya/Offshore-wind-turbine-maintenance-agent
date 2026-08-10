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
