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
                answer=(
                    "T06 最新一条告警记录 40 对应状态为 STOPPED。"
                    f"来源：{evidence['evidence_id']}。"
                ),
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

    assert answer.error == "回答缺少一致且可验证的本轮证据引用"


def test_application_rejects_unknown_structured_citation(database_path):
    class BadRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            evidence = json.loads(latest.invoke({"turbine_id": "T06"}))
            return {
                "structured_response": AgentDraft(
                    answer=f"来源 {evidence['evidence_id']}。",
                    citations=[evidence["evidence_id"], "missing-999"],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: BadRunner(tools),
    )

    answer = application.ask("测试无效引用")

    assert answer.error == "回答缺少一致且可验证的本轮证据引用"
    assert "无法生成可验证回答" in answer.answer


def test_application_rejects_unknown_rendered_citation(database_path):
    class BadRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            evidence = json.loads(latest.invoke({"turbine_id": "T06"}))
            return {
                "structured_response": AgentDraft(
                    answer=f"来源 {evidence['evidence_id']} 和 db-999。",
                    citations=[evidence["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: BadRunner(tools),
    )

    answer = application.ask("测试正文中的无效引用")

    assert answer.error == "回答缺少一致且可验证的本轮证据引用"


def test_application_rejects_business_answer_without_any_evidence(database_path):
    class FabricatingRunner:
        def invoke(self, payload, config):
            return {
                "structured_response": AgentDraft(
                    answer="T06 当前已安全恢复运行。",
                    citations=[],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: FabricatingRunner(),
    )

    answer = application.ask("T06 当前是否安全？")

    assert answer.error == "回答缺少一致且可验证的本轮证据引用"
    assert answer.database_evidence == []
    assert answer.document_evidence == []


def test_application_appends_footer_when_known_structured_citation_is_not_rendered(
    database_path,
):
    class HiddenCitationRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            evidence = json.loads(latest.invoke({"turbine_id": "T06"}))
            return {
                "structured_response": AgentDraft(
                    answer="最新记录对应状态为 STOPPED。",
                    citations=[evidence["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: HiddenCitationRunner(tools),
    )

    answer = application.ask("T06 最近状态是什么？")

    assert answer.error is None
    assert answer.citations == ["db-001"]
    assert answer.answer.endswith("证据引用：db-001")


def test_application_uses_all_known_rendered_ids_when_structured_list_omits_one(
    database_path,
):
    class PartiallyStructuredRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            first = json.loads(latest.invoke({"turbine_id": "T06"}))
            second = json.loads(latest.invoke({"turbine_id": "T05"}))
            return {
                "structured_response": AgentDraft(
                    answer=(
                        f"T06 来源 {first['evidence_id']}，"
                        f"另见 {second['evidence_id']}。"
                    ),
                    citations=[first["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: PartiallyStructuredRunner(tools),
    )

    answer = application.ask("比较 T06 和 T05。")

    assert answer.error is None
    assert answer.citations == ["db-001", "db-002"]


def test_application_appends_known_structured_citation_not_rendered(database_path):
    class ExtraStructuredRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            rendered = json.loads(latest.invoke({"turbine_id": "T06"}))
            extra = json.loads(latest.invoke({"turbine_id": "T05"}))
            return {
                "structured_response": AgentDraft(
                    answer=f"T06 最新状态来源：{rendered['evidence_id']}。",
                    citations=[extra["evidence_id"], rendered["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: ExtraStructuredRunner(tools),
    )

    answer = application.ask("T06 最近状态是什么？")

    assert answer.error is None
    assert answer.citations == ["db-001", "db-002"]
    assert answer.answer.endswith("证据引用：db-002")


def test_application_unions_rendered_document_with_structured_database_citation(
    database_path,
):
    class MixedCitationRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            search = next(
                tool for tool in self.tools if tool.name == "search_knowledge_base"
            )
            database = json.loads(latest.invoke({"turbine_id": "T06"}))
            document = json.loads(
                search.invoke({"query": "无匹配测试", "document_filter": "all"})
            )[0]
            return {
                "structured_response": AgentDraft(
                    answer=f"文档检索结果为 {document['evidence_id']}。",
                    citations=[database["evidence_id"], document["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: MixedCitationRunner(tools),
    )

    answer = application.ask("结合数据库和文档回答。")

    assert answer.error is None
    assert answer.citations == ["doc-002", "db-001"]
    assert answer.answer.endswith("证据引用：db-001")


def test_application_preserves_first_rendered_order_for_canonical_citations(
    database_path,
):
    class ReorderedRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            latest = next(tool for tool in self.tools if tool.name == "get_latest_alarm")
            first = json.loads(latest.invoke({"turbine_id": "T06"}))
            second = json.loads(latest.invoke({"turbine_id": "T05"}))
            return {
                "structured_response": AgentDraft(
                    answer=(
                        f"先引用 {second['evidence_id']}，"
                        f"再引用 {first['evidence_id']}。"
                    ),
                    citations=[first["evidence_id"], second["evidence_id"]],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: ReorderedRunner(tools),
    )

    answer = application.ask("比较 T05 和 T06。")

    assert answer.error is None
    assert answer.citations == ["db-002", "db-001"]


def test_application_can_cite_structured_empty_rag_search(database_path):
    class InsufficientEvidenceRunner:
        def __init__(self, tools):
            self.tools = tools

        def invoke(self, payload, config):
            search = next(
                tool for tool in self.tools if tool.name == "search_knowledge_base"
            )
            evidence = json.loads(
                search.invoke(
                    {
                        "query": "巧克力蛋糕配方",
                        "document_filter": "all",
                    }
                )
            )[0]
            return {
                "structured_response": AgentDraft(
                    answer=(
                        "知识库未找到足够依据，无法回答。"
                        f"检索结果：{evidence['evidence_id']}。"
                    ),
                    citations=[evidence["evidence_id"]],
                    limitations=["没有匹配的资料片段"],
                )
            }

    application = AgentApplication(
        repository=SQLiteRepository(database_path),
        retriever=NoopRetriever(),
        model=object(),
        agent_builder=lambda model, tools: InsufficientEvidenceRunner(tools),
    )

    answer = application.ask("巧克力蛋糕怎么做？")

    assert answer.error is None
    assert answer.citations == ["doc-001"]
    assert answer.document_evidence[0].matched is False
