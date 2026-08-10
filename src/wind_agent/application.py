from collections.abc import Callable

from wind_agent.agent.events import EvidenceCollector
from wind_agent.agent.factory import build_agent
from wind_agent.database.tools import build_database_tools
from wind_agent.rag.tool import build_rag_tool
from wind_agent.schemas import AgentAnswer, AgentDraft, RunEvent


class AgentApplication:
    """Run one evidence-grounded agent question at a time."""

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
