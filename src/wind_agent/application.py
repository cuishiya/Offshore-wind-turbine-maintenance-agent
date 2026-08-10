import re
from collections.abc import Callable

from wind_agent.agent.events import EvidenceCollector
from wind_agent.agent.factory import build_agent
from wind_agent.database.tools import build_database_tools
from wind_agent.rag.tool import build_rag_tool
from wind_agent.schemas import AgentAnswer, AgentDraft, RunEvent


EVIDENCE_ID_RE = re.compile(r"(?<![\w-])(?:db|doc)-\d{3}(?![\w-])")
EVIDENCE_VALIDATION_ERROR = "回答缺少一致且可验证的本轮证据引用"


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
            collector_ids = collector.evidence_ids
            structured_citations = list(dict.fromkeys(draft.citations))
            rendered_ids = list(dict.fromkeys(EVIDENCE_ID_RE.findall(draft.answer)))
            if (
                not collector_ids
                or not structured_citations
                or not set(structured_citations).issubset(collector_ids)
                or not set(rendered_ids).issubset(collector_ids)
            ):
                raise ValueError("invalid evidence citation")
            canonical_answer = draft.answer
            rendered_id_set = set(rendered_ids)
            missing_structured_ids = [
                evidence_id
                for evidence_id in structured_citations
                if evidence_id not in rendered_id_set
            ]
            canonical_citations = [*rendered_ids, *missing_structured_ids]
            if missing_structured_ids:
                canonical_answer += (
                    "\n\n证据引用：" + "、".join(missing_structured_ids)
                )
            answer_data = draft.model_dump()
            answer_data.update(
                answer=canonical_answer,
                citations=canonical_citations,
            )
            return AgentAnswer(
                **answer_data,
                database_evidence=collector.database_evidence,
                document_evidence=collector.document_evidence,
            )
        except ValueError as exc:
            if str(exc) == "invalid evidence citation":
                return AgentAnswer(
                    answer="当前无法生成可验证回答。",
                    error=EVIDENCE_VALIDATION_ERROR,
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
