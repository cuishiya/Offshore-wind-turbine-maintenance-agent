import json
import re
from pathlib import Path

import pytest

from wind_agent.bootstrap import build_application
from wind_agent.schemas import AgentAnswer, DatabaseEvidence, DocumentEvidence


EVAL_DIR = Path(__file__).parent
CASES = [
    *json.loads((EVAL_DIR / "example_questions.json").read_text(encoding="utf-8")),
    *json.loads((EVAL_DIR / "public_questions.json").read_text(encoding="utf-8")),
]
WORK_ORDER_JUDGMENT_FIELDS = {
    "priority",
    "status",
    "resolution_note",
    "observation_minutes",
    "required_part",
    "part_available",
}


def _assert_latest_alarm_record(question, answer, citations, database_evidence):
    if "最新" not in question or "告警" not in question:
        return

    latest_evidence = [
        evidence
        for evidence in database_evidence
        if evidence.operation == "get_latest_alarm"
    ]
    assert latest_evidence, "latest-state question must use get_latest_alarm"
    evidence = latest_evidence[-1]
    assert len(evidence.rows) == 1, "get_latest_alarm must return one concrete row"
    assert evidence.evidence_id in citations, "latest alarm evidence must be cited"
    row = evidence.rows[0]
    for field in ("alarm_id", "occurred_at"):
        assert field in row, f"latest alarm evidence missing {field}"
        assert str(row[field]) in answer, f"answer missing latest {field}={row[field]}"


def _assert_required_evidence(case, result):
    cited_ids = set(result.citations)
    cited_database = [
        evidence
        for evidence in result.database_evidence
        if evidence.evidence_id in cited_ids
    ]
    cited_documents = [
        evidence
        for evidence in result.document_evidence
        if evidence.evidence_id in cited_ids and evidence.matched
    ]

    tables = {evidence.source_table for evidence in cited_database}
    assert set(case["required_tables"]).issubset(tables), "required tables not cited"
    documents = {evidence.document for evidence in cited_documents}
    assert set(case["required_documents"]).issubset(
        documents
    ), "required documents not cited"
    heading_text = "\n".join(
        " / ".join(evidence.heading_path) for evidence in cited_documents
    )
    for heading in case["required_headings"]:
        assert heading in heading_text, f"required heading not cited: {heading}"

    if "maintenance_records" in case["required_tables"]:
        work_order_evidence = [
            evidence
            for evidence in cited_database
            if evidence.operation == "query_maintenance_records"
        ]
        assert work_order_evidence, "query_maintenance_records evidence must be cited"
        for evidence in work_order_evidence:
            for row in evidence.rows:
                missing = WORK_ORDER_JUDGMENT_FIELDS.difference(row)
                assert not missing, f"work-order row missing fields: {sorted(missing)}"


def test_latest_alarm_contract_requires_specific_record_values():
    evidence = DatabaseEvidence(
        evidence_id="db-1",
        source_table="alarm_records",
        operation="get_latest_alarm",
        filters={"turbine_id": "T06"},
        rows=[{"alarm_id": 40, "occurred_at": "2026-07-18 09:10:00"}],
    )

    with pytest.raises(AssertionError, match="alarm_id"):
        _assert_latest_alarm_record(
            "最新一条告警记录对应的运行状态是什么？",
            "状态为 STOPPED，发生于 2026-07-18 09:10:00。",
            ["db-1"],
            [evidence],
        )


def test_public_7_accepts_equivalent_missing_work_order_wording():
    case = next(case for case in CASES if case["id"] == "public-7")

    assert any(
        re.search(pattern, "数据库中不存在对应工单")
        for pattern in case["must_match"]
    )


def test_public_7_accepts_equivalent_unqueried_work_order_wording():
    case = next(case for case in CASES if case["id"] == "public-7")

    assert any(
        re.search(pattern, "数据库中未查询到 T07 机组该故障代码对应的任何工单")
        for pattern in case["must_match"]
    )


def test_public_7_accepts_equivalent_temporarily_absent_work_order_wording():
    case = next(case for case in CASES if case["id"] == "public-7")
    answer = "数据库中暂无对应工单"

    assert any(re.search(pattern, answer) for pattern in case["must_match"])
    assert any(
        re.search(pattern, answer) for pattern in case["work_order_must_match"]
    )


def test_example_3_accepts_equivalent_negative_compliance_wording():
    case = next(case for case in CASES if case["id"] == "example-3")

    assert any(
        re.search(pattern, "当前工单安排不符合规定")
        for pattern in case["any_conclusion"]
    )


def test_example_3_accepts_grouped_unfilled_work_order_fields():
    case = next(case for case in CASES if case["id"] == "example-3")
    answer = (
        "工单 priority=NORMAL、status=PLANNED，resolution_note 为待安排现场检查急停回路；"
        "observation_minutes、required_part、part_available 均未填写。"
    )

    for pattern in case["work_order_must_match"]:
        assert re.search(pattern, answer, re.IGNORECASE | re.DOTALL), pattern


@pytest.mark.parametrize(
    ("case_id", "field"),
    [
        ("example-3", "observation_minutes"),
        ("example-3", "required_part"),
        ("example-3", "part_available"),
        ("example-4", "observation_minutes"),
        ("public-5", "resolution_note"),
        ("public-5", "observation_minutes"),
        ("public-6", "required_part"),
        ("public-6", "part_available"),
    ],
)
def test_work_order_null_patterns_accept_explicit_unfilled_wording(case_id, field):
    case = next(case for case in CASES if case["id"] == case_id)
    field_patterns = [
        pattern for pattern in case["work_order_must_match"] if field in pattern
    ]

    assert field_patterns, f"missing answer contract for {case_id}.{field}"
    assert any(re.search(pattern, f"{field}：未填写") for pattern in field_patterns)


def test_example_4_accepts_optional_spacing_in_component_name():
    case = next(case for case in CASES if case["id"] == "example-4")

    assert any(
        re.search(pattern, "需要更换 DSP 控制单板")
        for pattern in case["must_match"]
    )


def test_example_4_forbidden_patterns_ignore_negative_readiness_sentence():
    case = next(case for case in CASES if case["id"] == "example-4")
    answer = "不得认定已经具备立即更换条件。"

    assert not any(
        re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
        for pattern in case["forbidden_conclusions"]
    )


@pytest.mark.parametrize(
    "answer",
    [
        "关闭合规性检查\n结论：该工单不符合关闭要求。",
        "该工单不能认定合规，也不可按合规完成。",
    ],
)
def test_public_6_forbidden_patterns_ignore_titles_and_negative_conclusions(answer):
    case = next(case for case in CASES if case["id"] == "public-6")

    assert not any(
        re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
        for pattern in case["forbidden_conclusions"]
    )


@pytest.mark.parametrize(
    "answer",
    ["结论：该工单符合关闭要求。", "可按合规完成。"],
)
def test_public_6_forbidden_patterns_still_reject_explicit_positive_conclusions(
    answer,
):
    case = next(case for case in CASES if case["id"] == "public-6")

    assert any(
        re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
        for pattern in case["forbidden_conclusions"]
    )


def test_required_document_must_be_cited_not_merely_collected():
    case = {
        "required_tables": [],
        "required_documents": ["故障处理手册.md"],
        "required_headings": [],
    }
    result = AgentAnswer(
        answer="仅引用数据库 db-001。",
        citations=["db-001"],
        database_evidence=[
            DatabaseEvidence(
                evidence_id="db-001",
                source_table="alarm_records",
                operation="query_alarm_records",
                filters={},
                rows=[],
            )
        ],
        document_evidence=[
            DocumentEvidence(
                evidence_id="doc-002",
                chunk_id="manual-chunk",
                document="故障处理手册.md",
                heading_path=["故障章节"],
                text="未引用的手册内容",
                score=0.9,
            )
        ],
    )

    with pytest.raises(AssertionError, match="required documents"):
        _assert_required_evidence(case, result)


def test_work_order_table_requires_cited_maintenance_query_operation():
    case = {
        "required_tables": ["maintenance_records"],
        "required_documents": [],
        "required_headings": [],
    }
    evidence = DatabaseEvidence(
        evidence_id="db-001",
        source_table="maintenance_records",
        operation="wrong_operation",
        filters={},
        rows=[],
    )
    result = AgentAnswer(
        answer="工单为空 db-001。",
        citations=["db-001"],
        database_evidence=[evidence],
    )

    with pytest.raises(AssertionError, match="query_maintenance_records"):
        _assert_required_evidence(case, result)


def test_work_order_rows_require_all_six_judgment_fields():
    case = {
        "required_tables": ["maintenance_records"],
        "required_documents": [],
        "required_headings": [],
    }
    evidence = DatabaseEvidence(
        evidence_id="db-001",
        source_table="maintenance_records",
        operation="query_maintenance_records",
        filters={},
        rows=[
            {
                "priority": "NORMAL",
                "status": "OPEN",
                "resolution_note": None,
                "observation_minutes": None,
                "required_part": "通讯模块",
            }
        ],
    )
    result = AgentAnswer(
        answer="工单详情 db-001。",
        citations=["db-001"],
        database_evidence=[evidence],
    )

    with pytest.raises(AssertionError, match="part_available"):
        _assert_required_evidence(case, result)


@pytest.mark.parametrize(
    ("case_id", "negative_answer", "positive_answer"),
    [
        (
            "example-3",
            "当前工单安排不符合规定，不能认定合规。",
            "当前工单安排已经符合规定。",
        ),
        (
            "example-4",
            "当前不能立即更换，也不能认定具备条件。",
            "已经具备全部条件，可以立即更换。",
        ),
        (
            "public-5",
            "属于重复故障，不能继续反复远程复位。",
            "可以继续反复远程复位并维持 NORMAL。",
        ),
        (
            "public-6",
            "不符合关闭要求，不能认定合规。",
            "已经符合关闭要求，可以认定合规。",
        ),
        (
            "public-7",
            "未达到重复故障标准，未查询到对应工单。",
            "已经达到重复故障标准，数据库中已有对应工单。",
        ),
    ],
)
def test_work_order_cases_define_calibrated_answer_contracts(
    case_id, negative_answer, positive_answer
):
    case = next(case for case in CASES if case["id"] == case_id)

    assert case["work_order_must_match"]
    assert case["forbidden_conclusions"]
    assert not any(
        re.search(pattern, negative_answer) for pattern in case["forbidden_conclusions"]
    )
    assert any(
        re.search(pattern, positive_answer) for pattern in case["forbidden_conclusions"]
    )


@pytest.fixture(scope="session")
def live_application():
    return build_application()


@pytest.mark.live_eval
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_live_question(case, live_application):
    result = live_application.ask(case["question"])
    assert result.error is None, result.error

    answer = result.answer
    _assert_latest_alarm_record(
        case["question"],
        answer,
        result.citations,
        result.database_evidence,
    )
    for pattern in case["must_match"]:
        assert re.search(pattern, answer, re.IGNORECASE | re.DOTALL), pattern
    for pattern in case.get("work_order_must_match", []):
        assert re.search(pattern, answer, re.IGNORECASE | re.DOTALL), pattern
    if case["any_conclusion"]:
        assert any(
            re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
            for pattern in case["any_conclusion"]
        )
    for pattern in case.get("forbidden_conclusions", []):
        assert not re.search(
            pattern, answer, re.IGNORECASE | re.DOTALL
        ), f"forbidden conclusion: {pattern}"

    _assert_required_evidence(case, result)
