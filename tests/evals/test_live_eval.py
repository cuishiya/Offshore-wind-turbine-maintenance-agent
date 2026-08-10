import json
import re
from pathlib import Path

import pytest

from wind_agent.bootstrap import build_application
from wind_agent.schemas import DatabaseEvidence


EVAL_DIR = Path(__file__).parent
CASES = [
    *json.loads((EVAL_DIR / "example_questions.json").read_text(encoding="utf-8")),
    *json.loads((EVAL_DIR / "public_questions.json").read_text(encoding="utf-8")),
]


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


def test_example_3_accepts_equivalent_negative_compliance_wording():
    case = next(case for case in CASES if case["id"] == "example-3")

    assert any(
        re.search(pattern, "当前工单安排不符合规定")
        for pattern in case["any_conclusion"]
    )


def test_example_4_accepts_optional_spacing_in_component_name():
    case = next(case for case in CASES if case["id"] == "example-4")

    assert any(
        re.search(pattern, "需要更换 DSP 控制单板")
        for pattern in case["must_match"]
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
    if case["any_conclusion"]:
        assert any(
            re.search(pattern, answer, re.IGNORECASE | re.DOTALL)
            for pattern in case["any_conclusion"]
        )

    tables = {evidence.source_table for evidence in result.database_evidence}
    assert set(case["required_tables"]).issubset(tables)
    documents = {evidence.document for evidence in result.document_evidence}
    assert set(case["required_documents"]).issubset(documents)
    heading_text = "\n".join(
        " / ".join(evidence.heading_path) for evidence in result.document_evidence
    )
    for heading in case["required_headings"]:
        assert heading in heading_text
