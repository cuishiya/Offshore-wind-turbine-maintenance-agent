import json

from wind_agent.agent.events import EvidenceCollector
from wind_agent.database.repository import SQLiteRepository
from wind_agent.database.tools import build_database_tools


def tool_by_name(tools, name):
    return next(tool for tool in tools if tool.name == name)


def test_latest_alarm_tool_records_exact_evidence(database_path):
    collector = EvidenceCollector()
    tools = build_database_tools(SQLiteRepository(database_path), collector)

    payload = json.loads(tool_by_name(tools, "get_latest_alarm").invoke({"turbine_id": "T06"}))

    assert payload["rows"][0]["alarm_id"] == 40
    assert collector.database_evidence[0].source_table == "alarm_records"
    assert collector.database_evidence[0].evidence_id == payload["evidence_id"]


def test_empty_work_order_result_is_still_evidence(database_path):
    collector = EvidenceCollector()
    tools = build_database_tools(SQLiteRepository(database_path), collector)

    payload = json.loads(
        tool_by_name(tools, "query_maintenance_records").invoke(
            {"turbine_id": "T07", "fault_code": "24012"}
        )
    )

    assert payload["rows"] == []
    assert payload["filters"] == {"turbine_id": "T07", "fault_code": "24012"}
