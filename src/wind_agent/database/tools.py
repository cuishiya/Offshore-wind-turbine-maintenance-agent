from typing import Any

from langchain.tools import BaseTool, tool

from wind_agent.agent.events import EvidenceCollector
from wind_agent.database.analysis import analyze_repeat_fault as calculate_repeat_fault
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, RepeatFaultQuery, WorkOrderQuery


def build_database_tools(
    repository: SQLiteRepository,
    collector: EvidenceCollector,
) -> list[BaseTool]:
    """Build the allow-listed, read-only database tools for one agent run."""

    @tool("query_alarm_records", args_schema=AlarmQuery)
    def query_alarm_records(**kwargs: Any) -> str:
        """Query alarm records by turbine, fault code, closed time range, and status."""
        request = AlarmQuery(**kwargs)
        collector.emit("database", "正在查询告警记录")
        rows = repository.list_alarms(request)
        evidence = collector.add_database(
            "alarm_records",
            "query_alarm_records",
            request.model_dump(exclude_none=True, mode="json"),
            rows,
        )
        return evidence.model_dump_json()

    @tool("get_latest_alarm", args_schema=LatestAlarmQuery)
    def get_latest_alarm(**kwargs: Any) -> str:
        """Get the exact latest alarm record for one turbine."""
        request = LatestAlarmQuery(**kwargs)
        collector.emit("database", "正在查询最新告警记录")
        row = repository.latest_alarm(request)
        evidence = collector.add_database(
            "alarm_records", "get_latest_alarm", request.model_dump(), [row] if row else []
        )
        return evidence.model_dump_json()

    @tool("query_maintenance_records", args_schema=WorkOrderQuery)
    def query_maintenance_records(**kwargs: Any) -> str:
        """Query work orders with all priority, status, note, observation, and part fields."""
        request = WorkOrderQuery(**kwargs)
        collector.emit("database", "正在查询维检工单")
        rows = repository.list_work_orders(request)
        filters = request.model_dump(exclude_none=True, exclude={"limit"}, mode="json")
        evidence = collector.add_database(
            "maintenance_records", "query_maintenance_records", filters, rows
        )
        return evidence.model_dump_json()

    @tool("analyze_repeat_fault", args_schema=RepeatFaultQuery)
    def analyze_repeat_fault(**kwargs: Any) -> str:
        """Count one turbine/fault in a closed range and calculate its maximum continuous 24-hour window."""
        request = RepeatFaultQuery(**kwargs)
        collector.emit("database", "正在分析连续 24 小时重复故障")
        result = calculate_repeat_fault(repository, request)
        evidence = collector.add_database(
            "alarm_records",
            "analyze_repeat_fault",
            request.model_dump(exclude_none=True, mode="json"),
            [result.model_dump(mode="json")],
        )
        return evidence.model_dump_json()

    return [
        query_alarm_records,
        get_latest_alarm,
        query_maintenance_records,
        analyze_repeat_fault,
    ]
