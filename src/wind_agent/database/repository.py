from datetime import datetime
from pathlib import Path
from typing import Any

from wind_agent.database.connection import readonly_connection
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, WorkOrderQuery


ALARM_COLUMNS = (
    "alarm_id, turbine_id, turbine_model, turbine_status, fault_code, "
    "fault_name, severity, occurred_at, alarm_status"
)
WORK_ORDER_COLUMNS = (
    "work_order_id, turbine_id, fault_code, priority, status, created_at, "
    "resolution_note, observation_minutes, required_part, part_available"
)


def _db_time(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S")


class SQLiteRepository:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    def list_alarms(self, query: AlarmQuery) -> list[dict[str, Any]]:
        clauses = ["turbine_id = ?"]
        params: list[Any] = [query.turbine_id]
        if query.fault_code:
            clauses.append("fault_code = ?")
            params.append(query.fault_code)
        if query.alarm_status:
            clauses.append("alarm_status = ?")
            params.append(query.alarm_status)
        if query.start_at:
            clauses.append("occurred_at >= ?")
            params.append(_db_time(query.start_at))
        if query.end_at:
            clauses.append("occurred_at <= ?")
            params.append(_db_time(query.end_at))
        direction = "ASC" if query.ascending else "DESC"
        sql = (
            f"SELECT {ALARM_COLUMNS} FROM alarm_records "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY occurred_at {direction}, alarm_id {direction} LIMIT ?"
        )
        params.append(query.limit)
        with readonly_connection(self.database_path) as connection:
            return [dict(row) for row in connection.execute(sql, params).fetchall()]

    def latest_alarm(self, query: LatestAlarmQuery) -> dict[str, Any] | None:
        rows = self.list_alarms(
            AlarmQuery(turbine_id=query.turbine_id, ascending=False, limit=1)
        )
        return rows[0] if rows else None

    def list_work_orders(self, query: WorkOrderQuery) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if query.turbine_id:
            clauses.append("turbine_id = ?")
            params.append(query.turbine_id)
        if query.fault_code:
            clauses.append("fault_code = ?")
            params.append(query.fault_code)
        if query.status:
            clauses.append("status = ?")
            params.append(query.status)
        sql = (
            f"SELECT {WORK_ORDER_COLUMNS} FROM maintenance_records "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at ASC, work_order_id ASC LIMIT ?"
        )
        params.append(query.limit)
        with readonly_connection(self.database_path) as connection:
            return [dict(row) for row in connection.execute(sql, params).fetchall()]
