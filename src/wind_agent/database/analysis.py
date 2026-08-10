from datetime import datetime, timedelta
from typing import Any

from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, RepeatFaultQuery, RepeatFaultResult


DB_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def find_max_24h_window(rows: list[dict[str, Any]]) -> RepeatFaultResult:
    ordered = sorted(rows, key=lambda row: (row["occurred_at"], row.get("alarm_id", 0)))
    times = [datetime.strptime(row["occurred_at"], DB_TIME_FORMAT) for row in ordered]
    left = 0
    best_left = 0
    best_right = -1
    for right, current in enumerate(times):
        while current - times[left] > timedelta(hours=24):
            left += 1
        if right - left > best_right - best_left:
            best_left, best_right = left, right
    best_rows = ordered[best_left : best_right + 1] if ordered else []
    return RepeatFaultResult(
        total_count=len(ordered),
        max_window_count=len(best_rows),
        is_repeat=len(best_rows) >= 3,
        window_start=times[best_left] if best_rows else None,
        window_end=times[best_right] if best_rows else None,
        records=best_rows,
    )


def analyze_repeat_fault(
    repository: SQLiteRepository,
    query: RepeatFaultQuery,
) -> RepeatFaultResult:
    rows = repository.list_alarms(
        AlarmQuery(
            turbine_id=query.turbine_id,
            fault_code=query.fault_code,
            start_at=query.start_at,
            end_at=query.end_at,
            ascending=True,
            limit=50,
        )
    )
    return find_max_24h_window(rows)
