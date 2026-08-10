import sqlite3
from datetime import datetime

import pytest

from wind_agent.database.connection import readonly_connection
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import AlarmQuery, LatestAlarmQuery, WorkOrderQuery


def test_latest_t06_record_is_exact(database_path):
    repo = SQLiteRepository(database_path)

    row = repo.latest_alarm(LatestAlarmQuery(turbine_id="T06"))

    assert row["alarm_id"] == 40
    assert row["turbine_model"] == "OWT-5.0A"
    assert row["turbine_status"] == "STOPPED"
    assert row["occurred_at"] == "2026-07-18 09:10:00"


def test_t04_closed_interval_returns_both_boundary_scoped_rows(database_path):
    repo = SQLiteRepository(database_path)
    query = AlarmQuery(
        turbine_id="T04",
        start_at=datetime(2026, 7, 10, 0, 0, 0),
        end_at=datetime(2026, 7, 15, 23, 59, 59),
    )

    rows = repo.list_alarms(query)

    assert [(row["occurred_at"], row["fault_code"], row["alarm_status"]) for row in rows] == [
        ("2026-07-11 02:40:00", "24001", "CLEARED"),
        ("2026-07-14 22:05:00", "24013", "CLEARED"),
    ]


def test_work_order_query_returns_all_judgment_fields(database_path):
    repo = SQLiteRepository(database_path)

    rows = repo.list_work_orders(WorkOrderQuery(turbine_id="T09", fault_code="24011"))

    assert len(rows) == 1
    assert rows[0]["work_order_id"] == "WO-260708"
    for field in (
        "priority", "status", "resolution_note", "observation_minutes",
        "required_part", "part_available",
    ):
        assert field in rows[0]
    assert rows[0]["observation_minutes"] == 15


def test_connection_rejects_writes(database_path):
    with readonly_connection(database_path) as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE forbidden_table(id INTEGER)")
