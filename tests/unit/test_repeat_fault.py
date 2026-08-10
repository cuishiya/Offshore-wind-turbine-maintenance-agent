from datetime import datetime

from wind_agent.database.analysis import analyze_repeat_fault, find_max_24h_window
from wind_agent.database.repository import SQLiteRepository
from wind_agent.schemas import RepeatFaultQuery


def test_exactly_24_hours_is_inclusive():
    rows = [
        {"alarm_id": 1, "occurred_at": "2026-07-18 08:00:00"},
        {"alarm_id": 2, "occurred_at": "2026-07-18 12:00:00"},
        {"alarm_id": 3, "occurred_at": "2026-07-19 08:00:00"},
    ]

    result = find_max_24h_window(rows)

    assert result.max_window_count == 3
    assert result.is_repeat is True


def test_events_spanning_more_than_24_hours_are_not_combined():
    rows = [
        {"alarm_id": 1, "occurred_at": "2026-07-18 08:00:00"},
        {"alarm_id": 2, "occurred_at": "2026-07-18 12:00:00"},
        {"alarm_id": 3, "occurred_at": "2026-07-19 12:01:00"},
        {"alarm_id": 4, "occurred_at": "2026-07-19 16:00:00"},
    ]

    result = find_max_24h_window(rows)

    assert result.total_count == 4
    assert result.max_window_count == 2
    assert result.is_repeat is False
    assert [row["alarm_id"] for row in result.records] == [1, 2]


def test_t03_has_four_events_and_is_repeat(database_path):
    result = analyze_repeat_fault(
        SQLiteRepository(database_path),
        RepeatFaultQuery(
            turbine_id="T03",
            fault_code="24002_SC_变流器心路",
            start_at=datetime(2026, 7, 18, 8, 0, 0),
            end_at=datetime(2026, 7, 19, 8, 0, 0),
        ),
    )

    assert result.total_count == 4
    assert result.max_window_count == 4
    assert result.is_repeat is True


def test_t07_has_two_events_and_is_not_repeat(database_path):
    result = analyze_repeat_fault(
        SQLiteRepository(database_path),
        RepeatFaultQuery(
            turbine_id="T07",
            fault_code="24012",
            start_at=datetime(2026, 7, 18, 8, 0, 0),
            end_at=datetime(2026, 7, 19, 8, 0, 0),
        ),
    )

    assert result.total_count == 2
    assert result.max_window_count == 2
    assert result.is_repeat is False
