# Task 3 Report: Deterministic Repeat-Fault Analysis

## Status

Complete. The analysis module uses an inclusive 24-hour two-pointer window: events
whose boundary difference is exactly 24 hours remain in the same window, and a
window with at least three records is a repeat fault.

## Files

- `src/wind_agent/database/analysis.py` (created)
- `tests/unit/test_repeat_fault.py` (created)

## RED

Command:

```powershell
conda run -n offshore-wind-agent pytest tests/unit/test_repeat_fault.py -v
```

Failure summary: Python 3.11.15 collected no tests because import collection
failed with `ModuleNotFoundError: No module named 'wind_agent.database.analysis'`.
This is the expected missing-analysis-module failure.

## GREEN

Command:

```powershell
conda run -n offshore-wind-agent pytest tests/unit/test_repeat_fault.py -v
```

Output: `3 passed in 0.09s`.

Additional verification:

```powershell
conda run -n offshore-wind-agent pytest tests/unit -v
```

Output: `9 passed in 0.13s`.

## Self-review

- Rows are sorted by `occurred_at`, then `alarm_id` for deterministic tie handling.
- The shrinking condition is strictly greater than 24 hours, preserving the closed
  24-hour interval required by the boundary test.
- The repository query applies the supplied turbine, normalized fault code, and
  closed start/end bounds in ascending order.
- Empty input yields a zero-count, non-repeat result with null window bounds.
- `git diff --cached --check` produced no whitespace errors before commit.

## Commit

`1c5c71e2e97486239cd75fce0432cf7c5164ff47` — `feat: analyze continuous repeat-fault windows`

## Concerns

None. The working tree contains this required report as an uncommitted task
artifact; the implementation commit intentionally contains only the two files
specified by the task's commit step.

## Fix Round 1: Maximum Window Coverage

### Added regression test

`test_events_spanning_more_than_24_hours_are_not_combined` uses four literal
rows across 32 hours. Its two valid 24-hour windows each contain only alarm IDs
`[1, 2]` or `[3, 4]`; the deterministic first window is asserted. The expected
result is `total_count == 4`, `max_window_count == 2`, and `is_repeat is False`.

### Mutant RED

Temporary local mutant: changed `max_window_count=len(best_rows)` to
`max_window_count=len(ordered)` in `analysis.py`, then restored the original
production code before GREEN.

Command:

```powershell
conda run -n offshore-wind-agent pytest tests/unit/test_repeat_fault.py -v
```

Output: `1 failed, 3 passed in 0.60s`. The new case failed as intended with
`AssertionError: assert 4 == 2` for `max_window_count`.

### GREEN

Commands:

```powershell
conda run -n offshore-wind-agent pytest tests/unit/test_repeat_fault.py -v
conda run -n offshore-wind-agent pytest tests/unit -v
```

Output: `4 passed in 0.07s` for the repeat-fault tests and `10 passed in 0.13s`
for all unit tests.

### Self-review

- The fixture has four total events but no 24-hour window with three events, so
  it fails the `max_window_count = total_count` mutant.
- It asserts both the numerical result and the selected deterministic window
  records.
- The restored `analysis.py` has no diff; this round changes production behavior
  neither intentionally nor incidentally.

### Commit

`a586506c67c5f46439037ffdfb109e6ad1288ceb` — `test: cover repeat-fault windows below threshold`
