"""
Scheduled exercise programs: week progress, end transitions, legacy migration.

Calendar week = Monday–Sunday in the given timezone (same as patient progress).
One qualifying session = one calendar day with ≥1 linked submission (not raw count).
Mid-week start still expects full frequency_per_week (no prorating).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import inspect, text

from models import ExerciseAssignment, ExerciseSubmission, db


ASSIGNMENT_STATUS_ACTIVE = "active"
ASSIGNMENT_STATUS_ENDED = "ended"
ENDED_REASON_DURATION = "duration_elapsed"
ENDED_REASON_PHYSIO = "physio_ended"
ENDED_REASON_LEGACY = "legacy_completed"


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_local_date(dt: datetime, tz=timezone.utc) -> date:
    return _as_utc(dt).astimezone(tz).date()


def compute_end_date(start: date, duration_weeks: int | None) -> date | None:
    """Inclusive end date for a fixed-duration program; None if open-ended."""
    if duration_weeks is None:
        return None
    weeks = max(1, int(duration_weeks))
    return start + timedelta(days=weeks * 7 - 1)


def week_start_for(as_of: date) -> date:
    """Monday of the calendar week containing ``as_of``."""
    return as_of - timedelta(days=as_of.weekday())


def qualifying_session_dates(
    submissions: list[ExerciseSubmission],
    *,
    assignment_id: int,
    start_date: date,
    end_date: date | None,
    tz=timezone.utc,
) -> set[date]:
    """Unique calendar days with ≥1 submission linked to this assignment in range."""
    days: set[date] = set()
    for s in submissions:
        if s.assignment_id != assignment_id or not s.created_at:
            continue
        d = to_local_date(s.created_at, tz)
        if d < start_date:
            continue
        if end_date is not None and d > end_date:
            continue
        days.add(d)
    return days


def week_progress_for_assignment(
    assignment: ExerciseAssignment,
    submissions: list[ExerciseSubmission],
    *,
    as_of: date | None = None,
    tz=timezone.utc,
) -> dict[str, Any]:
    """
    This calendar week's done/target/state for one assignment.

    state: on_track | behind
      - on_track: sessions this week >= frequency
      - behind: done < frequency (week still open or closed short — same label)
    """
    as_of = as_of or datetime.now(tz).date()
    freq = max(1, int(assignment.frequency_per_week or 1))
    start = assignment.start_date
    end = assignment.end_date

    ws = week_start_for(as_of)
    window_start = max(ws, start) if start else ws
    window_end = as_of
    if end is not None:
        window_end = min(window_end, end)
    if window_start > window_end:
        done = 0
    else:
        all_days = qualifying_session_dates(
            submissions,
            assignment_id=assignment.id,
            start_date=start or window_start,
            end_date=end,
            tz=tz,
        )
        done = sum(1 for d in all_days if window_start <= d <= window_end)

    on_track = done >= freq
    state = "on_track" if on_track else "behind"

    return {
        "assignment_id": assignment.id,
        "exercise_name": assignment.exercise_name,
        "frequency_per_week": freq,
        "done": done,
        "target": freq,
        "state": state,
        "week_start": ws.isoformat(),
        "on_track": on_track,
    }


def program_lifetime_summary(
    assignment: ExerciseAssignment,
    submissions: list[ExerciseSubmission],
    *,
    tz=timezone.utc,
) -> dict[str, Any]:
    """Overall sessions_done / sessions_expected for an ended (or active) program."""
    freq = max(1, int(assignment.frequency_per_week or 1))
    start = assignment.start_date
    end = assignment.end_date
    if start is None:
        return {
            "sessions_done": 0,
            "sessions_expected": None,
            "met_target": None,
        }

    days = qualifying_session_dates(
        submissions,
        assignment_id=assignment.id,
        start_date=start,
        end_date=end,
        tz=tz,
    )
    sessions_done = len(days)

    if assignment.duration_weeks is not None:
        sessions_expected = freq * max(1, int(assignment.duration_weeks))
    elif end is not None and start is not None:
        # Open-ended then manually ended: expect freq * ceil(span/7)
        span_days = (end - start).days + 1
        weeks = max(1, (span_days + 6) // 7)
        sessions_expected = freq * weeks
    else:
        sessions_expected = None

    met = None
    if sessions_expected is not None:
        met = sessions_done >= sessions_expected

    return {
        "sessions_done": sessions_done,
        "sessions_expected": sessions_expected,
        "met_target": met,
    }


def close_expired_assignments(
    *,
    patient_id: int | None = None,
    physio_id: int | None = None,
    as_of: date | None = None,
    tz=timezone.utc,
) -> int:
    """
    Transition active → ended when end_date < as_of.
    Returns number of rows updated. Call on roster/detail load.
    """
    as_of = as_of or datetime.now(tz).date()
    q = ExerciseAssignment.query.filter_by(status=ASSIGNMENT_STATUS_ACTIVE)
    if patient_id is not None:
        q = q.filter_by(patient_id=patient_id)
    if physio_id is not None:
        q = q.filter_by(physio_id=physio_id)

    closed = 0
    now = datetime.now(timezone.utc)
    for a in q.all():
        if a.end_date is not None and a.end_date < as_of:
            a.status = ASSIGNMENT_STATUS_ENDED
            a.ended_at = now
            a.ended_reason = ENDED_REASON_DURATION
            closed += 1
    if closed:
        db.session.commit()
    return closed


def end_assignment_by_physio(assignment: ExerciseAssignment, *, as_of: date | None = None, tz=timezone.utc) -> None:
    """Manually end an active (typically open-ended) program."""
    as_of = as_of or datetime.now(tz).date()
    if assignment.status != ASSIGNMENT_STATUS_ACTIVE:
        return
    assignment.status = ASSIGNMENT_STATUS_ENDED
    assignment.end_date = as_of
    assignment.ended_at = datetime.now(timezone.utc)
    assignment.ended_reason = ENDED_REASON_PHYSIO


def _column_names(table: str) -> set[str]:
    inspector = inspect(db.engine)
    if table not in inspector.get_table_names():
        return set()
    return {c["name"] for c in inspector.get_columns(table)}


def migrate_assignment_schedule_schema() -> dict[str, Any]:
    """
    ADD new columns if missing, backfill legacy one-off rows.
    Does not DROP completed_submission_id (SQLite-safe); ORM stops using it.
    """
    engine = db.engine
    report: dict[str, Any] = {
        "columns_added": [],
        "before": {},
        "after": {},
        "examples": [],
    }

    assign_cols = _column_names("exercise_assignments")
    sub_cols = _column_names("exercise_submissions")

    alter_assign = [
        ("frequency_per_week", "INTEGER"),
        ("duration_weeks", "INTEGER"),
        ("start_date", "DATE"),
        ("end_date", "DATE"),
        ("ended_at", "DATETIME"),
        ("ended_reason", "VARCHAR(40)"),
    ]
    with engine.begin() as conn:
        for name, sql_type in alter_assign:
            if name not in assign_cols:
                conn.execute(
                    text(f"ALTER TABLE exercise_assignments ADD COLUMN {name} {sql_type}")
                )
                report["columns_added"].append(f"exercise_assignments.{name}")
        if "assignment_id" not in sub_cols:
            conn.execute(
                text(
                    "ALTER TABLE exercise_submissions ADD COLUMN assignment_id "
                    "INTEGER REFERENCES exercise_assignments(id)"
                )
            )
            report["columns_added"].append("exercise_submissions.assignment_id")

    has_completed_fk = "completed_submission_id" in _column_names("exercise_assignments")

    # Before snapshot via raw SQL where needed
    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM exercise_assignments")).scalar()
        status_rows = conn.execute(
            text("SELECT status, COUNT(*) FROM exercise_assignments GROUP BY status")
        ).fetchall()
        with_comp = 0
        if has_completed_fk:
            with_comp = conn.execute(
                text(
                    "SELECT COUNT(*) FROM exercise_assignments "
                    "WHERE completed_submission_id IS NOT NULL"
                )
            ).scalar()
        report["before"] = {
            "assignment_count": n,
            "by_status": {r[0]: r[1] for r in status_rows},
            "with_completed_submission": with_comp,
        }

    # Backfill rows missing schedule fields
    examples = []
    rows = ExerciseAssignment.query.order_by(ExerciseAssignment.id).all()
    completed_map: dict[int, int] = {}
    if has_completed_fk:
        with engine.connect() as conn:
            for aid, sid in conn.execute(
                text(
                    "SELECT id, completed_submission_id FROM exercise_assignments "
                    "WHERE completed_submission_id IS NOT NULL"
                )
            ):
                completed_map[aid] = sid

    for a in rows:
        needs = a.start_date is None or a.frequency_per_week is None
        if not needs:
            continue

        created = a.created_at
        start = to_local_date(created) if created else datetime.now(timezone.utc).date()
        a.frequency_per_week = a.frequency_per_week or 1
        a.duration_weeks = 1 if a.duration_weeks is None else a.duration_weeks
        # Force legacy one-off duration=1 even if somehow set
        if a.status in ("assigned", "completed") or a.start_date is None:
            a.duration_weeks = 1
        a.start_date = start

        legacy_status = a.status
        completed_id = completed_map.get(a.id)

        if legacy_status == "completed" or completed_id:
            a.status = ASSIGNMENT_STATUS_ENDED
            a.ended_reason = ENDED_REASON_LEGACY
            a.ended_at = a.ended_at or (
                created if created else datetime.now(timezone.utc)
            )
            end = start
            if completed_id:
                sub = db.session.get(ExerciseSubmission, completed_id)
                if sub and sub.created_at:
                    end = to_local_date(sub.created_at)
                    if sub.assignment_id is None:
                        sub.assignment_id = a.id
            a.end_date = end
            a.duration_weeks = 1
            a.frequency_per_week = 1
        elif legacy_status == "assigned" or legacy_status not in (
            ASSIGNMENT_STATUS_ACTIVE,
            ASSIGNMENT_STATUS_ENDED,
        ):
            # Still-open one-off → active, duration 1 week
            a.status = ASSIGNMENT_STATUS_ACTIVE
            a.frequency_per_week = 1
            a.duration_weeks = 1
            a.end_date = compute_end_date(start, 1)
            a.ended_at = None
            a.ended_reason = None
        else:
            # Already active/ended from a prior migrate pass but missing dates
            if a.end_date is None and a.duration_weeks is not None:
                a.end_date = compute_end_date(start, a.duration_weeks)

        examples.append({
            "id": a.id,
            "exercise": a.exercise_name,
            "legacy_status": legacy_status,
            "new_status": a.status,
            "frequency_per_week": a.frequency_per_week,
            "duration_weeks": a.duration_weeks,
            "start_date": a.start_date.isoformat() if a.start_date else None,
            "end_date": a.end_date.isoformat() if a.end_date else None,
            "ended_reason": a.ended_reason,
            "linked_submission_id": completed_id,
        })

    db.session.commit()

    rows_after = ExerciseAssignment.query.order_by(ExerciseAssignment.id).all()
    report["after"] = {
        "assignment_count": len(rows_after),
        "by_status": {},
        "with_assignment_id_on_sub": ExerciseSubmission.query.filter(
            ExerciseSubmission.assignment_id.isnot(None)
        ).count(),
    }
    for a in rows_after:
        report["after"]["by_status"][a.status] = (
            report["after"]["by_status"].get(a.status, 0) + 1
        )
    report["examples"] = examples[:10]
    report["migrated_count"] = len(examples)
    return report
