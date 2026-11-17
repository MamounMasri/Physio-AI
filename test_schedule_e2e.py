"""
E2E checks for scheduled programs (no real video analysis).

Creates a 3×/week, 2-week program; verifies week-1 on_track, week-2 behind,
auto-end after end_date, and open-ended manual end.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from app import create_app
from assignment_schedule import (
    ASSIGNMENT_STATUS_ACTIVE,
    ASSIGNMENT_STATUS_ENDED,
    ENDED_REASON_DURATION,
    ENDED_REASON_PHYSIO,
    close_expired_assignments,
    end_assignment_by_physio,
    program_lifetime_summary,
    week_progress_for_assignment,
)
from models import ExerciseAssignment, ExerciseSubmission, User, db
from utils import compute_patient_progress


def _utc(d: date, hour: int = 12) -> datetime:
    return datetime(d.year, d.month, d.day, hour, 0, 0, tzinfo=timezone.utc)


def _add_session(patient_id: int, assignment_id: int, on: date) -> ExerciseSubmission:
    sub = ExerciseSubmission(
        patient_id=patient_id,
        assignment_id=assignment_id,
        exercise_name="squat",
        status="processed",
        combined_result_json={"ok": True},
        created_at=_utc(on),
    )
    db.session.add(sub)
    db.session.commit()
    return sub


def main() -> None:
    app = create_app()
    results = []

    with app.app_context():
        physio = User.query.filter_by(email="physio@test.com").one()
        patient = User.query.filter_by(email="patient@test.com").one()

        # Monday of a fixed known week so calendar math is stable
        # 2026-06-01 is a Monday
        week1_mon = date(2026, 6, 1)
        start = week1_mon  # Mon start → full week 1
        duration_weeks = 2
        end = start + timedelta(days=duration_weeks * 7 - 1)  # Sun Jun 14

        a = ExerciseAssignment(
            physio_id=physio.id,
            patient_id=patient.id,
            exercise_name="squat",
            instructions="E2E 3x2wk",
            frequency_per_week=3,
            duration_weeks=duration_weeks,
            start_date=start,
            end_date=end,
            status=ASSIGNMENT_STATUS_ACTIVE,
        )
        db.session.add(a)
        db.session.commit()
        aid = a.id
        results.append(f"Created assignment #{aid}: 3×/week, 2 weeks, {start}–{end}")

        # Week 1: submit Mon, Wed, Fri → on_track
        for d in (week1_mon, week1_mon + timedelta(days=2), week1_mon + timedelta(days=4)):
            _add_session(patient.id, aid, d)

        a = db.session.get(ExerciseAssignment, aid)
        subs = ExerciseSubmission.query.filter_by(assignment_id=aid).all()
        as_of_week1 = week1_mon + timedelta(days=4)  # Friday
        wp1 = week_progress_for_assignment(a, subs, as_of=as_of_week1)
        assert wp1["done"] == 3 and wp1["target"] == 3, wp1
        assert wp1["state"] == "on_track", wp1
        results.append(f"Week 1 (as_of {as_of_week1}): {wp1['done']}/{wp1['target']} → {wp1['state']} ✓")

        # Same calendar day double-submit still counts as 1
        _add_session(patient.id, aid, week1_mon + timedelta(days=4))
        subs = ExerciseSubmission.query.filter_by(assignment_id=aid).all()
        wp1b = week_progress_for_assignment(a, subs, as_of=as_of_week1)
        assert wp1b["done"] == 3, wp1b
        results.append(f"Same-day duplicate still 3 sessions ✓ (raw subs={len(subs)})")

        # Week 2: only 1 session → behind
        week2_mon = week1_mon + timedelta(days=7)
        _add_session(patient.id, aid, week2_mon)
        subs = ExerciseSubmission.query.filter_by(assignment_id=aid).all()
        as_of_week2 = week2_mon + timedelta(days=3)  # Thu
        wp2 = week_progress_for_assignment(a, subs, as_of=as_of_week2)
        assert wp2["done"] == 1 and wp2["target"] == 3, wp2
        assert wp2["state"] == "behind", wp2
        results.append(f"Week 2 partial (as_of {as_of_week2}): {wp2['done']}/{wp2['target']} → {wp2['state']} ✓")

        progress = compute_patient_progress(patient.id, as_of=as_of_week2)
        prog = next(p for p in progress["programs"] if p["assignment_id"] == aid)
        assert prog["state"] == "behind", prog
        results.append(f"compute_patient_progress programs includes behind ✓")

        # Still active before end_date
        assert a.status == ASSIGNMENT_STATUS_ACTIVE
        closed = close_expired_assignments(patient_id=patient.id, as_of=end)
        assert closed == 0
        results.append(f"close_expired on end_date={end}: closed={closed} (still active) ✓")

        # Day after end_date → auto-end
        after = end + timedelta(days=1)
        closed = close_expired_assignments(patient_id=patient.id, as_of=after)
        assert closed == 1, closed
        db.session.refresh(a)
        assert a.status == ASSIGNMENT_STATUS_ENDED
        assert a.ended_reason == ENDED_REASON_DURATION
        life = program_lifetime_summary(a, ExerciseSubmission.query.filter_by(assignment_id=aid).all())
        # Week1: 3 days + week2: 1 day = 4; expected = 3*2 = 6
        assert life["sessions_done"] == 4, life
        assert life["sessions_expected"] == 6, life
        assert life["met_target"] is False
        results.append(
            f"Auto-end after {after}: status={a.status}, reason={a.ended_reason}, "
            f"sessions {life['sessions_done']}/{life['sessions_expected']} ✓"
        )

        # Open-ended + manual end
        oe_start = date(2026, 7, 1)
        oe = ExerciseAssignment(
            physio_id=physio.id,
            patient_id=patient.id,
            exercise_name="plank",
            instructions="E2E open-ended",
            frequency_per_week=2,
            duration_weeks=None,
            start_date=oe_start,
            end_date=None,
            status=ASSIGNMENT_STATUS_ACTIVE,
        )
        db.session.add(oe)
        db.session.commit()
        oe_id = oe.id
        _add_session(patient.id, oe_id, oe_start)
        _add_session(patient.id, oe_id, oe_start + timedelta(days=2))

        end_day = oe_start + timedelta(days=10)
        end_assignment_by_physio(oe, as_of=end_day)
        db.session.commit()
        db.session.refresh(oe)
        assert oe.status == ASSIGNMENT_STATUS_ENDED
        assert oe.ended_reason == ENDED_REASON_PHYSIO
        assert oe.end_date == end_day
        life_oe = program_lifetime_summary(
            oe, ExerciseSubmission.query.filter_by(assignment_id=oe_id).all()
        )
        # span 11 days → ceil(11/7)=2 weeks → expected 4; done 2
        assert life_oe["sessions_done"] == 2, life_oe
        assert life_oe["sessions_expected"] == 4, life_oe
        results.append(
            f"Open-ended #{oe_id} manual end: reason={oe.ended_reason}, "
            f"end_date={oe.end_date}, sessions {life_oe['sessions_done']}/{life_oe['sessions_expected']} ✓"
        )

        # Submit must not auto-end (assignment stays active until physio/duration)
        still = ExerciseAssignment(
            physio_id=physio.id,
            patient_id=patient.id,
            exercise_name="squat",
            frequency_per_week=1,
            duration_weeks=None,
            start_date=date(2026, 7, 10),
            end_date=None,
            status=ASSIGNMENT_STATUS_ACTIVE,
        )
        db.session.add(still)
        db.session.commit()
        _add_session(patient.id, still.id, date(2026, 7, 10))
        db.session.refresh(still)
        assert still.status == ASSIGNMENT_STATUS_ACTIVE
        results.append(f"Submit against open-ended #{still.id} left status=active ✓")

    print("\n=== E2E SCHEDULE RESULTS ===")
    for line in results:
        print(line)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
