"""
Backdate squat submissions with synthetic trend metrics for chart testing.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app import create_app
from models import ExerciseSubmission, User, db


def _squat_result(pct_at_depth: float, *, linked_reps: int = 2) -> dict:
    """Build a minimal side squat result with given % reps at depth."""
    depth_threshold = 110
    ok_reps = max(0, min(linked_reps, round(linked_reps * pct_at_depth / 100)))
    reps = []
    for i in range(linked_reps):
        angle = 95 if i < ok_reps else 125  # 95 = at depth, 125 = shallow
        reps.append({
            "start_frame": i * 30,
            "bottom_frame": i * 30 + 15,
            "end_frame": i * 30 + 28,
            "min_knee_angle": angle,
        })
    return {
        "exercise": "squat",
        "exercise_type": "reps",
        "view": "side",
        "flags": {
            "insufficient_depth": ok_reps < linked_reps,
            "excessive_forward_lean": False,
        },
        "metrics": {
            "min_knee_angle": min(r["min_knee_angle"] for r in reps),
            "reached_full_depth": ok_reps == linked_reps,
            "max_torso_lean_angle": 12.0,
        },
        "reps": reps,
        "rep_count": len(reps),
        "detection_rate": 0.95,
    }


def seed_squat_trends() -> list[str]:
    app = create_app()
    lines: list[str] = []
    base = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)

    with app.app_context():
        patient = User.query.filter_by(email="patient@test.com").one()
        series = [
            (14, 50.0, None),
            (10, 50.0, None),
            (7, 100.0, None),
            (3, 100.0, None),
            (1, 100.0, None),
        ]
        for days_ago, pct, assignment_id in series:
            created = base - timedelta(days=days_ago)
            sub = ExerciseSubmission(
                patient_id=patient.id,
                assignment_id=assignment_id,
                exercise_name="squat",
                status="processed",
                combined_result_json=_squat_result(pct),
                created_at=created,
            )
            db.session.add(sub)
            lines.append(f"  + squat {created.date()} → {pct}% at depth")
        db.session.commit()
        lines.insert(0, f"Seeded {len(series)} squat trend points for patient@test.com")
    return lines


if __name__ == "__main__":
    for line in seed_squat_trends():
        print(line)
