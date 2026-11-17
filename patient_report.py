"""
Build context for physio patient PDF reports (date-range scoped).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import os

from assignment_schedule import (
    ASSIGNMENT_STATUS_ACTIVE,
    week_progress_for_assignment,
)
from exercise_config import display_name_for, trend_metric_for
from models import ExerciseAssignment, ExerciseSubmission, User
from trend_chart_image import trend_series_chart_data_uri
from trend_metrics import patient_trend_series
from utils import (
    _to_local_date,
    activity_status_label,
    compute_patient_progress,
    count_flagged_issues,
    get_display_result,
)


def default_report_range(*, as_of: date | None = None) -> tuple[date, date]:
    """Inclusive last-30-days window ending on ``as_of`` (default today)."""
    end = as_of or date.today()
    start = end - timedelta(days=29)
    return start, end


def parse_report_date_range(
    start_raw: str | None,
    end_raw: str | None,
    *,
    as_of: date | None = None,
) -> tuple[date, date]:
    """Parse ``YYYY-MM-DD`` query params; default to last 30 days."""
    default_start, default_end = default_report_range(as_of=as_of)
    try:
        start = date.fromisoformat(start_raw) if start_raw else default_start
        end = date.fromisoformat(end_raw) if end_raw else default_end
    except ValueError as exc:
        raise ValueError("Dates must be YYYY-MM-DD.") from exc
    if start > end:
        raise ValueError("Start date must be on or before end date.")
    return start, end


def _assignment_active_in_range(
    assignment: ExerciseAssignment,
    start: date,
    end: date,
) -> bool:
    a_start = assignment.start_date
    a_end = assignment.end_date
    if a_start and a_start > end:
        return False
    if a_end and a_end < start:
        return False
    return True


def _trend_value_stats(
    points: list[dict[str, Any]],
    *,
    direction: str,
) -> dict[str, Any] | None:
    values = [p["value"] for p in points if p.get("value") is not None]
    if not values:
        return None
    if direction == "lower":
        best = min(values)
        worst = max(values)
    else:
        best = max(values)
        worst = min(values)
    avg = round(sum(values) / len(values), 1)
    return {
        "best": best,
        "worst": worst,
        "average": avg,
        "count": len(values),
    }


def load_report_css(static_folder: str) -> str:
    path = os.path.join(static_folder, "report.css")
    with open(path, encoding="utf-8") as f:
        return f.read()


def build_patient_report_context(
    patient: User,
    physio: User,
    *,
    start_date: date,
    end_date: date,
    tz=timezone.utc,
) -> dict[str, Any]:
    """Assemble all data for the patient PDF report template."""
    all_submissions = (
        ExerciseSubmission.query.filter_by(patient_id=patient.id)
        .order_by(ExerciseSubmission.created_at.asc())
        .all()
    )
    submissions_in_range = [
        s
        for s in all_submissions
        if s.created_at
        and start_date <= _to_local_date(s.created_at, tz) <= end_date
    ]

    history_days = (end_date - start_date).days + 1
    progress = compute_patient_progress(
        patient.id,
        as_of=end_date,
        history_days=history_days,
        tz=tz,
    )

    range_counts = {
        "submissions": len(submissions_in_range),
        "processed": sum(1 for s in submissions_in_range if s.status == "processed"),
        "reviewed": sum(1 for s in submissions_in_range if s.status == "reviewed"),
        "active_days": len({
            _to_local_date(s.created_at, tz)
            for s in submissions_in_range
            if s.created_at
        }),
    }

    assignments = ExerciseAssignment.query.filter_by(
        physio_id=physio.id,
        patient_id=patient.id,
    ).all()
    programs_in_range = []
    for a in assignments:
        if not _assignment_active_in_range(a, start_date, end_date):
            continue
        wp = week_progress_for_assignment(
            a, all_submissions, as_of=end_date, tz=tz
        )
        sessions_in_range = sum(
            1
            for s in all_submissions
            if s.assignment_id == a.id
            and s.created_at
            and start_date <= _to_local_date(s.created_at, tz) <= end_date
        )
        programs_in_range.append({
            "assignment": a,
            "week": wp,
            "sessions_in_range": sessions_in_range,
            "status": a.status,
            "is_active": a.status == ASSIGNMENT_STATUS_ACTIVE,
        })

    exercise_names = sorted({
        (s.exercise_name or "").strip().lower()
        for s in submissions_in_range
        if s.exercise_name
    })

    exercise_sections = []
    for name in exercise_names:
        subs = [s for s in submissions_in_range if s.exercise_name.strip().lower() == name]
        flagged_total = 0
        for s in subs:
            flagged_total += count_flagged_issues(get_display_result(s))

        series = patient_trend_series(
            patient.id,
            name,
            start_date=start_date,
            end_date=end_date,
            tz=tz,
        )
        metric = series.get("metric") or {}
        stats = _trend_value_stats(
            series.get("points") or [],
            direction=metric.get("direction") or "higher",
        )
        chart_uri = trend_series_chart_data_uri(series) if series.get("can_chart") else None

        extra_series = []
        for metric_key in ("pain", "difficulty"):
            self_series = patient_trend_series(
                patient.id,
                name,
                metric=metric_key,
                start_date=start_date,
                end_date=end_date,
                tz=tz,
            )
            if not self_series.get("points"):
                continue
            self_metric = self_series.get("metric") or {}
            self_stats = _trend_value_stats(
                self_series.get("points") or [],
                direction=self_metric.get("direction") or "lower",
            )
            extra_series.append({
                "metric_key": metric_key,
                "series": self_series,
                "stats": self_stats,
                "chart_uri": (
                    trend_series_chart_data_uri(self_series)
                    if self_series.get("can_chart")
                    else None
                ),
            })

        # Self-report notes on submissions in range for this exercise
        self_reports = []
        for s in subs:
            if s.pain_level is None and s.difficulty_level is None:
                continue
            self_reports.append({
                "submission_id": s.id,
                "date": s.created_at.strftime("%Y-%m-%d") if s.created_at else "",
                "pain": s.pain_level,
                "difficulty": s.difficulty_level,
            })

        exercise_sections.append({
            "exercise": name,
            "display_name": display_name_for(name),
            "submission_count": len(subs),
            "flagged_issues": flagged_total,
            "series": series,
            "stats": stats,
            "chart_uri": chart_uri,
            "has_metric": trend_metric_for(name) is not None,
            "extra_series": extra_series,
            "self_reports": self_reports,
        })

    notes_entries = []
    for s in submissions_in_range:
        note = (s.physio_notes or "").strip()
        if not note:
            continue
        notes_entries.append({
            "date": _to_local_date(s.created_at, tz).isoformat() if s.created_at else "",
            "date_display": s.created_at.strftime("%Y-%m-%d") if s.created_at else "",
            "exercise": display_name_for(s.exercise_name or ""),
            "submission_id": s.id,
            "note": note,
        })
    notes_entries.sort(key=lambda e: e["date"])

    generated_at = datetime.now(tz)

    return {
        "patient": patient,
        "physio": physio,
        "start_date": start_date,
        "end_date": end_date,
        "generated_at": generated_at,
        "progress": progress,
        "activity_label": activity_status_label(progress),
        "range_counts": range_counts,
        "programs_in_range": programs_in_range,
        "exercise_sections": exercise_sections,
        "notes_entries": notes_entries,
    }
