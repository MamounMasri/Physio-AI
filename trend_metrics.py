"""
Extract headline trend values from submission results for progress charts.
"""

from __future__ import annotations

from datetime import date, timezone
from typing import Any

from exercise_config import EXERCISES, TrendMetricSpec, display_name_for, trend_metric_for
from models import ExerciseSubmission
from utils import _to_local_date, get_display_result


def _metric(metrics: dict, *keys: str):
    """First present metric, including combined side_/front_ prefixes."""
    for key in keys:
        if key in metrics and metrics[key] is not None:
            return metrics[key]
        for prefix in ("side_", "front_"):
            pref = prefix + key
            if pref in metrics and metrics[pref] is not None:
                return metrics[pref]
    return None


def _pct(numerator: int | float, denominator: int | float) -> float | None:
    if denominator is None or denominator == 0:
        return None
    return round(100.0 * float(numerator) / float(denominator), 1)


def _extract_by_strategy(
    exercise_name: str,
    result: dict[str, Any],
    spec: TrendMetricSpec,
) -> float | None:
    metrics = result.get("metrics") or {}
    exercise = EXERCISES.get(exercise_name)
    thresholds = exercise.thresholds if exercise else {}

    if spec.strategy == "pct_reps_at_depth":
        depth_threshold = float(thresholds.get("depth_angle_threshold", 110))
        reps = result.get("reps") or []
        angles = [
            r.get("min_knee_angle")
            for r in reps
            if r.get("min_knee_angle") is not None
        ]
        if angles:
            ok = sum(1 for a in angles if float(a) < depth_threshold)
            return _pct(ok, len(angles))
        reached = _metric(metrics, "reached_full_depth")
        if reached is not None:
            return 100.0 if reached else 0.0
        min_knee = _metric(metrics, "min_knee_angle")
        if min_knee is not None:
            return 100.0 if float(min_knee) < depth_threshold else 0.0
        return None

    if spec.strategy == "pct_reps_in_depth_range":
        in_range = _metric(metrics, "reps_in_range")
        total = _metric(metrics, "total_reps")
        if in_range is not None and total is not None:
            return _pct(in_range, total)
        return None

    if spec.strategy == "max_torso_lean":
        lean = _metric(metrics, "max_torso_lean_angle")
        if lean is not None:
            return round(float(lean), 1)
        return None

    if spec.strategy == "pct_hold_correct":
        pct = _metric(metrics, "pct_hold_correct")
        if pct is not None:
            return round(float(pct), 1)
        return None

    if spec.strategy == "peak_thigh_raise":
        reps = result.get("reps") or []
        peaks = [
            r.get("peak_thigh_raise")
            for r in reps
            if r.get("peak_thigh_raise") is not None
        ]
        if peaks:
            return round(max(float(p) for p in peaks), 1)
        return None

    if spec.strategy == "pct_of_abduction_target":
        peak = _metric(metrics, "max_arm_abduction")
        target = _metric(
            metrics, "arm_abduction_target_angle", "arm_abduction_min_peak"
        )
        if peak is not None and target and float(target) > 0:
            return round(100.0 * float(peak) / float(target), 1)
        return None

    if spec.strategy == "pct_of_extension_target":
        peak = _metric(metrics, "max_arm_extension")
        target = _metric(
            metrics, "arm_extension_target_angle", "arm_extension_min_peak"
        )
        if peak is not None and target and float(target) > 0:
            return round(100.0 * float(peak) / float(target), 1)
        return None

    if spec.strategy == "pct_reps_body_line_ok":
        pct = _metric(metrics, "pct_reps_body_line_ok")
        if pct is not None:
            return round(float(pct), 1)
        n_ok = _metric(metrics, "reps_body_line_ok")
        total = _metric(metrics, "total_reps")
        if n_ok is not None and total is not None:
            return _pct(n_ok, total)
        return None

    if spec.strategy == "pct_reps_elbow_asym_ok":
        pct = _metric(metrics, "pct_reps_elbow_asym_ok")
        if pct is not None:
            return round(float(pct), 1)
        n_ok = _metric(metrics, "reps_elbow_asym_ok")
        n_scored = _metric(metrics, "reps_elbow_asym_scored")
        if n_ok is not None and n_scored:
            return _pct(n_ok, n_scored)
        return None

    return None


def extract_trend_value(
    exercise_name: str,
    result: dict[str, Any] | None,
    *,
    spec: TrendMetricSpec | None = None,
) -> float | None:
    """Return the chart y-value for one processed submission result."""
    if not result or result.get("error"):
        return None
    name = exercise_name.strip().lower()
    spec = spec or trend_metric_for(name)
    if spec is None:
        return None
    return _extract_by_strategy(name, result, spec)


SELF_REPORT_METRIC_SPECS: dict[str, dict[str, Any]] = {
    "pain": {
        "key": "pain",
        "label": "Pain",
        "unit": "/10",
        "direction": "lower",
        "description": "Patient-reported pain during the exercise (0 = none, 10 = worst).",
        "attr": "pain_level",
        "reference_value": 7.0,
        "reference_label": "High-pain threshold",
    },
    "difficulty": {
        "key": "difficulty",
        "label": "Difficulty",
        "unit": "/10",
        "direction": "lower",
        "description": "Patient-reported difficulty (0 = very easy, 10 = couldn’t complete).",
        "attr": "difficulty_level",
        "reference_value": None,
        "reference_label": None,
    },
}


def exercises_with_trend_data(patient_id: int) -> list[str]:
    """Exercise names with form-metric or self-report trend data."""
    names: set[str] = set()
    processed = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id, status="processed")
        .with_entities(ExerciseSubmission.exercise_name)
        .distinct()
        .all()
    )
    for r in processed:
        if not r[0]:
            continue
        n = r[0].strip().lower()
        if trend_metric_for(n) is not None:
            names.add(n)

    self_rows = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id)
        .filter(
            (ExerciseSubmission.pain_level.isnot(None))
            | (ExerciseSubmission.difficulty_level.isnot(None))
        )
        .with_entities(ExerciseSubmission.exercise_name)
        .distinct()
        .all()
    )
    for r in self_rows:
        if r[0]:
            names.add(r[0].strip().lower())
    return sorted(names)


def _submission_in_date_range(
    submission: ExerciseSubmission,
    *,
    start_date: date | None,
    end_date: date | None,
    tz=timezone.utc,
) -> bool:
    if not submission.created_at:
        return False
    d = _to_local_date(submission.created_at, tz)
    if start_date is not None and d < start_date:
        return False
    if end_date is not None and d > end_date:
        return False
    return True


def _available_metrics_for_exercise(
    patient_id: int,
    exercise_name: str,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    tz=timezone.utc,
) -> list[dict[str, str]]:
    """Metric options that have at least one data point for this exercise."""
    name = exercise_name.strip().lower()
    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id, exercise_name=name)
        .order_by(ExerciseSubmission.created_at.asc())
        .all()
    )
    options: list[dict[str, str]] = []
    if trend_metric_for(name) is not None:
        for sub in submissions:
            if sub.status != "processed":
                continue
            if not _submission_in_date_range(
                sub, start_date=start_date, end_date=end_date, tz=tz
            ):
                continue
            if extract_trend_value(name, get_display_result(sub)) is not None:
                spec = trend_metric_for(name)
                options.append({"key": "form", "label": spec.label if spec else "Form"})
                break
    for key, meta in SELF_REPORT_METRIC_SPECS.items():
        attr = meta["attr"]
        for sub in submissions:
            if not _submission_in_date_range(
                sub, start_date=start_date, end_date=end_date, tz=tz
            ):
                continue
            if getattr(sub, attr, None) is not None:
                options.append({"key": key, "label": meta["label"]})
                break
    return options


def _self_report_series(
    patient_id: int,
    exercise_name: str,
    metric_key: str,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    tz=timezone.utc,
) -> dict[str, Any]:
    name = exercise_name.strip().lower()
    meta = SELF_REPORT_METRIC_SPECS[metric_key]
    attr = meta["attr"]
    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id, exercise_name=name)
        .order_by(ExerciseSubmission.created_at.asc())
        .all()
    )
    points = []
    for sub in submissions:
        if not _submission_in_date_range(
            sub, start_date=start_date, end_date=end_date, tz=tz
        ):
            continue
        value = getattr(sub, attr, None)
        if value is None:
            continue
        created = sub.created_at
        points.append({
            "submission_id": sub.id,
            "date": created.date().isoformat() if created else None,
            "label": created.strftime("%b %d") if created else "",
            "value": float(value),
            "linked": sub.assignment_id is not None,
            "assignment_id": sub.assignment_id,
        })

    reference = None
    if meta.get("reference_value") is not None:
        reference = {
            "value": meta["reference_value"],
            "label": meta.get("reference_label") or "Reference",
        }

    available = _available_metrics_for_exercise(
        patient_id, name, start_date=start_date, end_date=end_date, tz=tz
    )
    return {
        "exercise": name,
        "display_name": display_name_for(name),
        "metric_key": metric_key,
        "metric": {
            "label": meta["label"],
            "unit": meta["unit"],
            "direction": meta["direction"],
            "description": meta["description"],
        },
        "reference": reference,
        "points": points,
        "count": len(points),
        "can_chart": len(points) >= 2,
        "available_metrics": available,
    }


def patient_trend_series(
    patient_id: int,
    exercise_name: str,
    *,
    metric: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    tz=timezone.utc,
) -> dict[str, Any]:
    """
    Ordered trend points for one patient + exercise.

    ``metric``: ``form`` (default AI form metric), ``pain``, or ``difficulty``.
    Includes assignment-linked vs free-submit distinction for chart styling.
    Optional ``start_date`` / ``end_date`` filter points (inclusive, local tz).
    """
    name = exercise_name.strip().lower()
    metric_key = (metric or "form").strip().lower()
    if metric_key in ("", "form_metric"):
        metric_key = "form"

    available = _available_metrics_for_exercise(
        patient_id, name, start_date=start_date, end_date=end_date, tz=tz
    )
    available_keys = {m["key"] for m in available}

    if metric_key in SELF_REPORT_METRIC_SPECS:
        return _self_report_series(
            patient_id,
            name,
            metric_key,
            start_date=start_date,
            end_date=end_date,
            tz=tz,
        )

    if metric_key != "form":
        metric_key = "form"

    if metric_key == "form" and "form" not in available_keys and available:
        return patient_trend_series(
            patient_id,
            name,
            metric=available[0]["key"],
            start_date=start_date,
            end_date=end_date,
            tz=tz,
        )

    spec = trend_metric_for(name)
    if spec is None:
        return {
            "exercise": name,
            "display_name": display_name_for(name),
            "metric_key": "form",
            "error": "No trend metric configured for this exercise.",
            "points": [],
            "count": 0,
            "can_chart": False,
            "available_metrics": available,
        }

    submissions = (
        ExerciseSubmission.query.filter_by(
            patient_id=patient_id,
            exercise_name=name,
            status="processed",
        )
        .order_by(ExerciseSubmission.created_at.asc())
        .all()
    )

    points = []
    for sub in submissions:
        if not _submission_in_date_range(
            sub, start_date=start_date, end_date=end_date, tz=tz
        ):
            continue
        result = get_display_result(sub)
        value = extract_trend_value(name, result, spec=spec)
        if value is None:
            continue
        created = sub.created_at
        points.append({
            "submission_id": sub.id,
            "date": created.date().isoformat() if created else None,
            "label": created.strftime("%b %d") if created else "",
            "value": value,
            "linked": sub.assignment_id is not None,
            "assignment_id": sub.assignment_id,
        })

    reference = None
    if spec.reference_value is not None:
        reference = {
            "value": spec.reference_value,
            "label": spec.reference_label or "Reference",
        }

    return {
        "exercise": name,
        "display_name": display_name_for(name),
        "metric_key": "form",
        "metric": {
            "label": spec.label,
            "unit": spec.unit,
            "direction": spec.direction,
            "description": spec.description,
        },
        "reference": reference,
        "points": points,
        "count": len(points),
        "can_chart": len(points) >= 2,
        "available_metrics": available,
    }
