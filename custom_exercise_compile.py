"""
Compile DB CustomExercise rows into ExerciseDefinition-compatible objects.

Used by get_exercise() for custom_{id} keys. Built-ins never go through here.
"""

from __future__ import annotations

from exercise_config import CustomCheckSpec, ExerciseDefinition


def parse_custom_exercise_id(name: str) -> int | None:
    """Return numeric id from 'custom_12', or None if not a custom key."""
    key = name.strip().lower()
    if not key.startswith("custom_"):
        return None
    suffix = key[len("custom_"):]
    if not suffix.isdigit():
        return None
    return int(suffix)


def compile_custom_exercise(row) -> ExerciseDefinition:
    """
    Build an ExerciseDefinition from a CustomExercise ORM row (with checks loaded).
    """
    specs: list[CustomCheckSpec] = []
    side_checks: list[str] = []
    front_checks: list[str] = []

    checks = sorted(row.checks, key=lambda c: (c.sort_order, c.id))
    for c in checks:
        key = f"custom_check_{c.id}"
        spec = CustomCheckSpec(
            check_key=key,
            check_id=c.id,
            label=c.label,
            primitive=c.primitive,
            severity=c.severity,
            view=c.view,
            evaluate_when=c.evaluate_when,
            joints=dict(c.joints or {}),
            compare=dict(c.compare or {}),
            gate=dict(c.gate) if c.gate else None,
            sort_order=int(c.sort_order or 0),
        )
        specs.append(spec)
        if c.view == "side":
            side_checks.append(key)
        elif c.view == "front":
            front_checks.append(key)

    return ExerciseDefinition(
        name=f"custom_{row.id}",
        display_name=row.display_name,
        exercise_type=row.exercise_type,
        rep_signal=row.rep_signal,
        side_checks=side_checks,
        front_checks=front_checks,
        thresholds={},
        is_custom=True,
        custom_exercise_id=row.id,
        custom_checks=tuple(specs),
        threshold_provenance="physio_set",
        tracked_side=row.tracked_side or "right",
        required_view=row.required_view,
        filming_hint=row.filming_hint,
    )


def load_custom_exercise(name: str) -> ExerciseDefinition:
    """
    Load custom_{id} from the DB and compile. Requires an active Flask app context.
    """
    custom_id = parse_custom_exercise_id(name)
    if custom_id is None:
        raise ValueError(f"Not a custom exercise key: {name!r}")

    from models import CustomExercise

    row = CustomExercise.query.get(custom_id)
    if row is None:
        raise ValueError(f"Unknown custom exercise {name!r}")
    if row.status == "archived":
        raise ValueError(f"Custom exercise {name!r} is archived")
    return compile_custom_exercise(row)


def ready_custom_keys_for_physio(physio_id: int) -> list[str]:
    """Exercise keys (custom_N) for ready customs owned by this physio."""
    from models import CustomExercise

    rows = (
        CustomExercise.query.filter_by(physio_id=physio_id, status="ready")
        .order_by(CustomExercise.display_name.asc())
        .all()
    )
    return [row.exercise_name for row in rows]
