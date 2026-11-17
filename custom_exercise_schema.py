"""
Closed vocabularies and app-layer JSON validation for custom exercises.

DB columns store unconstrained JSON (same pattern as submission result JSON).
Call these validators before insert/update — not enforced by SQLite.
"""

from __future__ import annotations

from typing import Any

# --- Closed enums -----------------------------------------------------------

EXERCISE_TYPES = frozenset({"reps", "hold"})
REP_SIGNALS = frozenset({
    "knee_flexion",
    "thigh_raise",
    "arm_abduction",
    "arm_extension",
    "elbow_flexion",
    "arm_elevation_cycle",
    "none",
})
REQUIRED_VIEWS = frozenset({"side", "front"})
TRACKED_SIDES = frozenset({"left", "right", "auto_more_flexed"})
EXERCISE_STATUSES = frozenset({"draft", "ready", "archived"})

PRIMITIVES = frozenset({
    "joint_angle",
    "axis_angle",
    "line_deviation",
    "distance_ratio",
})
SEVERITIES = frozenset({"pass_fail", "informational"})
EVALUATE_WHENS = frozenset({
    "every_frame",
    "rep_bottom",
    "rep_peak",
    "hold_median",
})
COMPARE_OPS = frozenset({"lt", "gt", "between"})

# Body landmarks + derived midpoints + auto_working_* (v1)
_SIDED = (
    "shoulder",
    "elbow",
    "wrist",
    "hip",
    "knee",
    "ankle",
)
LANDMARK_TOKENS = frozenset(
    {f"left_{p}" for p in _SIDED}
    | {f"right_{p}" for p in _SIDED}
    | {
        "nose",
        "mid_hip",
        "mid_shoulder",
        "auto_working_hip",
        "auto_working_knee",
        "auto_working_ankle",
        "auto_working_shoulder",
        "auto_working_elbow",
        "auto_working_wrist",
    }
)

REFERENCE_AXES = frozenset({"image_vertical_up", "torso_down"})
NORMALIZE_BY = frozenset({"hip_width", "torso_length", "segment"})
LINE_DIRECTIONS = frozenset({"unsigned", "inward", "signed"})

# Soft adjacency for validate warnings (not hard errors)
BODY_EDGES = frozenset({
    ("shoulder", "elbow"),
    ("elbow", "wrist"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("shoulder", "hip"),
})


class SchemaValidationError(ValueError):
    """Invalid custom-exercise / check payload."""


def _require_dict(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{label} must be a JSON object")
    return value


def _require_token(value: Any, allowed: frozenset[str], label: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise SchemaValidationError(
            f"{label} must be one of: {', '.join(sorted(allowed))}"
        )
    return value


def _require_landmark(value: Any, label: str) -> str:
    return _require_token(value, LANDMARK_TOKENS, label)


def validate_compare(compare: Any) -> dict:
    """Validate compare JSON: {op: lt|gt, threshold} or {op: between, min, max}."""
    c = _require_dict(compare, "compare")
    op = _require_token(c.get("op"), COMPARE_OPS, "compare.op")
    if op == "between":
        if "min" not in c or "max" not in c:
            raise SchemaValidationError("compare.between requires min and max")
        try:
            lo, hi = float(c["min"]), float(c["max"])
        except (TypeError, ValueError) as exc:
            raise SchemaValidationError("compare min/max must be numbers") from exc
        if lo > hi:
            raise SchemaValidationError("compare.min must be ≤ compare.max")
        return {"op": "between", "min": lo, "max": hi}
    if "threshold" not in c:
        raise SchemaValidationError(f"compare.{op} requires threshold")
    try:
        thr = float(c["threshold"])
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError("compare.threshold must be a number") from exc
    return {"op": op, "threshold": thr}


def validate_joints(primitive: str, joints: Any) -> dict:
    """Validate joints JSON for the given primitive."""
    j = _require_dict(joints, "joints")
    if primitive == "joint_angle":
        return {
            "proximal": _require_landmark(j.get("proximal"), "joints.proximal"),
            "vertex": _require_landmark(j.get("vertex"), "joints.vertex"),
            "distal": _require_landmark(j.get("distal"), "joints.distal"),
        }
    if primitive == "axis_angle":
        out = {
            "from": _require_landmark(j.get("from"), "joints.from"),
            "to": _require_landmark(j.get("to"), "joints.to"),
            "reference_axis": _require_token(
                j.get("reference_axis"), REFERENCE_AXES, "joints.reference_axis"
            ),
        }
        posterior = j.get("posterior_only", False)
        if not isinstance(posterior, bool):
            raise SchemaValidationError("joints.posterior_only must be a boolean")
        out["posterior_only"] = posterior
        return out
    if primitive == "line_deviation":
        return {
            "point": _require_landmark(j.get("point"), "joints.point"),
            "line_a": _require_landmark(j.get("line_a"), "joints.line_a"),
            "line_b": _require_landmark(j.get("line_b"), "joints.line_b"),
            "normalize_by": _require_token(
                j.get("normalize_by"), NORMALIZE_BY, "joints.normalize_by"
            ),
            "direction": _require_token(
                j.get("direction"), LINE_DIRECTIONS, "joints.direction"
            ),
        }
    if primitive == "distance_ratio":
        return {
            "num_a": _require_landmark(j.get("num_a"), "joints.num_a"),
            "num_b": _require_landmark(j.get("num_b"), "joints.num_b"),
            "den_a": _require_landmark(j.get("den_a"), "joints.den_a"),
            "den_b": _require_landmark(j.get("den_b"), "joints.den_b"),
        }
    raise SchemaValidationError(f"Unknown primitive {primitive!r}")


def validate_gate(gate: Any) -> dict | None:
    """Optional gate: must be a joint_angle measurement + compare."""
    if gate is None:
        return None
    g = _require_dict(gate, "gate")
    prim = g.get("primitive", "joint_angle")
    if prim != "joint_angle":
        raise SchemaValidationError("gate.primitive must be joint_angle in v1")
    return {
        "primitive": "joint_angle",
        "joints": validate_joints("joint_angle", g.get("joints")),
        "compare": validate_compare(g.get("compare")),
    }


def validate_exercise_fields(
    *,
    exercise_type: str,
    rep_signal: str,
    required_view: str,
    tracked_side: str,
    status: str,
) -> None:
    _require_token(exercise_type, EXERCISE_TYPES, "exercise_type")
    _require_token(rep_signal, REP_SIGNALS, "rep_signal")
    _require_token(required_view, REQUIRED_VIEWS, "required_view")
    _require_token(tracked_side, TRACKED_SIDES, "tracked_side")
    _require_token(status, EXERCISE_STATUSES, "status")
    if exercise_type == "hold" and rep_signal != "none":
        raise SchemaValidationError("hold exercises require rep_signal=none")
    if exercise_type == "reps" and rep_signal == "none":
        raise SchemaValidationError("reps exercises require a non-none rep_signal")


def assert_ready_to_publish(*, check_count: int, preview_passed_at, status: str) -> None:
    """
    Gate draft → ready. Requires ≥1 check and a successful preview run.
    """
    if status == "archived":
        raise SchemaValidationError("Archived exercises can’t be published.")
    if check_count < 1:
        raise SchemaValidationError("Add at least one form check before publishing.")
    if preview_passed_at is None:
        raise SchemaValidationError(
            "Run a successful video preview before publishing."
        )


def validate_check_fields(
    *,
    primitive: str,
    severity: str,
    view: str,
    evaluate_when: str,
    joints: Any,
    compare: Any,
    gate: Any = None,
) -> dict[str, Any]:
    """
    Validate a check payload. Returns normalized joints/compare/gate dicts.
    """
    prim = _require_token(primitive, PRIMITIVES, "primitive")
    _require_token(severity, SEVERITIES, "severity")
    _require_token(view, REQUIRED_VIEWS, "view")
    _require_token(evaluate_when, EVALUATE_WHENS, "evaluate_when")
    return {
        "joints": validate_joints(prim, joints),
        "compare": validate_compare(compare),
        "gate": validate_gate(gate),
    }


def soft_warnings_for_check(
    *,
    exercise_type: str,
    required_view: str,
    primitive: str,
    view: str,
    evaluate_when: str,
    joints: dict,
) -> list[str]:
    """Non-blocking configuration warnings (preview / validate endpoint)."""
    warnings: list[str] = []
    if view != required_view:
        warnings.append(
            f"Check view {view!r} differs from exercise required_view {required_view!r}"
        )
    if exercise_type == "hold" and evaluate_when in ("rep_bottom", "rep_peak"):
        warnings.append(
            f"Hold exercise with evaluate_when={evaluate_when!r} — prefer hold_median"
        )
    if exercise_type == "reps" and evaluate_when == "hold_median":
        warnings.append("Reps exercise with evaluate_when=hold_median")
    if primitive == "joint_angle":
        warnings.extend(_joint_angle_adjacency_warnings(joints))
    return warnings


def _base_part(token: str) -> str | None:
    """Map landmark token to body-part name for adjacency, or None if derived."""
    if token.startswith("auto_working_"):
        return token.removeprefix("auto_working_")
    if token.startswith("left_") or token.startswith("right_"):
        return token.split("_", 1)[1]
    return None


def _joint_angle_adjacency_warnings(joints: dict) -> list[str]:
    out: list[str] = []
    for a_key, b_key in (("proximal", "vertex"), ("vertex", "distal")):
        a, b = joints.get(a_key), joints.get(b_key)
        pa, pb = _base_part(a or ""), _base_part(b or "")
        if pa is None or pb is None:
            continue
        edge = tuple(sorted((pa, pb)))
        # BODY_EDGES stored as directed anatomical pairs; compare undirected
        if (pa, pb) not in BODY_EDGES and (pb, pa) not in BODY_EDGES:
            # also allow same-part nonsense already caught elsewhere
            if edge not in {tuple(sorted(e)) for e in BODY_EDGES}:
                out.append(
                    f"joint_angle landmarks {a!r}–{b!r} are not adjacent "
                    f"in the body graph"
                )
    return out
