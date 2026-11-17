"""
Plain-language copy and helpers for the custom-exercise builder UI.
"""

from __future__ import annotations

from typing import Any

from custom_exercise_schema import (
    LANDMARK_TOKENS,
    LINE_DIRECTIONS,
    NORMALIZE_BY,
    REFERENCE_AXES,
    soft_warnings_for_check,
)

# --- Plain-language option lists (value → label) -----------------------------

REP_SIGNAL_OPTIONS = [
    ("knee_flexion", "Knees bending (squat, lunge, sit-to-stand)"),
    ("thigh_raise", "Thigh lifting (straight leg raise)"),
    ("arm_abduction", "Arm raising out to the side"),
    ("arm_extension", "Arm moving behind the body"),
    ("elbow_flexion", "Elbows bending (push-up)"),
    ("arm_elevation_cycle", "Arm elevation cycle (peak↔W)"),
    ("none", "No repeating motion — this is a hold"),
]

EXERCISE_TYPE_OPTIONS = [
    ("reps", "Repeating reps"),
    ("hold", "Sustained hold"),
]

VIEW_OPTIONS = [
    ("side", "Side camera"),
    ("front", "Front camera"),
]

TRACKED_SIDE_OPTIONS = [
    ("right", "Right side"),
    ("left", "Left side"),
    ("auto_more_flexed", "Whichever leg is more bent (alternating)"),
]

EVALUATE_WHEN_OPTIONS = [
    ("every_frame", "Throughout the video"),
    ("rep_bottom", "At the deepest point of each rep"),
    ("rep_peak", "At the highest point of each rep"),
    ("hold_median", "Median across the hold"),
]

SEVERITY_OPTIONS = [
    ("pass_fail", "Pass / fail"),
    ("informational", "Informational only (show the number, don’t fail)"),
]

PRIMITIVE_CARDS = [
    {
        "id": "joint_angle",
        "title": "This joint should bend into a range",
        "blurb": "Measure the angle at a joint (e.g. knee formed by hip–knee–ankle).",
    },
    {
        "id": "axis_angle",
        "title": "This body part shouldn’t lean too far from upright / the torso",
        "blurb": "Angle between a body segment and vertical, or along the torso.",
    },
    {
        "id": "line_deviation",
        "title": "This joint shouldn’t drift off a straight line",
        "blurb": "How far a joint sits from a line between two other joints (valgus / alignment).",
    },
    {
        "id": "distance_ratio",
        "title": "Show how wide / far this is (info only)",
        "blurb": "A distance divided by another distance — shown as a metric, not a fail by default.",
    },
]

COMPARE_OP_OPTIONS = [
    ("between", "Stay within a range"),
    ("lt", "Stay under a maximum"),
    ("gt", "Reach at least a minimum"),
]

NORMALIZE_OPTIONS = [
    ("hip_width", "Hip width"),
    ("torso_length", "Torso length"),
    ("segment", "Length of the reference line"),
]

DIRECTION_OPTIONS = [
    ("inward", "Toward the body’s midline (valgus-style)"),
    ("signed", "Signed left/right of the line"),
    ("unsigned", "Distance only (ignore side)"),
]

AXIS_OPTIONS = [
    ("image_vertical_up", "Upright (image vertical)"),
    ("torso_down", "Along the torso (hanging direction)"),
]


def landmark_label(token: str) -> str:
    special = {
        "nose": "Nose",
        "mid_hip": "Mid-hip (center)",
        "mid_shoulder": "Mid-shoulder (center)",
        "auto_working_hip": "Working-side hip (auto)",
        "auto_working_knee": "Working-side knee (auto)",
        "auto_working_ankle": "Working-side ankle (auto)",
        "auto_working_shoulder": "Working-side shoulder (auto)",
        "auto_working_elbow": "Working-side elbow (auto)",
        "auto_working_wrist": "Working-side wrist (auto)",
    }
    if token in special:
        return special[token]
    parts = token.split("_", 1)
    if len(parts) == 2:
        side, joint = parts
        return f"{side.title()} {joint}"
    return token.replace("_", " ").title()


def landmark_options() -> list[tuple[str, str]]:
    """Sorted (value, label) for dropdowns — fixed vocabulary only."""
    preferred = [
        "auto_working_hip",
        "auto_working_knee",
        "auto_working_ankle",
        "auto_working_shoulder",
        "auto_working_elbow",
        "auto_working_wrist",
        "mid_hip",
        "mid_shoulder",
        "left_hip",
        "left_knee",
        "left_ankle",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_hip",
        "right_knee",
        "right_ankle",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "nose",
    ]
    ordered = [t for t in preferred if t in LANDMARK_TOKENS]
    for t in sorted(LANDMARK_TOKENS):
        if t not in ordered:
            ordered.append(t)
    return [(t, landmark_label(t)) for t in ordered]


def _when_phrase(evaluate_when: str) -> str:
    return {
        "every_frame": "Throughout the video",
        "rep_bottom": "At the deepest point of each rep",
        "rep_peak": "At the highest point of each rep",
        "hold_median": "Using the median across the hold",
    }.get(evaluate_when, evaluate_when)


def _severity_phrase(severity: str) -> str:
    if severity == "informational":
        return "Informational only (not pass/fail)."
    return "Pass/fail."


def _compare_phrase(compare: dict[str, Any], *, unit: str = "°") -> str:
    op = compare.get("op")
    if op == "between":
        return f"should be between {compare['min']}{unit} and {compare['max']}{unit}"
    if op == "lt":
        return f"should stay under {compare['threshold']}{unit}"
    if op == "gt":
        return f"should reach at least {compare['threshold']}{unit}"
    return "should meet the set target"


def check_sentence(check) -> str:
    """
    Plain-language sentence for review (CustomCheck ORM or dict-like).
    """
    primitive = check.primitive if hasattr(check, "primitive") else check["primitive"]
    evaluate_when = (
        check.evaluate_when if hasattr(check, "evaluate_when") else check["evaluate_when"]
    )
    severity = check.severity if hasattr(check, "severity") else check["severity"]
    joints = check.joints if hasattr(check, "joints") else check["joints"]
    compare = check.compare if hasattr(check, "compare") else check["compare"]
    label = check.label if hasattr(check, "label") else check.get("label", "Check")

    when = _when_phrase(evaluate_when)
    sev = _severity_phrase(severity)

    if primitive == "joint_angle":
        unit = "°"
        body = (
            f"{landmark_label(joints['vertex'])} angle "
            f"({landmark_label(joints['proximal'])}–"
            f"{landmark_label(joints['vertex'])}–"
            f"{landmark_label(joints['distal'])}) "
            f"{_compare_phrase(compare, unit=unit)}"
        )
    elif primitive == "axis_angle":
        axis = {
            "image_vertical_up": "upright",
            "torso_down": "the torso axis",
        }.get(joints.get("reference_axis"), joints.get("reference_axis"))
        body = (
            f"angle of {landmark_label(joints['from'])}→"
            f"{landmark_label(joints['to'])} vs {axis} "
            f"{_compare_phrase(compare, unit='°')}"
        )
    elif primitive == "line_deviation":
        body = (
            f"how far {landmark_label(joints['point'])} drifts from the line "
            f"{landmark_label(joints['line_a'])}–{landmark_label(joints['line_b'])} "
            f"{_compare_phrase(compare, unit='')}"
        )
    elif primitive == "distance_ratio":
        body = (
            f"distance {landmark_label(joints['num_a'])}–"
            f"{landmark_label(joints['num_b'])} ÷ "
            f"{landmark_label(joints['den_a'])}–"
            f"{landmark_label(joints['den_b'])} "
            f"{_compare_phrase(compare, unit='')}"
        )
    else:
        body = f"{label} {_compare_phrase(compare, unit='')}"

    return f"{when}, {body}. {sev}"


def warnings_for_check(exercise, check) -> list[str]:
    """Soft warnings for one check card."""
    return soft_warnings_for_check(
        exercise_type=exercise.exercise_type,
        required_view=exercise.required_view,
        primitive=check.primitive,
        view=check.view,
        evaluate_when=check.evaluate_when,
        joints=check.joints or {},
    )


def checks_are_equivalent(a: Any, b: Any) -> bool:
    """True when two checks share the same scoring configuration (ignore label/id)."""
    def _get(obj, key):
        if hasattr(obj, key):
            return getattr(obj, key)
        return obj.get(key)

    return (
        _get(a, "primitive") == _get(b, "primitive")
        and _get(a, "severity") == _get(b, "severity")
        and _get(a, "evaluate_when") == _get(b, "evaluate_when")
        and _get(a, "view") == _get(b, "view")
        and (_get(a, "joints") or {}) == (_get(b, "joints") or {})
        and (_get(a, "compare") or {}) == (_get(b, "compare") or {})
        and (_get(a, "gate") or None) == (_get(b, "gate") or None)
    )


def status_badge_class(status: str) -> str:
    return {
        "draft": "badge-neutral",
        "ready": "badge-pass",
        "archived": "badge-ended",
    }.get(status, "badge-neutral")
