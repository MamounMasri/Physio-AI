"""
Generic primitive evaluator for physio-authored custom checks.

Pure geometry + compare/gate/evaluate_when logic. No MediaPipe, no video I/O.
Callers supply landmark coordinates (image space: x right, y down).

Landmark tokens match custom_exercise_schema.LANDMARK_TOKENS, including
auto_working_* resolved via tracked_side / more-flexed knee at the sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

Point = tuple[float, float]
LandmarkMap = dict[str, Point | None]

SampleStatus = Literal["pass", "fail", "skipped", "info"]


@dataclass(frozen=True)
class SampleResult:
    """One measured sample (one frame or one rep extremum)."""

    status: SampleStatus
    value: float | None
    passed: bool | None  # None when skipped or informational-only display
    reason: str | None = None  # e.g. "gate_failed", "missing_landmark:left_knee"
    frame_index: int | None = None


@dataclass(frozen=True)
class CheckEvalResult:
    """Aggregated result for one CustomCheck over a clip / synthetic sequence."""

    severity: str
    evaluate_when: str
    samples: tuple[SampleResult, ...] = ()
    # Video-level: True if any scored pass_fail sample failed
    failed: bool = False
    # Representative value (median for hold; mean of sample values otherwise)
    aggregate_value: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Landmark resolution
# ---------------------------------------------------------------------------

def resolve_landmark(
    token: str,
    landmarks: LandmarkMap,
    *,
    tracked_side: str = "right",
    working_side: str | None = None,
) -> Point | None:
    """
    Resolve a landmark token to (x, y).

    Derived:
      mid_hip / mid_shoulder from left+right when both present.
      auto_working_* from working_side or tracked_side (not auto_more_flexed
      unless working_side was precomputed by the caller).
    """
    if token in landmarks:
        return landmarks[token]

    if token == "mid_hip":
        return _midpoint(landmarks.get("left_hip"), landmarks.get("right_hip"))
    if token == "mid_shoulder":
        return _midpoint(landmarks.get("left_shoulder"), landmarks.get("right_shoulder"))

    if token.startswith("auto_working_"):
        part = token.removeprefix("auto_working_")
        side = working_side or (
            tracked_side if tracked_side in ("left", "right") else None
        )
        if side not in ("left", "right"):
            return None
        return landmarks.get(f"{side}_{part}")

    return None


def _midpoint(a: Point | None, b: Point | None) -> Point | None:
    if a is None or b is None:
        return None
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def infer_working_side(
    landmarks: LandmarkMap,
    tracked_side: str,
) -> str | None:
    """
    Pick working side for this sample.

    auto_more_flexed → side with smaller hip–knee–ankle angle (more flexed).
    left/right → that side. Missing data → None.
    """
    if tracked_side in ("left", "right"):
        return tracked_side
    if tracked_side != "auto_more_flexed":
        return None
    left = measure_joint_angle_points(
        landmarks.get("left_hip"),
        landmarks.get("left_knee"),
        landmarks.get("left_ankle"),
    )
    right = measure_joint_angle_points(
        landmarks.get("right_hip"),
        landmarks.get("right_knee"),
        landmarks.get("right_ankle"),
    )
    if left is None and right is None:
        return None
    if left is None:
        return "right"
    if right is None:
        return "left"
    return "left" if left <= right else "right"


# ---------------------------------------------------------------------------
# Primitive measurements (pure geometry)
# ---------------------------------------------------------------------------

def measure_joint_angle_points(
    proximal: Point | None,
    vertex: Point | None,
    distal: Point | None,
) -> float | None:
    """Angle at vertex formed by proximal–vertex–distal, degrees in [0, 180]."""
    if proximal is None or vertex is None or distal is None:
        return None
    a = np.asarray(proximal, dtype=float)
    b = np.asarray(vertex, dtype=float)
    c = np.asarray(distal, dtype=float)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-12
    cos = float(np.dot(ba, bc) / denom)
    # Snap near-collinear cases so 0°/180° are exact under float noise
    if cos >= 1.0 - 1e-9:
        return 0.0
    if cos <= -1.0 + 1e-9:
        return 180.0
    cos = float(np.clip(cos, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def measure_axis_angle_points(
    seg_from: Point | None,
    seg_to: Point | None,
    reference_axis: str,
    landmarks: LandmarkMap,
    *,
    posterior_only: bool = False,
    facing_sign: int = 1,
) -> float | None:
    """
    Angle between segment (from→to) and a reference axis, degrees [0, 180].

    image_vertical_up: (0, -1) in image coords (y down).
    torso_down: mid_hip - mid_shoulder (hanging direction along torso).

    If posterior_only and the segment is not behind the shoulder along the
    facing axis, returns 0.0 (same convention as standing shoulder extension).
    """
    if seg_from is None or seg_to is None:
        return None
    origin = np.asarray(seg_from, dtype=float)
    tip = np.asarray(seg_to, dtype=float)
    seg = tip - origin
    if posterior_only:
        # Posterior = arm points opposite facing direction on image x
        if float(seg[0]) * float(facing_sign) >= 0:
            return 0.0

    axis = _reference_axis_vector(reference_axis, landmarks)
    if axis is None:
        return None
    su = seg / (np.linalg.norm(seg) + 1e-12)
    au = axis / (np.linalg.norm(axis) + 1e-12)
    cos = float(np.dot(su, au))
    if cos >= 1.0 - 1e-9:
        return 0.0
    if cos <= -1.0 + 1e-9:
        return 180.0
    cos = float(np.clip(cos, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _reference_axis_vector(name: str, landmarks: LandmarkMap) -> np.ndarray | None:
    if name == "image_vertical_up":
        return np.array([0.0, -1.0], dtype=float)
    if name == "torso_down":
        mid_sh = resolve_landmark("mid_shoulder", landmarks)
        mid_hp = resolve_landmark("mid_hip", landmarks)
        if mid_sh is None or mid_hp is None:
            return None
        return np.asarray(mid_hp, dtype=float) - np.asarray(mid_sh, dtype=float)
    return None


def measure_line_deviation_points(
    point: Point | None,
    line_a: Point | None,
    line_b: Point | None,
    *,
    normalize_by: str,
    direction: str,
    landmarks: LandmarkMap,
) -> float | None:
    """
    Deviation of ``point`` from the infinite line through line_a→line_b.

    Normalization:
      hip_width     — |left_hip.x - right_hip.x|
      torso_length  — ||mid_shoulder - mid_hip||
      segment       — ||line_b - line_a||

    Direction:
      unsigned — |perp_distance| / scale
      signed   — 2D cross-product sign: positive when point is to the *left*
                 of the directed line A→B in image coords (x right, y down).
                 Formula: cross = (Bx-Ax)*(Py-Ay) - (By-Ay)*(Px-Ax); +cross → +signed.
      inward   — toward mid_hip, matching production valgus geometry:
                 interpolate line x at point's y, raw = point.x - line_x;
                 flip so positive means toward mid_x from the line_a hip side.
                 Requires mid_hip (or both hips) and uses line_a as the hip-like end.
    """
    if point is None or line_a is None or line_b is None:
        return None
    p = np.asarray(point, dtype=float)
    a = np.asarray(line_a, dtype=float)
    b = np.asarray(line_b, dtype=float)
    ab = b - a
    ab_len = float(np.linalg.norm(ab)) + 1e-12

    scale = _normalize_scale(normalize_by, landmarks, ab_len)
    if scale is None or scale <= 0:
        return None

    if direction == "inward":
        mid = resolve_landmark("mid_hip", landmarks)
        if mid is None:
            return None
        mid_x = float(mid[0])
        # Same interpolation as pose_analysis._knee_inward_deviation_px
        t = (p[1] - a[1]) / ((b[1] - a[1]) + 1e-6)
        line_x_at_py = a[0] + (b[0] - a[0]) * t
        raw = float(p[0] - line_x_at_py)
        to_mid = mid_x - float(a[0])
        if abs(to_mid) < 1e-6:
            return 0.0
        signed_in = raw * (1.0 if to_mid > 0 else -1.0)
        return signed_in / scale

    # Perpendicular distance via cross product magnitude / |AB|
    cross = float(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0]))
    if direction == "unsigned":
        return abs(cross) / ab_len / scale
    if direction == "signed":
        # cross > 0 ⇒ point left of directed A→B in image coords
        return (cross / ab_len) / scale
    return None


def _normalize_scale(
    normalize_by: str,
    landmarks: LandmarkMap,
    segment_len: float,
) -> float | None:
    if normalize_by == "segment":
        return segment_len
    if normalize_by == "hip_width":
        lh = landmarks.get("left_hip")
        rh = landmarks.get("right_hip")
        if lh is None or rh is None:
            return None
        return abs(float(lh[0]) - float(rh[0])) + 1e-12
    if normalize_by == "torso_length":
        mid_sh = resolve_landmark("mid_shoulder", landmarks)
        mid_hp = resolve_landmark("mid_hip", landmarks)
        if mid_sh is None or mid_hp is None:
            return None
        return float(np.linalg.norm(
            np.asarray(mid_sh, dtype=float) - np.asarray(mid_hp, dtype=float)
        )) + 1e-12
    return None


def measure_distance_ratio_points(
    num_a: Point | None,
    num_b: Point | None,
    den_a: Point | None,
    den_b: Point | None,
) -> float | None:
    """||num_a−num_b|| / ||den_a−den_b||."""
    if None in (num_a, num_b, den_a, den_b):
        return None
    num = math.dist(num_a, num_b)
    den = math.dist(den_a, den_b) + 1e-12
    return num / den


def measure_primitive(
    primitive: str,
    joints: dict[str, Any],
    landmarks: LandmarkMap,
    *,
    tracked_side: str = "right",
    working_side: str | None = None,
    facing_sign: int = 1,
) -> tuple[float | None, str | None]:
    """
    Measure one primitive. Returns (value, skip_reason).
    skip_reason set when a required landmark is missing.
    """
    side = working_side or infer_working_side(landmarks, tracked_side)

    def _get(token: str) -> Point | None:
        return resolve_landmark(
            token, landmarks, tracked_side=tracked_side, working_side=side
        )

    if primitive == "joint_angle":
        for key in ("proximal", "vertex", "distal"):
            if _get(joints[key]) is None:
                return None, f"missing_landmark:{joints[key]}"
        return (
            measure_joint_angle_points(
                _get(joints["proximal"]),
                _get(joints["vertex"]),
                _get(joints["distal"]),
            ),
            None,
        )

    if primitive == "axis_angle":
        for key in ("from", "to"):
            if _get(joints[key]) is None:
                return None, f"missing_landmark:{joints[key]}"
        val = measure_axis_angle_points(
            _get(joints["from"]),
            _get(joints["to"]),
            joints["reference_axis"],
            landmarks,
            posterior_only=bool(joints.get("posterior_only", False)),
            facing_sign=facing_sign,
        )
        if val is None:
            return None, "missing_reference_axis_landmarks"
        return val, None

    if primitive == "line_deviation":
        for key in ("point", "line_a", "line_b"):
            if _get(joints[key]) is None:
                return None, f"missing_landmark:{joints[key]}"
        val = measure_line_deviation_points(
            _get(joints["point"]),
            _get(joints["line_a"]),
            _get(joints["line_b"]),
            normalize_by=joints["normalize_by"],
            direction=joints["direction"],
            landmarks=landmarks,
        )
        if val is None:
            return None, "missing_normalization_or_midline_landmarks"
        return val, None

    if primitive == "distance_ratio":
        for key in ("num_a", "num_b", "den_a", "den_b"):
            if _get(joints[key]) is None:
                return None, f"missing_landmark:{joints[key]}"
        return (
            measure_distance_ratio_points(
                _get(joints["num_a"]),
                _get(joints["num_b"]),
                _get(joints["den_a"]),
                _get(joints["den_b"]),
            ),
            None,
        )

    return None, f"unknown_primitive:{primitive}"


# ---------------------------------------------------------------------------
# Compare + gate
# ---------------------------------------------------------------------------

def evaluate_compare(value: float, compare: dict[str, Any]) -> bool:
    """
    Apply compare op to a measured value.

    between: min <= value <= max (inclusive both ends).
    lt: value < threshold  (threshold itself → False)
    gt: value > threshold  (threshold itself → False)
    """
    op = compare["op"]
    if op == "between":
        return float(compare["min"]) <= value <= float(compare["max"])
    if op == "lt":
        return value < float(compare["threshold"])
    if op == "gt":
        return value > float(compare["threshold"])
    raise ValueError(f"Unknown compare op {op!r}")


def gate_allows(
    gate: dict[str, Any] | None,
    landmarks: LandmarkMap,
    *,
    tracked_side: str = "right",
    working_side: str | None = None,
    facing_sign: int = 1,
) -> tuple[bool, str | None]:
    """
    Return (allowed, reason).

    If gate is None → allowed.
    If gate landmarks missing → not allowed (sample skipped), reason missing_*.
    If gate compare fails → not allowed, reason gate_failed.
    """
    if gate is None:
        return True, None
    value, skip = measure_primitive(
        gate.get("primitive", "joint_angle"),
        gate["joints"],
        landmarks,
        tracked_side=tracked_side,
        working_side=working_side,
        facing_sign=facing_sign,
    )
    if skip or value is None:
        return False, skip or "gate_missing_value"
    if not evaluate_compare(value, gate["compare"]):
        return False, "gate_failed"
    return True, None


def evaluate_sample(
    *,
    primitive: str,
    joints: dict[str, Any],
    compare: dict[str, Any],
    severity: str,
    landmarks: LandmarkMap,
    gate: dict[str, Any] | None = None,
    tracked_side: str = "right",
    facing_sign: int = 1,
    frame_index: int | None = None,
) -> SampleResult:
    """Score one landmark snapshot against a check definition."""
    working = infer_working_side(landmarks, tracked_side)
    allowed, gate_reason = gate_allows(
        gate,
        landmarks,
        tracked_side=tracked_side,
        working_side=working,
        facing_sign=facing_sign,
    )
    if not allowed:
        return SampleResult(
            status="skipped",
            value=None,
            passed=None,
            reason=gate_reason,
            frame_index=frame_index,
        )

    value, skip = measure_primitive(
        primitive,
        joints,
        landmarks,
        tracked_side=tracked_side,
        working_side=working,
        facing_sign=facing_sign,
    )
    if skip or value is None:
        return SampleResult(
            status="skipped",
            value=None,
            passed=None,
            reason=skip or "missing_value",
            frame_index=frame_index,
        )

    ok = evaluate_compare(value, compare)
    if severity == "informational":
        return SampleResult(
            status="info",
            value=value,
            passed=None,
            reason=None,
            frame_index=frame_index,
        )
    return SampleResult(
        status="pass" if ok else "fail",
        value=value,
        passed=ok,
        reason=None,
        frame_index=frame_index,
    )


# ---------------------------------------------------------------------------
# evaluate_when over a frame sequence
# ---------------------------------------------------------------------------

def evaluate_check_sequence(
    *,
    primitive: str,
    joints: dict[str, Any],
    compare: dict[str, Any],
    severity: str,
    evaluate_when: str,
    frames: Sequence[LandmarkMap],
    gate: dict[str, Any] | None = None,
    tracked_side: str = "right",
    facing_sign: int = 1,
    reps: Sequence[dict[str, int]] | None = None,
    # Optional 1D series used to pick peak/bottom when reps not provided:
    # for rep_bottom: trough indices; for rep_peak: peak indices.
    extremum_frames: Sequence[int] | None = None,
) -> CheckEvalResult:
    """
    Evaluate a check across a synthetic or real frame sequence.

    evaluate_when:
      every_frame  — one sample per frame
      rep_bottom   — samples at each rep['bottom_frame'] or extremum_frames
      rep_peak     — samples at each rep['peak_frame'] / bottom_frame alias
                     or extremum_frames
      hold_median  — measure every frame, then one SampleResult from the
                     median of successful values; compare applied to that median
    """
    if evaluate_when == "every_frame":
        samples = [
            evaluate_sample(
                primitive=primitive,
                joints=joints,
                compare=compare,
                severity=severity,
                landmarks=frame,
                gate=gate,
                tracked_side=tracked_side,
                facing_sign=facing_sign,
                frame_index=i,
            )
            for i, frame in enumerate(frames)
        ]
        return _aggregate(severity, evaluate_when, samples)

    if evaluate_when in ("rep_bottom", "rep_peak"):
        indices = _rep_indices(evaluate_when, reps, extremum_frames)
        samples = []
        for idx in indices:
            if idx < 0 or idx >= len(frames):
                samples.append(
                    SampleResult(
                        status="skipped",
                        value=None,
                        passed=None,
                        reason="frame_out_of_range",
                        frame_index=idx,
                    )
                )
                continue
            samples.append(
                evaluate_sample(
                    primitive=primitive,
                    joints=joints,
                    compare=compare,
                    severity=severity,
                    landmarks=frames[idx],
                    gate=gate,
                    tracked_side=tracked_side,
                    facing_sign=facing_sign,
                    frame_index=idx,
                )
            )
        return _aggregate(severity, evaluate_when, samples)

    if evaluate_when == "hold_median":
        per_frame_values: list[float] = []
        per_frame_samples: list[SampleResult] = []
        for i, frame in enumerate(frames):
            # Gate/missing skip that frame's contribution to the median
            working = infer_working_side(frame, tracked_side)
            allowed, gate_reason = gate_allows(
                gate,
                frame,
                tracked_side=tracked_side,
                working_side=working,
                facing_sign=facing_sign,
            )
            if not allowed:
                per_frame_samples.append(
                    SampleResult(
                        status="skipped",
                        value=None,
                        passed=None,
                        reason=gate_reason,
                        frame_index=i,
                    )
                )
                continue
            value, skip = measure_primitive(
                primitive,
                joints,
                frame,
                tracked_side=tracked_side,
                working_side=working,
                facing_sign=facing_sign,
            )
            if skip or value is None:
                per_frame_samples.append(
                    SampleResult(
                        status="skipped",
                        value=None,
                        passed=None,
                        reason=skip or "missing_value",
                        frame_index=i,
                    )
                )
                continue
            per_frame_values.append(value)
            per_frame_samples.append(
                SampleResult(
                    status="info",
                    value=value,
                    passed=None,
                    reason="hold_frame",
                    frame_index=i,
                )
            )

        if not per_frame_values:
            empty = SampleResult(
                status="skipped",
                value=None,
                passed=None,
                reason="no_hold_samples",
                frame_index=None,
            )
            return CheckEvalResult(
                severity=severity,
                evaluate_when=evaluate_when,
                samples=(empty,),
                failed=False,
                aggregate_value=None,
                metrics={"hold_frames_used": 0},
            )

        med = float(np.median(per_frame_values))
        ok = evaluate_compare(med, compare)
        if severity == "informational":
            hold_sample = SampleResult(
                status="info", value=med, passed=None, reason="hold_median"
            )
            failed = False
        else:
            hold_sample = SampleResult(
                status="pass" if ok else "fail",
                value=med,
                passed=ok,
                reason="hold_median",
            )
            failed = not ok
        return CheckEvalResult(
            severity=severity,
            evaluate_when=evaluate_when,
            samples=tuple(per_frame_samples) + (hold_sample,),
            failed=failed,
            aggregate_value=med,
            metrics={
                "hold_frames_used": len(per_frame_values),
                "hold_median": med,
            },
        )

    raise ValueError(f"Unknown evaluate_when {evaluate_when!r}")


def _rep_indices(
    evaluate_when: str,
    reps: Sequence[dict[str, int]] | None,
    extremum_frames: Sequence[int] | None,
) -> list[int]:
    if extremum_frames is not None:
        return list(extremum_frames)
    if not reps:
        return []
    key = "bottom_frame" if evaluate_when == "rep_bottom" else "peak_frame"
    out: list[int] = []
    for rep in reps:
        if key in rep:
            out.append(int(rep[key]))
        elif evaluate_when == "rep_peak" and "bottom_frame" in rep:
            # Peak-mode segmentation often stores the extremum as bottom_frame
            out.append(int(rep["bottom_frame"]))
        elif "bottom_frame" in rep:
            out.append(int(rep["bottom_frame"]))
    return out


def _aggregate(
    severity: str,
    evaluate_when: str,
    samples: list[SampleResult],
) -> CheckEvalResult:
    scored = [s for s in samples if s.status in ("pass", "fail")]
    values = [s.value for s in samples if s.value is not None]
    failed = any(s.status == "fail" for s in scored) if severity == "pass_fail" else False
    agg = float(np.mean(values)) if values else None
    return CheckEvalResult(
        severity=severity,
        evaluate_when=evaluate_when,
        samples=tuple(samples),
        failed=failed,
        aggregate_value=agg,
        metrics={
            "n_samples": len(samples),
            "n_scored": len(scored),
            "n_failed": sum(1 for s in scored if s.status == "fail"),
            "n_skipped": sum(1 for s in samples if s.status == "skipped"),
        },
    )
