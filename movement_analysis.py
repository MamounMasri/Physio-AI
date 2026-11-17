"""
Rep segmentation and rule-based lunge variant classification from pose trajectories.

Heuristic only — based on 2D pixel positions, not a trained classifier. Will fail on
camera movement, unusual pacing, or partial reps. Surfaces variant_confidence so the
app can flag uncertain results.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import find_peaks

# Rep segmentation defaults (tune per exercise if needed)
DEFAULT_MIN_PROMINENCE = 12.0  # degrees — knee angle drop to count as a rep bottom
DEFAULT_MIN_DISTANCE = 40        # frames — minimum gap between rep bottoms

# Lunge variant thresholds (PLACEHOLDER — tune with real lunge videos)
WALKING_NET_DISPLACEMENT_RATIO = 1.5   # net hip travel / person height
RETURN_TO_START_TOLERANCE = 0.15       # fraction of leg length in pixels
FORWARD_STEP_RATIO = 0.10              # ankle-hip shift indicating forward step
REVERSE_STEP_RATIO = -0.10
STATIC_STEP_RATIO = 0.08               # max shift for static lunge
MAJORITY_FRACTION = 0.6                # reps agreeing for overall video label


def segment_arm_vw_cycles(
    elev_signal: list[float],
    min_prominence: float = 15.0,
    min_distance: int = 35,
) -> list[dict[str, Any]]:
    """
    Peak-to-peak elevation cycles for Arm VW / Shoulder Y-W Raise.

    Each cycle spans consecutive elevation peaks (V-like). W is *not* the
    elevation minimum — callers must select W via elbow flexion within a
    mid-elevation band (see pose_analysis._select_arm_vw_w_frame).
    """
    if len(elev_signal) < 3:
        return []
    elev = np.asarray(elev_signal, dtype=float)
    peaks, _ = find_peaks(elev, prominence=min_prominence, distance=min_distance)
    if len(peaks) < 2:
        return []

    reps: list[dict[str, Any]] = []
    for i in range(len(peaks) - 1):
        start = int(peaks[i])
        end = int(peaks[i + 1])
        # Placeholder bottom until W selection; mid-cycle is a neutral default.
        mid = start + (end - start) // 2
        reps.append({
            "start_frame": start,
            "end_frame": end,
            "bottom_frame": mid,
            "peak_arm_elevation": round(float(elev[start]), 1),
            "cycle_peak_end_elevation": round(float(elev[end]), 1),
        })
    return reps


def segment_reps(
    signal: list[float],
    min_prominence: float = DEFAULT_MIN_PROMINENCE,
    min_distance: int = DEFAULT_MIN_DISTANCE,
    *,
    mode: str = "trough",
    value_key: str = "extremum_value",
) -> list[dict[str, Any]]:
    """
    Detect exercise reps from a 1D angle/signal time series.

    Joint-agnostic: works for knee flexion, thigh raise, arm abduction, etc.

    mode:
      - "trough": find local minima (default; knee flexion bottoms)
      - "peak": find local maxima (arm raise / thigh raise peaks)

    Each rep dict includes start_frame, bottom_frame (extremum index), end_frame,
    and ``value_key`` (default extremum_value). For backward compatibility with
    knee-based callers, also sets min_knee_angle when value_key is the default
    or explicitly "min_knee_angle".
    """
    if len(signal) < 3:
        return []

    angles = np.asarray(signal, dtype=float)
    if mode == "peak":
        search = angles
    elif mode == "trough":
        search = -angles
    else:
        raise ValueError(f"mode must be 'peak' or 'trough', got {mode!r}")

    extrema, _props = find_peaks(
        search,
        prominence=min_prominence,
        distance=min_distance,
    )

    if len(extrema) == 0:
        return []

    # Bounds search: for peaks, invert so "bottom" logic finds surrounding troughs
    bound_series = -angles if mode == "peak" else angles

    reps = []
    for extremum_idx in extrema:
        start_idx, end_idx = _find_rep_bounds(bound_series, int(extremum_idx))
        value = round(float(angles[extremum_idx]), 1)
        rep = {
            "start_frame": start_idx,
            "bottom_frame": int(extremum_idx),
            "end_frame": end_idx,
            value_key: value,
        }
        # Legacy alias for knee-flexion callers / summaries
        if value_key in ("extremum_value", "min_knee_angle"):
            rep["min_knee_angle"] = value
        reps.append(rep)

    return reps


def _find_rep_bounds(angles: np.ndarray, bottom_idx: int, max_span: int = 150) -> tuple[int, int]:
    """Find rep start (preceding peak) and end (following peak) around a bottom."""
    n = len(angles)
    left = max(0, bottom_idx - max_span)
    right = min(n, bottom_idx + max_span + 1)

    pre_segment = angles[left:bottom_idx + 1]
    if len(pre_segment) > 1:
        start_idx = left + int(np.argmax(pre_segment[:-1]))
    else:
        start_idx = bottom_idx

    post_segment = angles[bottom_idx:right]
    if len(post_segment) > 1:
        end_idx = bottom_idx + int(np.argmax(post_segment))
    else:
        end_idx = bottom_idx

    return start_idx, end_idx


def _value_at(frames: list, frame_idx: int):
    if frame_idx < 0 or frame_idx >= len(frames):
        return None
    return frames[frame_idx]


MAJORITY_FRACTION = 0.6                # reps agreeing for overall video label

# Scale-invariant step gates (PLACEHOLDER — derived from reverse-lunge submission #9
# at 640×360, where person_height ≈ 254px and real steps were ~0.6–0.9× height.
# Old pixel gates (20px / 15px) ≈ 0.08 / 0.06 × that height; keep equivalent ratios
# so camera distance/resolution no longer silently breaks detection.
# Validate against more forward/reverse/walking footage when available.
STEP_MOVE_MIN_RATIO = 0.08             # |ankle travel| / body_scale
STEP_DIRECTION_MIN_RATIO = 0.06        # |signed forward amount| / body_scale
# If the other knee is this many degrees more flexed at bottom, prefer it for
# depth (fixes alternating-lunge cases where ankle travel picks the rear leg).
DEPTH_FLEXION_OVERRIDE_DEG = 8.0
# Video-level depth flags fire when this many reps fail (single-rep: 1 is enough)
DEPTH_FAIL_REP_THRESHOLD = 2


def infer_facing_sign(
    nose_x: list[float | None],
    hip_center_x: list[float | None],
) -> int:
    """
    Infer body facing along the image x-axis from nose vs hip-center.

    Returns +1 if facing screen-right (+x), -1 if facing screen-left (−x).
    Defaults to +1 when landmarks are missing.
    """
    diffs = [
        n - h
        for n, h in zip(nose_x, hip_center_x)
        if n is not None and h is not None
    ]
    if not diffs:
        return 1
    return 1 if float(np.median(diffs)) >= 0 else -1


def _other_leg(leg: str) -> str:
    return "left" if leg == "right" else "right"


def detect_working_leg(
    left_ankle_start: float,
    right_ankle_start: float,
    left_ankle_bottom: float,
    right_ankle_bottom: float,
    facing_sign: int = 1,
    side_hint: str = "right",
    body_scale: float | None = None,
) -> tuple[str, str, str, bool, dict[str, Any]]:
    """
    Identify the working (front / weight-bearing) leg for one lunge rep.

    Uses absolute ankle travel start→bottom to find the stepping leg, then the
    step's direction along the body-facing axis:
      - stepped forward  → working leg = stepping leg
      - stepped backward → working leg = stationary (other) leg

    Absolute ankle travel is preferred over ankle–hip separation magnitude: hip
    drift during reverse lunges can make the planted foot look like it "moved"
    relative to the hip even when it stayed planted.

    body_scale must be in the SAME units as the ankle coordinates (typically
    person height in image pixels for the live pipeline). Thresholds are
    ratios of travel/body_scale so meter-scale or far-camera footage does not
    silently fall through to "ambiguous".

    Returns (working_leg, stepping_leg, step_direction, auto_detected, details).
    step_direction is 'forward' | 'backward' | 'ambiguous'.
    """
    left_delta = left_ankle_bottom - left_ankle_start
    right_delta = right_ankle_bottom - right_ankle_start
    details = {
        "left_ankle_delta": round(left_delta, 1),
        "right_ankle_delta": round(right_delta, 1),
        "facing_sign": facing_sign,
        "body_scale": round(body_scale, 1) if body_scale else None,
    }

    scale = body_scale if body_scale and body_scale > 1e-6 else None
    if scale is None:
        details["reason"] = "missing body_scale"
        return side_hint, side_hint, "ambiguous", False, details

    max_travel_ratio = max(abs(left_delta), abs(right_delta)) / scale
    details["max_travel_ratio"] = round(max_travel_ratio, 3)

    if max_travel_ratio < STEP_MOVE_MIN_RATIO:
        details["reason"] = "insufficient ankle travel"
        return side_hint, side_hint, "ambiguous", False, details

    if abs(left_delta) >= abs(right_delta):
        stepping = "left"
        step_delta = left_delta
    else:
        stepping = "right"
        step_delta = right_delta

    # Positive = stepped in the facing direction (forward lunge)
    forward_amount = step_delta * facing_sign
    forward_ratio = forward_amount / scale
    details["forward_amount"] = round(forward_amount, 1)
    details["forward_ratio"] = round(forward_ratio, 3)
    details["stepping_leg"] = stepping

    if forward_ratio >= STEP_DIRECTION_MIN_RATIO:
        return stepping, stepping, "forward", True, details
    if forward_ratio <= -STEP_DIRECTION_MIN_RATIO:
        working = _other_leg(stepping)
        return working, stepping, "backward", True, details

    details["reason"] = "step direction ambiguous"
    return side_hint, stepping, "ambiguous", False, details



def resolve_depth_knee_leg(
    ankle_working_leg: str | None,
    left_knee_at_bottom: float | None,
    right_knee_at_bottom: float | None,
    override_deg: float = DEPTH_FLEXION_OVERRIDE_DEG,
) -> tuple[str | None, str]:
    """
    Choose which knee to score for lunge depth.

    Starts from ankle-travel working-leg detection, but if the opposite knee is
    clearly more flexed at the rep bottom, override to that knee. Alternating
    lunges occasionally mis-assign the rear (stepping) leg as working; the
    more-flexed knee at bottom is the more reliable depth signal.
    """
    if left_knee_at_bottom is None or right_knee_at_bottom is None:
        return ankle_working_leg, ("ankle" if ankle_working_leg in ("left", "right") else "unknown")

    more_flexed = (
        "left" if left_knee_at_bottom <= right_knee_at_bottom else "right"
    )
    if ankle_working_leg not in ("left", "right"):
        return more_flexed, "flexion_only"

    ank_angle = (
        left_knee_at_bottom if ankle_working_leg == "left" else right_knee_at_bottom
    )
    other_angle = (
        right_knee_at_bottom if ankle_working_leg == "left" else left_knee_at_bottom
    )
    if other_angle <= ank_angle - override_deg:
        return more_flexed, "flexion_override"
    return ankle_working_leg, "ankle"


# Backward-compatible alias (previous API name)
def detect_front_leg(
    left_ankle_x: float,
    right_ankle_x: float,
    hip_center_x: float,
    side_hint: str = "right",
) -> tuple[str, bool]:
    """Deprecated magnitude-only heuristic — prefer detect_working_leg."""
    left_sep = abs(left_ankle_x - hip_center_x)
    right_sep = abs(right_ankle_x - hip_center_x)
    if abs(left_sep - right_sep) < 8.0:
        return side_hint, False
    return ("left" if left_sep > right_sep else "right"), True


def evaluate_lunge_depth_per_rep(
    reps: list[dict],
    left_knee_angles: list[float],
    right_knee_angles: list[float],
    left_ankle_x: list[float | None],
    right_ankle_x: list[float | None],
    hip_center_x: list[float | None],
    depth_min: float,
    depth_max: float,
    side_hint: str = "right",
    facing_sign: int = 1,
    fail_rep_threshold: int = DEPTH_FAIL_REP_THRESHOLD,
    person_heights: list[float | None] | None = None,
) -> dict[str, Any]:
    """
    Per-rep lunge knee-depth check with direction-aware working-leg detection.

    Each rep is evaluated independently on its working (front) knee; video-level
    flags only fire when enough reps fail so a single outlier doesn't fail the set.
    """
    per_rep_results = []
    insufficient_count = 0
    excessive_count = 0

    for i, rep in enumerate(reps, start=1):
        s, b, e = rep["start_frame"], rep["bottom_frame"], rep["end_frame"]

        la_s = _value_at(left_ankle_x, s)
        ra_s = _value_at(right_ankle_x, s)
        la_b = _value_at(left_ankle_x, b)
        ra_b = _value_at(right_ankle_x, b)
        body_scale = None
        if person_heights is not None:
            body_scale = _value_at(person_heights, b) or _value_at(person_heights, s)

        if None in (la_s, ra_s, la_b, ra_b):
            per_rep_results.append({
                "rep_number": i,
                "bottom_frame": b,
                "detected_front_leg": None,
                "detected_working_leg": None,
                "detected_stepping_leg": None,
                "step_direction": None,
                "auto_detected": False,
                "knee_angle": None,
                "in_range": None,
                "flags": ["missing_data"],
            })
            continue

        ankle_working, stepping_leg, step_dir, auto_detected, leg_details = detect_working_leg(
            la_s, ra_s, la_b, ra_b,
            facing_sign=facing_sign,
            side_hint=side_hint,
            body_scale=body_scale,
        )
        left_at_bottom = _value_at(left_knee_angles, b)
        right_at_bottom = _value_at(right_knee_angles, b)
        working_leg, depth_leg_source = resolve_depth_knee_leg(
            ankle_working, left_at_bottom, right_at_bottom,
        )
        leg_details = {
            **leg_details,
            "ankle_working_leg": ankle_working,
            "depth_leg_source": depth_leg_source,
            "left_knee_at_bottom": (
                round(left_at_bottom, 1) if left_at_bottom is not None else None
            ),
            "right_knee_at_bottom": (
                round(right_at_bottom, 1) if right_at_bottom is not None else None
            ),
        }
        # Score depth on the resolved working knee at the segmented bottom frame
        if working_leg == "left":
            bottom_angle = (
                round(float(left_at_bottom), 1) if left_at_bottom is not None else None
            )
        elif working_leg == "right":
            bottom_angle = (
                round(float(right_at_bottom), 1) if right_at_bottom is not None else None
            )
        else:
            bottom_angle = None

        in_range = depth_min <= bottom_angle <= depth_max if bottom_angle is not None else None
        rep_flags = []
        if bottom_angle is not None:
            if bottom_angle > depth_max:
                rep_flags.append("insufficient_depth")
                insufficient_count += 1
            elif bottom_angle < depth_min:
                rep_flags.append("excessive_knee_flexion")
                excessive_count += 1

        per_rep_results.append({
            "rep_number": i,
            "bottom_frame": b,
            "detected_front_leg": working_leg,  # front == working for both fwd/rev
            "detected_working_leg": working_leg,
            "detected_stepping_leg": stepping_leg,
            "step_direction": step_dir,
            "auto_detected": auto_detected,
            "depth_leg_source": depth_leg_source,
            "knee_angle": bottom_angle,
            "in_range": in_range,
            "flags": rep_flags or None,
            "leg_details": leg_details,
        })

    total_reps = len(per_rep_results)
    reps_in_range = sum(1 for r in per_rep_results if r.get("in_range") is True)

    def _video_flag(fail_count: int) -> bool:
        if total_reps <= 1:
            return fail_count >= 1
        return fail_count >= fail_rep_threshold

    flags = {
        "insufficient_depth": _video_flag(insufficient_count),
        "excessive_knee_flexion": _video_flag(excessive_count),
    }

    return {
        "flags": flags,
        "metrics": {
            "total_reps": total_reps,
            "reps_in_range": reps_in_range,
            "knee_depth_in_range": reps_in_range == total_reps and total_reps > 0,
            "knee_depth_target_min": depth_min,
            "knee_depth_target_max": depth_max,
            "insufficient_depth_reps": insufficient_count,
            "excessive_knee_flexion_reps": excessive_count,
            "facing_sign": facing_sign,
        },
        "per_rep_results": per_rep_results,
    }


def evaluate_side_lunge_depth_per_rep(
    reps: list[dict],
    left_knee_angles: list[float],
    right_knee_angles: list[float],
    left_ankle_x: list[float | None],
    right_ankle_x: list[float | None],
    hip_center_x: list[float | None],
    depth_min: float,
    depth_max: float,
    person_heights: list[float | None] | None = None,
    fail_rep_threshold: int = DEPTH_FAIL_REP_THRESHOLD,
) -> dict[str, Any]:
    """
    Per-rep side-lunge working-knee depth + informational lateral step.

    Working leg = more-flexed knee at the segmented bottom (front-view side
    lunges alternate left/right; sagittal ankle-travel detection does not apply).

    Lateral step ratio = |working_ankle_x − mid_hip_x| / person_height at bottom.
    Informational only — never contributes to pass/fail flags.
    """
    per_rep_results = []
    per_rep_lateral = []
    insufficient_count = 0
    excessive_count = 0
    step_ratios: list[float] = []

    for i, rep in enumerate(reps, start=1):
        b = rep["bottom_frame"]
        left_at_bottom = _value_at(left_knee_angles, b)
        right_at_bottom = _value_at(right_knee_angles, b)

        if left_at_bottom is None and right_at_bottom is None:
            per_rep_results.append({
                "rep_number": i,
                "bottom_frame": b,
                "detected_working_leg": None,
                "depth_leg_source": "missing",
                "knee_angle": None,
                "in_range": None,
                "flags": ["missing_data"],
                "left_knee_at_bottom": None,
                "right_knee_at_bottom": None,
            })
            per_rep_lateral.append({
                "rep_number": i,
                "bottom_frame": b,
                "detected_working_leg": None,
                "lateral_step_ratio": None,
            })
            continue

        if left_at_bottom is None:
            working_leg = "right"
        elif right_at_bottom is None:
            working_leg = "left"
        else:
            working_leg = (
                "left" if left_at_bottom <= right_at_bottom else "right"
            )

        bottom_angle = (
            round(float(left_at_bottom), 1)
            if working_leg == "left"
            else round(float(right_at_bottom), 1)
        )
        in_range = depth_min <= bottom_angle <= depth_max
        rep_flags: list[str] = []
        if bottom_angle > depth_max:
            rep_flags.append("insufficient_depth")
            insufficient_count += 1
        elif bottom_angle < depth_min:
            rep_flags.append("excessive_knee_flexion")
            excessive_count += 1

        per_rep_results.append({
            "rep_number": i,
            "bottom_frame": b,
            "detected_front_leg": working_leg,
            "detected_working_leg": working_leg,
            "depth_leg_source": "flexion_only",
            "knee_angle": bottom_angle,
            "in_range": in_range,
            "flags": rep_flags or None,
            "left_knee_at_bottom": (
                round(float(left_at_bottom), 1) if left_at_bottom is not None else None
            ),
            "right_knee_at_bottom": (
                round(float(right_at_bottom), 1) if right_at_bottom is not None else None
            ),
        })

        # Informational lateral step at bottom
        la = _value_at(left_ankle_x, b)
        ra = _value_at(right_ankle_x, b)
        hx = _value_at(hip_center_x, b)
        height = None
        if person_heights is not None:
            height = _value_at(person_heights, b)
        step_ratio = None
        if working_leg == "left" and la is not None and hx is not None and height:
            step_ratio = round(abs(float(la) - float(hx)) / float(height), 3)
        elif working_leg == "right" and ra is not None and hx is not None and height:
            step_ratio = round(abs(float(ra) - float(hx)) / float(height), 3)
        if step_ratio is not None:
            step_ratios.append(step_ratio)
        per_rep_lateral.append({
            "rep_number": i,
            "bottom_frame": b,
            "detected_working_leg": working_leg,
            "lateral_step_ratio": step_ratio,
        })

    total_reps = len(per_rep_results)
    reps_in_range = sum(1 for r in per_rep_results if r.get("in_range") is True)

    def _video_flag(fail_count: int) -> bool:
        if total_reps <= 1:
            return fail_count >= 1
        return fail_count >= fail_rep_threshold

    flags = {
        "insufficient_depth": _video_flag(insufficient_count),
        "excessive_knee_flexion": _video_flag(excessive_count),
    }

    metrics: dict[str, Any] = {
        "total_reps": total_reps,
        "reps_in_range": reps_in_range,
        "knee_depth_in_range": reps_in_range == total_reps and total_reps > 0,
        "knee_depth_target_min": depth_min,
        "knee_depth_target_max": depth_max,
        "insufficient_depth_reps": insufficient_count,
        "excessive_knee_flexion_reps": excessive_count,
        "depth_band_source": "placeholder_uiprmd_side_lunge",
    }
    if step_ratios:
        metrics["mean_lateral_step_ratio"] = round(float(np.mean(step_ratios)), 3)
        metrics["max_lateral_step_ratio"] = round(max(step_ratios), 3)

    return {
        "flags": flags,
        "metrics": metrics,
        "per_rep_results": per_rep_results,
        "per_rep_lateral_step": per_rep_lateral,
    }


def build_rep_trajectories(
    reps: list[dict],
    hip_center_x: list[float | None],
    left_ankle_x: list[float | None],
    right_ankle_x: list[float | None],
    person_heights: list[float | None],
    facing_sign: int = 1,
    side_hint: str = "right",
) -> list[dict[str, Any]]:
    """Attach hip/ankle trajectory samples and working/stepping legs to each rep."""
    trajectories = []
    for rep in reps:
        s, b, e = rep["start_frame"], rep["bottom_frame"], rep["end_frame"]
        start_hip = _value_at(hip_center_x, s)
        bottom_hip = _value_at(hip_center_x, b)
        end_hip = _value_at(hip_center_x, e)
        la_s = _value_at(left_ankle_x, s)
        ra_s = _value_at(right_ankle_x, s)
        la_b = _value_at(left_ankle_x, b)
        ra_b = _value_at(right_ankle_x, b)
        height = _value_at(person_heights, b) or _value_at(person_heights, s)

        working_leg = side_hint
        stepping_leg = side_hint
        step_direction = "ambiguous"
        auto_detected = False
        if None not in (la_s, ra_s, la_b, ra_b):
            working_leg, stepping_leg, step_direction, auto_detected, _ = detect_working_leg(
                la_s, ra_s, la_b, ra_b,
                facing_sign=facing_sign,
                side_hint=side_hint,
                body_scale=height,
            )

        # Trajectory for variant classification uses the stepping ankle
        if stepping_leg == "left":
            start_ankle, bottom_ankle = la_s, la_b
            end_ankle = _value_at(left_ankle_x, e)
        else:
            start_ankle, bottom_ankle = ra_s, ra_b
            end_ankle = _value_at(right_ankle_x, e)

        leg_length = None
        if start_hip is not None and start_ankle is not None and height:
            leg_length = abs(start_ankle - start_hip) + 0.25 * height

        trajectories.append({
            **rep,
            "start_hip_x": start_hip,
            "bottom_hip_x": bottom_hip,
            "end_hip_x": end_hip,
            "start_ankle_x": start_ankle,
            "bottom_ankle_x": bottom_ankle,
            "end_ankle_x": end_ankle,
            "person_height": height,
            "leg_length": leg_length,
            "working_leg": working_leg,
            "stepping_leg": stepping_leg,
            "step_direction": step_direction,
            "auto_detected": auto_detected,
            "facing_sign": facing_sign,
        })
    return trajectories


def _classify_single_rep(
    traj: dict,
    net_displacement_ratio: float,
) -> tuple[str, str, dict]:
    """
    Classify one rep. Returns (variant, confidence, details).
    confidence is 'high' or 'low'.

    Step direction is projected onto the body-facing axis so alternating left/right
    reverse lunges all label as reverse_lunge (leg identity is not a variant).
    """
    leg = traj.get("leg_length") or 1.0
    height = traj.get("person_height") or leg
    facing_sign = traj.get("facing_sign") or 1

    start_hip = traj.get("start_hip_x")
    bottom_hip = traj.get("bottom_hip_x")
    end_hip = traj.get("end_hip_x")
    start_ankle = traj.get("start_ankle_x")
    bottom_ankle = traj.get("bottom_ankle_x")
    step_direction = traj.get("step_direction")

    if None in (start_hip, bottom_hip, end_hip, start_ankle, bottom_ankle):
        return "unknown", "low", {"reason": "missing trajectory data"}

    returned = abs(end_hip - start_hip) < RETURN_TO_START_TOLERANCE * leg

    # Absolute stepping-ankle travel along facing axis (primary signal)
    ankle_travel = bottom_ankle - start_ankle
    forward_travel_ratio = (ankle_travel * facing_sign) / leg

    # Relative ankle–hip shift (secondary; sensitive to hip drift)
    ankle_hip_at_bottom = bottom_ankle - bottom_hip
    ankle_hip_at_start = start_ankle - start_hip
    foot_shift = ankle_hip_at_bottom - ankle_hip_at_start
    foot_shift_forward_ratio = (foot_shift * facing_sign) / leg

    details = {
        "returned_to_start": returned,
        "forward_travel_ratio": round(forward_travel_ratio, 3),
        "foot_shift_forward_ratio": round(foot_shift_forward_ratio, 3),
        "hip_drift": round(end_hip - start_hip, 1),
        "stepping_leg": traj.get("stepping_leg"),
        "working_leg": traj.get("working_leg"),
        "step_direction": step_direction,
    }

    # Walking lunge: whole-body travel + reps don't reset hip position
    if net_displacement_ratio >= WALKING_NET_DISPLACEMENT_RATIO and not returned:
        return "walking_lunge", "high", details

    # Prefer explicit step_direction from working-leg detection when confident.
    # Alternating legs share the same forward/backward pattern; do not require a
    # perfect hip reset when the step direction itself is unambiguous.
    if step_direction == "backward":
        return "reverse_lunge", ("high" if returned else "low"), details
    if step_direction == "forward":
        # Large net travel without return → walking, already handled above
        return "forward_lunge", ("high" if returned else "low"), details

    if abs(forward_travel_ratio) < STATIC_STEP_RATIO and returned:
        return "static_lunge", "low", details

    if forward_travel_ratio >= FORWARD_STEP_RATIO and returned:
        return "forward_lunge", "high", details

    if forward_travel_ratio <= REVERSE_STEP_RATIO and returned:
        return "reverse_lunge", "high", details

    # Weak signals — don't force a label
    if forward_travel_ratio > 0 and returned:
        return "forward_lunge", "low", {**details, "reason": "weak forward signal"}
    if forward_travel_ratio < 0 and returned:
        return "reverse_lunge", "low", {**details, "reason": "weak reverse signal"}

    return "unknown", "low", {**details, "reason": "variant unclear"}


def classify_lunge_video(
    reps: list[dict],
    hip_center_x: list[float | None],
    left_ankle_x: list[float | None],
    right_ankle_x: list[float | None],
    person_heights: list[float | None],
    facing_sign: int = 1,
    side_hint: str = "right",
) -> dict[str, Any]:
    """
    Per-rep and overall lunge variant classification from trajectory heuristics.

    Uses both ankles so alternating-leg reverse/forward sets agree on variant
    (forward vs reverse vs walking), rather than disagreeing because only one
    fixed --side ankle was tracked.

    Limitations: 2D side-view pixels only; camera pan and partial reps can
    mislead the classifier. Check variant_confidence before trusting labels.
    """
    if not reps:
        return {
            "video_variant": "unknown",
            "variant_confidence": "low",
            "variant_note": "No reps detected — cannot classify lunge variant.",
            "per_rep_variants": [],
            "anomaly_reps": [],
            "net_hip_displacement_ratio": None,
        }

    trajectories = build_rep_trajectories(
        reps, hip_center_x, left_ankle_x, right_ankle_x, person_heights,
        facing_sign=facing_sign, side_hint=side_hint,
    )

    valid_hips = [x for x in hip_center_x if x is not None]
    valid_heights = [h for h in person_heights if h is not None]
    avg_height = float(np.mean(valid_heights)) if valid_heights else 1.0

    first_start = trajectories[0].get("start_hip_x")
    last_end = trajectories[-1].get("end_hip_x")
    if first_start is not None and last_end is not None and avg_height > 0:
        net_displacement_ratio = abs(last_end - first_start) / avg_height
    else:
        net_displacement_ratio = 0.0

    per_rep = []
    variant_votes: dict[str, int] = {}
    high_conf_votes: dict[str, int] = {}

    for i, traj in enumerate(trajectories):
        variant, conf, details = _classify_single_rep(traj, net_displacement_ratio)
        per_rep.append({
            "rep_index": i + 1,
            "start_frame": traj["start_frame"],
            "bottom_frame": traj["bottom_frame"],
            "end_frame": traj["end_frame"],
            "variant": variant,
            "confidence": conf,
            "working_leg": traj.get("working_leg"),
            "stepping_leg": traj.get("stepping_leg"),
            "step_direction": traj.get("step_direction"),
            "details": details,
        })
        variant_votes[variant] = variant_votes.get(variant, 0) + 1
        if conf == "high":
            high_conf_votes[variant] = high_conf_votes.get(variant, 0) + 1

    n_reps = len(per_rep)
    overall = "unknown"
    overall_conf = "low"
    note = ""

    # Pick majority variant among non-unknown labels
    classified = {k: v for k, v in variant_votes.items() if k != "unknown"}
    if classified:
        overall = max(classified, key=classified.get)
        majority = classified[overall] / n_reps
        if majority >= MAJORITY_FRACTION and high_conf_votes.get(overall, 0) >= max(1, n_reps // 2):
            overall_conf = "high"
        else:
            overall_conf = "low"
            if majority < MAJORITY_FRACTION:
                note = "Reps disagree on variant — classification uncertain."
                overall = "unknown"
            else:
                note = note or "Weak trajectory signals — classification uncertain."
    else:
        note = "variant unclear — trajectory did not match forward, reverse, walking, or static patterns."

    # Alternating working legs is expected and not an anomaly if step_direction agrees
    step_dirs = {r.get("step_direction") for r in per_rep if r.get("step_direction")}
    anomaly_reps = [
        r["rep_index"] for r in per_rep
        if r["variant"] != overall and r["variant"] != "unknown"
    ]

    return {
        "video_variant": overall,
        "variant_confidence": overall_conf,
        "variant_note": note or None,
        "per_rep_variants": per_rep,
        "anomaly_reps": anomaly_reps,
        "net_hip_displacement_ratio": round(net_displacement_ratio, 3),
        "facing_sign": facing_sign,
        "step_directions": sorted(step_dirs),
        "classification_method": "heuristic_2d_trajectory",
        "limitations": (
            "Rule-based 2D trajectory classifier — not ML. Sensitive to camera movement, "
            "filming angle, and partial reps. Alternating legs are supported when both "
            "ankles are tracked; variant is forward/reverse/walking/static, not which leg."
        ),
    }
