"""
Exercise form analysis from video using MediaPipe Pose.

Supports multiple exercises via exercise_config.EXERCISES. The frame-processing
loop and angle math are shared; per-exercise checks and thresholds vary.

Run:
    python3 pose_analysis.py --input path/to/video.mp4 --output_dir output/ \\
        --view side --exercise squat
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np

from exercise_config import (
    CHECK_LABELS,
    SUPPORTED_EXERCISE_NAMES,
    ExerciseDefinition,
    checks_for_view,
    get_exercise,
    is_hold_exercise,
    resolve_lunge_depth_band,
)
from custom_check_evaluator import evaluate_check_sequence, evaluate_sample
from movement_analysis import (
    classify_lunge_video,
    evaluate_lunge_depth_per_rep,
    evaluate_side_lunge_depth_per_rep,
    infer_facing_sign,
    segment_arm_vw_cycles,
    segment_reps,
)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def _find_ffmpeg() -> str | None:
    """Locate ffmpeg even when Homebrew is not on PATH (common for GUI-launched apps)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _reencode_h264(src_path: str, dest_path: str | None = None) -> str:
    """
    Re-encode a video to H.264 (yuv420p) for HTML5 <video> playback.

    OpenCV's mp4v (MPEG-4 Part 2) writes files browsers often cannot decode.
    Returns the path to the playable file. If ffmpeg is unavailable, leaves
    the source as-is and returns src_path.
    """
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return src_path

    out_path = dest_path or src_path
    # Write to a temp file first so we can safely replace in-place
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(src_path) or ".")
    os.close(fd)
    try:
        cmd = [
            ffmpeg, "-y", "-i", src_path,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            tmp_path,
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False,
        )
        if result.returncode != 0 or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return src_path
        os.replace(tmp_path, out_path)
        return out_path
    except OSError:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return src_path


def calculate_angle(a, b, c):
    """Angle at point b, formed by points a-b-c, in degrees (0-180)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return math.degrees(math.acos(cosine_angle))


def calculate_torso_lean_angle(hip, shoulder):
    """
    Forward lean of the torso relative to vertical, in degrees.

    Convention (image coords, y increases downward):
      - 0°  = torso upright (hip→shoulder aligns with straight-up vector (0, -1))
      - larger = more forward lean
      - independent of knee position (unlike shoulder-hip-knee hip angle)

    Uses the unsigned angle between the torso vector and vertical so left/right
    facing both yield a non-negative lean magnitude.
    """
    hip = np.asarray(hip, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)
    torso = shoulder - hip
    torso_norm = np.linalg.norm(torso) + 1e-9
    torso_u = torso / torso_norm
    vertical_up = np.array([0.0, -1.0])
    cos = float(np.clip(np.dot(torso_u, vertical_up), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def calculate_thigh_raise_angle(hip, knee):
    """
    Thigh raise from hanging-down (standing) toward horizontal, in degrees.

    Image coords (y down): 0° = thigh along downward vertical; ~90° ≈ horizontal.
    Used for standing ASLR rep segmentation (knee stays nearly straight).
    """
    hip = np.asarray(hip, dtype=float)
    knee = np.asarray(knee, dtype=float)
    thigh = knee - hip
    thigh_u = thigh / (np.linalg.norm(thigh) + 1e-9)
    vertical_down = np.array([0.0, 1.0])
    cos = float(np.clip(np.dot(thigh_u, vertical_down), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def calculate_arm_abduction_angle(shoulder, elbow, mid_hip, mid_shoulder):
    """
    Upper-arm abduction relative to the torso-down axis, in degrees.

    0° ≈ arm hanging parallel to torso; ~90° ≈ horizontal; larger toward overhead.
    Uses torso axis (mid_hip→mid_shoulder inverted) so the measurement is not
    contaminated by a raw three-point joint angle involving unrelated landmarks.
    Image coords (y down).
    """
    shoulder = np.asarray(shoulder, dtype=float)
    elbow = np.asarray(elbow, dtype=float)
    mid_hip = np.asarray(mid_hip, dtype=float)
    mid_shoulder = np.asarray(mid_shoulder, dtype=float)
    torso_down = mid_hip - mid_shoulder
    arm = elbow - shoulder
    tu = torso_down / (np.linalg.norm(torso_down) + 1e-9)
    au = arm / (np.linalg.norm(arm) + 1e-9)
    cos = float(np.clip(np.dot(tu, au), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def wrist_height_normalized(hand, shoulder, hip) -> float:
    """
    Hand height above the hip, normalized by torso length (shoulder–hip).

    Image coords (y increases downward): higher hand → larger positive value.
    Same convention as REHAB24-6 Ex2 ``wrist_h_at_w``.
    """
    hand = np.asarray(hand, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)
    hip = np.asarray(hip, dtype=float)
    torso = float(np.linalg.norm(shoulder - hip)) + 1e-9
    return float((hip[1] - hand[1]) / torso)


def bilateral_elbow_asymmetry_deg(left_elbow_angle, right_elbow_angle) -> float:
    """Absolute L/R elbow angle difference (deg) — Arm VW W-phase primitive."""
    return abs(float(left_elbow_angle) - float(right_elbow_angle))


def calculate_arm_extension_angle(
    shoulder, elbow, mid_hip, mid_shoulder, facing_sign: int = 1
):
    """
    Upper-arm extension behind the torso relative to the torso-down axis.

    Same vertical-reference geometry as abduction, but only counts when the
    elbow is posterior to the shoulder along the facing axis (side view).
    Returns 0° when the arm is forward / hanging (not in extension).
    Image coords (y down); facing_sign +1 = facing screen-right.
    """
    shoulder = np.asarray(shoulder, dtype=float)
    elbow = np.asarray(elbow, dtype=float)
    arm_dx = float(elbow[0] - shoulder[0])
    # Posterior = arm points opposite the facing direction on image x
    if arm_dx * float(facing_sign) >= 0:
        return 0.0
    return calculate_arm_abduction_angle(shoulder, elbow, mid_hip, mid_shoulder)


def get_xy(landmark, frame_w, frame_h):
    return [landmark.x * frame_w, landmark.y * frame_h]


def _knee_inward_deviation_px(hip, knee, ankle, mid_x):
    """
    Signed medial deviation of the knee from the hip–ankle line (pixels).

    Positive = knee is closer to the body midline than the hip–ankle line
    (inward / valgus). Negative = knee is lateral of that line (outward / varus).

    Uses the midline between the hips so the sign is correct whether the
    person faces the camera (anatomical right on image-left) or faces away.
    """
    line_x_at_knee_y = hip[0] + (ankle[0] - hip[0]) * (
        (knee[1] - hip[1]) / ((ankle[1] - hip[1]) + 1e-6)
    )
    # +raw => knee is to the right of the hip–ankle line in image coords
    raw = knee[0] - line_x_at_knee_y
    to_mid = mid_x - hip[0]
    if abs(to_mid) < 1e-6:
        return 0.0
    return raw * (1.0 if to_mid > 0 else -1.0)


# Near lockout, a wide foot stance tilts the hip–ankle reference so small
# landmark noise looks like mild "inward". Valgus is only meaningful when flexed.
_VALGUS_FLEXION_GATE_DEG = 150.0

# Push-up elbow depth: MediaPipe can collapse S–E–W to ~0° when the camera
# drifts rear-facing (submission #39 reps 4–6). Reject before pass/fail scoring.
_ELBOW_ANATOMICAL_FLOOR_DEFAULT = 25.0
_ELBOW_MIN_VISIBILITY_DEFAULT = 0.5


def _landmark_visibility(landmark) -> float:
    """MediaPipe Pose landmark visibility in [0, 1]; 0 if missing."""
    if landmark is None:
        return 0.0
    try:
        return float(getattr(landmark, "visibility", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _elbow_angle_raw_and_scored(
    shoulder_lm,
    elbow_lm,
    wrist_lm,
    frame_w: int,
    frame_h: int,
    anatomical_floor: float,
    min_visibility: float,
) -> tuple[float | None, float | None, str | None]:
    """
    One arm's shoulder–elbow–wrist angle.

    Returns (raw_angle, scored_angle, skip_reason).
    scored_angle is None when visibility is too low or angle is below the
    anatomical floor (landmark collapse) — skip for pass/fail, same spirit as
    custom-check missing_landmark skips.
    """
    shoulder = get_xy(shoulder_lm, frame_w, frame_h)
    elbow = get_xy(elbow_lm, frame_w, frame_h)
    wrist = get_xy(wrist_lm, frame_w, frame_h)
    raw = float(calculate_angle(shoulder, elbow, wrist))
    vis = min(
        _landmark_visibility(shoulder_lm),
        _landmark_visibility(elbow_lm),
        _landmark_visibility(wrist_lm),
    )
    if vis < min_visibility:
        return raw, None, "low_visibility"
    if raw < anatomical_floor:
        return raw, None, "anatomical_floor"
    return raw, raw, None


def _bilateral_elbow_raw_and_scored(
    left_shoulder_lm,
    left_elbow_lm,
    left_wrist_lm,
    right_shoulder_lm,
    right_elbow_lm,
    right_wrist_lm,
    frame_w: int,
    frame_h: int,
    anatomical_floor: float,
    min_visibility: float,
) -> tuple[float | None, float | None, str | None]:
    """
    Bilateral elbow angles for push-up rep signal + depth scoring.

    Returns (raw_min, scored_min, skip_reason_if_unscored).
    raw drives trough segmentation even when collapsed.
    scored is None when both arms fail the validity gate.
    """
    left_raw, left_scored, left_skip = _elbow_angle_raw_and_scored(
        left_shoulder_lm, left_elbow_lm, left_wrist_lm,
        frame_w, frame_h, anatomical_floor, min_visibility,
    )
    right_raw, right_scored, right_skip = _elbow_angle_raw_and_scored(
        right_shoulder_lm, right_elbow_lm, right_wrist_lm,
        frame_w, frame_h, anatomical_floor, min_visibility,
    )
    raws = [a for a in (left_raw, right_raw) if a is not None]
    scored = [a for a in (left_scored, right_scored) if a is not None]
    skip = None
    if not scored:
        reasons = {r for r in (left_skip, right_skip) if r}
        if reasons == {"anatomical_floor"}:
            skip = "anatomical_floor"
        elif reasons == {"low_visibility"}:
            skip = "low_visibility"
        elif reasons:
            skip = "missing_or_invalid_elbow"
        else:
            skip = "missing_or_invalid_elbow"
    return (
        min(raws) if raws else None,
        min(scored) if scored else None,
        skip,
    )

def _compute_valgus_bilateral(
    left_hip, left_knee, left_ankle,
    right_hip, right_knee, right_ankle,
    threshold_ratio,
    left_knee_angle=None,
    right_knee_angle=None,
):
    """
    Front-view knee valgus: true if either flexed knee caves inward past threshold.

    Each knee is measured against its own hip–ankle line; inward is toward
    the midline between both hips (not a --side-dependent image-axis flip).
    Normalized by hip width (same scale as the previous single-leg check).
    """
    mid_x = (left_hip[0] + right_hip[0]) / 2.0
    hip_width = abs(left_hip[0] - right_hip[0]) + 1e-6
    left_in = _knee_inward_deviation_px(left_hip, left_knee, left_ankle, mid_x) / hip_width
    right_in = _knee_inward_deviation_px(right_hip, right_knee, right_ankle, mid_x) / hip_width

    left_flexed = left_knee_angle is None or left_knee_angle < _VALGUS_FLEXION_GATE_DEG
    right_flexed = right_knee_angle is None or right_knee_angle < _VALGUS_FLEXION_GATE_DEG
    return (
        (left_flexed and left_in > threshold_ratio)
        or (right_flexed and right_in > threshold_ratio)
    )

def _compute_feet_width_ratio(left_ankle, right_ankle, left_hip, right_hip):
    """Ankle–ankle distance / hip–hip distance (same width-normalization idea as valgus)."""
    ankle_dist = math.dist(left_ankle, right_ankle)
    hip_width = math.dist(left_hip, right_hip) + 1e-6
    return ankle_dist / hip_width


def _compute_knee_over_toe(knee, ankle, side, threshold_ratio):
    """Side view: flag when front knee extends past front ankle toward the toes."""
    shank_len = math.dist(knee, ankle) + 1e-6
    if side == "right":
        forward_deviation = knee[0] - ankle[0]
    else:
        forward_deviation = ankle[0] - knee[0]
    return forward_deviation / shank_len > threshold_ratio


def signed_spine_deviation(shoulder, hip, ankle):
    """
    Signed hip distance from the shoulder–ankle line, normalized by torso length.

    Clinical convention (matches EC3D-calibrated thresholds):
      − = hip toward the floor side of the line (sagging / arched_back)
      + = hip toward the ceiling side of the line (piking / hunch_back)
      ~0 = hip on the line (straight plank)

    Image coords: y increases downward. Uses the planar perpendicular signed
    so floor-side displacement is negative. Scale-invariant via shoulder–hip length.
    """
    sh = np.asarray(shoulder, dtype=float)
    hp = np.asarray(hip, dtype=float)
    an = np.asarray(ankle, dtype=float)
    axis = an - sh
    al2 = float(np.dot(axis, axis)) + 1e-12
    t = float(np.clip(np.dot(hp - sh, axis) / al2, 0.0, 1.0))
    on_line = sh + t * axis
    # 2D normal pointing toward +y (floor); clinical sign flips so floor = negative
    normal = np.array([-axis[1], axis[0]], dtype=float)
    nlen = float(np.linalg.norm(normal)) + 1e-12
    if normal[1] < 0:
        normal = -normal
    torso = float(np.linalg.norm(hp - sh)) + 1e-9
    floor_side = float(np.dot(hp - on_line, normal / nlen)) / torso
    return -floor_side


def _evaluate_hold_spine_alignment(
    spine_devs: list[float],
    thresholds: dict,
) -> dict:
    """
    Hold-level spine check from per-frame signed deviations.

    Uses the **median** across detected frames as the primary measurement:
    a plank should be fairly steady, and the median ignores brief get-in /
    get-out transitions better than the mean. Rolling-window status is still
    useful on the overlay (per-frame), but a single median answers "overall,
    were they arched / hunched / aligned?"

    Also reports % of frames inside the correct band — more meaningful for a
    static hold than a binary pass/fail alone (form can drift mid-hold).
    """
    arched_max = float(thresholds["spine_dev_arched_max"])
    hunch_min = float(thresholds["spine_dev_hunch_min"])
    if not spine_devs:
        return {
            "flags": {"arched_back": False, "hunch_back": False},
            "metrics": {
                "spine_dev_median": None,
                "spine_dev_mean": None,
                "pct_hold_correct": None,
                "pct_hold_arched": None,
                "pct_hold_hunched": None,
                "spine_dev_arched_max": arched_max,
                "spine_dev_hunch_min": hunch_min,
                "hold_frames": 0,
            },
        }

    arr = np.asarray(
        [float(v) for v in spine_devs if v is not None and np.isfinite(v)],
        dtype=float,
    )
    if arr.size == 0:
        return {
            "flags": {"arched_back": False, "hunch_back": False},
            "metrics": {
                "spine_dev_median": None,
                "spine_dev_mean": None,
                "pct_hold_correct": None,
                "pct_hold_arched": None,
                "pct_hold_hunched": None,
                "spine_dev_arched_max": arched_max,
                "spine_dev_hunch_min": hunch_min,
                "hold_frames": 0,
            },
        }

    med = float(np.median(arr))
    mean = float(np.mean(arr))
    n = len(arr)
    n_correct = int(np.sum((arr >= arched_max) & (arr <= hunch_min)))
    n_arched = int(np.sum(arr < arched_max))
    n_hunch = int(np.sum(arr > hunch_min))

    return {
        "flags": {
            "arched_back": med < arched_max,
            "hunch_back": med > hunch_min,
        },
        "metrics": {
            "spine_dev_median": round(med, 4),
            "spine_dev_mean": round(mean, 4),
            "pct_hold_correct": round(100.0 * n_correct / n, 1),
            "pct_hold_arched": round(100.0 * n_arched / n, 1),
            "pct_hold_hunched": round(100.0 * n_hunch / n, 1),
            "spine_dev_arched_max": arched_max,
            "spine_dev_hunch_min": hunch_min,
            "hold_frames": n,
            "hold_summary": "median",
        },
    }


def _facing_to_side_convention(facing_sign: int) -> str:
    """Map facing (+x/-x) onto the existing knee-over-toe side convention."""
    return "right" if facing_sign >= 0 else "left"


def _evaluate_lunge_side_checks_per_rep(
    reps: list[dict],
    per_rep_depth: list[dict],
    left_landmarks: dict[str, list],
    right_landmarks: dict[str, list],
    facing_sign: int,
    thresholds: dict,
) -> dict:
    """
    Re-evaluate torso lean and knee-over-toe using each rep's working leg.

    Frame-loop checks use a fixed --side; for alternating lunges that often
    tracks the stepping (rear) leg. This post-pass uses the detected working
    (front) leg for frames within each rep window.
    """
    side_conv = _facing_to_side_convention(facing_sign)
    kot_ratio = thresholds["knee_over_toe_ratio"]
    lean_thresh = thresholds["torso_lean_threshold"]

    working_by_rep = {
        r["rep_number"]: r.get("detected_working_leg") or r.get("detected_front_leg")
        for r in per_rep_depth
    }

    torso_frames = 0
    kot_frames = 0
    per_rep_side = []
    torso_leans_working = []
    legacy_hip_angles = []

    for i, rep in enumerate(reps, start=1):
        leg = working_by_rep.get(i)
        if leg not in ("left", "right"):
            continue
        lm = left_landmarks if leg == "left" else right_landmarks
        s, b, e = rep["start_frame"], rep["bottom_frame"], rep["end_frame"]

        rep_lean = 0
        rep_kot = 0
        bottom_lean = None
        bottom_legacy = None
        bottom_kot = None

        for f in range(s, e + 1):
            hip = _value_at_xy(lm["hip"], f)
            knee = _value_at_xy(lm["knee"], f)
            ankle = _value_at_xy(lm["ankle"], f)
            shoulder = _value_at_xy(lm["shoulder"], f)
            if None in (hip, knee, ankle, shoulder):
                continue
            lean_angle = calculate_torso_lean_angle(hip, shoulder)
            legacy_hip = calculate_angle(shoulder, hip, knee)
            torso_leans_working.append(lean_angle)
            legacy_hip_angles.append(legacy_hip)
            lean = lean_angle > lean_thresh
            kot = _compute_knee_over_toe(knee, ankle, side_conv, kot_ratio)
            if lean:
                rep_lean += 1
                torso_frames += 1
            if kot:
                rep_kot += 1
                kot_frames += 1
            if f == b:
                bottom_lean = round(lean_angle, 1)
                bottom_legacy = round(legacy_hip, 1)
                bottom_kot = kot

        per_rep_side.append({
            "rep_number": i,
            "bottom_frame": b,
            "working_leg": leg,
            "torso_lean_at_bottom": bottom_lean,
            "legacy_hip_angle_at_bottom": bottom_legacy,
            "torso_lean_flag_at_bottom": (
                bottom_lean > lean_thresh if bottom_lean is not None else None
            ),
            "knee_over_toe_at_bottom": bottom_kot,
            "torso_lean_frames": rep_lean,
            "knee_over_toe_frames": rep_kot,
        })

    max_lean = round(max(torso_leans_working), 1) if torso_leans_working else None
    return {
        "flags": {
            "excessive_torso_lean": torso_frames > 0,
            "knee_over_toe": kot_frames > 0,
        },
        "metrics": {
            "torso_lean_frames": torso_frames,
            "knee_over_toe_frames": kot_frames,
            "max_torso_lean_angle": max_lean,
            "min_legacy_hip_angle": (
                round(min(legacy_hip_angles), 1) if legacy_hip_angles else None
            ),
            "torso_lean_threshold": lean_thresh,
            "side_checks_leg_source": "working_leg_per_rep",
        },
        "per_rep_side_checks": per_rep_side,
    }


def _value_at_xy(series: list, idx: int):
    if idx < 0 or idx >= len(series):
        return None
    return series[idx]


def _evaluate_side_lunge_valgus_at_bottoms(
    reps: list[dict],
    per_rep_depth: list[dict],
    left_lm: dict,
    right_lm: dict,
    left_knee_angles: list[float],
    right_knee_angles: list[float],
    valgus_threshold: float,
) -> dict:
    """
    Secondary side-lunge check: working-leg knee valgus only at each rep bottom.

    Uses the same hip–ankle inward geometry as frame-level bilateral valgus, but
    only on the more-flexed (working) knee and only when that knee is flexed
    past the shared lockout gate (not nearly straight).
    """
    by_rep = {r["rep_number"]: r for r in per_rep_depth}
    per_rep_valgus = []
    fail_count = 0
    evaluated = 0

    for i, rep in enumerate(reps, start=1):
        b = rep["bottom_frame"]
        depth_row = by_rep.get(i, {})
        working = depth_row.get("detected_working_leg")
        left_ang = (
            left_knee_angles[b]
            if 0 <= b < len(left_knee_angles) and left_knee_angles[b] is not None
            else None
        )
        right_ang = (
            right_knee_angles[b]
            if 0 <= b < len(right_knee_angles) and right_knee_angles[b] is not None
            else None
        )

        entry = {
            "rep_number": i,
            "bottom_frame": b,
            "detected_working_leg": working,
            "working_knee_angle": depth_row.get("knee_angle"),
            "valgus_evaluated": False,
            "valgus_flag": False,
            "working_inward_ratio": None,
        }

        if working not in ("left", "right"):
            per_rep_valgus.append(entry)
            continue

        working_ang = left_ang if working == "left" else right_ang
        # Skip near-lockout — same gate as frame-level bilateral valgus
        if working_ang is None or working_ang >= _VALGUS_FLEXION_GATE_DEG:
            per_rep_valgus.append(entry)
            continue

        try:
            lh = left_lm["hip"][b]
            lk = left_lm["knee"][b]
            la = left_lm["ankle"][b]
            rh = right_lm["hip"][b]
            rk = right_lm["knee"][b]
            ra = right_lm["ankle"][b]
        except (IndexError, KeyError, TypeError):
            per_rep_valgus.append(entry)
            continue

        if None in (lh, lk, la, rh, rk, ra):
            per_rep_valgus.append(entry)
            continue

        mid_x = (lh[0] + rh[0]) / 2.0
        hip_width = abs(lh[0] - rh[0]) + 1e-6
        if working == "left":
            inward = _knee_inward_deviation_px(lh, lk, la, mid_x) / hip_width
        else:
            inward = _knee_inward_deviation_px(rh, rk, ra, mid_x) / hip_width

        flagged = inward > valgus_threshold
        evaluated += 1
        if flagged:
            fail_count += 1
        entry.update({
            "valgus_evaluated": True,
            "valgus_flag": flagged,
            "working_inward_ratio": round(float(inward), 4),
        })
        per_rep_valgus.append(entry)

    return {
        "flags": {
            # Video-level: any evaluated bottom with valgus fails the set
            "knee_valgus": fail_count > 0,
        },
        "metrics": {
            "valgus_reps_flagged": fail_count,
            "valgus_reps_evaluated": evaluated,
            "valgus_threshold_px_ratio": valgus_threshold,
            "valgus_eval_source": "working_leg_at_bottom",
        },
        "per_rep_valgus": per_rep_valgus,
    }


def _evaluate_frame_flags(
    exercise,
    view,
    side,
    knee_angle,
    torso_lean_angle,
    landmarks_xy,
    thresholds,
    bilateral_xy=None,
    left_knee_angle=None,
    right_knee_angle=None,
    spine_dev=None,
):
    """Run active per-frame checks for this exercise/view. Returns dict of bool flags."""
    hip, knee, ankle, shoulder, opp_hip = landmarks_xy
    active = set(checks_for_view(exercise, view))
    flags = {}

    if "knee_valgus" in active:
        # Side lunge: valgus is scored only at rep bottoms (post-segmentation),
        # not every frame — continuous frontal tilt of a straight stance leg
        # is not meaningful here.
        if exercise.name == "side_lunge":
            pass
        elif bilateral_xy is None:
            flags["knee_valgus"] = False
        else:
            (
                left_hip, left_knee, left_ankle,
                right_hip, right_knee, right_ankle,
            ) = bilateral_xy
            flags["knee_valgus"] = _compute_valgus_bilateral(
                left_hip, left_knee, left_ankle,
                right_hip, right_knee, right_ankle,
                thresholds["valgus_threshold_px_ratio"],
                left_knee_angle=left_knee_angle,
                right_knee_angle=right_knee_angle,
            )

    # New convention: flag when lean FROM VERTICAL exceeds threshold (larger = worse)
    if "back_lean" in active:
        flags["back_lean"] = torso_lean_angle > thresholds["back_lean_threshold"]

    if "torso_lean" in active:
        flags["torso_lean"] = torso_lean_angle > thresholds["torso_lean_threshold"]

    if "knee_over_toe" in active:
        flags["knee_over_toe"] = _compute_knee_over_toe(
            knee, ankle, side, thresholds["knee_over_toe_ratio"]
        )

    if "spine_alignment" in active and spine_dev is not None:
        # Per-frame overlay flags; video-level uses median (see hold eval)
        flags["arched_back"] = spine_dev < thresholds["spine_dev_arched_max"]
        flags["hunch_back"] = spine_dev > thresholds["spine_dev_hunch_min"]

    if "body_line" in active and spine_dev is not None:
        # Push-up: abs deviation vs REHAB24-6–informed placeholder (not plank band)
        abs_max = float(thresholds["body_line_abs_max"])
        flags["body_line_break"] = abs(spine_dev) > abs_max

    # Stance width is informational only — never a pass/fail flag.
    # Elbow depth is scored at rep bottoms in _evaluate_pushup_per_rep (not here:
    # straight-arm lockout would look "shallow" on every frame).

    return flags


def _evaluate_pushup_per_rep(
    reps: list[dict],
    scored_elbow: list,
    spine_devs: list,
    thresholds: dict,
    skip_reasons: list | None = None,
) -> dict:
    """
    Push-up form at each rep bottom (elbow trough).

    Body-line: pass/fail when |signed hip deviation| exceeds body_line_abs_max.
    Elbow depth: pass/fail vs elbow_depth_ref_max when the sample is valid;
    samples with low landmark visibility or anatomically impossible angles are
    skipped (neither pass nor fail) — same convention as missing_landmark skips.
    """
    abs_max = float(thresholds["body_line_abs_max"])
    elbow_ref = float(thresholds["elbow_depth_ref_max"])
    floor = float(
        thresholds.get("elbow_anatomical_floor_deg", _ELBOW_ANATOMICAL_FLOOR_DEFAULT)
    )
    per_rep = []
    for i, rep in enumerate(reps):
        bf = int(rep.get("bottom_frame", 0))
        elbow = None
        if scored_elbow and 0 <= bf < len(scored_elbow):
            val = scored_elbow[bf]
            if val is not None:
                try:
                    elbow = round(float(val), 1)
                except (TypeError, ValueError):
                    elbow = None

        frame_skip = None
        if skip_reasons and 0 <= bf < len(skip_reasons):
            frame_skip = skip_reasons[bf]

        spine = None
        if spine_devs and 0 <= bf < len(spine_devs) and spine_devs[bf] is not None:
            try:
                spine = float(spine_devs[bf])
            except (TypeError, ValueError):
                spine = None

        abs_dev = abs(spine) if spine is not None else None
        line_ok = abs_dev is not None and abs_dev <= abs_max
        fault = None
        if spine is not None and abs_dev is not None and abs_dev > abs_max:
            fault = "pike" if spine > 0 else "sag"

        # Validity gate on the already-gated scored series; belt-and-suspenders
        # floor check if a raw collapse slipped through.
        if elbow is None:
            depth_status = "skipped"
            depth_ok = None
            skip_reason = frame_skip or "missing_or_invalid_elbow"
        elif elbow < floor:
            depth_status = "skipped"
            depth_ok = None
            skip_reason = "anatomical_floor"
            elbow = round(elbow, 1)
        elif elbow > elbow_ref:
            depth_status = "fail"
            depth_ok = False
            skip_reason = None
        else:
            depth_status = "pass"
            depth_ok = True
            skip_reason = None

        per_rep.append({
            "rep_number": i + 1,
            "bottom_frame": bf,
            "elbow_angle": elbow,
            "spine_dev": round(spine, 4) if spine is not None else None,
            "spine_abs": round(abs_dev, 4) if abs_dev is not None else None,
            "body_line_ok": line_ok,
            "body_line_fault": fault,
            "elbow_depth_ok": depth_ok,
            "elbow_depth_status": depth_status,
            "elbow_depth_skip_reason": skip_reason,
            # Back-compat alias for older result formatters
            "elbow_depth_cue_ok": depth_ok is True,
        })

    n = len(per_rep)
    n_line_ok = sum(1 for r in per_rep if r["body_line_ok"])
    scored_depth = [r for r in per_rep if r["elbow_depth_status"] != "skipped"]
    n_depth_ok = sum(1 for r in scored_depth if r["elbow_depth_ok"])
    n_depth_skip = n - len(scored_depth)
    elbows = [
        r["elbow_angle"]
        for r in scored_depth
        if r["elbow_angle"] is not None
    ]
    abs_vals = [r["spine_abs"] for r in per_rep if r["spine_abs"] is not None]

    return {
        "flags": {
            # Fail if any evaluated rep breaks the body line (strict, primary check)
            "body_line_break": n > 0 and n_line_ok < n,
            # Secondary: only scored (non-skipped) bottoms; skip ≠ fail
            "insufficient_elbow_depth": (
                len(scored_depth) > 0 and n_depth_ok < len(scored_depth)
            ),
        },
        "metrics": {
            "body_line_abs_max": abs_max,
            "elbow_depth_ref_max": elbow_ref,
            "elbow_anatomical_floor_deg": floor,
            "reps_body_line_ok": n_line_ok,
            "total_reps": n,
            "pct_reps_body_line_ok": round(100.0 * n_line_ok / n, 1) if n else None,
            "mean_spine_abs_at_bottom": (
                round(float(np.mean(abs_vals)), 4) if abs_vals else None
            ),
            "min_elbow_angle": round(min(elbows), 1) if elbows else None,
            "reps_elbow_depth_ok": n_depth_ok,
            "reps_elbow_depth_scored": len(scored_depth),
            "reps_elbow_depth_skipped": n_depth_skip,
            # Honesty markers for UI / audits
            "body_line_threshold_source": "rehab24_6_mocap_placeholder",
            "elbow_depth_threshold_source": "rehab24_6_mocap_placeholder_moderate",
            "elbow_depth_severity": "pass_fail",
        },
        "per_rep_push_up": per_rep,
    }


def _series_at(series: list, idx: int):
    if series and 0 <= idx < len(series) and series[idx] is not None:
        try:
            return float(series[idx])
        except (TypeError, ValueError):
            return None
    return None


def _select_arm_vw_w_frame(
    start: int,
    end: int,
    elev_series: list,
    left_elbow_series: list,
    right_elbow_series: list,
    elev_min: float,
    elev_max: float,
) -> tuple:
    """
    W = frame of maximum bilateral elbow flexion (minimum mean elbow angle)
    inside the mid-elevation band [elev_min, elev_max].

    Returns (w_frame, skip_reason). Skip when no in-band candidate exists —
    do not fall back to elevation minima (hang/rest).
    """
    lo = max(0, int(start))
    hi = int(end)
    if elev_series:
        hi = min(hi, len(elev_series) - 1)
    if left_elbow_series:
        hi = min(hi, len(left_elbow_series) - 1)
    if right_elbow_series:
        hi = min(hi, len(right_elbow_series) - 1)
    if hi < lo:
        return None, "no_valid_w_frame"

    best_idx = None
    best_mean_elb = None
    for fi in range(lo, hi + 1):
        elev = _series_at(elev_series, fi)
        if elev is None or elev < elev_min or elev > elev_max:
            continue
        left_el = _series_at(left_elbow_series, fi)
        right_el = _series_at(right_elbow_series, fi)
        if left_el is None or right_el is None:
            continue
        mean_elb = 0.5 * (left_el + right_el)
        if best_mean_elb is None or mean_elb < best_mean_elb:
            best_mean_elb = mean_elb
            best_idx = fi

    if best_idx is None:
        return None, "no_valid_w_frame"
    return best_idx, None


def _evaluate_arm_vw_per_rep(
    reps: list[dict],
    left_elbow_series: list,
    right_elbow_series: list,
    wrist_h_series: list,
    elev_series: list,
    thresholds: dict,
) -> dict:
    """
    Arm VW form at elbow-flexion-guided W frames within peak-to-peak cycles.

    W is max bilateral elbow flexion inside a mid-elevation band — not the
    elevation trough (hang/rest is lower than true W when arms return to sides).

    V phase is located within the rep window for metrics only — peak elevation
    is NOT a pass/fail check (REHAB24-6 AUC≈0.59).

    Fluency/jerk is intentionally omitted (soft mocap-scale signal; do not fake
    a hard threshold — EX2_ARM_VW_ANALYSIS.md).
    """
    asym_max = float(thresholds["elbow_asym_max_deg"])
    wrist_min = float(thresholds["wrist_height_min"])
    elev_min = float(thresholds.get("w_elevation_min", 35.0))
    elev_max = float(thresholds.get("w_elevation_max", 105.0))
    per_rep = []

    for i, rep in enumerate(reps):
        start = int(rep.get("start_frame", 0))
        end = int(rep.get("end_frame", start))

        w_f, w_skip = _select_arm_vw_w_frame(
            start,
            end,
            elev_series,
            left_elbow_series,
            right_elbow_series,
            elev_min,
            elev_max,
        )

        # V peak for metrics only (within [start, end])
        v_frame = None
        v_elev = None
        if elev_series:
            lo = max(0, start)
            hi = min(len(elev_series) - 1, end)
            best_idx, best_val = None, None
            for fi in range(lo, hi + 1):
                val = _series_at(elev_series, fi)
                if val is None:
                    continue
                if best_val is None or val > best_val:
                    best_val, best_idx = val, fi
            v_frame, v_elev = best_idx, (
                round(best_val, 1) if best_val is not None else None
            )

        if w_f is None:
            per_rep.append({
                "rep_number": i + 1,
                "w_frame": None,
                "bottom_frame": None,
                "w_status": "skipped",
                "w_skip_reason": w_skip or "no_valid_w_frame",
                "v_frame": v_frame,
                "v_elevation": v_elev,
                "left_elbow_angle": None,
                "right_elbow_angle": None,
                "elbow_asym_deg": None,
                "elbow_asym_ok": None,
                "wrist_height": None,
                "wrist_height_ok": None,
                "w_elevation": None,
            })
            continue

        left_el = _series_at(left_elbow_series, w_f)
        right_el = _series_at(right_elbow_series, w_f)
        wrist_h = _series_at(wrist_h_series, w_f)
        w_elev = _series_at(elev_series, w_f)

        asym = None
        if left_el is not None and right_el is not None:
            asym = round(bilateral_elbow_asymmetry_deg(left_el, right_el), 2)

        asym_ok = asym is not None and asym <= asym_max
        wrist_ok = wrist_h is not None and wrist_h >= wrist_min

        per_rep.append({
            "rep_number": i + 1,
            "w_frame": w_f,
            "bottom_frame": w_f,
            "w_status": "ok",
            "w_skip_reason": None,
            "v_frame": v_frame,
            "v_elevation": v_elev,
            "left_elbow_angle": round(left_el, 1) if left_el is not None else None,
            "right_elbow_angle": round(right_el, 1) if right_el is not None else None,
            "elbow_asym_deg": asym,
            "elbow_asym_ok": asym_ok if asym is not None else None,
            "wrist_height": round(wrist_h, 3) if wrist_h is not None else None,
            "wrist_height_ok": wrist_ok if wrist_h is not None else None,
            "w_elevation": round(w_elev, 1) if w_elev is not None else None,
        })

    n = len(per_rep)
    n_w_ok = sum(1 for r in per_rep if r.get("w_status") == "ok")
    n_w_skipped = sum(1 for r in per_rep if r.get("w_status") == "skipped")
    asym_scored = [r for r in per_rep if r["elbow_asym_ok"] is not None]
    wrist_scored = [r for r in per_rep if r["wrist_height_ok"] is not None]
    n_asym_ok = sum(1 for r in asym_scored if r["elbow_asym_ok"])
    n_wrist_ok = sum(1 for r in wrist_scored if r["wrist_height_ok"])
    asym_vals = [r["elbow_asym_deg"] for r in asym_scored if r["elbow_asym_deg"] is not None]
    wrist_vals = [
        r["wrist_height"] for r in wrist_scored if r["wrist_height"] is not None
    ]

    return {
        "flags": {
            "elbow_asymmetry_w_break": (
                len(asym_scored) > 0 and n_asym_ok < len(asym_scored)
            ),
            "wrist_height_w_break": (
                len(wrist_scored) > 0 and n_wrist_ok < len(wrist_scored)
            ),
        },
        "metrics": {
            "elbow_asym_max_deg": asym_max,
            "wrist_height_min": wrist_min,
            "w_elevation_min": elev_min,
            "w_elevation_max": elev_max,
            "reps_w_detected": n_w_ok,
            "reps_w_skipped": n_w_skipped,
            "reps_elbow_asym_ok": n_asym_ok,
            "reps_elbow_asym_scored": len(asym_scored),
            "pct_reps_elbow_asym_ok": (
                round(100.0 * n_asym_ok / len(asym_scored), 1) if asym_scored else None
            ),
            "reps_wrist_height_ok": n_wrist_ok,
            "reps_wrist_height_scored": len(wrist_scored),
            "pct_reps_wrist_height_ok": (
                round(100.0 * n_wrist_ok / len(wrist_scored), 1)
                if wrist_scored
                else None
            ),
            "total_reps": n,
            "mean_elbow_asym_at_w": (
                round(float(np.mean(asym_vals)), 2) if asym_vals else None
            ),
            "mean_wrist_height_at_w": (
                round(float(np.mean(wrist_vals)), 3) if wrist_vals else None
            ),
            "elbow_asym_threshold_source": "rehab24_6_mocap_placeholder",
            "wrist_height_threshold_source": "rehab24_6_mocap_placeholder",
            "w_elevation_band_source": (
                "rehab24_6_front_c17_elev_at_w_floor_plus_reasoned_ceiling"
            ),
            # Peak-to-peak elevation cycles; W via elbow flexion in mid-elev band
            "rep_count_confidence": "low",
            "rep_count_note": (
                "Rep counting for Shoulder Y-W Raise is lower confidence until validated "
                "on phone footage (REHAB24-6 auto-extrema vs labeled MAE≈5)."
            ),
        },
        "per_rep_arm_vw": per_rep,
    }


def _interpolate_series(series: list) -> list[float]:
    """Fill None values via linear interpolation for trajectory/rep analysis."""
    arr = np.array([np.nan if v is None else float(v) for v in series], dtype=float)
    valid = ~np.isnan(arr)
    if not valid.any():
        return []
    if valid.all():
        return arr.tolist()
    idx = np.arange(len(arr))
    arr[~valid] = np.interp(idx[~valid], idx[valid], arr[valid])
    return arr.tolist()


def _person_height_px(shoulder, ankle):
    return abs(shoulder[1] - ankle[1])


def _overlay_labels(frame_flags, label_map=None):
    """Map active frame flags to on-screen warning text."""
    labels = []
    for check_id, is_set in frame_flags.items():
        if not is_set:
            continue
        if label_map and check_id in label_map:
            labels.append(label_map[check_id])
        elif check_id in CHECK_LABELS:
            labels.append(CHECK_LABELS[check_id])
    return labels


def _build_landmark_map(
    *,
    left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle,
    left_shoulder, right_shoulder, left_elbow, right_elbow,
    left_wrist, right_wrist, nose,
):
    """Build a LandmarkMap for the custom check evaluator (image xy)."""
    return {
        "left_hip": left_hip,
        "right_hip": right_hip,
        "left_knee": left_knee,
        "right_knee": right_knee,
        "left_ankle": left_ankle,
        "right_ankle": right_ankle,
        "left_shoulder": left_shoulder,
        "right_shoulder": right_shoulder,
        "left_elbow": left_elbow,
        "right_elbow": right_elbow,
        "left_wrist": left_wrist,
        "right_wrist": right_wrist,
        "nose": nose,
    }


def _apply_custom_checks(
    result: dict,
    exercise_def: ExerciseDefinition,
    landmark_frames: list,
    reps: list,
    view: str,
    facing_sign: int,
) -> dict:
    """
    Run Step-3 generic evaluator for each custom check on this view.

    Built-in check paths are skipped entirely when is_custom=True.
    """
    tracked = exercise_def.tracked_side or "right"
    custom_results = []
    flags = dict(result.get("flags") or {})
    metrics = dict(result.get("metrics") or {})

    for spec in exercise_def.custom_checks:
        if spec.view != view:
            continue
        eval_result = evaluate_check_sequence(
            primitive=spec.primitive,
            joints=spec.joints,
            compare=spec.compare,
            severity=spec.severity,
            evaluate_when=spec.evaluate_when,
            frames=landmark_frames,
            gate=spec.gate,
            tracked_side=tracked,
            facing_sign=facing_sign,
            reps=reps,
        )
        entry = {
            "check_key": spec.check_key,
            "label": spec.label,
            "primitive": spec.primitive,
            "severity": spec.severity,
            "evaluate_when": spec.evaluate_when,
            "failed": eval_result.failed,
            "aggregate_value": eval_result.aggregate_value,
            "metrics": eval_result.metrics,
            "samples": [
                {
                    "status": s.status,
                    "value": s.value,
                    "passed": s.passed,
                    "reason": s.reason,
                    "frame_index": s.frame_index,
                }
                for s in eval_result.samples
            ],
            "threshold_provenance": "physio_set",
        }
        custom_results.append(entry)
        if spec.severity == "pass_fail":
            flags[spec.check_key] = bool(eval_result.failed)
        if eval_result.aggregate_value is not None:
            metrics[f"{spec.check_key}_value"] = round(
                float(eval_result.aggregate_value), 4
            )
        metrics[f"{spec.check_key}_label"] = spec.label

    result["flags"] = flags
    result["metrics"] = metrics
    result["custom_check_results"] = custom_results
    result["threshold_provenance"] = "physio_set"
    result["is_custom"] = True
    return result


def _custom_every_frame_flags(exercise_def, landmarks, view, facing_sign):
    """Overlay flags for pass_fail customs with evaluate_when=every_frame."""
    if not landmarks:
        return {}
    flags = {}
    tracked = exercise_def.tracked_side or "right"
    for spec in exercise_def.custom_checks:
        if spec.view != view or spec.evaluate_when != "every_frame":
            continue
        if spec.severity != "pass_fail":
            continue
        sample = evaluate_sample(
            primitive=spec.primitive,
            joints=spec.joints,
            compare=spec.compare,
            severity=spec.severity,
            landmarks=landmarks,
            gate=spec.gate,
            tracked_side=tracked,
            facing_sign=facing_sign,
        )
        if sample.status == "fail":
            flags[spec.check_key] = True
    return flags


# Soft cap on overlay rows drawn (extras are dropped, not written into the person).
_OVERLAY_MAX_LINES = 6
# Lines reserved when sizing the strip (combined readout + a couple of flags).
_OVERLAY_RESERVED_LINES = 3


def _overlay_font_scale(frame_w: int) -> float:
    """Font size scales with frame width so narrow portrait clips less."""
    return float(np.clip(0.48 * (frame_w / 480.0), 0.36, 0.80))


def _overlay_strip_height(
    frame_w: int,
    frame_h: int,
    reserved_lines: int = _OVERLAY_RESERVED_LINES,
) -> int:
    """
    Black padding strip above the video for overlay text.

    Target height is ~10% of the source frame, clamped to roughly 60–90px
    for typical uploads, and at least tall enough for reserved_lines of
    scaled text so VideoWriter size stays fixed for the whole clip.
    """
    scale = _overlay_font_scale(frame_w)
    thickness = max(1, int(round(scale * 2)))
    (_tw, th), baseline = cv2.getTextSize(
        "Hg", cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    gap = max(3, int(round(6 * scale)))
    margin = max(6, int(round(8 * scale)))
    content_h = (
        margin * 2
        + reserved_lines * (th + baseline)
        + max(0, reserved_lines - 1) * gap
    )
    proportional = int(np.clip(frame_h * 0.10, 60, 90))
    # Prefer the ~60–90px band, but never smaller than what reserved_lines need.
    return max(proportional, content_h)


def _truncate_text_to_width(text: str, max_width: int, font, scale: float, thickness: int) -> str:
    """Truncate with ellipsis if text would overflow the strip horizontally."""
    (tw, _th), _bl = cv2.getTextSize(text, font, scale, thickness)
    if tw <= max_width:
        return text
    ellipsis = "..."
    (ew, _), _ = cv2.getTextSize(ellipsis, font, scale, thickness)
    if ew >= max_width:
        return ""
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ellipsis
        (cw, _), _ = cv2.getTextSize(candidate, font, scale, thickness)
        if cw <= max_width:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _build_overlay_lines(
    frame_w,
    knee_angle,
    torso_lean_angle,
    frame_flags,
    detected,
    left_knee_angle=None,
    right_knee_angle=None,
    show_both_knees=False,
    spine_dev=None,
    hold_mode=False,
    arm_abduction_angle=None,
    arm_extension_angle=None,
    elbow_angle=None,
    arm_elevation_angle=None,
    primary_metric=None,
    show_torso_lean=True,
    flag_label_map=None,
):
    """
    Build (text, BGR color) rows for the overlay strip.

    primary_metric: optional ("arm_abduction" | "arm_extension" | "elbow" |
    "arm_elevation" | "knee" | None)
    — drives which angle is shown so upper-body exercises don't display a
    meaningless knee.
    show_torso_lean: False for front-view side lunge (angle is mostly lateral
    tilt, and the old "forward lean" label was misleading).
    """
    white = (255, 255, 255)
    red = (0, 0, 255)
    orange = (0, 165, 255)
    if not detected:
        return [("No person detected", orange)]

    if primary_metric is None:
        if arm_abduction_angle is not None:
            primary_metric = "arm_abduction"
        elif arm_extension_angle is not None:
            primary_metric = "arm_extension"
        elif arm_elevation_angle is not None:
            primary_metric = "arm_elevation"
        elif elbow_angle is not None:
            primary_metric = "elbow"
        else:
            primary_metric = "knee"

    lines = []
    if hold_mode:
        if spine_dev is not None:
            lines.append((f"Spine dev: {spine_dev:+.3f}", white))
        else:
            lines.append(("Spine dev: --", white))
    elif primary_metric == "arm_abduction":
        if arm_abduction_angle is not None:
            lines.append((f"Arm raise: {arm_abduction_angle:.0f} deg", white))
        else:
            lines.append(("Arm raise: --", white))
        if show_torso_lean and torso_lean_angle is not None:
            lines.append((f"Torso lean: {torso_lean_angle:.0f} deg", white))
    elif primary_metric == "arm_extension":
        if arm_extension_angle is not None:
            lines.append((f"Arm extension: {arm_extension_angle:.0f} deg", white))
        else:
            lines.append(("Arm extension: --", white))
        if show_torso_lean and torso_lean_angle is not None:
            lines.append((f"Torso lean: {torso_lean_angle:.0f} deg", white))
    elif primary_metric == "arm_elevation":
        if arm_elevation_angle is not None:
            lines.append((f"Arm elev: {arm_elevation_angle:.0f} deg", white))
        else:
            lines.append(("Arm elev: --", white))
    elif primary_metric == "elbow":
        if elbow_angle is not None:
            lines.append((f"Elbow: {elbow_angle:.0f} deg", white))
        else:
            lines.append(("Elbow: --", white))
        if spine_dev is not None:
            lines.append((f"Body line: {spine_dev:+.3f}", white))
    else:
        both = (
            show_both_knees
            and left_knee_angle is not None
            and right_knee_angle is not None
        )
        if both:
            if frame_w < 480:
                lines.append((f"L: {left_knee_angle:.0f} deg", white))
                lines.append((f"R: {right_knee_angle:.0f} deg", white))
                if show_torso_lean and torso_lean_angle is not None:
                    lines.append((f"Torso lean: {torso_lean_angle:.0f} deg", white))
            elif show_torso_lean and torso_lean_angle is not None:
                lines.append((
                    f"L: {left_knee_angle:.0f} deg | R: {right_knee_angle:.0f} deg | "
                    f"Torso lean: {torso_lean_angle:.0f} deg",
                    white,
                ))
            else:
                lines.append((
                    f"L: {left_knee_angle:.0f} deg | R: {right_knee_angle:.0f} deg",
                    white,
                ))
        elif frame_w < 480:
            lines.append((f"Knee: {knee_angle:.0f} deg", white))
            if show_torso_lean and torso_lean_angle is not None:
                lines.append((f"Torso lean: {torso_lean_angle:.0f} deg", white))
        elif show_torso_lean and torso_lean_angle is not None:
            lines.append((
                f"Knee: {knee_angle:.0f} deg | Torso lean: {torso_lean_angle:.0f} deg",
                white,
            ))
        else:
            lines.append((f"Knee: {knee_angle:.0f} deg", white))

    for label in _overlay_labels(frame_flags, label_map=flag_label_map):
        lines.append((label, red))
    return lines[:_OVERLAY_MAX_LINES]


def _compose_frame_with_overlay(frame, lines, strip_h: int):
    """
    Place a black strip above the frame and draw overlay text inside it.

    Pose landmarks stay on the original frame region; text never overlaps the person.
    """
    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = _overlay_font_scale(frame_w)
    thickness = max(1, int(round(scale * 2)))
    margin_x = max(8, int(round(frame_w * 0.04)))
    margin_y = max(6, int(round(8 * scale)))
    gap = max(3, int(round(6 * scale)))
    max_text_w = max(1, frame_w - 2 * margin_x)

    out = np.zeros((frame_h + strip_h, frame_w, 3), dtype=frame.dtype)
    out[strip_h:, :] = frame

    y = margin_y
    for text, color in lines:
        fitted = _truncate_text_to_width(text, max_text_w, font, scale, thickness)
        if not fitted:
            continue
        (_tw, th), baseline = cv2.getTextSize(fitted, font, scale, thickness)
        y += th
        if y > strip_h - margin_y:
            break
        cv2.putText(
            out, fitted, (margin_x, y), font, scale, color, thickness, cv2.LINE_AA
        )
        y += baseline + gap
    return out


def _aggregate_results(
    exercise,
    view,
    side,
    knee_angles,
    torso_lean_angles,
    frame_flag_counts,
    total_frames,
    feet_width_ratios=None,
    legacy_hip_angles=None,
):
    """Build video-level flags and metrics from per-frame data."""
    thresholds = exercise.thresholds
    active = set(checks_for_view(exercise, view))
    flags = {}
    metrics = {}

    min_knee = round(min(knee_angles), 1) if knee_angles else None
    # Only emit knee metric for lower-body / knee-driven exercises
    if min_knee is not None and exercise.rep_signal == "knee_flexion":
        metrics["min_knee_angle"] = min_knee

    if torso_lean_angles and active & {"back_lean", "torso_lean"}:
        # New convention: report max lean (worst / most forward)
        metrics["max_torso_lean_angle"] = round(max(torso_lean_angles), 1)
        metrics["mean_torso_lean_angle"] = round(float(np.mean(torso_lean_angles)), 1)
    if legacy_hip_angles and active & {"back_lean", "torso_lean"}:
        # Kept for comparison with the old shoulder-hip-knee measurement
        metrics["min_legacy_hip_angle"] = round(min(legacy_hip_angles), 1)

    if "depth" in active and knee_angles:
        reached = min(knee_angles) < thresholds["depth_angle_threshold"]
        flags["insufficient_depth"] = not reached
        metrics["reached_full_depth"] = reached

    if "knee_depth_range" in active and knee_angles:
        # Lunge depth is evaluated per-rep after segmentation (see analyze_exercise)
        pass

    if "back_lean" in active:
        lean_frames = frame_flag_counts.get("back_lean", 0)
        flags["excessive_forward_lean"] = lean_frames > 0
        metrics["forward_lean_frames"] = lean_frames

    if "torso_lean" in active:
        lean_frames = frame_flag_counts.get("torso_lean", 0)
        flags["excessive_torso_lean"] = lean_frames > 0
        metrics["torso_lean_frames"] = lean_frames

    if "knee_over_toe" in active:
        count = frame_flag_counts.get("knee_over_toe", 0)
        flags["knee_over_toe"] = count > 0
        metrics["knee_over_toe_frames"] = count

    # Stance width: informational metric for squat front view (not a pass/fail flag)
    if feet_width_ratios and exercise.name == "squat" and view == "front":
        typical_min = thresholds.get(
            "feet_width_typical_min",
            1.5,
        )
        typical_max = thresholds.get(
            "feet_width_typical_max",
            2.8,
        )
        mean_ratio = round(float(np.mean(feet_width_ratios)), 3)
        metrics["mean_feet_width_ratio"] = mean_ratio
        metrics["max_feet_width_ratio"] = round(max(feet_width_ratios), 3)
        metrics["feet_width_typical_min"] = typical_min
        metrics["feet_width_typical_max"] = typical_max
        metrics["feet_width_outside_typical"] = not (
            typical_min <= mean_ratio <= typical_max
        )

    if "knee_valgus" in active:
        if exercise.name == "side_lunge":
            # Replaced after rep segmentation by bottom-only working-leg eval
            pass
        else:
            count = frame_flag_counts.get("knee_valgus", 0)
            flags["knee_valgus"] = count > 0
            metrics["valgus_frame_count"] = count
            if total_frames:
                metrics["valgus_frame_rate"] = round(count / total_frames, 3)

    return flags, metrics


def analyze_exercise(
    video_path,
    output_dir,
    view,
    exercise="squat",
    side="right",
    threshold_overrides=None,
    threshold_source=None,
):
    """
    Analyze exercise form from a single video.

    exercise: name from exercise_config.EXERCISES (squat, lunge, plank, …)
    view: 'side' or 'front' -- determines which checks are active
    side: 'right' or 'left' -- preferred working limb when the exercise is
          unilateral (leg for lower-body, arm for upper-body). Ignored for
          holds (plank) and when bilateral max is used (ASLR / shoulder abd).
    threshold_overrides: optional dict merged onto exercise thresholds for this
          run (e.g. {"arm_abduction_min_peak": 130}).
    threshold_source: optional audit label ("physio_assigned" / "patient_set" /
          "default") stored on the result when overrides apply to form checks.

    Known limitation (lunge): alternating left/right reps are supported via
    per-rep working-leg detection (step direction relative to body facing).
    --side remains an optional hint when auto-detection is ambiguous.
    """
    exercise_def = get_exercise(exercise)
    if view not in ("side", "front"):
        raise ValueError(f"view must be 'side' or 'front', got {view!r}")
    hold_mode = is_hold_exercise(exercise_def)

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Overlay lives in a top black strip; writer size must include strip height.
    overlay_strip_h = _overlay_strip_height(frame_w, frame_h)
    out_w, out_h = frame_w, frame_h + overlay_strip_h

    out_video_path = os.path.join(output_dir, "annotated_output.mp4")
    # Write with mp4v first (widely available in OpenCV), then re-encode to H.264
    # for browser playback — see _reencode_h264.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (out_w, out_h))

    csv_path = os.path.join(output_dir, "frame_angles.csv")
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame", "knee_angle", "torso_lean_angle", "legacy_hip_angle",
        "feet_width_ratio", "spine_deviation", "knee_valgus_flag",
        "knee_over_toe_flag", "person_detected",
    ])

    landmark_names = mp_pose.PoseLandmark
    hip_id = landmark_names[f"{side.upper()}_HIP"]
    knee_id = landmark_names[f"{side.upper()}_KNEE"]
    ankle_id = landmark_names[f"{side.upper()}_ANKLE"]
    shoulder_id = landmark_names[f"{side.upper()}_SHOULDER"]
    opp_hip_id = landmark_names[f"{'LEFT' if side == 'right' else 'RIGHT'}_HIP"]
    left_hip_id = landmark_names["LEFT_HIP"]
    right_hip_id = landmark_names["RIGHT_HIP"]
    left_knee_id = landmark_names["LEFT_KNEE"]
    right_knee_id = landmark_names["RIGHT_KNEE"]
    left_ankle_id = landmark_names["LEFT_ANKLE"]
    right_ankle_id = landmark_names["RIGHT_ANKLE"]
    left_shoulder_id = landmark_names["LEFT_SHOULDER"]
    right_shoulder_id = landmark_names["RIGHT_SHOULDER"]
    left_elbow_id = landmark_names["LEFT_ELBOW"]
    right_elbow_id = landmark_names["RIGHT_ELBOW"]
    left_wrist_id = landmark_names["LEFT_WRIST"]
    right_wrist_id = landmark_names["RIGHT_WRIST"]
    nose_id = landmark_names["NOSE"]

    knee_angles = []
    torso_lean_angles = []
    legacy_hip_angles = []
    feet_width_ratios = []
    knee_angle_series = []
    left_knee_angle_series = []
    right_knee_angle_series = []
    thigh_raise_series = []
    arm_abduction_series = []
    arm_extension_series = []
    elbow_angle_series = []
    elbow_scored_series = []
    elbow_skip_series = []
    arm_elev_mean_series = []
    left_elbow_series = []
    right_elbow_series = []
    wrist_h_mean_series = []
    left_ankle_x_series = []
    right_ankle_x_series = []
    hip_center_x_series = []
    nose_x_series = []
    ankle_x_series = []
    person_height_series = []
    spine_dev_series = []
    # Full bilateral landmarks for post-hoc working-leg side checks
    left_lm = {"hip": [], "knee": [], "ankle": [], "shoulder": []}
    right_lm = {"hip": [], "knee": [], "ankle": [], "shoulder": []}
    # Per-frame landmark maps for custom exercise evaluator (None when undetected)
    custom_landmark_frames: list = []
    custom_flag_label_map = {
        spec.check_key: spec.label.upper()
        for spec in exercise_def.custom_checks
    } if exercise_def.is_custom else None
    frame_flag_counts = {}
    frames_no_detection = 0
    frame_idx = 0
    thresholds = dict(exercise_def.thresholds)
    if threshold_overrides:
        thresholds.update(threshold_overrides)
    spine_check_active = "spine_alignment" in checks_for_view(exercise_def, view)
    body_line_active = "body_line" in checks_for_view(exercise_def, view)
    spine_needed = spine_check_active or body_line_active
    rep_signal = exercise_def.rep_signal
    arm_abd_mode = rep_signal == "arm_abduction"
    arm_ext_mode = rep_signal == "arm_extension"
    elbow_flex_mode = rep_signal == "elbow_flexion"
    arm_elev_cycle_mode = rep_signal == "arm_elevation_cycle"
    scapular_w_mode = rep_signal == "scapular_w"
    w_phase_metrics_mode = arm_elev_cycle_mode or scapular_w_mode
    elbow_floor = float(
        thresholds.get("elbow_anatomical_floor_deg", _ELBOW_ANATOMICAL_FLOOR_DEFAULT)
    )
    elbow_min_vis = float(
        thresholds.get("elbow_min_visibility", _ELBOW_MIN_VISIBILITY_DEFAULT)
    )
    if arm_abd_mode:
        primary_metric = "arm_abduction"
    elif arm_ext_mode:
        primary_metric = "arm_extension"
    elif elbow_flex_mode or scapular_w_mode:
        primary_metric = "elbow"
    elif arm_elev_cycle_mode:
        primary_metric = "arm_elevation"
    else:
        primary_metric = "knee"

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)

            knee_angle = None
            torso_lean_angle = None
            legacy_hip_angle = None
            feet_width_ratio = None
            left_knee_angle = None
            right_knee_angle = None
            thigh_raise = None
            arm_abduction_angle = None
            arm_extension_angle = None
            elbow_angle = None
            elbow_scored = None
            elbow_skip = None
            arm_elev_mean = None
            left_elbow_ang = None
            right_elbow_ang = None
            wrist_h_mean = None
            valgus_flag = False
            knee_over_toe_flag = False
            spine_dev = None
            detected = False
            hip_center_x = None
            tracked_ankle_x = None
            left_ankle_x = None
            right_ankle_x = None
            nose_x = None
            person_height = None
            left_points = {k: None for k in left_lm}
            right_points = {k: None for k in right_lm}

            if results.pose_landmarks:
                detected = True
                lm = results.pose_landmarks.landmark

                hip = get_xy(lm[hip_id], frame_w, frame_h)
                knee = get_xy(lm[knee_id], frame_w, frame_h)
                ankle = get_xy(lm[ankle_id], frame_w, frame_h)
                shoulder = get_xy(lm[shoulder_id], frame_w, frame_h)
                opp_hip = get_xy(lm[opp_hip_id], frame_w, frame_h)
                left_hip = get_xy(lm[left_hip_id], frame_w, frame_h)
                right_hip = get_xy(lm[right_hip_id], frame_w, frame_h)
                left_knee = get_xy(lm[left_knee_id], frame_w, frame_h)
                right_knee = get_xy(lm[right_knee_id], frame_w, frame_h)
                left_ankle = get_xy(lm[left_ankle_id], frame_w, frame_h)
                right_ankle = get_xy(lm[right_ankle_id], frame_w, frame_h)
                left_shoulder = get_xy(lm[left_shoulder_id], frame_w, frame_h)
                right_shoulder = get_xy(lm[right_shoulder_id], frame_w, frame_h)
                left_elbow = get_xy(lm[left_elbow_id], frame_w, frame_h)
                right_elbow = get_xy(lm[right_elbow_id], frame_w, frame_h)
                left_wrist = get_xy(lm[left_wrist_id], frame_w, frame_h)
                right_wrist = get_xy(lm[right_wrist_id], frame_w, frame_h)
                nose = get_xy(lm[nose_id], frame_w, frame_h)

                hip_center_x = (left_hip[0] + right_hip[0]) / 2.0
                # Absolute image-x (not recentered). Walking-lunge detection needs
                # net hip travel across the video; per-frame origin resets (e.g. EC3D
                # hip-centering) would erase that signal. MediaPipe landmarks here
                # are scaled to frame pixels via get_xy and left in that frame.
                tracked_ankle_x = ankle[0]
                left_ankle_x = left_ankle[0]
                right_ankle_x = right_ankle[0]
                nose_x = nose[0]
                person_height = max(
                    _person_height_px(left_shoulder, left_ankle),
                    _person_height_px(right_shoulder, right_ankle),
                )
                left_points = {
                    "hip": left_hip, "knee": left_knee,
                    "ankle": left_ankle, "shoulder": left_shoulder,
                }
                right_points = {
                    "hip": right_hip, "knee": right_knee,
                    "ankle": right_ankle, "shoulder": right_shoulder,
                }

                knee_angle = calculate_angle(hip, knee, ankle)
                torso_lean_angle = calculate_torso_lean_angle(hip, shoulder)
                legacy_hip_angle = calculate_angle(shoulder, hip, knee)
                feet_width_ratio = _compute_feet_width_ratio(
                    left_ankle, right_ankle, left_hip, right_hip,
                )
                left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
                right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

                mid_hip = [
                    (left_hip[0] + right_hip[0]) / 2.0,
                    (left_hip[1] + right_hip[1]) / 2.0,
                ]
                mid_shoulder = [
                    (left_shoulder[0] + right_shoulder[0]) / 2.0,
                    (left_shoulder[1] + right_shoulder[1]) / 2.0,
                ]

                if rep_signal == "thigh_raise":
                    thigh_raise = max(
                        calculate_thigh_raise_angle(left_hip, left_knee),
                        calculate_thigh_raise_angle(right_hip, right_knee),
                    )

                if arm_abd_mode:
                    arm_abduction_angle = max(
                        calculate_arm_abduction_angle(
                            left_shoulder, left_elbow, mid_hip, mid_shoulder
                        ),
                        calculate_arm_abduction_angle(
                            right_shoulder, right_elbow, mid_hip, mid_shoulder
                        ),
                    )

                if arm_ext_mode:
                    # Per-frame facing from nose vs hip (same convention as
                    # infer_facing_sign) so extension is only scored when the
                    # arm is behind the torso in side view.
                    facing = 1 if nose[0] >= mid_hip[0] else -1
                    arm_extension_angle = max(
                        calculate_arm_extension_angle(
                            left_shoulder, left_elbow, mid_hip, mid_shoulder, facing
                        ),
                        calculate_arm_extension_angle(
                            right_shoulder, right_elbow, mid_hip, mid_shoulder, facing
                        ),
                    )

                if elbow_flex_mode:
                    # raw (incl. collapsed ~0°) drives trough segmentation;
                    # scored applies visibility + anatomical-floor gate for depth.
                    elbow_angle, elbow_scored, elbow_skip = _bilateral_elbow_raw_and_scored(
                        lm[left_shoulder_id], lm[left_elbow_id], lm[left_wrist_id],
                        lm[right_shoulder_id], lm[right_elbow_id], lm[right_wrist_id],
                        frame_w, frame_h, elbow_floor, elbow_min_vis,
                    )

                if w_phase_metrics_mode:
                    # Elevation + bilateral elbows + wrist height for W-phase
                    # selection/checks (arm_vw cycles and scapular_w reps).
                    elev_l = calculate_arm_abduction_angle(
                        left_shoulder, left_elbow, mid_hip, mid_shoulder
                    )
                    elev_r = calculate_arm_abduction_angle(
                        right_shoulder, right_elbow, mid_hip, mid_shoulder
                    )
                    arm_elev_mean = 0.5 * (elev_l + elev_r)
                    left_elbow_ang = calculate_angle(
                        left_shoulder, left_elbow, left_wrist
                    )
                    right_elbow_ang = calculate_angle(
                        right_shoulder, right_elbow, right_wrist
                    )
                    left_hip_pt = left_hip
                    right_hip_pt = right_hip
                    wh_l = wrist_height_normalized(
                        left_wrist, left_shoulder, left_hip_pt
                    )
                    wh_r = wrist_height_normalized(
                        right_wrist, right_shoulder, right_hip_pt
                    )
                    wrist_h_mean = 0.5 * (wh_l + wh_r)

                if spine_needed:
                    mid_sh = [
                        (left_shoulder[0] + right_shoulder[0]) / 2.0,
                        (left_shoulder[1] + right_shoulder[1]) / 2.0,
                    ]
                    mid_hp = [
                        (left_hip[0] + right_hip[0]) / 2.0,
                        (left_hip[1] + right_hip[1]) / 2.0,
                    ]
                    mid_an = [
                        (left_ankle[0] + right_ankle[0]) / 2.0,
                        (left_ankle[1] + right_ankle[1]) / 2.0,
                    ]
                    spine_dev = signed_spine_deviation(mid_sh, mid_hp, mid_an)

                knee_angles.append(knee_angle)
                torso_lean_angles.append(torso_lean_angle)
                legacy_hip_angles.append(legacy_hip_angle)
                feet_width_ratios.append(feet_width_ratio)

                frame_landmarks = _build_landmark_map(
                    left_hip=left_hip, right_hip=right_hip,
                    left_knee=left_knee, right_knee=right_knee,
                    left_ankle=left_ankle, right_ankle=right_ankle,
                    left_shoulder=left_shoulder, right_shoulder=right_shoulder,
                    left_elbow=left_elbow, right_elbow=right_elbow,
                    left_wrist=left_wrist, right_wrist=right_wrist,
                    nose=nose,
                )
                if exercise_def.is_custom:
                    custom_landmark_frames.append(frame_landmarks)
                    frame_flags = _custom_every_frame_flags(
                        exercise_def, frame_landmarks, view, facing_sign=1
                    )
                else:
                    frame_flags = _evaluate_frame_flags(
                        exercise_def, view, side, knee_angle, torso_lean_angle,
                        (hip, knee, ankle, shoulder, opp_hip), thresholds,
                        bilateral_xy=(
                            left_hip, left_knee, left_ankle,
                            right_hip, right_knee, right_ankle,
                        ),
                        left_knee_angle=left_knee_angle,
                        right_knee_angle=right_knee_angle,
                        spine_dev=spine_dev,
                    )
                for check_id, is_set in frame_flags.items():
                    if is_set:
                        frame_flag_counts[check_id] = frame_flag_counts.get(check_id, 0) + 1

                valgus_flag = frame_flags.get("knee_valgus", False)
                knee_over_toe_flag = frame_flags.get("knee_over_toe", False)

                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
                )
                overlay_lines = _build_overlay_lines(
                    frame_w, knee_angle, torso_lean_angle, frame_flags, detected=True,
                    left_knee_angle=left_knee_angle,
                    right_knee_angle=right_knee_angle,
                    show_both_knees=(exercise_def.name in ("lunge", "side_lunge")),
                    spine_dev=spine_dev,
                    hold_mode=hold_mode,
                    arm_abduction_angle=arm_abduction_angle,
                    arm_extension_angle=arm_extension_angle,
                    elbow_angle=elbow_angle,
                    arm_elevation_angle=arm_elev_mean,
                    primary_metric=primary_metric,
                    show_torso_lean=(
                        exercise_def.name != "side_lunge"
                        and not exercise_def.is_custom
                        and not elbow_flex_mode
                        and not arm_elev_cycle_mode
                    ),
                    flag_label_map=custom_flag_label_map,
                )
            else:
                frames_no_detection += 1
                if exercise_def.is_custom:
                    custom_landmark_frames.append(None)
                overlay_lines = _build_overlay_lines(
                    frame_w, None, None, {}, detected=False,
                    hold_mode=hold_mode,
                    primary_metric=primary_metric,
                )

            frame = _compose_frame_with_overlay(frame, overlay_lines, overlay_strip_h)

            knee_angle_series.append(knee_angle)
            left_knee_angle_series.append(left_knee_angle)
            right_knee_angle_series.append(right_knee_angle)
            thigh_raise_series.append(thigh_raise)
            arm_abduction_series.append(arm_abduction_angle)
            arm_extension_series.append(arm_extension_angle)
            elbow_angle_series.append(elbow_angle)
            elbow_scored_series.append(elbow_scored)
            elbow_skip_series.append(elbow_skip)
            arm_elev_mean_series.append(arm_elev_mean)
            left_elbow_series.append(left_elbow_ang)
            right_elbow_series.append(right_elbow_ang)
            wrist_h_mean_series.append(wrist_h_mean)
            spine_dev_series.append(spine_dev)
            hip_center_x_series.append(hip_center_x)
            left_ankle_x_series.append(left_ankle_x)
            right_ankle_x_series.append(right_ankle_x)
            nose_x_series.append(nose_x)
            ankle_x_series.append(tracked_ankle_x)
            person_height_series.append(person_height)
            for key in left_lm:
                left_lm[key].append(left_points[key])
                right_lm[key].append(right_points[key])

            csv_writer.writerow([
                frame_idx, knee_angle, torso_lean_angle, legacy_hip_angle,
                feet_width_ratio, spine_dev, valgus_flag, knee_over_toe_flag,
                detected,
            ])
            writer.write(frame)
            frame_idx += 1

    cap.release()
    writer.release()
    csv_file.close()

    # Re-encode annotated video to H.264 so HTML5 <video> can play it
    out_video_path = _reencode_h264(out_video_path)

    total_frames = frame_idx
    detection_rate = 1 - (frames_no_detection / total_frames) if total_frames else 0

    flags, metrics = _aggregate_results(
        exercise_def, view, side, knee_angles, torso_lean_angles,
        frame_flag_counts, total_frames,
        feet_width_ratios=feet_width_ratios,
        legacy_hip_angles=legacy_hip_angles,
    )

    filled_left_knee = _interpolate_series(left_knee_angle_series)
    filled_right_knee = _interpolate_series(right_knee_angle_series)
    filled_tracked_knee = _interpolate_series(knee_angle_series)

    # Hold exercises (plank): no rep segmentation — evaluate whole-clip consistency.
    # Otherwise segment from the exercise's configured rep_signal (joint-agnostic).
    if hold_mode or rep_signal == "none":
        reps = []
    elif rep_signal == "thigh_raise":
        filled_raise = _interpolate_series(thigh_raise_series)
        reps = (
            segment_reps(filled_raise, mode="peak", value_key="peak_thigh_raise")
            if filled_raise else []
        )
    elif rep_signal == "arm_abduction":
        filled_arm = _interpolate_series(arm_abduction_series)
        reps = (
            segment_reps(filled_arm, mode="peak", value_key="peak_arm_abduction")
            if filled_arm else []
        )
    elif rep_signal == "arm_extension":
        filled_ext = _interpolate_series(arm_extension_series)
        reps = (
            segment_reps(filled_ext, mode="peak", value_key="peak_arm_extension")
            if filled_ext else []
        )
    elif rep_signal == "elbow_flexion":
        filled_elbow = _interpolate_series(elbow_angle_series)
        reps = (
            segment_reps(filled_elbow, mode="trough", value_key="min_elbow_angle")
            if filled_elbow else []
        )
    elif rep_signal == "arm_elevation_cycle":
        # Peak-to-peak elevation cycles; W selected later via elbow flexion
        # inside a mid-elevation band (not elevation minima / hang).
        filled_elev = _interpolate_series(arm_elev_mean_series)
        reps = (
            segment_arm_vw_cycles(
                filled_elev,
                min_prominence=15.0,
                min_distance=35,
            )
            if filled_elev
            else []
        )
    elif rep_signal == "scapular_w":
        # Elbow-flexion troughs (bilateral mean); W refined in mid-elev band.
        mean_elb = []
        for left_el, right_el in zip(left_elbow_series, right_elbow_series):
            if left_el is not None and right_el is not None:
                try:
                    mean_elb.append(0.5 * (float(left_el) + float(right_el)))
                except (TypeError, ValueError):
                    mean_elb.append(None)
            else:
                mean_elb.append(None)
        filled_elb = _interpolate_series(mean_elb)
        reps = (
            segment_reps(
                filled_elb,
                mode="trough",
                value_key="min_elbow_angle",
                min_prominence=20.0,
                min_distance=30,
            )
            if filled_elb
            else []
        )
    elif exercise_def.name in ("lunge", "side_lunge") and filled_left_knee and filled_right_knee:
        segmentation_series = [
            min(l, r) for l, r in zip(filled_left_knee, filled_right_knee)
        ]
        reps = (
            segment_reps(segmentation_series, value_key="min_knee_angle")
            if segmentation_series else []
        )
    else:
        segmentation_series = filled_tracked_knee
        reps = (
            segment_reps(segmentation_series, value_key="min_knee_angle")
            if segmentation_series else []
        )

    result = {
        "exercise": exercise_def.name,
        "exercise_type": exercise_def.exercise_type,
        "view": view,
        "side": side,
        "total_frames": total_frames,
        "detection_rate": round(detection_rate, 3),
        "checks_run": checks_for_view(exercise_def, view),
        "flags": flags,
        "metrics": metrics,
        "reps": reps,
        "rep_count": len(reps),
        "annotated_video_path": out_video_path,
        "csv_path": csv_path,
    }

    if hold_mode and spine_check_active:
        hold_eval = _evaluate_hold_spine_alignment(spine_dev_series, thresholds)
        # Replace any per-frame rollup with median-based hold flags
        result["flags"].update(hold_eval["flags"])
        result["metrics"].update(hold_eval["metrics"])
        result["hold_eval"] = hold_eval

    # Push-up: body-line (primary) + elbow depth (secondary pass/fail) at rep bottoms
    if (
        exercise_def.name == "push_up"
        and view == "side"
        and (
            "body_line" in checks_for_view(exercise_def, view)
            or "elbow_depth" in checks_for_view(exercise_def, view)
        )
    ):
        push_eval = _evaluate_pushup_per_rep(
            reps,
            elbow_scored_series,
            spine_dev_series,
            thresholds,
            skip_reasons=elbow_skip_series,
        )
        # Drop frame-count rollups for body_line_break; use per-rep evaluation
        result["flags"].update(push_eval["flags"])
        result["metrics"].update(push_eval["metrics"])
        result["per_rep_push_up"] = push_eval["per_rep_push_up"]

    # Arm VW / Scapular W: elbow asymmetry + wrist height at flexion-guided W.
    if (
        exercise_def.name in ("arm_vw", "scapular_w")
        and view == "front"
        and rep_signal in ("arm_elevation_cycle", "scapular_w")
    ):
        filled_elev = _interpolate_series(arm_elev_mean_series)
        filled_left_elb = _interpolate_series(left_elbow_series)
        filled_right_elb = _interpolate_series(right_elbow_series)
        vw_eval = _evaluate_arm_vw_per_rep(
            reps,
            filled_left_elb or left_elbow_series,
            filled_right_elb or right_elbow_series,
            wrist_h_mean_series,
            filled_elev,
            thresholds,
        )
        if exercise_def.name == "scapular_w":
            vw_eval["metrics"]["rep_count_note"] = (
                "Rep counting for Scapular W Raise uses elbow-flexion troughs with a "
                "mid-elevation W gate; validate on phone footage of W-only sets."
            )
            per_rep_key = "per_rep_scapular_w"
        else:
            per_rep_key = "per_rep_arm_vw"
        result["flags"].update(vw_eval["flags"])
        result["metrics"].update(vw_eval["metrics"])
        result[per_rep_key] = vw_eval["per_rep_arm_vw"]
        # Sync cycle/rep bottoms to selected W frames (or clear when skipped).
        for seg, pr in zip(reps, vw_eval["per_rep_arm_vw"]):
            if pr.get("w_status") == "ok" and pr.get("w_frame") is not None:
                seg["bottom_frame"] = pr["w_frame"]
                seg["w_frame"] = pr["w_frame"]
                if pr.get("w_elevation") is not None:
                    seg["w_elevation"] = pr["w_elevation"]
            else:
                seg["bottom_frame"] = None
                seg["w_frame"] = None
                seg["w_status"] = "skipped"
                seg["w_skip_reason"] = pr.get("w_skip_reason")
        result["reps"] = reps
        result["rep_count"] = len(reps)

    # Shoulder abduction: peak arm-raise ROM (front view), evaluated per rep / clip
    if (
        "arm_abduction_rom" in checks_for_view(exercise_def, view)
        and rep_signal == "arm_abduction"
    ):
        filled_arm = _interpolate_series(arm_abduction_series)
        min_peak = float(thresholds.get("arm_abduction_min_peak", 147))
        per_rep = []
        if reps and filled_arm:
            for i, rep in enumerate(reps):
                peak = rep.get("peak_arm_abduction")
                if peak is None:
                    bf = rep.get("bottom_frame", 0)
                    peak = (
                        round(float(filled_arm[bf]), 1)
                        if 0 <= bf < len(filled_arm)
                        else None
                    )
                ok = peak is not None and peak >= min_peak
                per_rep.append({
                    "rep_number": i + 1,
                    "peak_arm_abduction": peak,
                    "in_range": ok,
                })
            n_ok = sum(1 for r in per_rep if r["in_range"])
            clip_peak = max(
                (r["peak_arm_abduction"] for r in per_rep if r["peak_arm_abduction"] is not None),
                default=None,
            )
            result["flags"]["insufficient_arm_abduction"] = n_ok < len(per_rep)
            result["metrics"]["arm_abduction_min_peak"] = min_peak
            result["metrics"]["max_arm_abduction"] = clip_peak
            result["metrics"]["reps_full_abduction"] = n_ok
            result["metrics"]["total_reps"] = len(per_rep)
            result["per_rep_arm_abduction"] = per_rep
        elif filled_arm:
            clip_peak = round(float(max(filled_arm)), 1)
            result["flags"]["insufficient_arm_abduction"] = clip_peak < min_peak
            result["metrics"]["arm_abduction_min_peak"] = min_peak
            result["metrics"]["max_arm_abduction"] = clip_peak

        # Always record which threshold was applied (auditable for clinical use)
        source = threshold_source or "default"
        result["threshold_source"] = source
        result["metrics"]["threshold_source"] = source
        result["metrics"]["arm_abduction_target_angle"] = min_peak

    # Shoulder extension: peak arm-behind ROM (side view), per rep / clip
    if (
        "arm_extension_rom" in checks_for_view(exercise_def, view)
        and rep_signal == "arm_extension"
    ):
        filled_ext = _interpolate_series(arm_extension_series)
        min_peak = float(thresholds.get("arm_extension_min_peak", 21))
        per_rep = []
        if reps and filled_ext:
            for i, rep in enumerate(reps):
                peak = rep.get("peak_arm_extension")
                if peak is None:
                    bf = rep.get("bottom_frame", 0)
                    peak = (
                        round(float(filled_ext[bf]), 1)
                        if 0 <= bf < len(filled_ext)
                        else None
                    )
                ok = peak is not None and peak >= min_peak
                per_rep.append({
                    "rep_number": i + 1,
                    "peak_arm_extension": peak,
                    "in_range": ok,
                })
            n_ok = sum(1 for r in per_rep if r["in_range"])
            clip_peak = max(
                (
                    r["peak_arm_extension"]
                    for r in per_rep
                    if r["peak_arm_extension"] is not None
                ),
                default=None,
            )
            result["flags"]["insufficient_arm_extension"] = n_ok < len(per_rep)
            result["metrics"]["arm_extension_min_peak"] = min_peak
            result["metrics"]["max_arm_extension"] = clip_peak
            result["metrics"]["reps_full_extension"] = n_ok
            result["metrics"]["total_reps"] = len(per_rep)
            result["per_rep_arm_extension"] = per_rep
        elif filled_ext:
            clip_peak = round(float(max(filled_ext)), 1)
            result["flags"]["insufficient_arm_extension"] = clip_peak < min_peak
            result["metrics"]["arm_extension_min_peak"] = min_peak
            result["metrics"]["max_arm_extension"] = clip_peak

        source = threshold_source or "default"
        result["threshold_source"] = source
        result["metrics"]["threshold_source"] = source
        result["metrics"]["arm_extension_target_angle"] = min_peak

    # --- Lunge: type (metadata) parallel to shared form checks ---
    # Form always runs. Variant never gates form; it may only apply a mild
    # depth-band overlay when reverse is detected with high confidence.
    facing_sign = infer_facing_sign(nose_x_series, hip_center_x_series)
    if exercise_def.name == "lunge" and view == "side" and reps:
        variant_info = classify_lunge_video(
            reps,
            hip_center_x_series,
            left_ankle_x_series,
            right_ankle_x_series,
            person_height_series,
            facing_sign=facing_sign,
            side_hint=side,
        )
        result["lunge_variant"] = variant_info["video_variant"]
        result["variant_confidence"] = variant_info["variant_confidence"]
        result["variant_note"] = variant_info.get("variant_note")
        result["variant_analysis"] = variant_info
    elif exercise_def.name == "lunge":
        result["lunge_variant"] = "unknown"
        result["variant_confidence"] = "low"
        result["variant_note"] = (
            "Variant classification requires a side-view video with detectable reps."
        )

    if (
        exercise_def.name == "lunge"
        and view == "side"
        and reps
        and "knee_depth_range" in exercise_def.side_checks
    ):
        depth_min, depth_max, band_source = resolve_lunge_depth_band(
            exercise_def.thresholds,
            variant=result.get("lunge_variant"),
            variant_confidence=result.get("variant_confidence"),
        )
        depth_eval = evaluate_lunge_depth_per_rep(
            reps,
            filled_left_knee,
            filled_right_knee,
            left_ankle_x_series,
            right_ankle_x_series,
            hip_center_x_series,
            depth_min,
            depth_max,
            side_hint=side,
            facing_sign=facing_sign,
            person_heights=person_height_series,
        )
        result["flags"].update(depth_eval["flags"])
        result["metrics"].update(depth_eval["metrics"])
        result["metrics"]["depth_band_source"] = band_source
        result["metrics"]["knee_depth_shared_max"] = exercise_def.thresholds["knee_depth_max"]
        if exercise_def.thresholds.get("knee_depth_max_reverse") is not None:
            result["metrics"]["knee_depth_max_reverse"] = (
                exercise_def.thresholds["knee_depth_max_reverse"]
            )
        result["per_rep_depth"] = depth_eval["per_rep_results"]
        depth_angles = [
            r["knee_angle"]
            for r in depth_eval["per_rep_results"]
            if r.get("knee_angle") is not None
        ]
        if depth_angles:
            result["metrics"]["min_knee_angle"] = round(min(depth_angles), 1)
            result["metrics"]["min_knee_angle_source"] = "per_rep_working_leg"

        # Shared form: torso lean / knee-over-toe on the working leg per rep
        if set(exercise_def.side_checks) & {"torso_lean", "knee_over_toe"}:
            side_eval = _evaluate_lunge_side_checks_per_rep(
                reps,
                depth_eval["per_rep_results"],
                left_lm,
                right_lm,
                facing_sign,
                exercise_def.thresholds,
            )
            result["flags"].update(side_eval["flags"])
            result["metrics"].update(side_eval["metrics"])
            result["per_rep_side_checks"] = side_eval["per_rep_side_checks"]

    # Side lunge (front): working-knee depth + bottom-only valgus + informational step
    if (
        exercise_def.name == "side_lunge"
        and view == "front"
        and reps
        and "knee_depth_range" in exercise_def.front_checks
    ):
        depth_min = float(thresholds["knee_depth_min"])
        depth_max = float(thresholds["knee_depth_max"])
        depth_eval = evaluate_side_lunge_depth_per_rep(
            reps,
            filled_left_knee,
            filled_right_knee,
            left_ankle_x_series,
            right_ankle_x_series,
            hip_center_x_series,
            depth_min,
            depth_max,
            person_heights=person_height_series,
        )
        result["flags"].update(depth_eval["flags"])
        result["metrics"].update(depth_eval["metrics"])
        result["metrics"]["lateral_step_typical_min"] = thresholds.get(
            "lateral_step_typical_min"
        )
        result["metrics"]["lateral_step_typical_max"] = thresholds.get(
            "lateral_step_typical_max"
        )
        result["per_rep_depth"] = depth_eval["per_rep_results"]
        result["per_rep_lateral_step"] = depth_eval["per_rep_lateral_step"]
        depth_angles = [
            r["knee_angle"]
            for r in depth_eval["per_rep_results"]
            if r.get("knee_angle") is not None
        ]
        if depth_angles:
            result["metrics"]["min_knee_angle"] = round(min(depth_angles), 1)
            result["metrics"]["min_knee_angle_source"] = "per_rep_working_leg"

        if "knee_valgus" in exercise_def.front_checks:
            valgus_eval = _evaluate_side_lunge_valgus_at_bottoms(
                reps,
                depth_eval["per_rep_results"],
                left_lm,
                right_lm,
                filled_left_knee,
                filled_right_knee,
                float(thresholds["valgus_threshold_px_ratio"]),
            )
            result["flags"].update(valgus_eval["flags"])
            result["metrics"].update(valgus_eval["metrics"])
            result["per_rep_valgus"] = valgus_eval["per_rep_valgus"]

    # Custom exercises: generic primitive evaluator (built-in paths above are skipped
    # because they key off builtin check IDs / exercise names).
    if exercise_def.is_custom:
        # Replace empty frame maps with {} so evaluator skips cleanly
        frames_for_eval = [
            (f if f is not None else {}) for f in custom_landmark_frames
        ]
        result = _apply_custom_checks(
            result,
            exercise_def,
            frames_for_eval,
            reps,
            view,
            facing_sign,
        )

    return result


def combine_results(side_result=None, front_result=None):
    """
    Merge side and front analysis results into one combined report.

    If only one result is provided, returns that result unchanged.
    If both are provided, merges flags and metrics from each view.
    """
    if side_result and front_result:
        combined_flags = {}
        combined_flags.update(side_result.get("flags", {}))
        combined_flags.update(front_result.get("flags", {}))

        combined_metrics = {}
        for key, value in side_result.get("metrics", {}).items():
            combined_metrics[f"side_{key}"] = value
        for key, value in front_result.get("metrics", {}).items():
            combined_metrics[f"front_{key}"] = value

        combined = {
            "exercise": side_result.get("exercise") or front_result.get("exercise"),
            "views": ["side", "front"],
            "checks_run": side_result["checks_run"] + front_result["checks_run"],
            "detection_rate": {
                "side": side_result["detection_rate"],
                "front": front_result["detection_rate"],
            },
            "flags": combined_flags,
            "metrics": combined_metrics,
            "side_result": side_result,
            "front_result": front_result,
        }
        # Variant is side-view metadata — keep on the combined report for display
        for key in (
            "lunge_variant",
            "variant_confidence",
            "variant_note",
            "variant_analysis",
            "per_rep_depth",
            "per_rep_side_checks",
            "per_rep_lateral_step",
            "per_rep_valgus",
            "per_rep_arm_abduction",
            "per_rep_arm_extension",
            "per_rep_push_up",
            "per_rep_arm_vw",
            "per_rep_scapular_w",
            "rep_count",
            "reps",
            "exercise_type",
            "hold_eval",
            "threshold_source",
        ):
            if key in side_result:
                combined[key] = side_result[key]
            elif key in front_result:
                combined[key] = front_result[key]
        return combined

    if side_result:
        return side_result
    if front_result:
        return front_result
    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze exercise form from a video.")
    parser.add_argument("--input", type=str, default="samples/squat_sample.mp4")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument(
        "--exercise",
        type=str,
        default="squat",
        choices=SUPPORTED_EXERCISE_NAMES,
    )
    parser.add_argument("--view", type=str, default="side", choices=["side", "front"])
    parser.add_argument("--side", type=str, default="right", choices=["left", "right"])
    args = parser.parse_args()

    result = analyze_exercise(
        args.input,
        args.output_dir,
        view=args.view,
        exercise=args.exercise,
        side=args.side,
    )
    print(json.dumps(result, indent=2))
