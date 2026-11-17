"""
Per-sequence hand-engineered features from EC3D 3D poses (squat-focused).

Angles mirror pose_analysis.calculate_angle but operate on 3D XYZ.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from ml.ec3d_joints import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    MID_HIP,
    NECK,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    SQUAT_LABELS,
    TEST_SUBJECTS,
    TRAIN_SUBJECTS,
)


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at b formed by a-b-c, in degrees."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cos = float(np.clip(cos, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def _joint(frame_xyz: np.ndarray, idx: int) -> np.ndarray:
    """frame_xyz: (3, 25) → (3,) xyz for one joint."""
    return frame_xyz[:, idx]


def knee_angles_sequence(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """poses (T, 3, 25) → left and right knee angle series (T,)."""
    left, right = [], []
    for t in range(poses.shape[0]):
        f = poses[t]
        left.append(angle_3d(_joint(f, L_HIP), _joint(f, L_KNEE), _joint(f, L_ANKLE)))
        right.append(angle_3d(_joint(f, R_HIP), _joint(f, R_KNEE), _joint(f, R_ANKLE)))
    return np.asarray(left), np.asarray(right)


def back_angles_sequence(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Shoulder–hip–knee angle per side (degrees).

    Uses Neck as a stable mid-shoulder proxy (OpenPose Neck ≈ shoulder midpoint).
    Falls back to side-specific shoulder if needed; here Neck is preferred.
    """
    left, right = [], []
    for t in range(poses.shape[0]):
        f = poses[t]
        neck = _joint(f, NECK)
        mid_hip = _joint(f, MID_HIP)
        # Prefer Neck / MidHip / knee for torso lean relative to the working thigh.
        # Also compute per-side shoulder–hip–knee for comparison stability.
        l_sh = _joint(f, L_SHOULDER)
        r_sh = _joint(f, R_SHOULDER)
        left.append(angle_3d(l_sh, _joint(f, L_HIP), _joint(f, L_KNEE)))
        right.append(angle_3d(r_sh, _joint(f, R_HIP), _joint(f, R_KNEE)))
        _ = neck, mid_hip  # kept for clarity / future variants
    return np.asarray(left), np.asarray(right)


def _point_line_lateral_deviation(
    hip: np.ndarray,
    knee: np.ndarray,
    ankle: np.ndarray,
    mid_hip: np.ndarray,
) -> float:
    """
    Signed lateral offset of the knee from the hip–ankle line, toward/away from midline.

    Positive = knee closer to MidHip than the hip–ankle line (inward / valgus-ish).
    Normalized by thigh length (hip–knee).
    """
    axis = ankle - hip
    axis_len = np.linalg.norm(axis) + 1e-9
    axis_u = axis / axis_len
    knee_vec = knee - hip
    proj = np.dot(knee_vec, axis_u) * axis_u
    perp = knee_vec - proj  # 3D perpendicular from knee to hip-ankle axis

    # Direction toward midline in the horizontal plane approx: MidHip - hip
    to_mid = mid_hip - hip
    # Remove vertical component if spine is +Z (EC3D): keep XY for "lateral"
    to_mid_lat = to_mid.copy()
    to_mid_lat[2] = 0.0
    perp_lat = perp.copy()
    perp_lat[2] = 0.0

    to_mid_n = np.linalg.norm(to_mid_lat) + 1e-9
    signed = float(np.dot(perp_lat, to_mid_lat / to_mid_n))
    thigh = np.linalg.norm(knee - hip) + 1e-9
    return signed / thigh


def knee_inward_series(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame inward ratio for left and right knees."""
    left, right = [], []
    for t in range(poses.shape[0]):
        f = poses[t]
        mid = _joint(f, MID_HIP)
        left.append(
            _point_line_lateral_deviation(
                _joint(f, L_HIP), _joint(f, L_KNEE), _joint(f, L_ANKLE), mid
            )
        )
        right.append(
            _point_line_lateral_deviation(
                _joint(f, R_HIP), _joint(f, R_KNEE), _joint(f, R_ANKLE), mid
            )
        )
    return np.asarray(left), np.asarray(right)


def feet_width_ratio_series(poses: np.ndarray) -> np.ndarray:
    """Ankle–ankle distance / hip–hip distance per frame."""
    ratios = []
    for t in range(poses.shape[0]):
        f = poses[t]
        ankle_dist = np.linalg.norm(_joint(f, L_ANKLE) - _joint(f, R_ANKLE))
        hip_dist = np.linalg.norm(_joint(f, L_HIP) - _joint(f, R_HIP)) + 1e-9
        ratios.append(float(ankle_dist / hip_dist))
    return np.asarray(ratios)


def _mmr(series: np.ndarray) -> tuple[float, float, float]:
    return float(np.min(series)), float(np.max(series)), float(np.ptp(series))


def features_from_sequence(poses: np.ndarray) -> dict[str, float]:
    """
    Build one summary feature dict for a (T, 3, 25) pose sequence.

    For bilateral angle features, use the side with larger knee ROM (more
    consistent working-leg signal), and also include the mean of both sides.
    """
    lk, rk = knee_angles_sequence(poses)
    lb, rb = back_angles_sequence(poses)
    li, ri = knee_inward_series(poses)
    fw = feet_width_ratio_series(poses)

    l_rom = float(np.ptp(lk))
    r_rom = float(np.ptp(rk))
    if l_rom >= r_rom:
        knee = lk
        back = lb
        inward = li
        primary_side = 0.0  # left
    else:
        knee = rk
        back = rb
        inward = ri
        primary_side = 1.0  # right

    knee_mean = 0.5 * (lk + rk)
    back_mean = 0.5 * (lb + rb)
    inward_mean = 0.5 * (li + ri)

    kmin, kmax, krng = _mmr(knee)
    bmin, bmax, brng = _mmr(back)
    km_min, km_max, km_rng = _mmr(knee_mean)
    bm_min, bm_max, bm_rng = _mmr(back_mean)

    return {
        "knee_min": kmin,
        "knee_max": kmax,
        "knee_range": krng,
        "knee_mean_min": km_min,
        "knee_mean_max": km_max,
        "knee_mean_range": km_rng,
        "back_min": bmin,
        "back_max": bmax,
        "back_range": brng,
        "back_mean_min": bm_min,
        "back_mean_max": bm_max,
        "back_mean_range": bm_rng,
        "knee_inward_max": float(np.max(inward)),
        "knee_inward_mean": float(np.mean(inward)),
        "knee_inward_at_deepest": float(inward[int(np.argmin(knee))]),
        "knee_inward_bilateral_max": float(np.max(inward_mean)),
        "feet_width_mean": float(np.mean(fw)),
        "feet_width_max": float(np.max(fw)),
        "feet_width_min": float(np.min(fw)),
        "seq_length": float(poses.shape[0]),
        "primary_side_is_right": primary_side,
    }


FEATURE_NAMES = [
    "knee_min",
    "knee_max",
    "knee_range",
    "knee_mean_min",
    "knee_mean_max",
    "knee_mean_range",
    "back_min",
    "back_max",
    "back_range",
    "back_mean_min",
    "back_mean_max",
    "back_mean_range",
    "knee_inward_max",
    "knee_inward_mean",
    "knee_inward_at_deepest",
    "knee_inward_bilateral_max",
    "feet_width_mean",
    "feet_width_max",
    "feet_width_min",
    "seq_length",
    "primary_side_is_right",
]


def load_squat_sequences(
    pickle_path: str | Path,
    include_extra_lab10: bool = False,
) -> list[dict[str, Any]]:
    """
    Load squat sequences from data_3D.pickle.

    Returns list of dicts: subject, lab, label_name, rep, poses (T,3,25), features.
    Drops lab=10 by default (not in paper's 5 squat labels).
    """
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)

    labels = data["labels"]
    poses_all = data["poses"]

    sequences: list[dict[str, Any]] = []
    start = 0
    n = len(labels)
    while start < n:
        end = start + 1
        key = tuple(labels[start][:4])  # act, sub, lab, rep
        while end < n and tuple(labels[end][:4]) == key:
            end += 1

        act, sub, lab_s, rep_s = key
        if act != "SQUAT":
            start = end
            continue
        lab = int(lab_s)
        if lab == 10 and not include_extra_lab10:
            start = end
            continue
        if lab not in SQUAT_LABELS:
            start = end
            continue

        poses = poses_all[start:end]  # (T, 3, 25)
        feats = features_from_sequence(poses)
        sequences.append({
            "subject": str(sub),
            "lab": lab,
            "label_name": SQUAT_LABELS[lab],
            "rep": int(rep_s),
            "n_frames": end - start,
            "poses": poses,
            "features": feats,
        })
        start = end

    return sequences


def sequences_to_xy(
    sequences: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Stack feature matrix X, label ids y, label names, subjects."""
    X = np.array([[s["features"][k] for k in FEATURE_NAMES] for s in sequences], dtype=float)
    y = np.array([s["lab"] for s in sequences], dtype=int)
    names = [s["label_name"] for s in sequences]
    subjects = [s["subject"] for s in sequences]
    return X, y, names, subjects


def subject_split(
    sequences: list[dict[str, Any]],
    train_subjects: list[str] | None = None,
    test_subjects: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    train_subjects = train_subjects or TRAIN_SUBJECTS
    test_subjects = test_subjects or TEST_SUBJECTS
    train = [s for s in sequences if s["subject"] in train_subjects]
    test = [s for s in sequences if s["subject"] in test_subjects]
    return train, test
