"""
UI-PRMD Kinect skeletal joints (22) and relative→absolute conversion.

Per Vakanski et al. Table 2 / Fig 2: waist is absolute (Kinect sensor frame);
every other joint is stored relative to its parent in the Kinect hierarchy.
Positions are millimeters; angles are YXZ Euler degrees — required for a
usable absolute skeleton (Brekel stores many bone offsets along local +Y only).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# 0-based indices matching Table 2 Kinect column order
WAIST = 0
SPINE = 1
CHEST = 2
NECK = 3
HEAD = 4
HEAD_TIP = 5
L_COLLAR = 6
L_UPPER_ARM = 7  # ≈ shoulder joint
L_FOREARM = 8    # ≈ elbow
L_HAND = 9
R_COLLAR = 10
R_UPPER_ARM = 11
R_FOREARM = 12
R_HAND = 13
L_UPPER_LEG = 14  # ≈ hip joint
L_LOWER_LEG = 15  # ≈ knee
L_FOOT = 16       # ≈ ankle
L_TOES = 17
R_UPPER_LEG = 18
R_LOWER_LEG = 19
R_FOOT = 20
R_TOES = 21

N_JOINTS = 22

# Aliases for MediaPipe-oriented feature code
L_HIP, R_HIP = L_UPPER_LEG, R_UPPER_LEG
L_KNEE, R_KNEE = L_LOWER_LEG, R_LOWER_LEG
L_ANKLE, R_ANKLE = L_FOOT, R_FOOT
L_SHOULDER, R_SHOULDER = L_UPPER_ARM, R_UPPER_ARM
L_ELBOW, R_ELBOW = L_FOREARM, R_FOREARM
L_WRIST, R_WRIST = L_HAND, R_HAND

# Parent index for each joint (WAIST is root / None)
PARENT: dict[int, int | None] = {
    WAIST: None,
    SPINE: WAIST,
    CHEST: SPINE,
    NECK: CHEST,
    HEAD: NECK,
    HEAD_TIP: HEAD,
    L_COLLAR: CHEST,
    L_UPPER_ARM: L_COLLAR,
    L_FOREARM: L_UPPER_ARM,
    L_HAND: L_FOREARM,
    R_COLLAR: CHEST,
    R_UPPER_ARM: R_COLLAR,
    R_FOREARM: R_UPPER_ARM,
    R_HAND: R_FOREARM,
    L_UPPER_LEG: WAIST,
    L_LOWER_LEG: L_UPPER_LEG,
    L_FOOT: L_LOWER_LEG,
    L_TOES: L_FOOT,
    R_UPPER_LEG: WAIST,
    R_LOWER_LEG: R_UPPER_LEG,
    R_FOOT: R_LOWER_LEG,
    R_TOES: R_FOOT,
}

# Topological order (parents before children)
CHAIN_ORDER = [
    WAIST,
    SPINE,
    CHEST,
    NECK,
    HEAD,
    HEAD_TIP,
    L_COLLAR,
    L_UPPER_ARM,
    L_FOREARM,
    L_HAND,
    R_COLLAR,
    R_UPPER_ARM,
    R_FOREARM,
    R_HAND,
    L_UPPER_LEG,
    L_LOWER_LEG,
    L_FOOT,
    L_TOES,
    R_UPPER_LEG,
    R_LOWER_LEG,
    R_FOOT,
    R_TOES,
]

MOVEMENT_NAMES = {
    1: "deep_squat",
    2: "hurdle_step",
    3: "inline_lunge",
    4: "side_lunge",
    5: "sit_to_stand",
    6: "standing_aslr",
    7: "standing_shoulder_abduction",
    8: "standing_shoulder_extension",
    9: "standing_shoulder_ir_er",
    10: "standing_shoulder_scaption",
}

# MediaPipe PoseLandmark names (conceptual mapping for live checks).
# Shoulder abduction uses collar→upper_arm→forearm→hand ≈ shoulder/elbow/wrist.
KINECT_TO_MEDIAPIPE = {
    WAIST: "mid_hip (avg LEFT_HIP, RIGHT_HIP)",
    SPINE: "(no direct MP; between mid_hip and mid_shoulder)",
    CHEST: "mid_shoulder proxy (avg shoulders) / upper torso",
    NECK: "approx between shoulders / mouth",
    HEAD: "NOSE / between ears",
    L_COLLAR: "(no direct MP; between CHEST and LEFT_SHOULDER)",
    R_COLLAR: "(no direct MP; between CHEST and RIGHT_SHOULDER)",
    L_UPPER_ARM: "LEFT_SHOULDER",
    R_UPPER_ARM: "RIGHT_SHOULDER",
    L_FOREARM: "LEFT_ELBOW",
    R_FOREARM: "RIGHT_ELBOW",
    L_HAND: "LEFT_WRIST",
    R_HAND: "RIGHT_WRIST",
    L_UPPER_LEG: "LEFT_HIP",
    R_UPPER_LEG: "RIGHT_HIP",
    L_LOWER_LEG: "LEFT_KNEE",
    R_LOWER_LEG: "RIGHT_KNEE",
    L_FOOT: "LEFT_ANKLE",
    R_FOOT: "RIGHT_ANKLE",
    L_TOES: "LEFT_FOOT_INDEX",
    R_TOES: "RIGHT_FOOT_INDEX",
}


def load_kinect_positions_file(path: str | bytes) -> np.ndarray:
    """
    Load a Kinect positions txt → (T, 22, 3) relative/raw as stored.

    Correct segmented files are comma-delimited; some incorrect whole-session
    files are whitespace-delimited.
    """
    try:
        raw = np.loadtxt(path, delimiter=",")
    except ValueError:
        raw = np.loadtxt(path)
    raw = np.atleast_2d(raw)
    if raw.shape[1] != N_JOINTS * 3:
        raise ValueError(f"Expected {N_JOINTS * 3} cols, got {raw.shape[1]} in {path}")
    return raw.reshape(raw.shape[0], N_JOINTS, 3)


def load_kinect_angles_file(path: str | bytes) -> np.ndarray:
    """Load Kinect angles txt → (T, 22, 3) YXZ Euler degrees."""
    try:
        raw = np.loadtxt(path, delimiter=",")
    except ValueError:
        raw = np.loadtxt(path)
    raw = np.atleast_2d(raw)
    if raw.shape[1] != N_JOINTS * 3:
        raise ValueError(f"Expected {N_JOINTS * 3} cols, got {raw.shape[1]} in {path}")
    return raw.reshape(raw.shape[0], N_JOINTS, 3)


def _rot_yxz(euler_deg: np.ndarray) -> np.ndarray:
    """YXZ Euler (degrees) → 3×3 rotation matrix (paper convention)."""
    ey, ex, ez = np.radians(euler_deg.astype(float))
    cy, sy = np.cos(ey), np.sin(ey)
    cx, sx = np.cos(ex), np.sin(ex)
    cz, sz = np.cos(ez), np.sin(ez)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return ry @ rx @ rz


def relative_to_absolute(
    rel: np.ndarray,
    angles: np.ndarray | None = None,
) -> np.ndarray:
    """
    Convert Kinect relative positions to absolute sensor-frame coordinates.

    rel / angles: (T, 22, 3) or (22, 3)

    Brekel/Kinect stores many bone offsets along local +Y only (XZ≈0). Without
    angles, legs stay colinear and knee angles falsely read ~180°. When angles
    are provided, each child offset is rotated by the parent's accumulated
    YXZ orientation:  abs[child] = abs[parent] + R_parent @ rel[child].
    """
    single = rel.ndim == 2
    if single:
        rel = rel[np.newaxis, ...]
        if angles is not None:
            angles = angles[np.newaxis, ...]
    t, j, c = rel.shape
    if (j, c) != (N_JOINTS, 3):
        raise ValueError(f"Expected (*, {N_JOINTS}, 3), got {rel.shape}")

    abs_pos = np.zeros_like(rel)
    if angles is None:
        for joint in CHAIN_ORDER:
            parent = PARENT[joint]
            if parent is None:
                abs_pos[:, joint, :] = rel[:, joint, :]
            else:
                abs_pos[:, joint, :] = abs_pos[:, parent, :] + rel[:, joint, :]
        return abs_pos[0] if single else abs_pos

    if angles.shape != rel.shape:
        raise ValueError(f"angles shape {angles.shape} != rel shape {rel.shape}")

    for ti in range(t):
        r_world: dict[int, np.ndarray] = {}
        for joint in CHAIN_ORDER:
            parent = PARENT[joint]
            if parent is None:
                abs_pos[ti, joint, :] = rel[ti, joint, :]
                r_world[joint] = _rot_yxz(angles[ti, joint])
            else:
                r_world[joint] = r_world[parent] @ _rot_yxz(angles[ti, joint])
                abs_pos[ti, joint, :] = (
                    abs_pos[ti, parent, :] + r_world[parent] @ rel[ti, joint, :]
                )
    return abs_pos[0] if single else abs_pos


def limb_length_series(abs_pos: np.ndarray, a: int, b: int) -> np.ndarray:
    """Per-frame Euclidean distance between joints a and b. abs_pos (T, 22, 3)."""
    return np.linalg.norm(abs_pos[:, a, :] - abs_pos[:, b, :], axis=1)


def load_episode_absolute(positions_path: str | Path) -> np.ndarray:
    """Load positions (+ matching angles if present) → absolute (T, 22, 3)."""
    positions_path = Path(positions_path)
    rel = load_kinect_positions_file(positions_path)
    # .../Positions/m05_s01_e01_positions.txt → .../Angles/m05_s01_e01_angles.txt
    # Correct: *_positions.txt → *_angles.txt
    # Incorrect: *_positions_inc.txt → *_angles_inc.txt
    name = positions_path.name.replace("_positions", "_angles")
    angles_path = positions_path.parent.parent / "Angles" / name
    angles = load_kinect_angles_file(angles_path) if angles_path.is_file() else None
    if angles is not None and len(angles) != len(rel):
        n = min(len(angles), len(rel))
        rel, angles = rel[:n], angles[:n]
    return relative_to_absolute(rel, angles)
