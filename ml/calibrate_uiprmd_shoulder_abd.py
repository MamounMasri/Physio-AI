"""
Calibrate standing shoulder abduction (m07) thresholds from UI-PRMD Kinect.

Features (per episode, working arm = larger peak abduction):
  - peak_abd_torso: upper-arm vs torso-down axis (primary ROM)
  - peak_abd_vert: upper-arm vs world downward vertical
  - max_torso_lean / lean_at_peak: body swing compensation
  - shoulder_hike_norm: shoulder Y rise rest→peak / torso length
  - elbow_min / elbow_at_peak: elbow extension

Usage:
    python -m ml.calibrate_uiprmd_shoulder_abd
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.ec3d_features import angle_3d
from ml.uiprmd_kinect import (
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    load_episode_absolute,
)

CORRECT_ROOT = Path("datasets/ui-prmd/Segmented Movements/Kinect/Positions")
INCORRECT_ROOT = Path("datasets/ui-prmd/Incorrect Segmented Movements/Kinect/Positions")


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def torso_lean_from_vertical(mid_hip: np.ndarray, mid_sh: np.ndarray) -> float:
    torso = mid_sh - mid_hip
    u = torso / (np.linalg.norm(torso) + 1e-9)
    up = np.array([0.0, 1.0, 0.0])
    return float(np.degrees(np.arccos(np.clip(np.dot(u, up), -1.0, 1.0))))


def arm_abduction_vs_vertical(shoulder: np.ndarray, elbow: np.ndarray) -> float:
    """0° = hanging down, 90° ≈ horizontal, →180° overhead."""
    arm = elbow - shoulder
    u = arm / (np.linalg.norm(arm) + 1e-9)
    down = np.array([0.0, -1.0, 0.0])
    return float(np.degrees(np.arccos(np.clip(np.dot(u, down), -1.0, 1.0))))


def arm_abduction_vs_torso(
    mid_hip: np.ndarray,
    mid_sh: np.ndarray,
    shoulder: np.ndarray,
    elbow: np.ndarray,
) -> float:
    """Angle between upper arm and torso-down axis (not a contaminated 3-point hip angle)."""
    torso_down = mid_hip - mid_sh
    arm = elbow - shoulder
    tu = torso_down / (np.linalg.norm(torso_down) + 1e-9)
    au = arm / (np.linalg.norm(arm) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(np.dot(tu, au), -1.0, 1.0))))


def features_shoulder_abduction(abs_pos: np.ndarray) -> dict[str, float]:
    T = abs_pos.shape[0]
    abd_v_l, abd_v_r, abd_t_l, abd_t_r = [], [], [], []
    lean, elbow_l, elbow_r, sh_y_l, sh_y_r = [], [], [], [], []
    torso_lens = []

    for t in range(T):
        f = abs_pos[t]
        mh = _mid(f[L_HIP], f[R_HIP])
        ms = _mid(f[L_SHOULDER], f[R_SHOULDER])
        lean.append(torso_lean_from_vertical(mh, ms))
        abd_v_l.append(arm_abduction_vs_vertical(f[L_SHOULDER], f[L_ELBOW]))
        abd_v_r.append(arm_abduction_vs_vertical(f[R_SHOULDER], f[R_ELBOW]))
        abd_t_l.append(arm_abduction_vs_torso(mh, ms, f[L_SHOULDER], f[L_ELBOW]))
        abd_t_r.append(arm_abduction_vs_torso(mh, ms, f[R_SHOULDER], f[R_ELBOW]))
        elbow_l.append(angle_3d(f[L_SHOULDER], f[L_ELBOW], f[L_WRIST]))
        elbow_r.append(angle_3d(f[R_SHOULDER], f[R_ELBOW], f[R_WRIST]))
        sh_y_l.append(float(f[L_SHOULDER, 1]))
        sh_y_r.append(float(f[R_SHOULDER, 1]))
        torso_lens.append(float(np.linalg.norm(ms - mh)))

    avl, avr = np.asarray(abd_v_l), np.asarray(abd_v_r)
    atl, atr = np.asarray(abd_t_l), np.asarray(abd_t_r)
    if float(avl.max()) >= float(avr.max()):
        abd_v, abd_t = avl, atl
        el = np.asarray(elbow_l)
        shy = np.asarray(sh_y_l)
        raised = 0.0  # left
    else:
        abd_v, abd_t = avr, atr
        el = np.asarray(elbow_r)
        shy = np.asarray(sh_y_r)
        raised = 1.0

    t_peak = int(np.argmax(abd_t))
    rest = abd_t < 30.0
    if int(rest.sum()) < 3:
        rest = np.zeros(T, dtype=bool)
        rest[: max(3, T // 10)] = True
    torso_len = float(np.median(torso_lens))
    hike = float(shy[t_peak] - np.median(shy[rest]))
    lean_a = np.asarray(lean)

    return {
        "raised_side": raised,
        "peak_abd_vert": float(abd_v.max()),
        "peak_abd_torso": float(abd_t.max()),
        "abd_rom": float(abd_t.max() - abd_t.min()),
        "max_torso_lean": float(lean_a.max()),
        "lean_at_peak": float(lean_a[t_peak]),
        "elbow_min": float(el.min()),
        "elbow_at_peak": float(el[t_peak]),
        "elbow_mean": float(el.mean()),
        "shoulder_hike_mm": hike,
        "shoulder_hike_norm": hike / (torso_len + 1e-9),
        "duration_s": float(T) / 30.0,
    }


def load_episodes() -> list[dict]:
    rows = []
    for label, root in (("correct", CORRECT_ROOT), ("incorrect", INCORRECT_ROOT)):
        for path in sorted(root.glob("m07_*_positions*.txt")):
            try:
                abs_pos = load_episode_absolute(path)
            except Exception as exc:
                print(f"skip {path}: {exc}")
                continue
            rows.append({"label": label, "path": str(path), **features_shoulder_abduction(abs_pos)})
    return rows


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
    }


def cohens_d(a: list[float], b: list[float]) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(0.5 * (x.var(ddof=1) + y.var(ddof=1)))
    return float((x.mean() - y.mean()) / (pooled + 1e-12))


def main() -> None:
    rows = load_episodes()
    n_c = sum(1 for r in rows if r["label"] == "correct")
    n_i = sum(1 for r in rows if r["label"] == "incorrect")
    print(f"Loaded {len(rows)} m07 episodes (correct={n_c}, incorrect={n_i})")

    keys = [
        "peak_abd_torso",
        "peak_abd_vert",
        "abd_rom",
        "max_torso_lean",
        "lean_at_peak",
        "elbow_min",
        "elbow_at_peak",
        "elbow_mean",
        "shoulder_hike_norm",
        "duration_s",
    ]
    print("\n=== Feature separation (correct − incorrect) ===")
    for key in keys:
        co = [r[key] for r in rows if r["label"] == "correct"]
        inc = [r[key] for r in rows if r["label"] == "incorrect"]
        sc, si = _stats(co), _stats(inc)
        d = cohens_d(co, inc)
        print(f"\n  [{key}]")
        print(
            f"    correct   median={sc['median']:8.2f}  "
            f"p05–p95={sc['p05']:.1f}–{sc['p95']:.1f}"
        )
        print(
            f"    incorrect median={si['median']:8.2f}  "
            f"p05–p95={si['p05']:.1f}–{si['p95']:.1f}"
        )
        print(f"    Cohen's d = {d:+.3f}")

    print("\n=== Production recommendation ===")
    co = [r["peak_abd_torso"] for r in rows if r["label"] == "correct"]
    inc = [r["peak_abd_torso"] for r in rows if r["label"] == "incorrect"]
    thr = float(np.percentile(co, 5))
    print(
        f"  USE peak_abd_torso >= {thr:.0f}°  "
        f"(keep_correct={100 * np.mean(np.asarray(co) >= thr):.0f}%, "
        f"catch_incorrect={100 * np.mean(np.asarray(inc) < thr):.0f}%)"
    )
    print("  SKIP torso lean (|d|~0.7 but weak catch@95% keep); elbow; shoulder hike")
    print("       (hike is HIGHER in correct — confounded with raise height)")


if __name__ == "__main__":
    main()
