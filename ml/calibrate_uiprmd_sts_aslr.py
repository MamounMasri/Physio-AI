"""
Calibrate sit-to-stand (m05) and standing ASLR (m06) thresholds from UI-PRMD Kinect.

Steps: absolute-chain Kinect positions → biomechanical features per episode →
compare correct vs incorrect (binary labels) → suggest live thresholds.

Usage:
    python -m ml.calibrate_uiprmd_sts_aslr
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.ec3d_features import angle_3d
from ml.uiprmd_kinect import (
    L_ANKLE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    R_ANKLE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    load_episode_absolute,
)

CORRECT_ROOT = Path("datasets/ui-prmd/Segmented Movements/Kinect/Positions")
INCORRECT_ROOT = Path("datasets/ui-prmd/Incorrect Segmented Movements/Kinect/Positions")


def torso_lean_from_vertical(hip: np.ndarray, shoulder: np.ndarray) -> float:
    """
    Torso lean vs world vertical (degrees), matching pose_analysis convention.

    Kinect Y is up in absolute frames we inspected. 0° = upright.
    """
    torso = shoulder - hip
    torso_u = torso / (np.linalg.norm(torso) + 1e-9)
    vertical = np.array([0.0, 1.0, 0.0])
    cos = float(np.clip(np.dot(torso_u, vertical), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def hip_flexion_vs_trunk(shoulder: np.ndarray, hip: np.ndarray, knee: np.ndarray) -> float:
    """Angle at hip between shoulder–hip and knee–hip (deg). Larger ≈ more flexed."""
    return angle_3d(shoulder, hip, knee)


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def features_sit_to_stand(abs_pos: np.ndarray) -> dict[str, float]:
    """Per-episode STS features from absolute Kinect positions (T, 22, 3)."""
    T = abs_pos.shape[0]
    knee_l, knee_r, lean = [], [], []
    for t in range(T):
        f = abs_pos[t]
        knee_l.append(angle_3d(f[L_HIP], f[L_KNEE], f[L_ANKLE]))
        knee_r.append(angle_3d(f[R_HIP], f[R_KNEE], f[R_ANKLE]))
        mid_hip = _mid(f[L_HIP], f[R_HIP])
        mid_sh = _mid(f[L_SHOULDER], f[R_SHOULDER])
        # Prefer chest if shoulders noisy; use mid shoulder
        lean.append(torso_lean_from_vertical(mid_hip, mid_sh))

    kl, kr = np.asarray(knee_l), np.asarray(knee_r)
    # Working depth: more flexed of the two (min angle)
    knee_min_series = np.minimum(kl, kr)
    lean_a = np.asarray(lean)

    # Smoothness: mean abs frame-to-frame diff of knee angle (deg/frame)
    if T > 1:
        smoothness = float(np.mean(np.abs(np.diff(knee_min_series))))
    else:
        smoothness = 0.0

    return {
        "knee_min": float(np.min(knee_min_series)),
        "knee_max": float(np.max(knee_min_series)),
        "knee_rom": float(np.max(knee_min_series) - np.min(knee_min_series)),
        "max_torso_lean": float(np.max(lean_a)),
        "mean_torso_lean": float(np.mean(lean_a)),
        "n_frames": float(T),
        "duration_s": float(T) / 30.0,  # Kinect 30 Hz
        "knee_jerkiness": smoothness,
    }


def features_aslr(abs_pos: np.ndarray) -> dict[str, float]:
    """
    Standing active straight leg raise.

    Raised leg = side with larger peak hip flexion (shoulder-hip-knee angle).
    Trunk compensation = max torso lean during the raise.
    """
    T = abs_pos.shape[0]
    flex_l, flex_r, lean, knee_l, knee_r = [], [], [], [], []
    for t in range(T):
        f = abs_pos[t]
        mid_sh = _mid(f[L_SHOULDER], f[R_SHOULDER])
        # Per-side hip flexion using that side's shoulder if available
        flex_l.append(hip_flexion_vs_trunk(f[L_SHOULDER], f[L_HIP], f[L_KNEE]))
        flex_r.append(hip_flexion_vs_trunk(f[R_SHOULDER], f[R_HIP], f[R_KNEE]))
        knee_l.append(angle_3d(f[L_HIP], f[L_KNEE], f[L_ANKLE]))
        knee_r.append(angle_3d(f[R_HIP], f[R_KNEE], f[R_ANKLE]))
        mid_hip = _mid(f[L_HIP], f[R_HIP])
        lean.append(torso_lean_from_vertical(mid_hip, mid_sh))

    fl, fr = np.asarray(flex_l), np.asarray(flex_r)
    # Peak flexion = max angle at hip (more open from upright ≈ larger flexion in this def)
    # Actually shoulder-hip-knee: standing with straight leg ≈ 180°; raising leg decreases
    # OR increases depending on geometry. Use complement: hip flexion = 180 - angle
    # when angle is the interior shoulder-hip-knee.
    # Standing upright: shoulder above hip, knee below hip → angle ~180°
    # Leg raise forward: knee comes forward/up → angle decreases
    # So peak raise = MIN shoulder-hip-knee angle (most flexed)
    peak_l = float(np.min(fl))
    peak_r = float(np.min(fr))
    if peak_l <= peak_r:
        raised = "left"
        peak_hip_angle = peak_l
        peak_flexion = 180.0 - peak_l  # degrees of flexion from straight
        support_lean_at_peak = float(lean[int(np.argmin(fl))])
        raised_knee_at_peak = float(knee_l[int(np.argmin(fl))])
    else:
        raised = "right"
        peak_hip_angle = peak_r
        peak_flexion = 180.0 - peak_r
        support_lean_at_peak = float(lean[int(np.argmin(fr))])
        raised_knee_at_peak = float(knee_r[int(np.argmin(fr))])

    lean_a = np.asarray(lean)
    return {
        "raised_side": 0.0 if raised == "left" else 1.0,
        "peak_hip_angle": peak_hip_angle,  # min shoulder-hip-knee (smaller = higher raise)
        "peak_hip_flexion": peak_flexion,  # 180 - angle
        "max_torso_lean": float(np.max(lean_a)),
        "mean_torso_lean": float(np.mean(lean_a)),
        "torso_lean_at_peak": support_lean_at_peak,
        "raised_knee_at_peak": raised_knee_at_peak,  # should stay near 180 if straight-leg
        "n_frames": float(T),
        "duration_s": float(T) / 30.0,
    }


def load_episodes(movement: int) -> list[dict]:
    rows = []
    for label, root in (("correct", CORRECT_ROOT), ("incorrect", INCORRECT_ROOT)):
        pattern = f"m{movement:02d}_*_positions*.txt"
        for path in sorted(root.glob(pattern)):
            try:
                abs_pos = load_episode_absolute(path)
            except Exception as exc:
                print(f"skip {path}: {exc}")
                continue
            if movement == 5:
                feat = features_sit_to_stand(abs_pos)
            else:
                feat = features_aslr(abs_pos)
            rows.append({"label": label, "path": str(path), **feat})
    return rows


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
    }


def cohens_d(a: list[float], b: list[float]) -> float:
    """Effect size correct vs incorrect (positive = correct higher)."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    nx, ny = len(x), len(y)
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return float((x.mean() - y.mean()) / (pooled + 1e-12))


def report_feature(name: str, rows: list[dict], key: str) -> None:
    co = [r[key] for r in rows if r["label"] == "correct"]
    inc = [r[key] for r in rows if r["label"] == "incorrect"]
    sc, si = _stats(co), _stats(inc)
    d = cohens_d(co, inc)
    # Separation heuristic: |d| >= 0.5 medium, >= 0.8 large; also median gap vs pooled IQR
    print(f"\n  [{key}]")
    print(f"    correct   n={sc['n']:4d}  median={sc['median']:8.2f}  "
          f"mean={sc['mean']:8.2f}  p25–p75={sc['p25']:.1f}–{sc['p75']:.1f}")
    print(f"    incorrect n={si['n']:4d}  median={si['median']:8.2f}  "
          f"mean={si['mean']:8.2f}  p25–p75={si['p25']:.1f}–{si['p75']:.1f}")
    print(f"    Cohen's d (correct−incorrect) = {d:+.3f}")


def suggest_threshold_max(co: list[float], inc: list[float], higher_is_worse: bool) -> tuple[float, float]:
    """
    Suggest a single cutoff. If higher_is_worse (e.g. lean), flag when > thresh.
    Returns (threshold, correct_recall_at_thresh).
    """
    c, i = np.asarray(co), np.asarray(inc)
    best = None
    for t in np.linspace(float(np.percentile(c, 50)), float(np.percentile(i if higher_is_worse else c, 95)), 40):
        if higher_is_worse:
            c_ok = np.mean(c <= t)
            i_hit = np.mean(i > t)
        else:
            c_ok = np.mean(c >= t)
            i_hit = np.mean(i < t)
        score = c_ok + i_hit
        if best is None or score > best[0]:
            best = (score, float(t), float(c_ok), float(i_hit))
    return best[1], best[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movement", type=int, choices=[5, 6], default=None)
    args = parser.parse_args()
    movements = [args.movement] if args.movement else [5, 6]

    for m in movements:
        name = "sit_to_stand" if m == 5 else "standing_aslr"
        print(f"\n{'=' * 60}\n=== m{m:02d} {name} ===")
        rows = load_episodes(m)
        n_c = sum(1 for r in rows if r["label"] == "correct")
        n_i = sum(1 for r in rows if r["label"] == "incorrect")
        print(f"Loaded {len(rows)} episodes (correct={n_c}, incorrect={n_i})")

        if m == 5:
            keys = [
                "knee_min", "knee_rom", "max_torso_lean", "mean_torso_lean",
                "duration_s", "knee_jerkiness",
            ]
        else:
            keys = [
                "peak_hip_flexion", "peak_hip_angle", "max_torso_lean",
                "torso_lean_at_peak", "raised_knee_at_peak", "duration_s",
            ]
        for k in keys:
            report_feature(name, rows, k)

        # Quick threshold suggestions for promising features
        print("\n  --- threshold sketches ---")
        if m == 5:
            for key, higher_worse in [
                ("knee_min", True),   # incorrect may not bend enough → higher min
                ("knee_rom", False),  # incorrect may have less ROM
                ("max_torso_lean", True),
            ]:
                co = [r[key] for r in rows if r["label"] == "correct"]
                inc = [r[key] for r in rows if r["label"] == "incorrect"]
                d = abs(cohens_d(co, inc))
                if d < 0.35:
                    print(f"  {key}: |d|={d:.2f} — WEAK, skip for production")
                    continue
                thr, crecall = suggest_threshold_max(co, inc, higher_worse)
                print(f"  {key}: |d|={d:.2f}  suggested thresh≈{thr:.1f}  "
                      f"correct_kept≈{100*crecall:.0f}%  (higher_worse={higher_worse})")
        else:
            for key, higher_worse in [
                ("peak_hip_flexion", False),  # incorrect may raise less
                ("max_torso_lean", True),
                ("torso_lean_at_peak", True),
                ("raised_knee_at_peak", False),  # bent knee = lower angle
            ]:
                co = [r[key] for r in rows if r["label"] == "correct"]
                inc = [r[key] for r in rows if r["label"] == "incorrect"]
                d = abs(cohens_d(co, inc))
                if d < 0.35:
                    print(f"  {key}: |d|={d:.2f} — WEAK, skip for production")
                    continue
                thr, crecall = suggest_threshold_max(co, inc, higher_worse)
                print(f"  {key}: |d|={d:.2f}  suggested thresh≈{thr:.1f}  "
                      f"correct_kept≈{100*crecall:.0f}%  (higher_worse={higher_worse})")


if __name__ == "__main__":
    main()
