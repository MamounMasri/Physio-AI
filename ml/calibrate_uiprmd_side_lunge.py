"""
Calibrate side lunge (m04) thresholds from UI-PRMD Kinect.

View: FRONT — lateral step is frontal-plane; Kinect ankle travel spans X/Z
depending on lab facing, but live MediaPipe should film front-on so
mediolateral displacement and lateral torso lean are visible (same reason
stance width needs front view for squat).

Features compared correct vs incorrect (binary labels):
  - knee_min / knee_rom: weak (|d|≈0.30)
  - lateral step size: weak (|d|<0.25)
  - valgus proxy: noisy / wrong clinical direction under these labels
  - max_torso_lean: strong (d≈−1.19) → production check

Usage:
    python -m ml.calibrate_uiprmd_side_lunge
"""

from __future__ import annotations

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


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def torso_lean_from_vertical(mid_hip: np.ndarray, mid_sh: np.ndarray) -> float:
    torso = mid_sh - mid_hip
    u = torso / (np.linalg.norm(torso) + 1e-9)
    up = np.array([0.0, 1.0, 0.0])
    return float(np.degrees(np.arccos(np.clip(np.dot(u, up), -1.0, 1.0))))


def features_side_lunge(abs_pos: np.ndarray) -> dict[str, float]:
    T = abs_pos.shape[0]
    kl = np.array([
        angle_3d(abs_pos[t, L_HIP], abs_pos[t, L_KNEE], abs_pos[t, L_ANKLE])
        for t in range(T)
    ])
    kr = np.array([
        angle_3d(abs_pos[t, R_HIP], abs_pos[t, R_KNEE], abs_pos[t, R_ANKLE])
        for t in range(T)
    ])
    if float(kl.max() - kl.min()) >= float(kr.max() - kr.min()):
        kseries = kl
        ank = L_ANKLE
    else:
        kseries = kr
        ank = R_ANKLE

    torso = float(np.median([
        np.linalg.norm(
            _mid(abs_pos[t, L_SHOULDER], abs_pos[t, R_SHOULDER])
            - _mid(abs_pos[t, L_HIP], abs_pos[t, R_HIP])
        )
        for t in range(T)
    ]))
    mh = np.array([_mid(abs_pos[t, L_HIP], abs_pos[t, R_HIP]) for t in range(T)])
    rel = abs_pos[:, ank, :] - mh
    ax = 0 if (np.ptp(rel[:, 0]) >= np.ptp(rel[:, 2])) else 2
    lat = rel[:, ax] - rel[0, ax]
    peak_lat_norm = float(np.max(np.abs(lat)) / (torso + 1e-9))

    leans = [
        torso_lean_from_vertical(
            _mid(abs_pos[t, L_HIP], abs_pos[t, R_HIP]),
            _mid(abs_pos[t, L_SHOULDER], abs_pos[t, R_SHOULDER]),
        )
        for t in range(T)
    ]
    return {
        "knee_min": float(kseries.min()),
        "knee_rom": float(kseries.max() - kseries.min()),
        "peak_lat_norm": peak_lat_norm,
        "max_torso_lean": float(max(leans)),
        "duration_s": float(T) / 30.0,
    }


def load_episodes() -> list[dict]:
    rows = []
    for label, root in (("correct", CORRECT_ROOT), ("incorrect", INCORRECT_ROOT)):
        for path in sorted(root.glob("m04_*_positions*.txt")):
            try:
                feat = features_side_lunge(load_episode_absolute(path))
            except Exception as exc:
                print(f"skip {path}: {exc}")
                continue
            rows.append({"label": label, "path": str(path), **feat})
    return rows


def cohens_d(a: list[float], b: list[float]) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(0.5 * (x.var(ddof=1) + y.var(ddof=1)))
    return float((x.mean() - y.mean()) / (pooled + 1e-12))


def main() -> None:
    rows = load_episodes()
    n_c = sum(1 for r in rows if r["label"] == "correct")
    n_i = sum(1 for r in rows if r["label"] == "incorrect")
    print(f"Loaded {len(rows)} m04 episodes (correct={n_c}, incorrect={n_i})")
    print("View recommendation: FRONT (lateral step / lateral lean are frontal-plane).")

    for key in ("knee_min", "knee_rom", "peak_lat_norm", "max_torso_lean", "duration_s"):
        co = [r[key] for r in rows if r["label"] == "correct"]
        inc = [r[key] for r in rows if r["label"] == "incorrect"]
        d = cohens_d(co, inc)
        print(
            f"\n  [{key}] C med={np.median(co):.2f}  I med={np.median(inc):.2f}  "
            f"d={d:+.3f}"
        )

    co = np.array([r["max_torso_lean"] for r in rows if r["label"] == "correct"])
    inc = np.array([r["max_torso_lean"] for r in rows if r["label"] == "incorrect"])
    thr = float(np.percentile(co, 90))
    print("\n=== Production recommendation ===")
    print(
        f"  USE max_torso_lean <= {thr:.0f}°  "
        f"(keep_correct={100 * np.mean(co <= thr):.0f}%, "
        f"catch_incorrect={100 * np.mean(inc > thr):.0f}%)"
    )
    print("  SKIP knee depth / lateral step / valgus — weak or wrong-direction under binary labels")


if __name__ == "__main__":
    main()
