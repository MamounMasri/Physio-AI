"""
Calibrate standing shoulder extension (m08) from UI-PRMD Kinect.

View: SIDE — extension is sagittal (arm behind the body). Front view would
foreshorten the forward/back arc the same way side view foreshortens abduction.

Peak upper-arm vs torso-down (abduction-style) separates poorly (|d|≈0.26)
because flexion and extension both raise that angle. Sagittal-behind angle
separates better (|d|≈0.46) but still noisy under binary labels.

Usage:
    python -m ml.calibrate_uiprmd_shoulder_ext
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ml.uiprmd_kinect import (
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    load_episode_absolute,
)

CORRECT_ROOT = Path("datasets/ui-prmd/Segmented Movements/Kinect/Positions")
INCORRECT_ROOT = Path("datasets/ui-prmd/Incorrect Segmented Movements/Kinect/Positions")


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def features_extension(abs_pos: np.ndarray) -> dict[str, float]:
    T = abs_pos.shape[0]
    best_ang = -1.0
    best_sag = -1.0
    for sh, el in ((L_SHOULDER, L_ELBOW), (R_SHOULDER, R_ELBOW)):
        angs, sags = [], []
        for t in range(T):
            mh = _mid(abs_pos[t, L_HIP], abs_pos[t, R_HIP])
            ms = _mid(abs_pos[t, L_SHOULDER], abs_pos[t, R_SHOULDER])
            torso_up = ms - mh
            torso_down = -torso_up
            arm = abs_pos[t, el] - abs_pos[t, sh]
            tu = torso_down / (np.linalg.norm(torso_down) + 1e-9)
            au = arm / (np.linalg.norm(arm) + 1e-9)
            ang = float(np.degrees(np.arccos(np.clip(np.dot(tu, au), -1.0, 1.0))))
            lateral = abs_pos[t, R_SHOULDER] - abs_pos[t, L_SHOULDER]
            forward = np.cross(torso_up, lateral)
            fn = np.linalg.norm(forward) + 1e-9
            fu = forward / fn
            behind = float(-np.dot(au, fu)) > 0
            lat_u = lateral / (np.linalg.norm(lateral) + 1e-9)
            arm_sag = au - np.dot(au, lat_u) * lat_u
            arm_sag = arm_sag / (np.linalg.norm(arm_sag) + 1e-9)
            sag = float(np.degrees(np.arccos(np.clip(np.dot(arm_sag, tu), -1.0, 1.0))))
            angs.append(ang)
            sags.append(sag if behind else 0.0)
        if max(angs) > best_ang:
            best_ang = float(max(angs))
            best_sag = float(max(sags))
    return {
        "peak_extension_3d": best_ang,
        "peak_extension_sagittal": best_sag,
        "duration_s": float(T) / 30.0,
    }


def load_episodes() -> list[dict]:
    rows = []
    for label, root in (("correct", CORRECT_ROOT), ("incorrect", INCORRECT_ROOT)):
        for path in sorted(root.glob("m08_*_positions*.txt")):
            try:
                feat = features_extension(load_episode_absolute(path))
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
    print(f"Loaded {len(rows)} m08 episodes")
    print("View recommendation: SIDE (sagittal arm path behind the torso).")

    for key in ("peak_extension_3d", "peak_extension_sagittal"):
        co = [r[key] for r in rows if r["label"] == "correct"]
        inc = [r[key] for r in rows if r["label"] == "incorrect"]
        d = cohens_d(co, inc)
        print(
            f"\n  [{key}] C med={np.median(co):.1f}  I med={np.median(inc):.1f}  "
            f"d={d:+.3f}"
        )
        c = np.asarray(co)
        i = np.asarray(inc)
        thr = float(np.percentile(c, 10))
        print(
            f"  suggested default >= {thr:.0f}° (p10): "
            f"keep_C={100 * np.mean(c >= thr):.0f}% catch_I={100 * np.mean(i < thr):.0f}%"
        )

    print("\n=== Production recommendation ===")
    print("  Wire ROM check with LOW confidence default (sagittal p10 ≈ 21°).")
    print("  Prefer physio/patient configurable target — binary labels are noisy here.")


if __name__ == "__main__":
    main()
