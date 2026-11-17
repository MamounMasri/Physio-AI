"""
Calibrate live lunge depth / knee-over-toe thresholds from EC3D distributions.

Same approach as the squat sanity checks in train_squat_classifier.py:
extract hand features per sequence, compare label groups, suggest cutoffs.
Does not train a classifier.

Usage:
    python -m ml.calibrate_lunge_thresholds
    python -m ml.calibrate_lunge_thresholds --data datasets/ec3d/data_3D.pickle
"""

from __future__ import annotations

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.ec3d_features import knee_angles_sequence
from ml.ec3d_joints import L_ANKLE, L_HIP, L_KNEE, NECK, R_ANKLE, R_HIP, R_KNEE

# Paper Table 1 lunge instruction ids in data_3D.pickle
LUNGE_LABELS = {
    1: "correct",
    4: "not_low_enough",
    6: "knee_passes_toe",
}


def _joint(frame_xyz: np.ndarray, idx: int) -> np.ndarray:
    return frame_xyz[:, idx]


def _infer_sagittal_axis(poses_list: list[np.ndarray]) -> int:
    """Horizontal axis with largest ankle travel (vertical = Neck from MidHip)."""
    neck_mean = np.mean([p[:, :, NECK].mean(0) for p in poses_list[:40]], axis=0)
    vertical = int(np.argmax(np.abs(neck_mean)))
    horiz = [a for a in (0, 1, 2) if a != vertical]
    travel = {}
    for ax in horiz:
        vals = []
        for p in poses_list:
            vals.append(
                max(float(np.ptp(p[:, ax, L_ANKLE])), float(np.ptp(p[:, ax, R_ANKLE])))
            )
        travel[ax] = float(np.mean(vals))
    return max(travel, key=travel.get)


def load_lunge_sequences(pickle_path: str | Path) -> list[dict]:
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    labels, poses_all = data["labels"], data["poses"]

    sequences: list[dict] = []
    start = 0
    n = len(labels)
    while start < n:
        end = start + 1
        key = tuple(labels[start][:4])
        while end < n and tuple(labels[end][:4]) == key:
            end += 1
        act, sub, lab_s, rep_s = key
        lab = int(lab_s)
        if act == "Lunges" and lab in LUNGE_LABELS:
            sequences.append({
                "subject": str(sub),
                "lab": lab,
                "label_name": LUNGE_LABELS[lab],
                "rep": int(rep_s),
                "poses": poses_all[start:end],
            })
        start = end
    return sequences


def features_for_lunge(poses: np.ndarray, sagittal: int) -> dict[str, float | str]:
    """
    Working-leg knee_min + knee-past-ankle ratio at deepest frame.

    Working leg = side with larger knee ROM (matches squat / live convention).
    Knee-over-toe proxy: horizontal knee−ankle projected onto hip→ankle (foot)
    direction, normalized by shank length. Positive = knee further toward toes.
    """
    lk, rk = knee_angles_sequence(poses)
    if float(np.ptp(lk)) >= float(np.ptp(rk)):
        side = "left"
        knee_series = lk
        ki, ai, hi = L_KNEE, L_ANKLE, L_HIP
    else:
        side = "right"
        knee_series = rk
        ki, ai, hi = R_KNEE, R_ANKLE, R_HIP

    bottom = int(np.argmin(knee_series))
    f = poses[bottom]
    kn, an, hp = _joint(f, ki), _joint(f, ai), _joint(f, hi)
    shank = float(np.linalg.norm(kn - an)) + 1e-9
    horiz = kn[[0, 1]] - an[[0, 1]]
    foot_dir = an[[0, 1]] - hp[[0, 1]]
    foot_u = foot_dir / (np.linalg.norm(foot_dir) + 1e-9)
    along_foot = float(np.dot(horiz, foot_u))

    return {
        "working_side": side,
        "knee_min": float(knee_series[bottom]),
        "kot_along_foot_ratio": along_foot / shank,
        "sagittal_knee_ankle_ratio": float(kn[sagittal] - an[sagittal]) / shank,
    }


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def _print_group_table(title: str, by_label: dict[str, list[float]], unit: str = "") -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    hdr = (
        f"{'label':18s} {'n':>3} {'mean':>8} {'median':>8} {'min':>8} "
        f"{'p25':>8} {'p75':>8} {'p90':>8} {'max':>8}"
    )
    print(hdr)
    for name in ("correct", "not_low_enough", "knee_passes_toe"):
        s = _stats(by_label[name])
        print(
            f"{name:18s} {s['n']:3d} {s['mean']:8.3f}{unit} {s['median']:8.3f}{unit} "
            f"{s['min']:8.3f}{unit} {s['p25']:8.3f}{unit} {s['p75']:8.3f}{unit} "
            f"{s['p90']:8.3f}{unit} {s['max']:8.3f}{unit}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("datasets/ec3d/data_3D.pickle"),
    )
    args = parser.parse_args()

    sequences = load_lunge_sequences(args.data)
    print(f"Loaded {len(sequences)} lunge sequences from {args.data}")
    print(
        "By label:",
        {n: sum(1 for s in sequences if s["label_name"] == n) for n in LUNGE_LABELS.values()},
    )

    sagittal = _infer_sagittal_axis([s["poses"] for s in sequences])
    print(f"Using sagittal axis index {sagittal} for side-view proxies")

    rows = []
    for s in sequences:
        feats = features_for_lunge(s["poses"], sagittal)
        rows.append({**feats, "label_name": s["label_name"], "subject": s["subject"]})

    by_knee: dict[str, list[float]] = defaultdict(list)
    by_kot: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_knee[r["label_name"]].append(float(r["knee_min"]))
        by_kot[r["label_name"]].append(float(r["kot_along_foot_ratio"]))

    _print_group_table(
        "STEP 1: Working-knee min angle at bottom (lower = deeper)",
        by_knee,
        unit="°",
    )
    c = np.asarray(by_knee["correct"])
    sh = np.asarray(by_knee["not_low_enough"])
    print("\nDepth separation (correct vs not_low_enough):")
    print(
        f"  correct median={np.median(c):.1f}°  "
        f"not_low_enough median={np.median(sh):.1f}°  "
        f"gap={np.median(sh) - np.median(c):.1f}°"
    )
    print(f"  midpoint of medians: {0.5 * (np.median(c) + np.median(sh)):.1f}°")
    print(
        f"  correct p05={np.percentile(c, 5):.1f}° "
        f"p90={np.percentile(c, 90):.1f}° p95={np.percentile(c, 95):.1f}°"
    )
    for thr in (80.0, 85.0, 86.5, 87.5, 90.0, 100.0):
        print(
            f"  depth_max={thr:.1f}° → correct FA (>{thr})={100 * np.mean(c > thr):5.1f}%  "
            f"shallow caught={100 * np.mean(sh > thr):5.1f}%"
        )

    _print_group_table(
        "STEP 2: Knee-past-toe ratio at bottom (along hip→ankle / shank)",
        by_kot,
    )
    co = np.asarray(by_kot["correct"])
    kt = np.asarray(by_kot["knee_passes_toe"])
    print("\nKnee-tracking separation (correct vs knee_passes_toe):")
    print(
        f"  correct median={np.median(co):+.3f}  "
        f"knee_passes_toe median={np.median(kt):+.3f}  "
        f"gap={np.median(kt) - np.median(co):+.3f}"
    )
    for thr in (0.15, 0.25, 0.30, 0.35, 0.40, 0.45):
        print(
            f"  kot>{thr:.2f} → correct FA={100 * np.mean(co > thr):5.1f}%  "
            f"knee_passes_toe caught={100 * np.mean(kt > thr):5.1f}%"
        )

    print("\n=== Suggested live thresholds (forward-lunge / EC3D-calibrated) ===")
    print(
        f"  knee_depth_min ≈ {np.percentile(c, 5):.0f}°  "
        f"(below correct distribution; no EC3D too-deep label)"
    )
    print(
        f"  knee_depth_max ≈ {np.percentile(c, 90):.0f}–{np.percentile(c, 95):.0f}°  "
        f"(near correct upper tail / shallow separation)"
    )
    print(
        f"  knee_over_toe_ratio ≈ {np.percentile(co, 90):.2f}  "
        f"(correct 90th pct along-foot; 3D→2D transfer still approximate)"
    )
    print(
        "  NOTE: EC3D lunges are a single forward-style pattern — reverse lunges "
        "may need a separate, likely wider depth band once labeled reverse footage exists."
    )


if __name__ == "__main__":
    main()
