"""
Calibrate live plank spine-alignment thresholds from EC3D distributions.

Plank is a hold (not reps). Per sequence we summarize the signed hip deviation
from the shoulder–ankle line across all frames (median / mean), then compare
correct vs arched_back vs hunch_back.

EC3D poses are hip-centered + spine-aligned, so raw Z-deviation for "correct"
is offset from geometric zero. Thresholds are therefore taken from
relative-to-correct clinical deviations (same spread applied around 0 for live
2D, where a straight plank should sit near zero).

Usage:
    python -m ml.calibrate_plank_thresholds
    python -m ml.calibrate_plank_thresholds --data datasets/ec3d/data_3D.pickle
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from ml.ec3d_joints import L_ANKLE, L_HIP, L_SHOULDER, R_ANKLE, R_HIP, R_SHOULDER

# Paper Table 1 plank instruction ids in data_3D.pickle
PLANK_LABELS = {
    1: "correct",
    7: "arched_back",
    8: "hunch_back",
}


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a + b)


def signed_spine_deviation_3d(shoulder: np.ndarray, hip: np.ndarray, ankle: np.ndarray) -> float:
    """
    Raw signed hip distance from shoulder–ankle line / torso length.

    Uses the vertical (Z-up) component of the rejection: hip_z − line_z.
    Positive = hip above the chord in EC3D's Z-up frame.
    """
    axis = ankle - shoulder
    al2 = float(np.dot(axis, axis)) + 1e-12
    t = float(np.clip(np.dot(hip - shoulder, axis) / al2, 0.0, 1.0))
    on_line = shoulder + t * axis
    torso = float(np.linalg.norm(hip - shoulder)) + 1e-9
    return float(hip[2] - on_line[2]) / torso


def clinical_signed_from_raw(raw: float, correct_raw_median: float) -> float:
    """
    Map EC3D raw Z-deviation onto the live clinical convention.

    Clinical / threshold convention:
      − = sagging / arched_back
      + = piking / hunch_back
      ~0 = correct

    On EC3D (relative to the correct-class median raw Z):
      clinical = correct_raw_median − raw
    separates labels as arched < 0 < hunch. Live 2D uses the same sign
    around geometric zero (no hip-centering offset).
    """
    return correct_raw_median - raw


def load_plank_sequences(pickle_path: str | Path) -> list[dict]:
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
        if act == "Plank" and lab in PLANK_LABELS:
            sequences.append({
                "subject": str(sub),
                "lab": lab,
                "label_name": PLANK_LABELS[lab],
                "rep": int(rep_s),
                "poses": poses_all[start:end],
            })
        start = end
    return sequences


def features_for_plank(poses: np.ndarray) -> dict[str, float]:
    """Per-frame signed deviations → sequence median/mean (hold summary)."""
    vals = []
    for t in range(len(poses)):
        f = poses[t]
        sh = _mid(f[:, L_SHOULDER], f[:, R_SHOULDER])
        hp = _mid(f[:, L_HIP], f[:, R_HIP])
        an = _mid(f[:, L_ANKLE], f[:, R_ANKLE])
        vals.append(signed_spine_deviation_3d(sh, hp, an))
    arr = np.asarray(vals, dtype=float)
    return {
        "raw_median": float(np.median(arr)),
        "raw_mean": float(np.mean(arr)),
        "n_frames": float(len(arr)),
    }


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=float)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p95": float(np.percentile(a, 95)),
    }


def suggest_band(clinical_by_label: dict[str, np.ndarray]) -> dict:
    """
    Search asymmetric band around 0: arched if < -ta, hunch if > th.
    Score = correct-in-band + arched-below + hunch-above (each 0–1).
    """
    co = clinical_by_label["correct"]
    ar = clinical_by_label["arched_back"]
    hu = clinical_by_label["hunch_back"]
    best = None
    for ta in np.arange(0.01, 0.12, 0.005):
        for th in np.arange(0.01, 0.20, 0.005):
            cin = float(np.mean((co >= -ta) & (co <= th)))
            arc = float(np.mean(ar < -ta))
            huc = float(np.mean(hu > th))
            score = cin + arc + huc
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "arched_max": -float(ta),
                    "hunch_min": float(th),
                    "correct_in_band": cin,
                    "arched_recall": arc,
                    "hunch_recall": huc,
                }
    return best or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate plank spine thresholds from EC3D.")
    parser.add_argument(
        "--data",
        type=str,
        default="datasets/ec3d/data_3D.pickle",
        help="Path to EC3D data_3D.pickle",
    )
    args = parser.parse_args()

    sequences = load_plank_sequences(args.data)
    rows = []
    for seq in sequences:
        feat = features_for_plank(seq["poses"])
        rows.append({**feat, "label": seq["label_name"], "subject": seq["subject"]})

    print(f"Plank sequences: {len(rows)}")
    for name in ("correct", "arched_back", "hunch_back"):
        n = sum(1 for r in rows if r["label"] == name)
        print(f"  {name}: {n}")

    print("\n=== Raw signed Z-dev (hip−line)/torso — per-sequence median ===")
    print("(EC3D Z-up; correct is offset from 0 due to hip-centering)")
    raw_by = {}
    for name in ("correct", "arched_back", "hunch_back"):
        vals = [r["raw_median"] for r in rows if r["label"] == name]
        raw_by[name] = np.asarray(vals, dtype=float)
        s = _stats(vals)
        print(
            f"  {name:14s} n={s['n']:3d}  median={s['median']:+.4f}  "
            f"mean={s['mean']:+.4f}  p25={s['p25']:+.4f}  p75={s['p75']:+.4f}"
        )

    correct_raw_median = float(np.median(raw_by["correct"]))
    print(f"\nCorrect-class raw median (reference): {correct_raw_median:+.4f}")

    print("\n=== Clinical signed = correct_raw_median − raw ===")
    print("Convention: − = arched (sag / hip toward floor), + = hunch (pike); ~0 = correct")
    clinical_by = {}
    for name in ("correct", "arched_back", "hunch_back"):
        clin = clinical_signed_from_raw(raw_by[name], correct_raw_median)
        clinical_by[name] = clin
        s = _stats(clin.tolist())
        print(
            f"  {name:14s} n={s['n']:3d}  median={s['median']:+.4f}  "
            f"mean={s['mean']:+.4f}  p25={s['p25']:+.4f}  p75={s['p75']:+.4f}"
        )

    band = suggest_band(clinical_by)
    print("\n=== Suggested band (clinical, around 0) ===")
    print(
        f"  arched if signed < {band['arched_max']:+.3f}  "
        f"(recall {100 * band['arched_recall']:.0f}%)"
    )
    print(
        f"  hunch  if signed > {band['hunch_min']:+.3f}  "
        f"(recall {100 * band['hunch_recall']:.0f}%)"
    )
    print(
        f"  correct in [{band['arched_max']:+.3f}, {band['hunch_min']:+.3f}]  "
        f"({100 * band['correct_in_band']:.0f}%)"
    )
    print(f"  score={band['score']:.2f} (max 3.0)")

    # Live config recommendation: slightly widen for 2D noise
    live_arched = round(band["arched_max"] - 0.005, 3)
    live_hunch = round(band["hunch_min"] + 0.01, 3)
    print("\n=== Recommended live thresholds (exercise_config PLANK) ===")
    print(f"  spine_dev_arched_max: {live_arched}")
    print(f"  spine_dev_hunch_min:  {live_hunch}")
    print(
        "\nLive 2D uses the same clinical sign (image y-down: + = hip below line) "
        "without the EC3D raw offset — geometric zero ≈ correct."
    )
    print(
        "EC3D capture used 4 cameras in a ring; arched/hunch are sagittal mistakes. "
        "Live app: side view required; front view not used for plank."
    )


if __name__ == "__main__":
    main()
