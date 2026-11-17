"""
Train a squat-only Random Forest baseline on EC3D hand-engineered features.

Subject-independent split (paper): train Hugues/Isinsu/Sena, test Vidit.

Usage:
    python -m ml.train_squat_classifier
    python -m ml.train_squat_classifier --data datasets/ec3d/data_3D.pickle
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from ml.ec3d_features import (
    FEATURE_NAMES,
    load_squat_sequences,
    sequences_to_xy,
    subject_split,
)
from ml.ec3d_joints import SQUAT_LABELS, TEST_SUBJECTS, TRAIN_SUBJECTS

# Live pipeline thresholds (exercise_config.SQUAT) for sanity comparison
DEPTH_ANGLE_THRESHOLD = 110  # min knee < this ⇒ reached depth
VALGUS_THRESHOLD_RATIO = 0.06  # 2D pixel ratio — order-of-magnitude only vs 3D


LABEL_ORDER = [1, 2, 3, 4, 5]
LABEL_NAMES_ORDERED = [SQUAT_LABELS[i] for i in LABEL_ORDER]


def _print_confusion(cm: np.ndarray) -> None:
    header = "pred→  " + "  ".join(f"{n[:12]:>12}" for n in LABEL_NAMES_ORDERED)
    print(header)
    for i, row in enumerate(cm):
        cells = "  ".join(f"{v:12d}" for v in row)
        print(f"{LABEL_NAMES_ORDERED[i][:12]:>12}  {cells}")


def _feature_importances(clf: RandomForestClassifier) -> list[tuple[str, float]]:
    pairs = sorted(
        zip(FEATURE_NAMES, clf.feature_importances_),
        key=lambda x: -x[1],
    )
    return pairs


def _group_stats(sequences: list[dict], key: str) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for s in sequences:
        buckets[s["label_name"]].append(s["features"][key])
    out = {}
    for name, vals in buckets.items():
        arr = np.asarray(vals)
        out[name] = {
            "n": len(arr),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "max": float(arr.max()),
        }
    return out


def sanity_check_thresholds(sequences: list[dict]) -> None:
    """Compare hand features to hard-coded squat checks conceptually."""
    print("\n" + "=" * 72)
    print("SANITY CHECK vs hard-coded squat thresholds")
    print("=" * 72)
    print(f"Existing depth_angle_threshold = {DEPTH_ANGLE_THRESHOLD}°")
    print(f"  (pipeline: insufficient_depth if min_knee >= {DEPTH_ANGLE_THRESHOLD})")
    print(f"Existing valgus_threshold_px_ratio = {VALGUS_THRESHOLD_RATIO}")
    print("  (2D pixel ratio — not directly comparable to 3D inward ratio)")

    knee_stats = _group_stats(sequences, "knee_min")
    print("\n--- knee_min by label (lower = deeper squat) ---")
    for name in LABEL_NAMES_ORDERED:
        s = knee_stats[name]
        pct_shallow = None
        vals = [x["features"]["knee_min"] for x in sequences if x["label_name"] == name]
        pct_shallow = 100.0 * np.mean(np.asarray(vals) >= DEPTH_ANGLE_THRESHOLD)
        print(
            f"  {name:16s}  n={s['n']:2d}  mean={s['mean']:6.1f}°  "
            f"median={s['median']:6.1f}°  "
            f"% with knee_min≥{DEPTH_ANGLE_THRESHOLD}: {pct_shallow:5.1f}%"
        )

    correct_knee = knee_stats["correct"]["median"]
    shallow_knee = knee_stats["not_low_enough"]["median"]
    print("\nDepth alignment:")
    print(f"  correct median knee_min ≈ {correct_knee:.1f}°")
    print(f"  not_low_enough median knee_min ≈ {shallow_knee:.1f}°")
    if shallow_knee > correct_knee + 5:
        print("  → Model feature separates depth in the expected direction.")
    else:
        print("  → WARNING: not_low_enough is not clearly higher-angle than correct.")

    if shallow_knee < DEPTH_ANGLE_THRESHOLD and correct_knee < DEPTH_ANGLE_THRESHOLD:
        print(
            f"  → Both sit below {DEPTH_ANGLE_THRESHOLD}° on average — our hard threshold "
            "is looser than EC3D's 'not low enough' distinction (many 'shallow' still "
            f"reach <{DEPTH_ANGLE_THRESHOLD}°)."
        )
    elif shallow_knee >= DEPTH_ANGLE_THRESHOLD > correct_knee:
        print(f"  → {DEPTH_ANGLE_THRESHOLD}° roughly bisects correct vs not_low_enough.")
    else:
        print(
            f"  → {DEPTH_ANGLE_THRESHOLD}° does not cleanly separate these EC3D classes; "
            "consider recalibrating if EC3D depth labels match clinical intent."
        )

    inward_stats = _group_stats(sequences, "knee_inward_at_deepest")
    print("\n--- knee_inward_at_deepest by label (higher ≈ more inward) ---")
    for name in LABEL_NAMES_ORDERED:
        s = inward_stats[name]
        print(
            f"  {name:16s}  n={s['n']:2d}  mean={s['mean']:+.3f}  "
            f"median={s['median']:+.3f}  max={s['max']:+.3f}"
        )

    correct_in = inward_stats["correct"]["median"]
    knees_in = inward_stats["knees_inward"]["median"]
    print("\nValgus / knees-inward alignment:")
    print(f"  correct median inward ≈ {correct_in:+.3f}")
    print(f"  knees_inward median inward ≈ {knees_in:+.3f}")
    if knees_in > correct_in:
        print("  → Feature ranks knees_inward above correct (expected direction).")
    else:
        print("  → WARNING: inward feature does not rank knees_inward higher than correct.")

    # Crude: what fraction of knees_inward exceed 95th pct of correct
    correct_vals = np.array(
        [s["features"]["knee_inward_at_deepest"] for s in sequences if s["label_name"] == "correct"]
    )
    ki_vals = np.array(
        [s["features"]["knee_inward_at_deepest"] for s in sequences if s["label_name"] == "knees_inward"]
    )
    thr = float(np.percentile(correct_vals, 90))
    print(f"  Using correct 90th-pct inward ({thr:+.3f}) as a data-driven cutoff:")
    print(f"    knees_inward caught: {100*np.mean(ki_vals >= thr):.0f}%")
    print(f"    correct false-alarm: {100*np.mean(correct_vals >= thr):.0f}%")
    print(
        f"  Live valgus_threshold_px_ratio={VALGUS_THRESHOLD_RATIO} is a 2D pixel heuristic; "
        "treat the 3D inward ratio as a relative signal only until re-tuned on MediaPipe."
    )

    feet_stats = _group_stats(sequences, "feet_width_mean")
    print("\n--- feet_width_mean by label (ankle_dist / hip_width) ---")
    for name in LABEL_NAMES_ORDERED:
        s = feet_stats[name]
        print(
            f"  {name:16s}  n={s['n']:2d}  mean={s['mean']:.3f}  "
            f"median={s['median']:.3f}"
        )
    print(
        f"  feet_too_wide median={feet_stats['feet_too_wide']['median']:.3f} vs "
        f"correct={feet_stats['correct']['median']:.3f}"
    )

    back_stats = _group_stats(sequences, "back_min")
    print("\n--- back_min by label (smaller = more lean) ---")
    for name in LABEL_NAMES_ORDERED:
        s = back_stats[name]
        print(
            f"  {name:16s}  n={s['n']:2d}  mean={s['mean']:6.1f}°  "
            f"median={s['median']:6.1f}°"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("datasets/ec3d/data_3D.pickle"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output_ml_squat/squat_rf_report.json"),
    )
    args = parser.parse_args()

    print("Loading squat sequences from", args.data)
    sequences = load_squat_sequences(args.data, include_extra_lab10=False)
    train_seqs, test_seqs = subject_split(sequences)

    print("\nSubject split (paper Subject 4 held out):")
    print(f"  TRAIN subjects: {TRAIN_SUBJECTS}")
    print(f"  TEST  subjects: {TEST_SUBJECTS}")
    print(f"  (Note: alphabetical EC3D order ≠ 'Hugues,Sena,Vidit'; test is Vidit.)")
    print(f"  train n={len(train_seqs)}, test n={len(test_seqs)}, total={len(sequences)}")

    def _counts(seqs):
        c = defaultdict(int)
        for s in seqs:
            c[s["label_name"]] += 1
        return dict(c)

    print("  train labels:", _counts(train_seqs))
    print("  test  labels:", _counts(test_seqs))

    X_train, y_train, _, _ = sequences_to_xy(train_seqs)
    X_test, y_test, _, _ = sequences_to_xy(test_seqs)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 72)
    print("RANDOM FOREST — Subject-4 (Vidit) test set")
    print("=" * 72)
    print(f"Overall accuracy: {acc:.3f} ({accuracy_score(y_test, y_pred, normalize=False)}"
          f"/{len(y_test)})")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=LABEL_ORDER,
            target_names=LABEL_NAMES_ORDERED,
            digits=3,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
    print("Confusion matrix (rows=true, cols=pred):")
    _print_confusion(cm)

    print("\nFeature importances (descending):")
    importances = _feature_importances(clf)
    for name, imp in importances:
        print(f"  {imp:6.3f}  {name}")

    sanity_check_thresholds(sequences)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "train_subjects": TRAIN_SUBJECTS,
        "test_subjects": TEST_SUBJECTS,
        "n_train": len(train_seqs),
        "n_test": len(test_seqs),
        "accuracy": acc,
        "labels": LABEL_NAMES_ORDERED,
        "confusion_matrix": cm.tolist(),
        "feature_importances": [
            {"feature": n, "importance": float(i)} for n, i in importances
        ],
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=LABEL_ORDER,
            target_names=LABEL_NAMES_ORDERED,
            output_dict=True,
            zero_division=0,
        ),
        "knee_min_by_label": _group_stats(sequences, "knee_min"),
        "knee_inward_at_deepest_by_label": _group_stats(
            sequences, "knee_inward_at_deepest"
        ),
        "feet_width_mean_by_label": _group_stats(sequences, "feet_width_mean"),
        "back_min_by_label": _group_stats(sequences, "back_min"),
        "depth_angle_threshold": DEPTH_ANGLE_THRESHOLD,
        "valgus_threshold_px_ratio": VALGUS_THRESHOLD_RATIO,
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote report → {args.out}")


if __name__ == "__main__":
    main()
