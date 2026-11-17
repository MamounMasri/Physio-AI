"""
Plot per-frame knee and back angles from pose_analysis output.

Reads output/frame_angles.csv and saves output/angle_plot.png.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt


def load_csv(csv_path):
    frames, knee_angles, lean_angles, valgus_flags = [], [], [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append(int(row["frame"]))
            knee_angles.append(float(row["knee_angle"]) if row["knee_angle"] else float("nan"))
            # Prefer new vertical-referenced lean; fall back to legacy hip angle column
            lean_key = "torso_lean_angle" if "torso_lean_angle" in row else "back_angle"
            lean_angles.append(float(row[lean_key]) if row.get(lean_key) else float("nan"))
            valgus_flags.append(row["knee_valgus_flag"].lower() == "true")
    return frames, knee_angles, lean_angles, valgus_flags


def plot_angles(csv_path, output_path):
    frames, knee_angles, lean_angles, valgus_flags = load_csv(csv_path)
    valgus_frames = [f for f, flag in zip(frames, valgus_flags) if flag]

    fig, (ax_knee, ax_back) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax_knee.plot(frames, knee_angles, color="steelblue", linewidth=1.5, label="Knee angle")
    ax_knee.set_ylabel("Knee angle (deg)")
    ax_knee.set_title("Squat angle analysis")
    ax_knee.grid(True, alpha=0.3)
    ax_knee.legend(loc="upper right")

    ax_back.plot(frames, lean_angles, color="darkorange", linewidth=1.5, label="Torso lean (from vertical)")
    ax_back.axhline(y=45, color="gray", linestyle="--", linewidth=1, label="Lean threshold (45°)")
    ax_back.set_xlabel("Frame")
    ax_back.set_ylabel("Torso lean (deg)")
    ax_back.grid(True, alpha=0.3)
    ax_back.legend(loc="upper right")

    for frame in valgus_frames:
        ax_knee.axvline(x=frame, color="red", alpha=0.4, linewidth=0.8)
        ax_back.axvline(x=frame, color="red", alpha=0.4, linewidth=0.8)

    if valgus_frames:
        ax_knee.plot([], [], color="red", alpha=0.6, linewidth=2, label="Knee valgus flag")
        ax_knee.legend(loc="upper right")

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot squat angles from frame_angles.csv")
    parser.add_argument("--csv", default="output/frame_angles.csv")
    parser.add_argument("--output", default="output/angle_plot.png")
    args = parser.parse_args()
    plot_angles(args.csv, args.output)
