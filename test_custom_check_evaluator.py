"""
Hand-crafted unit tests for custom_check_evaluator.

No video, no MediaPipe — only known coordinates and expected math.
Run: python -m pytest test_custom_check_evaluator.py -v
  or: python test_custom_check_evaluator.py
"""

from __future__ import annotations

import math
import sys

from custom_check_evaluator import (
    evaluate_check_sequence,
    evaluate_compare,
    evaluate_sample,
    measure_axis_angle_points,
    measure_distance_ratio_points,
    measure_joint_angle_points,
    measure_line_deviation_points,
)


def _approx(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) <= tol


def _report(name: str, passed: bool, detail: str) -> bool:
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}] {name}: {detail}")
    return passed


# ---------------------------------------------------------------------------
# 1. joint_angle
# ---------------------------------------------------------------------------

def test_joint_angle() -> list[tuple[str, bool]]:
    print("\n=== 1. joint_angle ===")
    results = []

    # Right angle: (0,1) — (0,0) — (1,0) → 90°
    ang = measure_joint_angle_points((0.0, 1.0), (0.0, 0.0), (1.0, 0.0))
    ok = ang is not None and _approx(ang, 90.0)
    results.append((
        "right_angle_90",
        _report("right angle", ok, f"got {ang}, expected 90"),
    ))

    # Straight line: (-1,0) — (0,0) — (1,0) → 180°
    ang = measure_joint_angle_points((-1.0, 0.0), (0.0, 0.0), (1.0, 0.0))
    ok = ang is not None and _approx(ang, 180.0)
    results.append((
        "straight_180",
        _report("straight line", ok, f"got {ang}, expected 180"),
    ))

    # Acute 45°: (1,0) — (0,0) — (1,1)
    # ba=(1,0), bc=(1,1); cos = 1/√2 → 45°
    ang = measure_joint_angle_points((1.0, 0.0), (0.0, 0.0), (1.0, 1.0))
    ok = ang is not None and _approx(ang, 45.0)
    results.append((
        "acute_45",
        _report("acute 45°", ok, f"got {ang}, expected 45"),
    ))

    # Missing landmark
    ang = measure_joint_angle_points((0.0, 0.0), None, (1.0, 0.0))
    ok = ang is None
    results.append((
        "missing_returns_none",
        _report("missing vertex → None", ok, f"got {ang}"),
    ))

    return results


# ---------------------------------------------------------------------------
# 2. axis_angle
# ---------------------------------------------------------------------------

def test_axis_angle() -> list[tuple[str, bool]]:
    print("\n=== 2. axis_angle ===")
    results = []
    empty = {}

    # Straight up in image coords (y down): from (0,10) to (0,0) → vector (0,-10)
    # vs image_vertical_up (0,-1) → 0°
    ang = measure_axis_angle_points(
        (0.0, 10.0), (0.0, 0.0), "image_vertical_up", empty
    )
    ok = ang is not None and _approx(ang, 0.0)
    results.append((
        "vertical_up_0",
        _report("segment straight up vs vertical", ok, f"got {ang}, expected 0"),
    ))

    # 45°: from (0,0) to (1,-1) → vector (1,-1); angle with (0,-1)
    # cos = (0+1)/(√2 * 1) = 1/√2 → 45°
    ang = measure_axis_angle_points(
        (0.0, 0.0), (1.0, -1.0), "image_vertical_up", empty
    )
    ok = ang is not None and _approx(ang, 45.0)
    results.append((
        "forty_five_vs_vertical",
        _report("45° vs image_vertical_up", ok, f"got {ang}, expected 45"),
    ))

    # torso_down: mid_shoulder (0,0), mid_hip (0,10) → torso_down = (0,10)
    # Arm hanging parallel: shoulder (0,0) → elbow (0,5) → angle 0° with torso_down
    lm = {
        "left_shoulder": (-10.0, 0.0),
        "right_shoulder": (10.0, 0.0),
        "left_hip": (-10.0, 10.0),
        "right_hip": (10.0, 10.0),
    }
    ang = measure_axis_angle_points(
        (0.0, 0.0), (0.0, 5.0), "torso_down", lm
    )
    ok = ang is not None and _approx(ang, 0.0)
    results.append((
        "hanging_arm_vs_torso_down_0",
        _report("hanging arm vs torso_down", ok, f"got {ang}, expected 0"),
    ))

    # Arm horizontal: (0,0)→(5,0) vs torso_down (0,1) → 90°
    ang = measure_axis_angle_points(
        (0.0, 0.0), (5.0, 0.0), "torso_down", lm
    )
    ok = ang is not None and _approx(ang, 90.0)
    results.append((
        "horizontal_arm_vs_torso_down_90",
        _report("horizontal arm vs torso_down", ok, f"got {ang}, expected 90"),
    ))

    return results


# ---------------------------------------------------------------------------
# 3. line_deviation (inward + signed — carefully verify signs)
# ---------------------------------------------------------------------------

def test_line_deviation() -> list[tuple[str, bool]]:
    print("\n=== 3. line_deviation ===")
    results = []

    # Vertical line from (0,0) to (0,10). Point on line (0,5) → 0
    lm_base = {
        "left_hip": (-10.0, 0.0),
        "right_hip": (10.0, 0.0),
    }
    # mid_hip = (0, 0)
    dev = measure_line_deviation_points(
        (0.0, 5.0),
        (0.0, 0.0),
        (0.0, 10.0),
        normalize_by="segment",
        direction="unsigned",
        landmarks=lm_base,
    )
    ok = dev is not None and _approx(dev, 0.0)
    results.append((
        "on_line_unsigned_0",
        _report("point on line → unsigned 0", ok, f"got {dev}"),
    ))

    # Point at (3,5), line (0,0)-(0,10), segment len=10
    # perp distance = 3; unsigned / segment = 3/10 = 0.3
    # Wait: unsigned returns abs(cross)/ab_len/scale with scale=segment_len=10
    # cross = 0*(5-0) - 10*(3-0) = -30; abs/10 = 3; /scale 10 = 0.3
    dev = measure_line_deviation_points(
        (3.0, 5.0),
        (0.0, 0.0),
        (0.0, 10.0),
        normalize_by="segment",
        direction="unsigned",
        landmarks=lm_base,
    )
    ok = dev is not None and _approx(dev, 0.3)
    results.append((
        "offset_unsigned_0_3",
        _report("offset 3px / seg10 → 0.3", ok, f"got {dev}, expected 0.3"),
    ))

    # Signed: point to the RIGHT of A→B (downward vertical).
    # A=(0,0), B=(0,10), P=(3,5)
    # cross = 0*(5-0) - 10*(3-0) = -30 < 0 → signed negative (right of directed line)
    # |perp|=3, signed = -3/10/10 = -0.3 with scale=segment
    # Actually (cross/ab_len)/scale = (-30/10)/10 = -0.3
    dev = measure_line_deviation_points(
        (3.0, 5.0),
        (0.0, 0.0),
        (0.0, 10.0),
        normalize_by="segment",
        direction="signed",
        landmarks=lm_base,
    )
    ok = dev is not None and _approx(dev, -0.3)
    results.append((
        "signed_right_of_line_negative",
        _report(
            "point right of A→B → signed negative",
            ok,
            f"got {dev}, expected -0.3 (left of directed line would be +)",
        ),
    ))

    # Point to the LEFT of A→B: P=(-3,5) → cross = +30 → signed +0.3
    dev = measure_line_deviation_points(
        (-3.0, 5.0),
        (0.0, 0.0),
        (0.0, 10.0),
        normalize_by="segment",
        direction="signed",
        landmarks=lm_base,
    )
    ok = dev is not None and _approx(dev, 0.3)
    results.append((
        "signed_left_of_line_positive",
        _report(
            "point left of A→B → signed positive",
            ok,
            f"got {dev}, expected +0.3",
        ),
    ))

    # --- inward (valgus-style) ---
    # Right leg: hip (10,0), ankle (10,20), mid_hip at x=0.
    # Knee on line (10,10) → inward 0
    # Hip width = 20 (left -10, right 10)
    lm_valgus = {
        "left_hip": (-10.0, 0.0),
        "right_hip": (10.0, 0.0),
    }
    # On the line
    dev = measure_line_deviation_points(
        (10.0, 10.0),
        (10.0, 0.0),  # hip
        (10.0, 20.0),  # ankle
        normalize_by="hip_width",
        direction="inward",
        landmarks=lm_valgus,
    )
    ok = dev is not None and _approx(dev, 0.0)
    results.append((
        "inward_on_line_0",
        _report("knee on hip–ankle line → inward 0", ok, f"got {dev}"),
    ))

    # Knee medial (toward mid at x=0): (10-4, 10)=(6,10)
    # line_x at y=10 = 10; raw = 6-10 = -4
    # to_mid = 0 - 10 = -10 < 0 → flip: signed_in = -4 * (-1) = +4
    # / hip_width(20) = 0.2  → POSITIVE = inward (toward midline) ✓
    dev = measure_line_deviation_points(
        (6.0, 10.0),
        (10.0, 0.0),
        (10.0, 20.0),
        normalize_by="hip_width",
        direction="inward",
        landmarks=lm_valgus,
    )
    ok = dev is not None and _approx(dev, 0.2)
    results.append((
        "inward_medial_positive",
        _report(
            "right knee toward midline → inward POSITIVE 0.2",
            ok,
            f"got {dev}, expected +0.2",
        ),
    ))

    # Knee lateral (away from mid): (14,10)
    # raw = 14-10 = +4; to_mid < 0 → signed_in = +4 * (-1) = -4
    # /20 = -0.2 → NEGATIVE = outward ✓
    dev = measure_line_deviation_points(
        (14.0, 10.0),
        (10.0, 0.0),
        (10.0, 20.0),
        normalize_by="hip_width",
        direction="inward",
        landmarks=lm_valgus,
    )
    ok = dev is not None and _approx(dev, -0.2)
    results.append((
        "inward_lateral_negative",
        _report(
            "right knee away from midline → inward NEGATIVE -0.2",
            ok,
            f"got {dev}, expected -0.2",
        ),
    ))

    # Left leg mirror: hip (-10,0), ankle (-10,20), knee medial (-6,10)
    # line_x=-10; raw=-6-(-10)=+4; to_mid=0-(-10)=+10>0 → signed_in=+4
    # /20 = +0.2 inward ✓
    dev = measure_line_deviation_points(
        (-6.0, 10.0),
        (-10.0, 0.0),
        (-10.0, 20.0),
        normalize_by="hip_width",
        direction="inward",
        landmarks=lm_valgus,
    )
    ok = dev is not None and _approx(dev, 0.2)
    results.append((
        "inward_left_leg_medial_positive",
        _report(
            "left knee toward midline → inward POSITIVE 0.2",
            ok,
            f"got {dev}, expected +0.2",
        ),
    ))

    return results


# ---------------------------------------------------------------------------
# 4. distance_ratio
# ---------------------------------------------------------------------------

def test_distance_ratio() -> list[tuple[str, bool]]:
    print("\n=== 4. distance_ratio ===")
    results = []

    # num = 6 (0,0)-(6,0); den = 2 (0,0)-(0,2) → ratio 3
    r = measure_distance_ratio_points(
        (0.0, 0.0), (6.0, 0.0), (0.0, 0.0), (0.0, 2.0)
    )
    ok = r is not None and _approx(r, 3.0)
    results.append((
        "ratio_3",
        _report("6/2 = 3", ok, f"got {r}, expected 3"),
    ))

    # Identical segments → 1
    r = measure_distance_ratio_points(
        (0.0, 0.0), (3.0, 4.0), (10.0, 10.0), (13.0, 14.0)
    )
    ok = r is not None and _approx(r, 1.0)
    results.append((
        "ratio_1",
        _report("equal lengths → 1", ok, f"got {r}, expected 1"),
    ))

    return results


# ---------------------------------------------------------------------------
# 5. compare operators + boundaries
# ---------------------------------------------------------------------------

def test_compare() -> list[tuple[str, bool]]:
    print("\n=== 5. compare operators ===")
    results = []

    cases = [
        ("lt_below", {"op": "lt", "threshold": 10}, 9.0, True),
        ("lt_at_threshold", {"op": "lt", "threshold": 10}, 10.0, False),
        ("lt_above", {"op": "lt", "threshold": 10}, 10.1, False),
        ("gt_above", {"op": "gt", "threshold": 10}, 10.1, True),
        ("gt_at_threshold", {"op": "gt", "threshold": 10}, 10.0, False),
        ("gt_below", {"op": "gt", "threshold": 10}, 9.9, False),
        ("between_inside", {"op": "between", "min": 75, "max": 120}, 95.0, True),
        ("between_at_min", {"op": "between", "min": 75, "max": 120}, 75.0, True),
        ("between_at_max", {"op": "between", "min": 75, "max": 120}, 120.0, True),
        ("between_below_min", {"op": "between", "min": 75, "max": 120}, 74.9, False),
        ("between_above_max", {"op": "between", "min": 75, "max": 120}, 120.1, False),
    ]
    for name, cmp, val, expected in cases:
        got = evaluate_compare(val, cmp)
        ok = got is expected
        results.append((
            name,
            _report(name, ok, f"value={val} compare={cmp} → {got}, expected {expected}"),
        ))
    return results


# ---------------------------------------------------------------------------
# 6. gate → skip (not fail)
# ---------------------------------------------------------------------------

def test_gate() -> list[tuple[str, bool]]:
    print("\n=== 6. gate (skip when gate fails) ===")
    results = []

    # Knee nearly straight (~180°) — gate requires angle < 150 → gate fails → skip
    landmarks = {
        "left_hip": (0.0, 0.0),
        "left_knee": (0.0, 10.0),
        "left_ankle": (0.0, 20.0),  # colinear → 180°
        # Dummy point for a line_deviation we never reach if gated
        "right_hip": (20.0, 0.0),
        "right_knee": (15.0, 10.0),  # would look "inward" if scored
        "right_ankle": (20.0, 20.0),
    }
    gate = {
        "primitive": "joint_angle",
        "joints": {
            "proximal": "left_hip",
            "vertex": "left_knee",
            "distal": "left_ankle",
        },
        "compare": {"op": "lt", "threshold": 150},
    }
    # Primary check: anything — if gate skips we never fail
    sample = evaluate_sample(
        primitive="joint_angle",
        joints={
            "proximal": "left_hip",
            "vertex": "left_knee",
            "distal": "left_ankle",
        },
        compare={"op": "between", "min": 0, "max": 90},  # would FAIL if scored (180°)
        severity="pass_fail",
        landmarks=landmarks,
        gate=gate,
        tracked_side="left",
    )
    ok = sample.status == "skipped" and sample.reason == "gate_failed" and sample.passed is None
    results.append((
        "gate_failed_skips_not_fails",
        _report(
            "straight knee: gate fails → skipped (not fail)",
            ok,
            f"status={sample.status} reason={sample.reason} passed={sample.passed}",
        ),
    ))

    # Same check without gate → would fail (180 not in 0–90)
    sample2 = evaluate_sample(
        primitive="joint_angle",
        joints={
            "proximal": "left_hip",
            "vertex": "left_knee",
            "distal": "left_ankle",
        },
        compare={"op": "between", "min": 0, "max": 90},
        severity="pass_fail",
        landmarks=landmarks,
        gate=None,
        tracked_side="left",
    )
    ok = sample2.status == "fail" and sample2.passed is False
    results.append((
        "ungated_would_fail",
        _report(
            "same sample without gate → fail (sanity)",
            ok,
            f"status={sample2.status} value={sample2.value}",
        ),
    ))

    # Missing landmark → skip
    sample3 = evaluate_sample(
        primitive="joint_angle",
        joints={
            "proximal": "left_hip",
            "vertex": "left_knee",
            "distal": "left_ankle",
        },
        compare={"op": "lt", "threshold": 100},
        severity="pass_fail",
        landmarks={"left_hip": (0.0, 0.0), "left_knee": (0.0, 1.0)},  # no ankle
        gate=None,
        tracked_side="left",
    )
    ok = sample3.status == "skipped" and sample3.reason is not None and "missing" in sample3.reason
    results.append((
        "missing_landmark_skips",
        _report(
            "missing ankle → skipped",
            ok,
            f"status={sample3.status} reason={sample3.reason}",
        ),
    ))

    # Gate passes (flexed knee) → sample is scored
    flexed = {
        "left_hip": (0.0, 0.0),
        "left_knee": (0.0, 10.0),
        "left_ankle": (10.0, 10.0),  # 90°
    }
    sample4 = evaluate_sample(
        primitive="joint_angle",
        joints={
            "proximal": "left_hip",
            "vertex": "left_knee",
            "distal": "left_ankle",
        },
        compare={"op": "between", "min": 80, "max": 100},
        severity="pass_fail",
        landmarks=flexed,
        gate=gate,
        tracked_side="left",
    )
    ok = sample4.status == "pass" and sample4.value is not None and _approx(sample4.value, 90.0)
    results.append((
        "gate_passes_then_scores",
        _report(
            "flexed knee: gate allows → scored pass @90°",
            ok,
            f"status={sample4.status} value={sample4.value}",
        ),
    ))

    return results


# ---------------------------------------------------------------------------
# 7. evaluate_when
# ---------------------------------------------------------------------------

def _frame_with_knee_flexion(flex_t: float) -> dict:
    """
    Left knee angle from straight (flex_t=0 → 180°) to right angle (flex_t=1 → 90°).

    hip (0,0), knee (0,10), ankle interpolates (0,20) → (10,10).
    """
    t = float(flex_t)
    ankle = (10.0 * t, 20.0 - 10.0 * t)
    return {
        "left_hip": (0.0, 0.0),
        "left_knee": (0.0, 10.0),
        "left_ankle": ankle,
        "right_hip": (20.0, 0.0),
        "right_knee": (20.0, 10.0),
        "right_ankle": (20.0, 20.0),
    }


def test_evaluate_when() -> list[tuple[str, bool]]:
    print("\n=== 7. evaluate_when ===")
    results = []

    # flex_t: 0, 0.5, 1.0, 0.5, 0 → angles 180°, ~143°, 90°, ~143°, 180°
    # Bottom (most flexed) at frame 2 (90°); peaks at frames 0 and 4 (180°)
    frames = [_frame_with_knee_flexion(t) for t in (0.0, 0.5, 1.0, 0.5, 0.0)]
    angles = [
        measure_joint_angle_points(f["left_hip"], f["left_knee"], f["left_ankle"])
        for f in frames
    ]
    print(f"    synthetic angles: {[round(a, 1) for a in angles]}")

    joints = {
        "proximal": "left_hip",
        "vertex": "left_knee",
        "distal": "left_ankle",
    }
    compare = {"op": "between", "min": 80, "max": 100}

    # rep_bottom at frame 2 → 90° → pass
    bottom = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare=compare,
        severity="pass_fail",
        evaluate_when="rep_bottom",
        frames=frames,
        tracked_side="left",
        reps=[{"bottom_frame": 2}],
    )
    s0 = bottom.samples[0]
    ok = (
        s0.frame_index == 2
        and s0.status == "pass"
        and s0.value is not None
        and _approx(s0.value, 90.0)
    )
    results.append((
        "rep_bottom_picks_frame_2",
        _report(
            "rep_bottom → frame 2 @90° pass",
            ok,
            f"frame={s0.frame_index} status={s0.status} value={s0.value}",
        ),
    ))

    # Peak at frame 0 (180°) — gt 170 → pass
    peak = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare={"op": "gt", "threshold": 170},
        severity="pass_fail",
        evaluate_when="rep_peak",
        frames=frames,
        tracked_side="left",
        extremum_frames=[0],
    )
    s1 = peak.samples[0]
    ok = (
        s1.frame_index == 0
        and s1.status == "pass"
        and s1.value is not None
        and _approx(s1.value, 180.0, tol=1e-3)
    )
    results.append((
        "rep_peak_picks_frame_0",
        _report(
            "rep_peak → frame 0 @180° pass (gt 170)",
            ok,
            f"frame={s1.frame_index} status={s1.status} value={s1.value}",
        ),
    ))

    # Wrong frame for bottom should fail between 80–100
    wrong = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare=compare,
        severity="pass_fail",
        evaluate_when="rep_bottom",
        frames=frames,
        tracked_side="left",
        extremum_frames=[0],
    )
    ok = wrong.samples[0].status == "fail" and wrong.failed is True
    results.append((
        "rep_bottom_wrong_frame_fails",
        _report(
            "rep_bottom at frame 0 (180°) → fail (sanity)",
            ok,
            f"status={wrong.samples[0].status} value={wrong.samples[0].value} "
            f"failed={wrong.failed}",
        ),
    ))

    # hold_median: values 180, 90, 180 → median 180
    hold_frames = [
        _frame_with_knee_flexion(0.0),   # 180
        _frame_with_knee_flexion(1.0),   # 90
        _frame_with_knee_flexion(0.0),   # 180
    ]
    hold = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare={"op": "gt", "threshold": 100},
        severity="pass_fail",
        evaluate_when="hold_median",
        frames=hold_frames,
        tracked_side="left",
    )
    ok = (
        hold.aggregate_value is not None
        and _approx(hold.aggregate_value, 180.0, tol=1e-3)
        and hold.failed is False
        and hold.samples[-1].status == "pass"
        and hold.samples[-1].reason == "hold_median"
    )
    results.append((
        "hold_median_180",
        _report(
            "hold_median of [180,90,180] = 180 → pass gt 100",
            ok,
            f"median={hold.aggregate_value} failed={hold.failed} "
            f"last={hold.samples[-1]}",
        ),
    ))

    # hold_median fail case: median 90, require gt 100
    hold2 = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare={"op": "gt", "threshold": 100},
        severity="pass_fail",
        evaluate_when="hold_median",
        frames=[
            _frame_with_knee_flexion(1.0),
            _frame_with_knee_flexion(1.0),
            _frame_with_knee_flexion(1.0),
        ],
        tracked_side="left",
    )
    ok = (
        hold2.aggregate_value is not None
        and _approx(hold2.aggregate_value, 90.0)
        and hold2.failed is True
        and hold2.samples[-1].status == "fail"
    )
    results.append((
        "hold_median_fail",
        _report(
            "hold_median of [90,90,90] = 90 → fail gt 100",
            ok,
            f"median={hold2.aggregate_value} failed={hold2.failed}",
        ),
    ))

    # every_frame: lt 100 → only the 90° frame passes
    every = evaluate_check_sequence(
        primitive="joint_angle",
        joints=joints,
        compare={"op": "lt", "threshold": 100},
        severity="pass_fail",
        evaluate_when="every_frame",
        frames=frames,
        tracked_side="left",
    )
    n_pass = sum(1 for s in every.samples if s.status == "pass")
    n_fail = sum(1 for s in every.samples if s.status == "fail")
    ok = len(every.samples) == 5 and n_pass == 1 and n_fail == 4 and every.failed is True
    results.append((
        "every_frame_mix",
        _report(
            "every_frame: 1 pass / 4 fail",
            ok,
            f"n={len(every.samples)} pass={n_pass} fail={n_fail} "
            f"failed={every.failed} values={[round(s.value,1) if s.value else None for s in every.samples]}",
        ),
    ))

    return results


def main() -> int:
    print("Custom check evaluator — hand-crafted coordinate tests")
    print("=" * 60)
    all_results: list[tuple[str, bool]] = []
    all_results.extend(test_joint_angle())
    all_results.extend(test_axis_angle())
    all_results.extend(test_line_deviation())
    all_results.extend(test_distance_ratio())
    all_results.extend(test_compare())
    all_results.extend(test_gate())
    all_results.extend(test_evaluate_when())

    print("\n" + "=" * 60)
    n_pass = sum(1 for _, p in all_results if p)
    n_fail = sum(1 for _, p in all_results if not p)
    print(f"TOTAL: {n_pass} passed, {n_fail} failed out of {len(all_results)}")
    if n_fail:
        print("Failed cases:")
        for name, p in all_results:
            if not p:
                print(f"  - {name}")
        return 1
    print("All hand-crafted cases passed.")
    return 0


# pytest discovery
def test_all_hand_crafted():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
