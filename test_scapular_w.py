"""Unit tests for Scapular W Raise (reuses W-phase selection + thresholds)."""

from exercise_config import (
    EXERCISES,
    FRONT_ONLY_EXERCISES,
    SUPPORTED_EXERCISE_NAMES,
    display_name_for,
)
from movement_analysis import segment_reps
from pose_analysis import _evaluate_arm_vw_per_rep, _interpolate_series
from utils import format_result_items


def test_config_wired():
    assert "scapular_w" in SUPPORTED_EXERCISE_NAMES
    assert "scapular_w" in FRONT_ONLY_EXERCISES
    assert "arm_vw" in SUPPORTED_EXERCISE_NAMES  # retained for history
    from exercise_config import SELECTABLE_EXERCISE_NAMES

    assert "scapular_w" in SELECTABLE_EXERCISE_NAMES
    assert "arm_vw" not in SELECTABLE_EXERCISE_NAMES
    ex = EXERCISES["scapular_w"]
    assert ex.display_name == "Scapular W Raise"
    assert ex.rep_signal == "scapular_w"
    assert ex.front_checks == ["elbow_asymmetry_w", "wrist_height_w"]
    assert ex.side_checks == []
    assert abs(ex.thresholds["elbow_asym_max_deg"] - 6.03) < 1e-9
    assert abs(ex.thresholds["wrist_height_min"] - 0.893) < 1e-9
    assert abs(ex.thresholds["w_elevation_min"] - 35.0) < 1e-9
    assert abs(ex.thresholds["w_elevation_max"] - 105.0) < 1e-9
    assert display_name_for("scapular_w") == "Scapular W Raise"


def test_elbow_trough_then_band_w_select():
    """Rep bottoms from elbow troughs; W refined to mid-elev flexed frame."""
    # Synthetic: rest → W → rest. Hang has straight elbows; W flexed mid-elev.
    n = 80
    elev = [10.0] * n
    left = [170.0] * n
    right = [170.0] * n
    wrist = [0.5] * n
    # Peak flexion (trough) at frame 40 with elev in band
    elev[40] = 75.0
    left[40] = right[40] = 85.0
    wrist[40] = 1.2
    # Surrounding frames slightly less flexed
    for i in range(35, 46):
        if i == 40:
            continue
        elev[i] = 70.0
        left[i] = right[i] = 100.0
        wrist[i] = 1.1

    mean_elb = [0.5 * (left[i] + right[i]) for i in range(n)]
    reps = segment_reps(
        mean_elb, mode="trough", value_key="min_elbow_angle",
        min_prominence=20.0, min_distance=20,
    )
    assert len(reps) >= 1
    thresh = EXERCISES["scapular_w"].thresholds
    out = _evaluate_arm_vw_per_rep(reps, left, right, wrist, elev, thresh)
    ok = [r for r in out["per_rep_arm_vw"] if r["w_status"] == "ok"]
    assert ok
    assert ok[0]["w_frame"] == 40
    assert ok[0]["w_elevation"] == 75.0
    assert ok[0]["elbow_asym_ok"] is True
    assert ok[0]["wrist_height_ok"] is True


def test_format_scapular_w():
    result = {
        "exercise": "scapular_w",
        "flags": {"elbow_asymmetry_w_break": False, "wrist_height_w_break": False},
        "metrics": {
            "elbow_asym_max_deg": 6.03,
            "wrist_height_min": 0.893,
            "reps_elbow_asym_ok": 1,
            "reps_elbow_asym_scored": 1,
            "reps_wrist_height_ok": 1,
            "reps_wrist_height_scored": 1,
            "reps_w_skipped": 0,
            "rep_count_confidence": "low",
            "rep_count_note": "Rep counting for Scapular W Raise uses elbow-flexion troughs.",
        },
        "per_rep_scapular_w": [
            {
                "rep_number": 1,
                "w_status": "ok",
                "w_frame": 40,
                "elbow_asym_deg": 2.0,
                "elbow_asym_ok": True,
                "wrist_height": 1.1,
                "wrist_height_ok": True,
            }
        ],
    }
    items = format_result_items(result)
    texts = [i["text"] for i in items]
    assert any("Scapular W Raise" in t for t in texts)
    assert any("Rep 1 (W):" in t for t in texts)
