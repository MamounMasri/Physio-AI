"""Unit tests for Arm VW W-phase selection + evaluation (no MediaPipe)."""

from pose_analysis import (
    _evaluate_arm_vw_per_rep,
    _select_arm_vw_w_frame,
    bilateral_elbow_asymmetry_deg,
    wrist_height_normalized,
)
from movement_analysis import segment_arm_vw_cycles
from exercise_config import EXERCISES, FRONT_ONLY_EXERCISES, SUPPORTED_EXERCISE_NAMES
from utils import format_result_items, count_flagged_issues

THRESH = {
    "elbow_asym_max_deg": 6.03,
    "wrist_height_min": 0.893,
    "w_elevation_min": 35.0,
    "w_elevation_max": 105.0,
}


def test_config_wired():
    assert "arm_vw" in SUPPORTED_EXERCISE_NAMES
    assert "arm_vw" in FRONT_ONLY_EXERCISES
    # Archived from new selection; still fully resolvable for history.
    from exercise_config import ARCHIVED_BUILTIN_EXERCISES, SELECTABLE_EXERCISE_NAMES, get_exercise

    assert "arm_vw" in ARCHIVED_BUILTIN_EXERCISES
    assert "arm_vw" not in SELECTABLE_EXERCISE_NAMES
    assert get_exercise("arm_vw").name == "arm_vw"
    ex = EXERCISES["arm_vw"]
    assert ex.rep_signal == "arm_elevation_cycle"
    assert ex.front_checks == ["elbow_asymmetry_w", "wrist_height_w"]
    assert abs(ex.thresholds["elbow_asym_max_deg"] - 6.03) < 1e-9
    assert abs(ex.thresholds["wrist_height_min"] - 0.893) < 1e-9
    assert abs(ex.thresholds["w_elevation_min"] - 35.0) < 1e-9
    assert abs(ex.thresholds["w_elevation_max"] - 105.0) < 1e-9


def test_primitives():
    assert bilateral_elbow_asymmetry_deg(80, 90) == 10
    # higher hand (smaller y) → larger height
    h = wrist_height_normalized([100, 50], [100, 100], [100, 200])
    assert abs(h - 1.5) < 1e-6


def test_select_w_prefers_flexed_mid_elev_over_hang():
    # Hang at f5 (elev 5°, elbows straight); true W at f10 (elev 75°, flexed)
    elev = [140.0] * 20
    left = [170.0] * 20
    right = [170.0] * 20
    elev[5], left[5], right[5] = 5.0, 175.0, 175.0
    elev[10], left[10], right[10] = 75.0, 90.0, 92.0
    elev[15] = 140.0
    w_f, skip = _select_arm_vw_w_frame(0, 19, elev, left, right, 35.0, 105.0)
    assert skip is None
    assert w_f == 10


def test_select_w_skips_when_only_hang_in_cycle():
    elev = [5.0] * 20
    left = [170.0] * 20
    right = [170.0] * 20
    elev[0] = elev[19] = 140.0  # peaks only at ends; mid is hang
    w_f, skip = _select_arm_vw_w_frame(0, 19, elev, left, right, 35.0, 105.0)
    assert w_f is None
    assert skip == "no_valid_w_frame"


def test_peak_to_peak_cycles():
    # Two peaks with a valley between → one cycle
    elev = [50.0] * 100
    elev[20] = 140.0
    elev[60] = 135.0
    elev[40] = 10.0
    cycles = segment_arm_vw_cycles(elev, min_prominence=20.0, min_distance=10)
    assert len(cycles) == 1
    assert cycles[0]["start_frame"] == 20
    assert cycles[0]["end_frame"] == 60


def test_asym_fail_and_wrist_pass_with_w_selection():
    # One peak-to-peak cycle; W must be chosen at flexed mid-elev frame 10
    reps = [{"start_frame": 0, "bottom_frame": 10, "end_frame": 20}]
    left = [170.0] * 21
    right = [170.0] * 21
    wrist = [1.0] * 21
    elev = [140.0] * 21
    # hang would be wrong W
    elev[5], left[5], right[5], wrist[5] = 5.0, 175.0, 175.0, 0.4
    # true W: flexed, mid elev, slight asym fail
    elev[10], left[10], right[10], wrist[10] = 75.0, 60.0, 75.0, 1.05
    elev[0] = elev[20] = 160.0

    out = _evaluate_arm_vw_per_rep(reps, left, right, wrist, elev, THRESH)
    assert out["per_rep_arm_vw"][0]["w_status"] == "ok"
    assert out["per_rep_arm_vw"][0]["w_frame"] == 10
    assert out["per_rep_arm_vw"][0]["w_elevation"] == 75.0
    assert out["per_rep_arm_vw"][0]["elbow_asym_ok"] is False
    assert out["flags"]["elbow_asymmetry_w_break"] is True
    assert out["metrics"]["reps_w_detected"] == 1
    assert out["metrics"]["reps_w_skipped"] == 0


def test_skip_cycle_without_valid_w():
    reps = [{"start_frame": 0, "bottom_frame": 5, "end_frame": 10}]
    elev = [140.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 140.0]
    left = [170.0] * 11
    right = [170.0] * 11
    wrist = [0.5] * 11
    out = _evaluate_arm_vw_per_rep(reps, left, right, wrist, elev, THRESH)
    assert out["per_rep_arm_vw"][0]["w_status"] == "skipped"
    assert out["per_rep_arm_vw"][0]["elbow_asym_ok"] is None
    assert out["flags"]["elbow_asymmetry_w_break"] is False
    assert out["metrics"]["reps_w_skipped"] == 1
    assert out["metrics"]["reps_elbow_asym_scored"] == 0


def test_format_result_items():
    result = {
        "exercise": "arm_vw",
        "flags": {
            "elbow_asymmetry_w_break": True,
            "wrist_height_w_break": False,
        },
        "metrics": {
            "elbow_asym_max_deg": 6.03,
            "wrist_height_min": 0.893,
            "reps_elbow_asym_ok": 1,
            "reps_elbow_asym_scored": 2,
            "reps_wrist_height_ok": 2,
            "reps_wrist_height_scored": 2,
            "reps_w_skipped": 1,
            "rep_count_confidence": "low",
            "rep_count_note": "Rep counting for Shoulder Y-W Raise is lower confidence.",
        },
        "per_rep_arm_vw": [
            {
                "rep_number": 1,
                "w_status": "ok",
                "w_frame": 10,
                "elbow_asym_deg": 12.0,
                "elbow_asym_ok": False,
                "wrist_height": 1.0,
                "wrist_height_ok": True,
            },
            {
                "rep_number": 2,
                "w_status": "ok",
                "w_frame": 30,
                "elbow_asym_deg": 3.0,
                "elbow_asym_ok": True,
                "wrist_height": 1.05,
                "wrist_height_ok": True,
            },
            {
                "rep_number": 3,
                "w_status": "skipped",
                "w_frame": None,
                "w_skip_reason": "no_valid_w_frame",
                "elbow_asym_ok": None,
                "wrist_height_ok": None,
            },
        ],
    }
    items = format_result_items(result)
    texts = [i["text"] for i in items]
    assert any("(W):" in t for t in texts)
    assert any("W not detected — skipped" in t for t in texts)
    assert any("rep(s) skipped" in t for t in texts)
    assert not any("Rep 3 (W):" in t for t in texts)
    kinds = {i["kind"] for i in items}
    assert "fail" in kinds and "pass" in kinds and "info" in kinds
    assert count_flagged_issues(result) == 1
    assert any("lower confidence" in i["text"] for i in items)
