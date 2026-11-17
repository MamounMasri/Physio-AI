"""Tests for patient plain-language result summaries (no digits)."""

import re

from patient_result_summary import assert_no_digits, build_patient_result_paragraph


def test_all_pass_squat():
    text = build_patient_result_paragraph({
        "exercise": "squat",
        "exercise_type": "reps",
        "flags": {
            "insufficient_depth": False,
            "excessive_forward_lean": False,
            "knee_valgus": False,
        },
        "metrics": {},
        "rep_count": 5,
    })
    assert_no_digits(text)
    assert "solid" in text.lower() or "nice work" in text.lower()
    assert "deeper" not in text.lower()


def test_pushup_failures_and_skips():
    text = build_patient_result_paragraph({
        "exercise": "push_up",
        "exercise_type": "reps",
        "flags": {
            "body_line_break": True,
            "insufficient_elbow_depth": True,
        },
        "metrics": {
            "reps_body_line_ok": 9,
            "total_reps": 15,
            "reps_elbow_depth_ok": 8,
            "reps_elbow_depth_scored": 12,
            "reps_elbow_depth_skipped": 3,
            "elbow_depth_severity": "pass_fail",
        },
    })
    assert_no_digits(text)
    assert "straight line" in text.lower()
    assert "side-on" in text.lower()
    assert "°" not in text
    assert "%" not in text


def test_abduction_physio_target():
    text = build_patient_result_paragraph({
        "exercise": "standing_shoulder_abduction",
        "flags": {"insufficient_arm_abduction": True},
        "metrics": {
            "reps_full_abduction": 1,
            "total_reps": 3,
            "threshold_source": "physio_assigned",
            "arm_abduction_min_peak": 147,
            "max_arm_abduction": 134,
        },
    })
    assert_no_digits(text)
    assert "physiotherapist" in text.lower()
    assert "147" not in text and "134" not in text


def test_plank_hold():
    text = build_patient_result_paragraph({
        "exercise": "plank",
        "exercise_type": "hold",
        "flags": {"arched_back": True, "hunch_back": False},
        "metrics": {"pct_hold_correct": 40},
    })
    assert_no_digits(text)
    assert "hips" in text.lower()


def test_custom_check_label():
    text = build_patient_result_paragraph({
        "exercise": "custom_6",
        "is_custom": True,
        "flags": {"custom_check_7": True},
        "custom_check_results": [{
            "check_key": "custom_check_7",
            "label": "Knee depth",
            "failed": True,
            "severity": "pass_fail",
            "aggregate_value": 55.7,
        }],
        "metrics": {},
    })
    assert_no_digits(text)
    assert "knee depth" in text.lower()
    assert "55" not in text


def test_scapular_evenness():
    text = build_patient_result_paragraph({
        "exercise": "scapular_w",
        "flags": {
            "elbow_asymmetry_w_break": False,
            "wrist_height_w_break": False,
        },
        "metrics": {
            "reps_elbow_asym_ok": 7,
            "reps_elbow_asym_scored": 7,
            "reps_wrist_height_ok": 7,
            "reps_wrist_height_scored": 7,
        },
        "per_rep_scapular_w": [],
    })
    assert_no_digits(text)
    assert "evenly" in text.lower() or "hands" in text.lower()


def test_no_digits_guard_on_many_shapes():
    digit = re.compile(r"\d")
    samples = [
        {"exercise": "squat", "flags": {"insufficient_depth": True}, "metrics": {"min_knee_angle": 71.1}},
        {"exercise": "plank", "exercise_type": "hold", "flags": {}, "metrics": {"pct_hold_correct": 92.5}},
        {"exercise": "side_lunge", "flags": {"excessive_torso_lean": True}, "metrics": {"total_reps": 4, "reps_in_range": 2, "knee_depth_in_range": False}},
    ]
    for r in samples:
        t = build_patient_result_paragraph(r)
        assert not digit.search(t), t
