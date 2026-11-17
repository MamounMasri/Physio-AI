"""Unit tests for push-up elbow depth validity gate + pass/fail promotion."""

from pose_analysis import _evaluate_pushup_per_rep

THRESH = {
    "body_line_abs_max": 0.16,
    "elbow_depth_ref_max": 91,
    "elbow_anatomical_floor_deg": 25,
}


def _reps(*bottom_frames):
    return [{"bottom_frame": bf} for bf in bottom_frames]


def test_shallow_reps_fail_depth_when_valid():
    # Spines OK; elbows deliberately shallow (submission #39 pattern)
    scored = [None] * 810
    spine = [0.05] * 810
    scored[747] = 116.9
    scored[803] = 134.3
    out = _evaluate_pushup_per_rep(_reps(747, 803), scored, spine, THRESH)
    assert out["flags"]["insufficient_elbow_depth"] is True
    assert out["flags"]["body_line_break"] is False
    assert out["per_rep_push_up"][0]["elbow_depth_status"] == "fail"
    assert out["per_rep_push_up"][1]["elbow_depth_status"] == "fail"


def test_collapse_angles_skipped_not_pass_or_fail():
    scored = [None] * 410  # None = failed validity gate at frame
    spine = [0.05] * 410
    # Simulate gated series: collapse bottoms are None (not 0.0)
    out = _evaluate_pushup_per_rep(_reps(239, 309, 408), scored, spine, THRESH)
    assert out["flags"]["insufficient_elbow_depth"] is False
    assert out["metrics"]["reps_elbow_depth_skipped"] == 3
    assert out["metrics"]["reps_elbow_depth_scored"] == 0
    for r in out["per_rep_push_up"]:
        assert r["elbow_depth_status"] == "skipped"
        assert r["elbow_depth_ok"] is None


def test_anatomical_floor_belt_and_suspenders():
    # If a collapse angle slips into the scored series, still skip
    scored = [0.0, 0.2, 0.6]
    spine = [0.05, 0.05, 0.05]
    out = _evaluate_pushup_per_rep(_reps(0, 1, 2), scored, spine, THRESH)
    assert out["flags"]["insufficient_elbow_depth"] is False
    assert all(r["elbow_depth_status"] == "skipped" for r in out["per_rep_push_up"])
    assert all(
        r["elbow_depth_skip_reason"] == "anatomical_floor"
        for r in out["per_rep_push_up"]
    )


def test_body_line_pike_unchanged_alongside_depth():
    scored = [144.5, 57.2]
    spine = [0.796, 0.043]
    out = _evaluate_pushup_per_rep(_reps(0, 1), scored, spine, THRESH)
    assert out["flags"]["body_line_break"] is True
    assert out["per_rep_push_up"][0]["body_line_fault"] == "pike"
    assert out["per_rep_push_up"][0]["elbow_depth_status"] == "fail"
    assert out["per_rep_push_up"][1]["body_line_ok"] is True
    assert out["per_rep_push_up"][1]["elbow_depth_status"] == "pass"


def test_mixed_skip_and_fail_counts_only_scored():
    scored = [None, 116.9, 60.0]
    spine = [0.05, 0.05, 0.05]
    out = _evaluate_pushup_per_rep(_reps(0, 1, 2), scored, spine, THRESH)
    assert out["metrics"]["reps_elbow_depth_skipped"] == 1
    assert out["metrics"]["reps_elbow_depth_scored"] == 2
    assert out["metrics"]["reps_elbow_depth_ok"] == 1
    assert out["flags"]["insufficient_elbow_depth"] is True
