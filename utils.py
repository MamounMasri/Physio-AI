import os
from datetime import date, datetime, timedelta, timezone
from typing import Any

from flask import abort

from exercise_config import INFORMATIONAL_FLAG_KEYS, threshold_source_label
from models import ExerciseAssignment, ExerciseSubmission, User

HIGH_PAIN_THRESHOLD = 7
HIGH_PAIN_LOOKBACK_DAYS = 7


def patient_belongs_to_physio(patient: User | None, physio: User) -> bool:
    """True when ``patient`` is a patient row assigned to ``physio``."""
    return (
        patient is not None
        and patient.role == "patient"
        and patient.physio_id == physio.id
    )


def can_view_submission(user, submission):
    if submission is None:
        return False
    if user.role == "physio":
        patient = submission.patient
        return patient_belongs_to_physio(patient, user)
    if user.role == "patient" and submission.patient_id == user.id:
        return True
    return False


def require_submission_access(user, submission):
    if submission is None:
        abort(404)
    if not can_view_submission(user, submission):
        abort(403)


def can_view_assignment(user, assignment):
    """True when user may see this assignment (roster / ownership)."""
    if assignment is None:
        return False
    if user.role == "physio":
        patient = assignment.patient
        return (
            assignment.physio_id == user.id
            and patient_belongs_to_physio(patient, user)
        )
    if user.role == "patient" and assignment.patient_id == user.id:
        return True
    return False


def require_assignment_access(user, assignment):
    if assignment is None:
        abort(404)
    if not can_view_assignment(user, assignment):
        abort(403)


def parse_optional_scale(raw: str | None, *, field_label: str) -> int | None:
    """Parse optional 0–10 self-report. Empty/missing → None (not reported)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_label} must be a whole number from 0 to 10.") from exc
    if value < 0 or value > 10:
        raise ValueError(f"{field_label} must be between 0 and 10.")
    return value


def format_scale_display(value: int | None) -> str:
    """Human label for a 0–10 scale — never conflate None with 0."""
    if value is None:
        return "Not reported"
    return str(int(value))


def high_pain_submissions_for_patient(
    patient_id: int,
    *,
    as_of: date | None = None,
    lookback_days: int = HIGH_PAIN_LOOKBACK_DAYS,
    threshold: int = HIGH_PAIN_THRESHOLD,
    tz=timezone.utc,
    unreviewed_only: bool = True,
) -> list[ExerciseSubmission]:
    """
    High-pain submissions for a patient (newest first).

    By default only returns rows that still need physio attention
    (``pain_reviewed_at`` is null). Lookback is unused when ``unreviewed_only``
    is True — reviewed rows stay cleared permanently.
    """
    rows = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id)
        .filter(ExerciseSubmission.pain_level.isnot(None))
        .filter(ExerciseSubmission.pain_level >= threshold)
        .order_by(ExerciseSubmission.created_at.desc())
        .all()
    )
    if unreviewed_only:
        return [s for s in rows if s.pain_reviewed_at is None]

    as_of = as_of or datetime.now(tz).date()
    window_start = as_of - timedelta(days=max(0, lookback_days - 1))
    flagged = []
    for s in rows:
        if not s.created_at:
            continue
        if window_start <= _to_local_date(s.created_at, tz) <= as_of:
            flagged.append(s)
    return flagged


def mark_high_pain_reviewed(submission: ExerciseSubmission, viewer: User) -> bool:
    """
    Stamp ``pain_reviewed_at`` the first time the owning physio opens a
    high-pain submission. Returns True if a new stamp was written.
    """
    if submission is None or viewer is None:
        return False
    if viewer.role != "physio":
        return False
    if not can_view_submission(viewer, submission):
        return False
    if submission.pain_level is None or int(submission.pain_level) < HIGH_PAIN_THRESHOLD:
        return False
    if submission.pain_reviewed_at is not None:
        return False
    submission.pain_reviewed_at = datetime.now(timezone.utc)
    from models import db

    db.session.commit()
    return True


def count_flagged_issues(result):
    """Count pass/fail form issues — excludes informational metrics (e.g. stance width)."""
    if not result:
        return 0
    if "error" in result:
        return 0
    flags = result.get("flags", {})
    return sum(
        1
        for key, value in flags.items()
        if value is True and key not in INFORMATIONAL_FLAG_KEYS
    )


def _metric(metrics, *keys):
    """Return the first present metric among keys (supports combined front_/side_ prefixes)."""
    for key in keys:
        if key in metrics and metrics[key] is not None:
            return metrics[key]
        for prefix in ("front_", "side_"):
            pref = prefix + key
            if pref in metrics and metrics[pref] is not None:
                return metrics[pref]
    return None


def format_result_items(result):
    """
    Structured analysis summary for templates.

    Each item:
      kind: fail | pass | info | metric | detail
      text: display string (may still include ✓/✗ for fail/pass)
      flag_key: result JSON flags key when this row maps to one, else None
      failed: True/False for pass/fail rows; None otherwise
    """
    if not result:
        return [{"kind": "metric", "text": "No analysis results available.", "flag_key": None, "failed": None}]

    if result.get("error"):
        return [{
            "kind": "metric",
            "text": f"Analysis error: {result['error']}",
            "flag_key": None,
            "failed": None,
        }]

    items = []
    flags = result.get("flags", {})
    metrics = result.get("metrics", {})

    def add(kind, text, *, flag_key=None, failed=None):
        items.append({
            "kind": kind,
            "text": text,
            "flag_key": flag_key,
            "failed": failed,
        })

    if result.get("is_custom") or result.get("threshold_provenance") == "physio_set":
        add(
            "info",
            "info:Custom · physio-set targets (clinical judgment, not AI-calibrated)",
        )

    if result.get("custom_check_results"):
        for cr in result["custom_check_results"]:
            label = cr.get("label") or cr.get("check_key")
            key = cr.get("check_key")
            sev = cr.get("severity")
            val = cr.get("aggregate_value")
            val_note = f" ({val:.1f})" if isinstance(val, (int, float)) else ""
            if sev == "informational":
                add("info", f"info:{label}{val_note} — physio-set reference")
            elif cr.get("failed"):
                add("fail", f"{label}: outside target{val_note} ✗", flag_key=key, failed=True)
            else:
                add("pass", f"{label}: within target{val_note} ✓", flag_key=key, failed=False)
            for sample in cr.get("samples") or []:
                if sample.get("status") in ("pass", "fail") and sample.get("value") is not None:
                    st = "✓" if sample["status"] == "pass" else "✗"
                    fi = sample.get("frame_index")
                    frame_note = f" frame {fi}" if fi is not None else ""
                    add(
                        "detail",
                        f"  {sample['value']:.1f}{frame_note} {st}",
                        failed=sample["status"] == "fail",
                    )

    if "excessive_forward_lean" in flags:
        if flags["excessive_forward_lean"]:
            add("fail", "Forward lean: excessive ✗", flag_key="excessive_forward_lean", failed=True)
        else:
            add("pass", "Forward lean: normal ✓", flag_key="excessive_forward_lean", failed=False)

    if "excessive_torso_lean" in flags:
        if flags["excessive_torso_lean"]:
            add("fail", "Torso lean: excessive ✗", flag_key="excessive_torso_lean", failed=True)
        else:
            add("pass", "Torso lean: normal ✓", flag_key="excessive_torso_lean", failed=False)

    if "insufficient_depth" in flags and "knee_depth_in_range" not in metrics:
        if flags["insufficient_depth"]:
            add("fail", "Depth: insufficient ✗", flag_key="insufficient_depth", failed=True)
        else:
            add("pass", "Depth: reached full depth ✓", flag_key="insufficient_depth", failed=False)

    if "knee_depth_in_range" in metrics or "side_knee_depth_in_range" in metrics:
        total = _metric(metrics, "total_reps")
        in_range = _metric(metrics, "reps_in_range")
        in_range_flag = _metric(metrics, "knee_depth_in_range")
        if total is not None and in_range is not None:
            add("metric", f"Knee depth: {in_range}/{total} reps in target range")
        elif in_range_flag:
            add("pass", "Knee depth: within target range ✓", failed=False)
        elif in_range_flag is False:
            add("fail", "Knee depth: outside target range ✗", failed=True)

    if result.get("per_rep_depth"):
        for rep in result["per_rep_depth"]:
            leg = rep.get("detected_working_leg") or rep.get("detected_front_leg") or "?"
            step = rep.get("step_direction")
            angle = rep.get("knee_angle")
            status = "✓" if rep.get("in_range") else "✗"
            step_note = f", {step} step" if step else ""
            src = rep.get("depth_leg_source")
            src_note = f", {src}" if src and src not in ("ankle",) else ""
            detect_note = ""
            if "auto_detected" in rep:
                detect_note = ", auto" if rep.get("auto_detected") else ", hint"
            if angle is not None:
                add(
                    "detail",
                    f"  Rep {rep['rep_number']}: {angle}° "
                    f"(working {leg}{step_note}{detect_note}{src_note}) {status}",
                    failed=not bool(rep.get("in_range")),
                )

    if flags.get("excessive_knee_flexion"):
        add(
            "fail",
            "Knee depth: too deep (below range) ✗",
            flag_key="excessive_knee_flexion",
            failed=True,
        )

    if "knee_over_toe" in flags:
        if flags["knee_over_toe"]:
            add("fail", "Knee tracking: past toes ✗", flag_key="knee_over_toe", failed=True)
        else:
            add("pass", "Knee tracking: over ankle ✓", flag_key="knee_over_toe", failed=False)

    if "knee_valgus" in flags:
        if flags["knee_valgus"]:
            add("fail", "Knee valgus: detected ✗", flag_key="knee_valgus", failed=True)
        else:
            add("pass", "Knee valgus: not detected ✓", flag_key="knee_valgus", failed=False)
        if result.get("per_rep_valgus"):
            for rep in result["per_rep_valgus"]:
                if not rep.get("valgus_evaluated"):
                    continue
                ratio = rep.get("working_inward_ratio")
                leg = rep.get("detected_working_leg") or "?"
                status = "✗" if rep.get("valgus_flag") else "✓"
                ratio_note = f", inward {ratio}" if ratio is not None else ""
                add(
                    "detail",
                    f"  Rep {rep['rep_number']}: valgus {status} "
                    f"(working {leg}{ratio_note})",
                    failed=bool(rep.get("valgus_flag")),
                )

    if flags.get("insufficient_arm_abduction") is True:
        peak = _metric(metrics, "max_arm_abduction")
        n_ok = _metric(metrics, "reps_full_abduction")
        total = _metric(metrics, "total_reps")
        if n_ok is not None and total is not None:
            add(
                "fail",
                f"Arm raise: {n_ok}/{total} reps reached full abduction ✗",
                flag_key="insufficient_arm_abduction",
                failed=True,
            )
        else:
            add("fail", "Arm raise: insufficient ✗", flag_key="insufficient_arm_abduction", failed=True)
        if peak is not None:
            add("info", f"info:Peak arm abduction: {peak}°")
    elif flags.get("insufficient_arm_abduction") is False:
        n_ok = _metric(metrics, "reps_full_abduction")
        total = _metric(metrics, "total_reps")
        if n_ok is not None and total is not None:
            add(
                "pass",
                f"Arm raise: {n_ok}/{total} reps reached full abduction ✓",
                flag_key="insufficient_arm_abduction",
                failed=False,
            )
        else:
            add("pass", "Arm raise: full abduction ✓", flag_key="insufficient_arm_abduction", failed=False)
        peak = _metric(metrics, "max_arm_abduction")
        if peak is not None:
            add("info", f"info:Peak arm abduction: {peak}°")

    if flags.get("insufficient_arm_extension") is True:
        peak = _metric(metrics, "max_arm_extension")
        n_ok = _metric(metrics, "reps_full_extension")
        total = _metric(metrics, "total_reps")
        if n_ok is not None and total is not None:
            add(
                "fail",
                f"Arm extension: {n_ok}/{total} reps reached full extension ✗",
                flag_key="insufficient_arm_extension",
                failed=True,
            )
        else:
            add(
                "fail",
                "Arm extension: insufficient ✗",
                flag_key="insufficient_arm_extension",
                failed=True,
            )
        if peak is not None:
            add("info", f"info:Peak arm extension: {peak}°")
    elif flags.get("insufficient_arm_extension") is False:
        n_ok = _metric(metrics, "reps_full_extension")
        total = _metric(metrics, "total_reps")
        if n_ok is not None and total is not None:
            add(
                "pass",
                f"Arm extension: {n_ok}/{total} reps reached full extension ✓",
                flag_key="insufficient_arm_extension",
                failed=False,
            )
        else:
            add(
                "pass",
                "Arm extension: full extension ✓",
                flag_key="insufficient_arm_extension",
                failed=False,
            )
        peak = _metric(metrics, "max_arm_extension")
        if peak is not None:
            add("info", f"info:Peak arm extension: {peak}°")

    abd_target = _metric(metrics, "arm_abduction_target_angle", "arm_abduction_min_peak")
    ext_target = _metric(metrics, "arm_extension_target_angle", "arm_extension_min_peak")
    source = result.get("threshold_source") or _metric(metrics, "threshold_source")
    target = abd_target if abd_target is not None else ext_target
    if target is not None and (
        flags.get("insufficient_arm_abduction") is not None
        or flags.get("insufficient_arm_extension") is not None
        or source
    ):
        src_label = threshold_source_label(source)
        add("info", f"info:Target: {target:g}° ({src_label})")

    if "arched_back" in flags or "hunch_back" in flags:
        if flags.get("arched_back"):
            add("fail", "Spine: arched back (hips sagging) ✗", flag_key="arched_back", failed=True)
        elif flags.get("hunch_back"):
            add("fail", "Spine: hunch back (hips piked) ✗", flag_key="hunch_back", failed=True)
        else:
            add("pass", "Spine: aligned ✓", failed=False)
        pct = _metric(metrics, "pct_hold_correct")
        if pct is not None:
            add("metric", f"In correct position: {pct}% of hold")
        med = _metric(metrics, "spine_dev_median")
        if med is not None:
            add("info", f"info:Spine deviation (median): {med:+.3f}")

    if "body_line_break" in flags:
        n_ok = _metric(metrics, "reps_body_line_ok")
        total = _metric(metrics, "total_reps")
        if flags.get("body_line_break"):
            if n_ok is not None and total is not None:
                add(
                    "fail",
                    f"Body line: {n_ok}/{total} reps stayed straight ✗",
                    flag_key="body_line_break",
                    failed=True,
                )
            else:
                add(
                    "fail",
                    "Body line: sagging or piking ✗",
                    flag_key="body_line_break",
                    failed=True,
                )
        else:
            if n_ok is not None and total is not None:
                add(
                    "pass",
                    f"Body line: {n_ok}/{total} reps straight ✓",
                    flag_key="body_line_break",
                    failed=False,
                )
            else:
                add(
                    "pass",
                    "Body line: straight ✓",
                    flag_key="body_line_break",
                    failed=False,
                )
        mean_abs = _metric(metrics, "mean_spine_abs_at_bottom")
        abs_max = _metric(metrics, "body_line_abs_max")
        if mean_abs is not None and abs_max is not None:
            add(
                "info",
                f"info:Mean |body-line| at bottom: {mean_abs:.3f} "
                f"(limit {abs_max:.2f}; REHAB24-6 mocap placeholder — retune on phone film)",
            )
        if result.get("per_rep_push_up"):
            for rep in result["per_rep_push_up"]:
                abs_v = rep.get("spine_abs")
                fault = rep.get("body_line_fault")
                ok = rep.get("body_line_ok")
                if abs_v is None:
                    continue
                mark = "✓" if ok else "✗"
                fault_note = f" ({fault})" if fault else ""
                add(
                    "detail",
                    f"  Rep {rep['rep_number']}: |dev| {abs_v:.3f}{fault_note} {mark}",
                )

    # Elbow depth for push-ups — secondary pass/fail (moderate confidence)
    if (
        "insufficient_elbow_depth" in flags
        or _metric(metrics, "elbow_depth_severity") == "pass_fail"
        or (
            result.get("exercise") == "push_up"
            and (
                _metric(metrics, "reps_elbow_depth_scored") is not None
                or _metric(metrics, "min_elbow_angle") is not None
            )
        )
    ):
        ref = _metric(metrics, "elbow_depth_ref_max")
        n_ok = _metric(metrics, "reps_elbow_depth_ok")
        n_scored = _metric(metrics, "reps_elbow_depth_scored")
        n_skip = _metric(metrics, "reps_elbow_depth_skipped")
        total = _metric(metrics, "total_reps")
        min_el = _metric(metrics, "min_elbow_angle")
        depth_failed = bool(flags.get("insufficient_elbow_depth"))

        if n_ok is not None and n_scored is not None and n_scored > 0:
            label = (
                f"Elbow depth: {n_ok}/{n_scored} scored reps ≤{ref:g}° ✗"
                if depth_failed
                else f"Elbow depth: {n_ok}/{n_scored} scored reps ≤{ref:g}° ✓"
            )
            add(
                "fail" if depth_failed else "pass",
                label,
                flag_key="insufficient_elbow_depth",
                failed=depth_failed,
            )
        elif "insufficient_elbow_depth" in flags:
            add(
                "fail" if depth_failed else "pass",
                (
                    "Elbow depth: too shallow ✗"
                    if depth_failed
                    else "Elbow depth: deep enough ✓"
                ),
                flag_key="insufficient_elbow_depth",
                failed=depth_failed,
            )

        add(
            "info",
            "info:Elbow depth is a moderate-confidence check (REHAB24-6 AUC≈0.70; "
            "can flip within some subjects) — PLACEHOLDER pending more phone film; "
            "lower confidence than body-line",
        )
        if min_el is not None and ref is not None:
            add(
                "info",
                f"info:Deepest valid elbow at bottom: {min_el}° (limit ≤{ref:g}°)",
            )
        if n_skip is not None and n_skip > 0 and total is not None:
            add(
                "info",
                f"info:Elbow depth skipped on {n_skip}/{total} reps "
                "(low landmark visibility or anatomically impossible angle — "
                "often from drifting off true side-on)",
            )
        if result.get("per_rep_push_up"):
            for rep in result["per_rep_push_up"]:
                status = rep.get("elbow_depth_status")
                el = rep.get("elbow_angle")
                if status == "skipped":
                    reason = rep.get("elbow_depth_skip_reason") or "invalid"
                    add(
                        "detail",
                        f"  Rep {rep['rep_number']}: elbow skipped ({reason})",
                    )
                elif el is not None:
                    mark = "✓" if rep.get("elbow_depth_ok") else "✗"
                    add(
                        "detail",
                        f"  Rep {rep['rep_number']}: elbow {el}° {mark}",
                    )

    # W-phase checks (Arm VW / Scapular W Raise) — front
    per_rep_w = result.get("per_rep_arm_vw") or result.get("per_rep_scapular_w")
    if (
        "elbow_asymmetry_w_break" in flags
        or "wrist_height_w_break" in flags
        or per_rep_w
        or result.get("exercise") in ("arm_vw", "scapular_w")
    ):
        ex_label = (
            "Scapular W Raise"
            if result.get("exercise") == "scapular_w"
            else "Shoulder Y-W Raise"
        )
        if _metric(metrics, "rep_count_confidence") == "low" or _metric(
            metrics, "rep_count_note"
        ):
            note = _metric(metrics, "rep_count_note") or (
                f"Rep counting for {ex_label} is lower confidence until validated "
                "on phone footage."
            )
            add("info", f"info:{note}")

        n_ok = _metric(metrics, "reps_elbow_asym_ok")
        n_scored = _metric(metrics, "reps_elbow_asym_scored")
        asym_max = _metric(metrics, "elbow_asym_max_deg")
        asym_failed = bool(flags.get("elbow_asymmetry_w_break"))
        if n_ok is not None and n_scored is not None and n_scored > 0:
            thr = asym_max if asym_max is not None else 6.03
            add(
                "fail" if asym_failed else "pass",
                (
                    f"Elbow evenness at W: {n_ok}/{n_scored} reps "
                    f"|L−R| ≤{thr:g}° ✗"
                    if asym_failed
                    else f"Elbow evenness at W: {n_ok}/{n_scored} reps "
                    f"|L−R| ≤{thr:g}° ✓"
                ),
                flag_key="elbow_asymmetry_w_break",
                failed=asym_failed,
            )
        elif "elbow_asymmetry_w_break" in flags:
            add(
                "fail" if asym_failed else "pass",
                (
                    "Elbow evenness at W: uneven ✗"
                    if asym_failed
                    else "Elbow evenness at W: even ✓"
                ),
                flag_key="elbow_asymmetry_w_break",
                failed=asym_failed,
            )
        add(
            "info",
            "info:Elbow asymmetry at W — REHAB24-6 mocap placeholder "
            f"(Youden ≤{(asym_max if asym_max is not None else 6.03):g}° on front/c17; "
            "AUC≈0.78) — primary check; retune on phone film",
        )

        wn_ok = _metric(metrics, "reps_wrist_height_ok")
        wn_scored = _metric(metrics, "reps_wrist_height_scored")
        wmin = _metric(metrics, "wrist_height_min")
        wrist_failed = bool(flags.get("wrist_height_w_break"))
        if wn_ok is not None and wn_scored is not None and wn_scored > 0:
            thr = wmin if wmin is not None else 0.893
            add(
                "fail" if wrist_failed else "pass",
                (
                    f"Hand height at W: {wn_ok}/{wn_scored} reps ≥{thr:g} ✗"
                    if wrist_failed
                    else f"Hand height at W: {wn_ok}/{wn_scored} reps ≥{thr:g} ✓"
                ),
                flag_key="wrist_height_w_break",
                failed=wrist_failed,
            )
        elif "wrist_height_w_break" in flags:
            add(
                "fail" if wrist_failed else "pass",
                (
                    "Hand height at W: too low ✗"
                    if wrist_failed
                    else "Hand height at W: hands up ✓"
                ),
                flag_key="wrist_height_w_break",
                failed=wrist_failed,
            )
        add(
            "info",
            "info:Wrist height at W — REHAB24-6 mocap placeholder "
            f"(Youden ≥{(wmin if wmin is not None else 0.893):g} torso-norm on front/c17; "
            "AUC≈0.77) — secondary; retune on phone film",
        )

        if per_rep_w:
            n_skip = _metric(metrics, "reps_w_skipped")
            if n_skip:
                add(
                    "info",
                    f"W phase: {int(n_skip)} rep(s) skipped — no mid-elevation "
                    "flexed-elbow frame (hang/rest is not scored as W)",
                )
            for rep in per_rep_w:
                if rep.get("w_status") == "skipped" or rep.get("w_frame") is None:
                    reason = rep.get("w_skip_reason") or "no_valid_w_frame"
                    add(
                        "detail",
                        f"  Rep {rep['rep_number']}: W not detected — skipped ({reason})",
                    )
                    continue
                asym = rep.get("elbow_asym_deg")
                wh = rep.get("wrist_height")
                parts = []
                if asym is not None:
                    am = "✓" if rep.get("elbow_asym_ok") else "✗"
                    parts.append(f"|L−R| {asym}° {am}")
                if wh is not None:
                    wm = "✓" if rep.get("wrist_height_ok") else "✗"
                    parts.append(f"hands {wh:.2f} {wm}")
                if parts:
                    add(
                        "detail",
                        f"  Rep {rep['rep_number']} (W): " + ", ".join(parts),
                    )

    stance = _metric(metrics, "mean_feet_width_ratio")
    if stance is not None:
        typical_min = _metric(metrics, "feet_width_typical_min")
        typical_max = _metric(metrics, "feet_width_typical_max")
        if typical_min is None:
            typical_min = 1.5
        if typical_max is None:
            typical_max = 2.8
        note = ""
        if not (typical_min <= stance <= typical_max):
            note = " — outside typical range"
        add(
            "info",
            f"info:Stance width ratio: {stance} "
            f"(typical range: {typical_min}–{typical_max}){note}",
        )

    lat_step = _metric(metrics, "mean_lateral_step_ratio")
    if lat_step is not None:
        typical_min = _metric(metrics, "lateral_step_typical_min")
        typical_max = _metric(metrics, "lateral_step_typical_max")
        note = ""
        if (
            typical_min is not None
            and typical_max is not None
            and not (typical_min <= lat_step <= typical_max)
        ):
            note = " — outside typical range"
        range_note = ""
        if typical_min is not None and typical_max is not None:
            range_note = f" (typical range: {typical_min}–{typical_max})"
        add(
            "info",
            f"info:Lateral step ratio: {lat_step}{range_note}{note}",
        )
    if result.get("per_rep_lateral_step"):
        for rep in result["per_rep_lateral_step"]:
            ratio = rep.get("lateral_step_ratio")
            leg = rep.get("detected_working_leg") or "?"
            if ratio is not None:
                add(
                    "detail",
                    f"  Rep {rep['rep_number']}: step {ratio} (working {leg})",
                )

    min_knee = _metric(metrics, "min_knee_angle")
    if min_knee is not None:
        add("metric", f"Minimum knee angle: {min_knee}°")

    max_lean = _metric(metrics, "max_torso_lean_angle")
    if max_lean is not None:
        add("metric", f"Max torso lean (from vertical): {max_lean}°")
    else:
        legacy = _metric(metrics, "min_back_angle", "min_legacy_hip_angle")
        if legacy is not None:
            add("metric", f"Minimum back angle: {legacy}°")

    valgus_frames = _metric(metrics, "valgus_frame_count")
    if valgus_frames is not None:
        add("metric", f"Valgus frames: {valgus_frames}")

    kot_frames = _metric(metrics, "knee_over_toe_frames")
    if kot_frames is not None:
        add("metric", f"Knee-over-toe frames: {kot_frames}")

    if result.get("rep_count") is not None and result.get("exercise_type") != "hold":
        conf = _metric(metrics, "rep_count_confidence")
        suffix = " (lower confidence — validate on phone film)" if conf == "low" else ""
        add("metric", f"Reps detected: {result['rep_count']}{suffix}")
    elif result.get("exercise_type") == "hold":
        hold_frames = _metric(metrics, "hold_frames")
        if hold_frames is not None:
            add("metric", f"Hold frames analyzed: {hold_frames}")

    if result.get("lunge_variant"):
        conf = result.get("variant_confidence", "low")
        variant = result["lunge_variant"].replace("_", " ")
        suffix = "" if conf == "high" else " (uncertain)"
        band = _metric(result.get("metrics") or {}, "depth_band_source")
        band_note = ""
        if band == "shared_ec3d+reverse_overlay":
            band_note = " — reverse depth overlay applied"
        add("info", f"info:Detected type: {variant}{suffix}{band_note}")
        if result.get("variant_note"):
            add("info", f"info:{result['variant_note']}")

    detection_rate = result.get("detection_rate")
    if isinstance(detection_rate, dict):
        parts = [
            f"{view} {rate * 100:.0f}%"
            for view, rate in detection_rate.items()
            if isinstance(rate, (int, float))
        ]
        if parts:
            add("metric", "Pose detection rate: " + ", ".join(parts))
    elif isinstance(detection_rate, (int, float)):
        add("metric", f"Pose detection rate: {detection_rate * 100:.0f}%")

    return items or [{"kind": "metric", "text": "No flags to report.", "flag_key": None, "failed": None}]


def format_result_summary(result):
    """
    Return summary lines for a result dict.

    Pass/fail checks use ✓/✗ (rendered as colored badges).
    Informational lines are plain text prefixed with 'info:' for template styling.
    Prefer ``format_result_items`` when flag keys / override UI are needed.
    """
    return [item["text"] for item in format_result_items(result)]


def get_display_result(submission):
    """Pick the best result dict to show summary lines from."""
    if submission.combined_result_json:
        return submission.combined_result_json
    if submission.side_result_json:
        return submission.side_result_json
    if submission.front_result_json:
        return submission.front_result_json
    return None


def get_view_coverage_notes(submission):
    """Explain which checks were skipped when only one camera angle was uploaded."""
    has_side = bool(submission.side_video_path)
    has_front = bool(submission.front_video_path)
    notes = []
    exercise = (submission.exercise_name or "").strip().lower()
    if exercise == "plank":
        if has_side:
            notes.append(
                "Plank uses side view only — spine alignment (shoulder–hip–ankle) "
                "is a sagittal check; front view is not used."
            )
        elif has_front:
            notes.append(
                "Plank requires a side-view video. Front view alone cannot assess "
                "arched/hunch spine alignment."
            )
        return notes
    if exercise == "push_up":
        if has_side:
            notes.append(
                "Push-ups use side view only — body-line (primary) and elbow depth "
                "(secondary, moderate confidence) are sagittal. Stay profile; "
                "rear drift skips unreliable elbow samples. Front view is not used."
            )
        elif has_front:
            notes.append(
                "Push-ups require a side-view video filmed beside the table/incline. "
                "Front view alone cannot assess body-line or elbow depth reliably."
            )
        return notes
    if exercise == "sit_to_stand":
        notes.append(
            "Sit to stand uses side view only — torso lean vs vertical; "
            "front view is not used."
        )
        return notes
    if exercise == "standing_aslr":
        notes.append(
            "Standing ASLR uses side view only. Form checks are not enabled yet "
            "(UI-PRMD labels did not separate cleanly); clip is analyzed for "
            "reps/metrics pending live video calibration."
        )
        return notes
    if exercise == "standing_shoulder_abduction":
        notes.append(
            "Standing shoulder abduction uses front view only — arm raise is a "
            "coronal-plane motion; side view is not used."
        )
        return notes
    if exercise == "side_lunge":
        notes.append(
            "Side lunge uses front view only — working-knee depth and knee "
            "alignment are frontal-plane; side view is not used. Lateral step "
            "size is reported as an informational metric (not pass/fail)."
        )
        return notes
    if exercise == "arm_vw":
        if has_front:
            notes.append(
                "Shoulder Y-W Raise uses true front view only — elbow evenness and hand "
                "height at the W phase are coronal. Stay square to the camera "
                "(not half-profile). Side view is not used. Rep count confidence "
                "is lower until validated on phone footage."
            )
        elif has_side:
            notes.append(
                "Shoulder Y-W Raise requires a true front-on video. Side view alone cannot "
                "assess bilateral elbow evenness or hand height at W."
            )
        return notes
    if exercise == "scapular_w":
        if has_front:
            notes.append(
                "Scapular W Raise uses true front view only — elbow evenness and hand "
                "height at W are coronal. Stay square to the camera (not half-profile). "
                "Side view is not used."
            )
        elif has_side:
            notes.append(
                "Scapular W Raise requires a true front-on video. Side view alone cannot "
                "assess bilateral elbow evenness or hand height at W."
            )
        return notes
    if exercise == "standing_shoulder_extension":
        notes.append(
            "Standing shoulder extension uses side view only — arm moving behind "
            "the body is sagittal; front view is not used."
        )
        return notes
    if has_side and not has_front:
        notes.append(
            "Only side view provided — knee valgus and stance width were not assessed."
        )
    elif has_front and not has_side:
        notes.append("Only front view provided — depth and forward lean were not assessed.")
    return notes


def relative_path(base_dir, absolute_path):
    if not absolute_path:
        return None
    return os.path.relpath(absolute_path, base_dir)


# ---------------------------------------------------------------------------
# Patient progress / accountability
# ---------------------------------------------------------------------------
# Designed for reuse on the physio adherence view and for a future target
# frequency (e.g. "3× per week") without rewriting callers — streak mode is
# parameterized; history is a plain day list; assignment stats are windowed.


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _to_local_date(dt: datetime, tz=timezone.utc) -> date:
    return _as_utc(dt).astimezone(tz).date()


def activity_dates_from_submissions(
    submissions: list,
    *,
    tz=timezone.utc,
) -> set[date]:
    """Calendar days (in ``tz``) with at least one submission."""
    return {_to_local_date(s.created_at, tz) for s in submissions if s.created_at}


def compute_streaks(
    active_days: set[date],
    *,
    as_of: date | None = None,
    mode: str = "daily_consecutive",
) -> dict[str, Any]:
    """
    Streak metrics from a set of active calendar days.

    ``mode``:
      - ``daily_consecutive`` (default): classic day-over-day streak.
        Current streak ends on ``as_of`` or ``as_of - 1`` (grace for today
        not yet submitted). A full idle calendar day breaks the streak.
      - Future modes (e.g. ``weekly_target``) can branch here without
        changing callers of ``compute_patient_progress``.
    """
    as_of = as_of or datetime.now(timezone.utc).date()
    if mode != "daily_consecutive":
        # Placeholder for scheduled-frequency streaks — keep shape stable.
        raise ValueError(f"Unsupported streak mode: {mode!r}")

    if not active_days:
        return {
            "mode": mode,
            "current": 0,
            "longest": 0,
            "anchor": None,
        }

    # Longest run over all history
    ordered = sorted(active_days)
    longest = 1
    run = 1
    for prev, cur in zip(ordered, ordered[1:]):
        if cur == prev + timedelta(days=1):
            run += 1
            longest = max(longest, run)
        else:
            run = 1

    # Current: walk back from today if active, else yesterday
    if as_of in active_days:
        anchor = as_of
    elif (as_of - timedelta(days=1)) in active_days:
        anchor = as_of - timedelta(days=1)
    else:
        return {
            "mode": mode,
            "current": 0,
            "longest": longest,
            "anchor": None,
        }

    current = 0
    cursor = anchor
    while cursor in active_days:
        current += 1
        cursor -= timedelta(days=1)

    return {
        "mode": mode,
        "current": current,
        "longest": max(longest, current),
        "anchor": anchor.isoformat(),
    }


def _assignment_completion(
    assignments: list,
    *,
    since: datetime | None = None,
) -> dict[str, Any]:
    if since is not None:
        assignments = [
            a for a in assignments
            if a.created_at and _as_utc(a.created_at) >= since
        ]
    total = len(assignments)
    # "ended" is the scheduled-program terminal state; keep "completed" for
    # any unmigrated legacy rows during transition.
    completed = sum(1 for a in assignments if a.status in ("ended", "completed"))
    rate = round(completed / total, 3) if total else None
    return {
        "completed": completed,
        "total": total,
        "rate": rate,
    }


def compute_patient_progress(
    patient_id: int,
    *,
    as_of: date | None = None,
    history_days: int = 28,
    tz=timezone.utc,
    streak_mode: str = "daily_consecutive",
) -> dict[str, Any]:
    """
    Aggregate activity + assignment progress for one patient.

    Returns a JSON-serializable dict suitable for templates and for a
    future physio adherence dashboard. ``streak_mode`` is forwarded so a
    later target-frequency mode can plug in without a new entrypoint.
    """
    as_of = as_of or datetime.now(tz).date()
    now = datetime.now(tz)

    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id)
        .order_by(ExerciseSubmission.created_at.asc())
        .all()
    )
    assignments = (
        ExerciseAssignment.query.filter_by(patient_id=patient_id).all()
    )

    active_days = activity_dates_from_submissions(submissions, tz=tz)
    streaks = compute_streaks(active_days, as_of=as_of, mode=streak_mode)

    # Calendar week (Mon–Sun) and calendar month in ``tz``
    week_start = as_of - timedelta(days=as_of.weekday())
    month_start = as_of.replace(day=1)
    week_count = sum(1 for d in active_days if week_start <= d <= as_of)
    # "submissions this week/month" = number of submission rows, not unique days
    week_subs = sum(
        1
        for s in submissions
        if s.created_at and week_start <= _to_local_date(s.created_at, tz) <= as_of
    )
    month_subs = sum(
        1
        for s in submissions
        if s.created_at and month_start <= _to_local_date(s.created_at, tz) <= as_of
    )

    since_30 = _as_utc(now) - timedelta(days=30)
    assignments_all = _assignment_completion(assignments)
    assignments_30 = _assignment_completion(assignments, since=since_30)

    history_days = max(1, int(history_days))
    history = []
    for i in range(history_days - 1, -1, -1):
        d = as_of - timedelta(days=i)
        count = sum(
            1
            for s in submissions
            if s.created_at and _to_local_date(s.created_at, tz) == d
        )
        history.append({
            "date": d.isoformat(),
            "label": d.strftime("%a"),
            "day_num": d.day,
            "has_submission": count > 0,
            "submission_count": count,
            "is_today": d == as_of,
        })

    last_date = max(active_days) if active_days else None
    days_since = (as_of - last_date).days if last_date else None
    # Quiet = no submission in 7+ days, or never submitted. Not a compliance label.
    quiet = days_since is None or days_since >= 7

    from assignment_schedule import (
        ASSIGNMENT_STATUS_ACTIVE,
        week_progress_for_assignment,
    )

    programs = []
    for a in assignments:
        if a.status != ASSIGNMENT_STATUS_ACTIVE:
            continue
        wp = week_progress_for_assignment(a, submissions, as_of=as_of, tz=tz)
        programs.append({
            **wp,
            "duration_weeks": a.duration_weeks,
            "is_open_ended": a.is_open_ended,
            "start_date": a.start_date.isoformat() if a.start_date else None,
            "end_date": a.end_date.isoformat() if a.end_date else None,
        })
    # Worst deficit first for roster attention
    programs.sort(
        key=lambda p: (
            0 if p["state"] == "behind" else 1,
            -(int(p["target"]) - int(p["done"])),
            p["exercise_name"],
        )
    )

    high_pain_ids: list[int] = []
    max_recent_pain: int | None = None
    for s in submissions:
        if s.pain_level is None:
            continue
        if s.pain_reviewed_at is not None:
            continue
        if int(s.pain_level) >= HIGH_PAIN_THRESHOLD:
            high_pain_ids.append(s.id)
            if max_recent_pain is None or int(s.pain_level) > max_recent_pain:
                max_recent_pain = int(s.pain_level)
    # Newest first for display (submissions are oldest→newest in history build;
    # append order follows iteration — reverse to show newest first)
    high_pain_ids = list(reversed(high_pain_ids))

    return {
        "as_of": as_of.isoformat(),
        "timezone": getattr(tz, "key", None) or str(tz),
        "streak": streaks,
        "activity": {
            "last_submission_date": last_date.isoformat() if last_date else None,
            "days_since_last": days_since,
            "quiet": quiet,
            "quiet_threshold_days": 7,
        },
        "counts": {
            "week": week_subs,
            "month": month_subs,
            "active_days_this_week": week_count,
            "total_submissions": len(submissions),
        },
        "assignments": {
            "all_time": assignments_all,
            "last_30_days": assignments_30,
        },
        "programs": programs,
        "high_pain": {
            "active": bool(high_pain_ids),
            "threshold": HIGH_PAIN_THRESHOLD,
            "submission_ids": high_pain_ids,
            "max_level": max_recent_pain,
            "count": len(high_pain_ids),
        },
        "history": history,
        "meta": {
            "history_days": history_days,
            "streak_mode": streak_mode,
        },
    }


def activity_status_label(progress: dict[str, Any]) -> str:
    """
    Neutral one-line activity status for physio roster cards.

    Avoids compliance language — only describes last-seen activity / streak.
    """
    streak = progress.get("streak") or {}
    activity = progress.get("activity") or {}
    current = int(streak.get("current") or 0)
    days = activity.get("days_since_last")

    if current > 0:
        unit = "day" if current == 1 else "days"
        return f"{current} {unit} in a row"

    if days is None:
        return "No submissions yet"

    if days == 0:
        return "Active today"
    if days == 1:
        return "Last activity yesterday"
    return f"No activity in {days} days"


def program_status_label(progress: dict[str, Any]) -> str | None:
    """
    Weekly program line for roster cards when active assignments exist.
    Returns None so callers can fall back to activity_status_label.
    """
    programs = progress.get("programs") or []
    if not programs:
        return None
    # programs already sorted worst-first
    p = programs[0]
    done = int(p.get("done") or 0)
    target = int(p.get("target") or 1)
    if p.get("state") == "behind":
        label = f"{done}/{target} sessions this week · Behind"
    else:
        label = f"{done}/{target} sessions this week · On track"
    if len(programs) > 1:
        behind_n = sum(1 for x in programs if x.get("state") == "behind")
        if behind_n:
            label += f" ({behind_n} behind)"
        else:
            label += f" (+{len(programs) - 1} more)"
    return label


def roster_status_label(progress: dict[str, Any]) -> str:
    """Prefer weekly program status; otherwise quiet/activity label."""
    return program_status_label(progress) or activity_status_label(progress)


def adherence_sort_key(progress: dict[str, Any], sort: str = "needs_attention"):
    """
    Sort key for physio roster rows.

    ``needs_attention`` priority:
      1. Unreviewed high pain (pain_level >= 7, pain_reviewed_at null)
      2. Active program behind this week (largest target−done first)
      3. Quiet (≥7 days no activity)
      4. Longest days_since_last
      5. Lower 30-day assignment completion rate
      6. Name
    """
    name = (progress.get("_patient_name") or "").lower()
    activity = progress.get("activity") or {}
    days = activity.get("days_since_last")
    days_key = 10_000 if days is None else int(days)
    quiet = bool(activity.get("quiet"))

    high_pain = progress.get("high_pain") or {}
    has_high_pain = bool(high_pain.get("active"))
    max_pain = int(high_pain.get("max_level") or 0)

    programs = progress.get("programs") or []
    behind_deficit = 0
    has_behind = False
    for p in programs:
        if p.get("state") == "behind":
            has_behind = True
            behind_deficit = max(
                behind_deficit,
                int(p.get("target") or 0) - int(p.get("done") or 0),
            )

    rate = (progress.get("assignments") or {}).get("last_30_days", {}).get("rate")
    rate_key = 1.0 if rate is None else float(rate)

    if sort == "name":
        return (name,)
    if sort == "recent_activity":
        return (days_key, name)
    return (
        0 if has_high_pain else 1,
        -max_pain,
        0 if has_behind else 1,
        -behind_deficit,
        0 if quiet else 1,
        -days_key,
        rate_key,
        name,
    )
