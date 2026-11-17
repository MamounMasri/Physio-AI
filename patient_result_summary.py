"""
Deterministic plain-language exercise summaries for the patient results page.

No LLM / external APIs. Builds 2–4 sentences from existing flags + metrics.
Never emits digits, degrees, percentages, or numeric thresholds.
"""

from __future__ import annotations

import re
from typing import Any

from utils import _metric

# Matches any digit — used as a hard guard on output.
_DIGIT_RE = re.compile(r"\d")


def _ratio_bucket(ok: float | int | None, total: float | int | None) -> str | None:
    if ok is None or total is None:
        return None
    try:
        total_f = float(total)
        ok_f = float(ok)
    except (TypeError, ValueError):
        return None
    if total_f <= 0:
        return None
    r = ok_f / total_f
    if r >= 0.95:
        return "all"
    if r >= 0.7:
        return "most"
    if r >= 0.45:
        return "about half"
    if r > 0:
        return "a few"
    return "none"


def _pct_bucket(pct: float | int | None) -> str | None:
    if pct is None:
        return None
    try:
        p = float(pct)
    except (TypeError, ValueError):
        return None
    if p >= 85:
        return "most"
    if p >= 55:
        return "much"
    if p >= 30:
        return "some"
    return "little"


def _flag_true(flags: dict, key: str) -> bool:
    return bool(flags.get(key) is True)


def _flag_false(flags: dict, key: str) -> bool:
    return flags.get(key) is False


def _uniq(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _collect_verdicts(result: dict) -> tuple[list[str], list[str], list[str]]:
    """
    Returns (positives, improvements, filming_notes) as short clause fragments.
    """
    flags = result.get("flags") or {}
    metrics = result.get("metrics") or {}
    positives: list[str] = []
    improvements: list[str] = []
    filming: list[str] = []

    exercise = (result.get("exercise") or "").strip().lower()

    # --- Custom checks (builder labels; qualitative outcome only) ---
    for cr in result.get("custom_check_results") or []:
        if cr.get("severity") == "informational":
            continue
        label = (cr.get("label") or cr.get("check_key") or "that check").strip()
        label_l = label[0].lower() + label[1:] if label else "that check"
        if cr.get("failed"):
            improvements.append(
                f"focus on {label_l} — it didn’t quite meet what your physiotherapist set"
            )
        else:
            positives.append(f"your {label_l} looked on target")

    # --- Squat / depth ---
    if "insufficient_depth" in flags and "knee_depth_in_range" not in metrics:
        if _flag_true(flags, "insufficient_depth"):
            improvements.append(
                "try to squat a bit deeper next time to get the full benefit of the exercise"
            )
        elif _flag_false(flags, "insufficient_depth"):
            positives.append("you reached a solid depth on your squats")

    # --- Lunge / side-lunge depth band ---
    if "knee_depth_in_range" in metrics or "reps_in_range" in metrics:
        total = _metric(metrics, "total_reps")
        in_range = _metric(metrics, "reps_in_range")
        bucket = _ratio_bucket(in_range, total)
        in_range_flag = _metric(metrics, "knee_depth_in_range")
        if bucket == "all" or in_range_flag is True:
            positives.append("your knee depth looked solid across your reps")
        elif bucket in ("most", "about half"):
            improvements.append(
                "most of your reps looked solid, but a couple were shallower or deeper than ideal"
            )
        elif bucket in ("a few", "none") or in_range_flag is False:
            improvements.append(
                "try to settle into a more consistent knee bend on each rep"
            )

    if _flag_true(flags, "excessive_knee_flexion"):
        improvements.append("ease up a little so you don’t sink deeper than needed")

    # --- Lean ---
    if _flag_true(flags, "excessive_forward_lean") or _flag_true(
        flags, "excessive_torso_lean"
    ):
        improvements.append(
            "try to keep your torso a bit more upright as you move"
        )
    elif _flag_false(flags, "excessive_forward_lean") or _flag_false(
        flags, "excessive_torso_lean"
    ):
        positives.append("you kept a nice upright posture")

    # --- Knee tracking ---
    if _flag_true(flags, "knee_valgus"):
        improvements.append(
            "watch that your knees stay lined up over your feet rather than collapsing inward"
        )
    elif _flag_false(flags, "knee_valgus"):
        positives.append("your knees tracked well over your feet")

    if _flag_true(flags, "knee_over_toe"):
        improvements.append(
            "try to keep your knees from drifting too far past your toes"
        )
    elif _flag_false(flags, "knee_over_toe"):
        positives.append("your knee tracking looked controlled")

    # --- Shoulder abduction (no degrees) ---
    if "insufficient_arm_abduction" in flags:
        n_ok = _metric(metrics, "reps_full_abduction")
        total = _metric(metrics, "total_reps")
        bucket = _ratio_bucket(n_ok, total)
        src = metrics.get("threshold_source")
        physio_set = src in ("physio_assigned", "physio_set", "patient")
        if _flag_false(flags, "insufficient_arm_abduction") or bucket == "all":
            if physio_set:
                positives.append(
                    "you reached the arm-raise range your physiotherapist set for you"
                )
            else:
                positives.append("you raised your arms through a full, healthy range")
        elif bucket == "most":
            improvements.append(
                "you're getting close to the range your physiotherapist set for you"
                if physio_set
                else "you're close to a full arm raise — keep aiming a little higher"
            )
        else:
            improvements.append(
                "try to lift a little higher toward the range your physiotherapist set"
                if physio_set
                else "try to raise your arms a little higher on each rep"
            )

    # --- Shoulder extension ---
    if "insufficient_arm_extension" in flags:
        n_ok = _metric(metrics, "reps_full_extension")
        total = _metric(metrics, "total_reps")
        bucket = _ratio_bucket(n_ok, total)
        src = metrics.get("threshold_source")
        physio_set = src in ("physio_assigned", "physio_set", "patient")
        if _flag_false(flags, "insufficient_arm_extension") or bucket == "all":
            if physio_set:
                positives.append(
                    "you reached the arm-extension range your physiotherapist set for you"
                )
            else:
                positives.append("you took your arms back through a solid extension")
        elif bucket == "most":
            improvements.append(
                "you're getting close to the extension range your physiotherapist set"
                if physio_set
                else "you're close — try reaching a little farther behind you"
            )
        else:
            improvements.append(
                "try to reach a little farther behind you toward your target"
                if physio_set
                else "try to reach a little farther behind you on each rep"
            )

    # --- Plank / hold spine ---
    if result.get("exercise_type") == "hold" or "pct_hold_correct" in metrics:
        pct = _metric(metrics, "pct_hold_correct")
        bucket = _pct_bucket(pct)
        if _flag_true(flags, "arched_back"):
            improvements.append(
                "try to keep your hips from dropping so your body stays in a straight line"
            )
        elif _flag_true(flags, "hunch_back"):
            improvements.append(
                "try to keep your hips from rising so your body stays in a straight line"
            )
        elif bucket == "most" or (
            _flag_false(flags, "arched_back") and _flag_false(flags, "hunch_back")
        ):
            positives.append("you held good form for most of the hold")
        elif bucket == "much":
            improvements.append(
                "try to maintain the position longer without your hips dropping or rising"
            )
        elif bucket in ("some", "little"):
            improvements.append(
                "focus on holding a steady straight line through your body for longer"
            )

    # --- Push-up body line ---
    if "body_line_break" in flags:
        n_ok = _metric(metrics, "reps_body_line_ok")
        total = _metric(metrics, "total_reps")
        bucket = _ratio_bucket(n_ok, total)
        if _flag_false(flags, "body_line_break") or bucket == "all":
            positives.append("you kept a strong, straight body line")
        elif bucket == "most":
            improvements.append(
                "most reps looked strong — watch for hips sagging or piking on a few"
            )
        else:
            improvements.append(
                "focus on keeping your body in one straight line from shoulders to ankles"
            )

    # --- Push-up elbow depth ---
    if (
        "insufficient_elbow_depth" in flags
        or _metric(metrics, "elbow_depth_severity") == "pass_fail"
        or _metric(metrics, "reps_elbow_depth_scored") is not None
    ):
        n_ok = _metric(metrics, "reps_elbow_depth_ok")
        n_scored = _metric(metrics, "reps_elbow_depth_scored")
        n_skip = _metric(metrics, "reps_elbow_depth_skipped")
        bucket = _ratio_bucket(n_ok, n_scored)
        if n_skip is not None and n_scored is not None:
            try:
                scored_f = float(n_scored)
                skip_f = float(n_skip)
                if skip_f > 0 and scored_f + skip_f > 0:
                    if skip_f / (scored_f + skip_f) >= 0.2:
                        filming.append(
                            "we had trouble tracking part of your video — try to stay "
                            "true side-on to the camera for the whole set"
                        )
            except (TypeError, ValueError):
                pass
        if n_scored and float(n_scored) > 0:
            if _flag_false(flags, "insufficient_elbow_depth") or bucket == "all":
                positives.append("you lowered with a good bend at the elbows")
            elif bucket == "most":
                improvements.append(
                    "most reps went deep enough — try to lower a little more on the rest"
                )
            elif bucket is not None:
                improvements.append(
                    "try to bend your elbows a little more at the bottom of each push-up"
                )

    # --- Scapular W / Arm VW ---
    if (
        "elbow_asymmetry_w_break" in flags
        or "wrist_height_w_break" in flags
        or result.get("per_rep_scapular_w")
        or result.get("per_rep_arm_vw")
        or exercise in ("scapular_w", "arm_vw")
    ):
        n_ok = _metric(metrics, "reps_elbow_asym_ok")
        n_scored = _metric(metrics, "reps_elbow_asym_scored")
        bucket = _ratio_bucket(n_ok, n_scored)
        n_skip = _metric(metrics, "reps_w_skipped")
        if n_skip is not None:
            try:
                total_c = float(_metric(metrics, "total_reps") or 0)
                if total_c > 0 and float(n_skip) / total_c >= 0.2:
                    filming.append(
                        "we couldn’t clearly see the W position on some reps — "
                        "stay square to the camera with both arms in frame"
                    )
            except (TypeError, ValueError):
                pass

        if _flag_false(flags, "elbow_asymmetry_w_break") or bucket == "all":
            positives.append("both sides moved evenly at the top of the movement")
        elif bucket == "most":
            improvements.append(
                "most reps looked even, but one side seemed to work a bit harder at times"
            )
        elif "elbow_asymmetry_w_break" in flags:
            improvements.append(
                "one side seemed to work harder than the other — try to keep both elbows even"
            )

        wn_ok = _metric(metrics, "reps_wrist_height_ok")
        wn_scored = _metric(metrics, "reps_wrist_height_scored")
        w_bucket = _ratio_bucket(wn_ok, wn_scored)
        if _flag_false(flags, "wrist_height_w_break") or w_bucket == "all":
            positives.append("you kept your hands nicely up in the W shape")
        elif w_bucket == "most":
            improvements.append(
                "keep your hands a little higher so the W shape stays clear"
            )
        elif "wrist_height_w_break" in flags:
            improvements.append(
                "try to keep your hands higher when you pull into the W"
            )

    return _uniq(positives), _uniq(improvements), _uniq(filming)


def _opening(positives: list[str], improvements: list[str], filming: list[str]) -> str:
    n_good, n_work = len(positives), len(improvements)
    if filming and not positives and not improvements:
        return (
            "Thanks for submitting your video — we could review parts of it, "
            "though tracking was tricky in places."
        )
    if n_work == 0 and n_good > 0:
        return "Nice work on this set — overall your form looked solid."
    if n_work == 0 and n_good == 0:
        return (
            "Thanks for submitting your video. We reviewed your movement, "
            "and there isn’t a strong form cue to call out from this clip."
        )
    if n_good == 0 and n_work >= 2:
        return (
            "Thanks for putting in the work on this set. There’s a bit to tidy up, "
            "and the notes below should help."
        )
    if n_good == 0 and n_work == 1:
        return (
            "Thanks for submitting this set. One main thing stands out to work on."
        )
    if n_work == 1:
        return (
            "Good effort on this set — there’s one main detail worth polishing."
        )
    return (
        "Good effort on this set — a few things looked strong, and a couple "
        "are worth attention next time."
    )


def _join_clauses(clauses: list[str], *, limit: int = 3) -> str:
    clauses = clauses[:limit]
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]}, and {clauses[1]}"
    return f"{', '.join(clauses[:-1])}, and {clauses[-1]}"


def _capitalize(sentence: str) -> str:
    sentence = sentence.strip()
    if not sentence:
        return sentence
    return sentence[0].upper() + sentence[1:]


def build_patient_result_paragraph(result: dict[str, Any] | None) -> str:
    """
    Build a 2–4 sentence patient-facing summary. Deterministic; no digits.
    """
    if not result:
        return (
            "Thanks for submitting your video. Analysis results aren’t available "
            "for this submission yet."
        )
    if result.get("error"):
        return (
            "We weren’t able to finish analyzing this video. Please try filming "
            "again with the camera tips for this exercise, or check with your "
            "physiotherapist if it keeps happening."
        )

    positives, improvements, filming = _collect_verdicts(result)
    sentences: list[str] = [_opening(positives, improvements, filming)]

    if positives:
        sentences.append(
            _capitalize(f"What looked good: {_join_clauses(positives)}.")
        )
    if improvements:
        sentences.append(
            _capitalize(f"Something to work on: {_join_clauses(improvements)}.")
        )
    if filming:
        sentences.append(_capitalize(f"{_join_clauses(filming)}."))

    if len(sentences) > 4:
        sentences = sentences[:3] + [" ".join(sentences[3:])]

    text = " ".join(s.strip() for s in sentences if s.strip())

    if _DIGIT_RE.search(text):
        text = _DIGIT_RE.sub("", text)
        text = re.sub(r"\s{2,}", " ", text).strip()

    return text


def assert_no_digits(text: str) -> None:
    """Test helper — raises if any digit appears."""
    if _DIGIT_RE.search(text):
        raise AssertionError(f"Patient summary leaked digits: {text!r}")
