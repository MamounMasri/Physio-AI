"""Physio custom-exercise builder (draft → preview → publish)."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from custom_exercise_schema import (
    SchemaValidationError,
    assert_ready_to_publish,
    validate_check_fields,
    validate_exercise_fields,
)
from custom_exercise_ui import (
    AXIS_OPTIONS,
    COMPARE_OP_OPTIONS,
    DIRECTION_OPTIONS,
    EVALUATE_WHEN_OPTIONS,
    EXERCISE_TYPE_OPTIONS,
    NORMALIZE_OPTIONS,
    PRIMITIVE_CARDS,
    REP_SIGNAL_OPTIONS,
    SEVERITY_OPTIONS,
    TRACKED_SIDE_OPTIONS,
    VIEW_OPTIONS,
    check_sentence,
    checks_are_equivalent,
    landmark_options,
    status_badge_class,
    warnings_for_check,
)
from models import CustomCheck, CustomExercise, ExerciseSubmission, User, db
from pose_analysis import analyze_exercise
from utils import format_result_items

custom_exercises_bp = Blueprint(
    "custom_exercises",
    __name__,
    url_prefix="/physio/custom-exercises",
)

_ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm"}


def _physio_required(f):
    from functools import wraps

    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user.role != "physio":
            flash("Physiotherapists only.", "error")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)

    return decorated


def _own_exercise(exercise_id: int) -> CustomExercise:
    ex = db.session.get(CustomExercise, exercise_id)
    if ex is None:
        abort(404)
    if ex.physio_id != current_user.id:
        abort(403)
    return ex


def _touch_and_maybe_revert(ex: CustomExercise) -> None:
    """Any edit clears ready status until re-preview."""
    if ex.status == "ready":
        ex.revert_to_draft()
    ex.updated_at = datetime.now(timezone.utc)


def _can_publish(ex: CustomExercise) -> bool:
    try:
        assert_ready_to_publish(
            check_count=len(ex.checks),
            preview_passed_at=ex.preview_passed_at,
            status=ex.status,
        )
    except SchemaValidationError:
        return False
    return ex.status != "ready"


def _builder_context(ex: CustomExercise, **extra):
    checks = list(ex.checks)
    check_rows = []
    for c in checks:
        check_rows.append({
            "check": c,
            "sentence": check_sentence(c),
            "warnings": warnings_for_check(ex, c),
        })
    return {
        "exercise": ex,
        "check_rows": check_rows,
        "rep_signal_options": REP_SIGNAL_OPTIONS,
        "exercise_type_options": EXERCISE_TYPE_OPTIONS,
        "view_options": VIEW_OPTIONS,
        "tracked_side_options": TRACKED_SIDE_OPTIONS,
        "evaluate_when_options": EVALUATE_WHEN_OPTIONS,
        "severity_options": SEVERITY_OPTIONS,
        "compare_op_options": COMPARE_OP_OPTIONS,
        "normalize_options": NORMALIZE_OPTIONS,
        "direction_options": DIRECTION_OPTIONS,
        "axis_options": AXIS_OPTIONS,
        "primitive_cards": PRIMITIVE_CARDS,
        "landmark_options": landmark_options(),
        "status_badge_class": status_badge_class(ex.status),
        "can_publish": _can_publish(ex),
        "has_preview_pass": ex.preview_passed_at is not None,
        **extra,
    }


def _preview_root(ex: CustomExercise) -> str:
    return os.path.join(
        current_app.config["UPLOAD_DIR"],
        "custom_preview",
        str(current_user.id),
        str(ex.id),
    )


def _preview_paths(ex: CustomExercise) -> dict[str, str]:
    root = _preview_root(ex)
    return {
        "root": root,
        "source": os.path.join(root, "source.mp4"),
        "analysis": os.path.join(root, "analysis"),
        "result_json": os.path.join(root, "result.json"),
    }


def _load_preview_result(ex: CustomExercise) -> dict | None:
    path = _preview_paths(ex)["result_json"]
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _recent_preview_sources(ex: CustomExercise, *, limit: int = 12) -> list[dict]:
    """Recent processed submissions from this physio's patients with the needed view."""
    view = ex.required_view
    q = (
        db.session.query(ExerciseSubmission, User)
        .join(User, User.id == ExerciseSubmission.patient_id)
        .filter(
            User.physio_id == current_user.id,
            ExerciseSubmission.status.in_(("processed", "reviewed")),
        )
        .order_by(ExerciseSubmission.created_at.desc())
    )
    rows = []
    for sub, patient in q.limit(80).all():
        path = sub.side_video_path if view == "side" else sub.front_video_path
        if not path or not os.path.isfile(path):
            continue
        rows.append({
            "submission": sub,
            "patient_name": patient.name or "Patient",
            "video_path": path,
        })
        if len(rows) >= limit:
            break
    return rows


def _allowed_video(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in _ALLOWED_VIDEO_EXT


def _parse_joints_from_form(primitive: str, form) -> dict:
    if primitive == "joint_angle":
        return {
            "proximal": form.get("proximal", "").strip(),
            "vertex": form.get("vertex", "").strip(),
            "distal": form.get("distal", "").strip(),
        }
    if primitive == "axis_angle":
        return {
            "from": form.get("seg_from", "").strip(),
            "to": form.get("seg_to", "").strip(),
            "reference_axis": form.get("reference_axis", "").strip(),
            "posterior_only": form.get("posterior_only") == "1",
        }
    if primitive == "line_deviation":
        return {
            "point": form.get("point", "").strip(),
            "line_a": form.get("line_a", "").strip(),
            "line_b": form.get("line_b", "").strip(),
            "normalize_by": form.get("normalize_by", "").strip(),
            "direction": form.get("direction", "").strip(),
        }
    if primitive == "distance_ratio":
        return {
            "num_a": form.get("num_a", "").strip(),
            "num_b": form.get("num_b", "").strip(),
            "den_a": form.get("den_a", "").strip(),
            "den_b": form.get("den_b", "").strip(),
        }
    raise SchemaValidationError(f"Unknown primitive {primitive!r}")


def _parse_compare_from_form(form) -> dict:
    op = (form.get("compare_op") or "between").strip()
    if op == "between":
        return {
            "op": "between",
            "min": form.get("compare_min"),
            "max": form.get("compare_max"),
        }
    return {"op": op, "threshold": form.get("compare_threshold")}


def _parse_gate_from_form(form) -> dict | None:
    if form.get("use_gate") != "1":
        return None
    return {
        "primitive": "joint_angle",
        "joints": {
            "proximal": form.get("gate_proximal", "").strip(),
            "vertex": form.get("gate_vertex", "").strip(),
            "distal": form.get("gate_distal", "").strip(),
        },
        "compare": {
            "op": "lt",
            "threshold": form.get("gate_threshold") or "150",
        },
    }


@custom_exercises_bp.route("/")
@_physio_required
def list_exercises():
    status = (request.args.get("status") or "all").strip().lower()
    q = CustomExercise.query.filter_by(physio_id=current_user.id)
    if status in ("draft", "ready", "archived"):
        q = q.filter_by(status=status)
    exercises = q.order_by(CustomExercise.updated_at.desc()).all()
    return render_template(
        "physio/custom_exercises_list.html",
        exercises=exercises,
        filter_status=status,
        status_badge_class=status_badge_class,
    )


@custom_exercises_bp.route("/new", methods=["GET", "POST"])
@_physio_required
def new_exercise():
    if request.method == "GET":
        return render_template(
            "physio/custom_exercise_new.html",
            rep_signal_options=REP_SIGNAL_OPTIONS,
            exercise_type_options=EXERCISE_TYPE_OPTIONS,
            view_options=VIEW_OPTIONS,
            tracked_side_options=TRACKED_SIDE_OPTIONS,
            form={},
        )

    form = request.form
    display_name = (form.get("display_name") or "").strip()
    exercise_type = (form.get("exercise_type") or "reps").strip()
    rep_signal = (form.get("rep_signal") or "knee_flexion").strip()
    required_view = (form.get("required_view") or "side").strip()
    tracked_side = (form.get("tracked_side") or "right").strip()
    filming_hint = (form.get("filming_hint") or "").strip() or None

    if not display_name:
        flash("Give the exercise a name.", "error")
        return render_template(
            "physio/custom_exercise_new.html",
            rep_signal_options=REP_SIGNAL_OPTIONS,
            exercise_type_options=EXERCISE_TYPE_OPTIONS,
            view_options=VIEW_OPTIONS,
            tracked_side_options=TRACKED_SIDE_OPTIONS,
            form=form,
        ), 400

    if exercise_type == "hold":
        rep_signal = "none"
    elif rep_signal == "none":
        exercise_type = "hold"

    try:
        validate_exercise_fields(
            exercise_type=exercise_type,
            rep_signal=rep_signal,
            required_view=required_view,
            tracked_side=tracked_side,
            status="draft",
        )
    except SchemaValidationError as exc:
        flash(str(exc), "error")
        return render_template(
            "physio/custom_exercise_new.html",
            rep_signal_options=REP_SIGNAL_OPTIONS,
            exercise_type_options=EXERCISE_TYPE_OPTIONS,
            view_options=VIEW_OPTIONS,
            tracked_side_options=TRACKED_SIDE_OPTIONS,
            form=form,
        ), 400

    ex = CustomExercise(
        physio_id=current_user.id,
        display_name=display_name,
        exercise_type=exercise_type,
        rep_signal=rep_signal,
        required_view=required_view,
        tracked_side=tracked_side,
        filming_hint=filming_hint,
        status="draft",
    )
    db.session.add(ex)
    db.session.commit()
    flash(f"Draft “{ex.display_name}” created. Add form checks next.", "success")
    return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))


@custom_exercises_bp.route("/<int:exercise_id>", methods=["GET"])
@_physio_required
def edit_exercise(exercise_id: int):
    ex = _own_exercise(exercise_id)
    return render_template(
        "physio/custom_exercise_edit.html",
        **_builder_context(ex),
    )


@custom_exercises_bp.route("/<int:exercise_id>/basics", methods=["POST"])
@_physio_required
def save_basics(exercise_id: int):
    ex = _own_exercise(exercise_id)
    if ex.status == "archived":
        flash("Archived exercises can’t be edited. Restore is not available in v1.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))

    form = request.form
    display_name = (form.get("display_name") or "").strip()
    exercise_type = (form.get("exercise_type") or ex.exercise_type).strip()
    rep_signal = (form.get("rep_signal") or ex.rep_signal).strip()
    required_view = (form.get("required_view") or ex.required_view).strip()
    tracked_side = (form.get("tracked_side") or ex.tracked_side).strip()
    filming_hint = (form.get("filming_hint") or "").strip() or None

    if not display_name:
        flash("Name is required.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))

    if exercise_type == "hold":
        rep_signal = "none"
    elif rep_signal == "none":
        exercise_type = "hold"

    try:
        validate_exercise_fields(
            exercise_type=exercise_type,
            rep_signal=rep_signal,
            required_view=required_view,
            tracked_side=tracked_side,
            status="draft",
        )
    except SchemaValidationError as exc:
        flash(str(exc), "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))

    was_ready = ex.status == "ready"
    _touch_and_maybe_revert(ex)
    ex.display_name = display_name
    ex.exercise_type = exercise_type
    ex.rep_signal = rep_signal
    ex.required_view = required_view
    ex.tracked_side = tracked_side
    ex.filming_hint = filming_hint
    for c in ex.checks:
        if c.view != required_view:
            c.view = required_view
    db.session.commit()
    if was_ready:
        flash(
            "Basics saved. Exercise returned to draft — re-preview before publishing.",
            "info",
        )
    else:
        flash("Basics saved.", "success")
    return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b")


@custom_exercises_bp.route("/<int:exercise_id>/checks", methods=["POST"])
@_physio_required
def add_check(exercise_id: int):
    ex = _own_exercise(exercise_id)
    if ex.status == "archived":
        flash("Archived exercises can’t be edited.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))

    form = request.form
    primitive = (form.get("primitive") or "").strip()
    label = (form.get("label") or "").strip() or "Untitled check"
    severity = (form.get("severity") or "pass_fail").strip()
    evaluate_when = (form.get("evaluate_when") or "rep_bottom").strip()
    view = ex.required_view

    if primitive == "distance_ratio" and severity == "pass_fail" and form.get("force_pass_fail") != "1":
        severity = "informational"

    try:
        joints = _parse_joints_from_form(primitive, form)
        compare = _parse_compare_from_form(form)
        gate = _parse_gate_from_form(form)
        norm = validate_check_fields(
            primitive=primitive,
            severity=severity,
            view=view,
            evaluate_when=evaluate_when,
            joints=joints,
            compare=compare,
            gate=gate,
        )
    except SchemaValidationError as exc:
        flash(f"Could not add check: {exc}", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b")

    was_ready = ex.status == "ready"
    _touch_and_maybe_revert(ex)
    sort_order = (max((c.sort_order for c in ex.checks), default=-1) + 1)
    candidate = {
        "primitive": primitive,
        "severity": severity,
        "evaluate_when": evaluate_when,
        "view": view,
        "joints": norm["joints"],
        "compare": norm["compare"],
        "gate": norm["gate"],
    }
    for existing in ex.checks:
        if checks_are_equivalent(existing, candidate):
            flash(
                f"Not added — this matches an existing check (“{existing.label}”) "
                "with the same joints and targets. Change the configuration or edit "
                "the existing check instead.",
                "error",
            )
            return redirect(
                url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b"
            )

    chk = CustomCheck(
        custom_exercise_id=ex.id,
        label=label,
        primitive=primitive,
        severity=severity,
        view=view,
        evaluate_when=evaluate_when,
        joints=norm["joints"],
        compare=norm["compare"],
        gate=norm["gate"],
        sort_order=sort_order,
    )
    db.session.add(chk)
    db.session.commit()
    msg = f"Check “{label}” added."
    if was_ready:
        msg += " Exercise returned to draft — re-preview before publishing."
        flash(msg, "info")
    else:
        flash(msg, "success")
    return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-c")


@custom_exercises_bp.route(
    "/<int:exercise_id>/checks/<int:check_id>", methods=["POST"]
)
@_physio_required
def update_check(exercise_id: int, check_id: int):
    ex = _own_exercise(exercise_id)
    chk = db.session.get(CustomCheck, check_id)
    if chk is None or chk.custom_exercise_id != ex.id:
        abort(404)
    if ex.status == "archived":
        flash("Archived exercises can’t be edited.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))

    form = request.form
    action = (form.get("action") or "save").strip()
    was_ready = ex.status == "ready"
    if action == "delete":
        _touch_and_maybe_revert(ex)
        db.session.delete(chk)
        db.session.commit()
        msg = "Check removed."
        if was_ready:
            msg += " Exercise returned to draft — re-preview before publishing."
            flash(msg, "info")
        else:
            flash(msg, "success")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b")

    primitive = (form.get("primitive") or chk.primitive).strip()
    label = (form.get("label") or chk.label).strip()
    severity = (form.get("severity") or chk.severity).strip()
    evaluate_when = (form.get("evaluate_when") or chk.evaluate_when).strip()
    view = ex.required_view

    try:
        joints = _parse_joints_from_form(primitive, form)
        compare = _parse_compare_from_form(form)
        gate = _parse_gate_from_form(form)
        norm = validate_check_fields(
            primitive=primitive,
            severity=severity,
            view=view,
            evaluate_when=evaluate_when,
            joints=joints,
            compare=compare,
            gate=gate,
        )
    except SchemaValidationError as exc:
        flash(f"Could not update check: {exc}", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b")

    _touch_and_maybe_revert(ex)
    chk.label = label
    chk.primitive = primitive
    chk.severity = severity
    chk.evaluate_when = evaluate_when
    chk.view = view
    chk.joints = norm["joints"]
    chk.compare = norm["compare"]
    chk.gate = norm["gate"]
    db.session.commit()
    msg = "Check updated."
    if was_ready:
        msg += " Exercise returned to draft — re-preview before publishing."
        flash(msg, "info")
    else:
        flash(msg, "success")
    return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-c")


@custom_exercises_bp.route("/<int:exercise_id>/preview", methods=["GET"])
@_physio_required
def preview_form(exercise_id: int):
    ex = _own_exercise(exercise_id)
    if ex.status == "archived":
        flash("Archived exercises can’t be previewed.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))
    return render_template(
        "physio/custom_exercise_preview.html",
        exercise=ex,
        recent_sources=_recent_preview_sources(ex),
    )


@custom_exercises_bp.route("/<int:exercise_id>/preview", methods=["POST"])
@_physio_required
def run_preview(exercise_id: int):
    ex = _own_exercise(exercise_id)
    if ex.status == "archived":
        flash("Archived exercises can’t be previewed.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id))
    if not ex.checks:
        flash("Add at least one form check before previewing.", "error")
        return redirect(url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-b")

    source_mode = (request.form.get("source") or "upload").strip()
    src_path = None
    paths = _preview_paths(ex)
    os.makedirs(paths["root"], exist_ok=True)

    if source_mode == "submission":
        raw_id = request.form.get("submission_id")
        try:
            sub_id = int(raw_id)
        except (TypeError, ValueError):
            flash("Choose a valid submission.", "error")
            return redirect(url_for("custom_exercises.preview_form", exercise_id=ex.id))
        sub = db.session.get(ExerciseSubmission, sub_id)
        patient = db.session.get(User, sub.patient_id) if sub else None
        if sub is None or patient is None or patient.physio_id != current_user.id:
            abort(403)
        src_path = (
            sub.side_video_path if ex.required_view == "side" else sub.front_video_path
        )
        if not src_path or not os.path.isfile(src_path):
            flash("That submission has no usable video for this camera angle.", "error")
            return redirect(url_for("custom_exercises.preview_form", exercise_id=ex.id))
    else:
        upload = request.files.get("preview_video")
        if not upload or not upload.filename:
            flash("Upload a video to preview.", "error")
            return redirect(url_for("custom_exercises.preview_form", exercise_id=ex.id))
        filename = secure_filename(upload.filename)
        if not _allowed_video(filename):
            flash("Video must be MP4, MOV, AVI, or WebM.", "error")
            return redirect(url_for("custom_exercises.preview_form", exercise_id=ex.id))
        ext = os.path.splitext(filename)[1].lower() or ".mp4"
        staging = os.path.join(paths["root"], f"upload{ext}")
        upload.save(staging)
        src_path = staging

    if os.path.abspath(src_path) != os.path.abspath(paths["source"]):
        shutil.copy2(src_path, paths["source"])
        src_path = paths["source"]

    if os.path.isdir(paths["analysis"]):
        shutil.rmtree(paths["analysis"], ignore_errors=True)
    os.makedirs(paths["analysis"], exist_ok=True)

    try:
        result = analyze_exercise(
            src_path,
            paths["analysis"],
            view=ex.required_view,
            exercise=ex.exercise_name,
        )
    except Exception as exc:
        with open(paths["result_json"], "w", encoding="utf-8") as fh:
            json.dump({"error": str(exc)}, fh)
        flash(f"Preview analysis failed: {exc}", "error")
        return redirect(url_for("custom_exercises.preview_result", exercise_id=ex.id))

    try:
        with open(paths["result_json"], "w", encoding="utf-8") as fh:
            json.dump(result, fh)
    except TypeError:
        with open(paths["result_json"], "w", encoding="utf-8") as fh:
            json.dump(json.loads(json.dumps(result, default=str)), fh)

    ex.preview_passed_at = datetime.now(timezone.utc)
    ex.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash("Preview succeeded. You can publish when you’re satisfied.", "success")
    return redirect(url_for("custom_exercises.preview_result", exercise_id=ex.id))


@custom_exercises_bp.route("/<int:exercise_id>/preview/result", methods=["GET"])
@_physio_required
def preview_result(exercise_id: int):
    ex = _own_exercise(exercise_id)
    result = _load_preview_result(ex)
    error = None
    summary_items = []
    has_annotated = False
    if result is None:
        error = "No preview result yet. Run a preview first."
    elif result.get("error"):
        error = result["error"]
        summary_items = format_result_items(result)
    else:
        summary_items = format_result_items(result)
        ann = result.get("annotated_video_path")
        has_annotated = bool(ann and os.path.isfile(ann))

    return render_template(
        "physio/custom_exercise_preview_result.html",
        exercise=ex,
        summary_items=summary_items,
        error=error,
        has_annotated=has_annotated,
        can_publish=_can_publish(ex) and error is None,
        status_badge_class=status_badge_class(ex.status),
    )


@custom_exercises_bp.route(
    "/<int:exercise_id>/preview/media/<video_type>", methods=["GET"]
)
@_physio_required
def preview_media(exercise_id: int, video_type: str):
    ex = _own_exercise(exercise_id)
    paths = _preview_paths(ex)
    path = None
    if video_type == "source":
        path = paths["source"]
    elif video_type == "annotated":
        result = _load_preview_result(ex) or {}
        path = result.get("annotated_video_path")
    else:
        abort(404)
    if not path or not os.path.isfile(path):
        abort(404)
    return send_file(path, mimetype="video/mp4", conditional=True, as_attachment=False)


@custom_exercises_bp.route("/<int:exercise_id>/publish", methods=["POST"])
@_physio_required
def publish_exercise(exercise_id: int):
    ex = _own_exercise(exercise_id)
    try:
        assert_ready_to_publish(
            check_count=len(ex.checks),
            preview_passed_at=ex.preview_passed_at,
            status=ex.status,
        )
    except SchemaValidationError as exc:
        flash(str(exc), "error")
        return redirect(
            url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-c"
        )

    if ex.status == "ready":
        flash("Already published.", "info")
        return redirect(
            url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-c"
        )

    ex.status = "ready"
    ex.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash(f"“{ex.display_name}” published — ready to assign.", "success")
    return redirect(
        url_for("custom_exercises.edit_exercise", exercise_id=ex.id) + "#step-c"
    )


@custom_exercises_bp.route("/<int:exercise_id>/archive", methods=["POST"])
@_physio_required
def archive_exercise(exercise_id: int):
    ex = _own_exercise(exercise_id)
    ex.status = "archived"
    ex.preview_passed_at = None
    ex.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    flash(f"“{ex.display_name}” archived.", "success")
    return redirect(url_for("custom_exercises.list_exercises"))
