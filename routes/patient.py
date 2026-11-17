import os
from datetime import datetime, timezone

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required

from exercise_config import (
    FRONT_ONLY_EXERCISES,
    SELECTABLE_EXERCISE_NAMES,
    SIDE_ONLY_EXERCISES,
    TARGET_ANGLE_EXERCISES,
    default_target_angle,
    display_name_for,
    is_known_exercise,
    parse_target_angle,
    required_view_for,
    resolve_target_angle,
    supports_target_angle,
    target_angle_meta,
    threshold_overrides_for_target,
    upload_hints_for,
)
from assignment_schedule import (
    ASSIGNMENT_STATUS_ACTIVE,
    close_expired_assignments,
    program_lifetime_summary,
    week_progress_for_assignment,
)
from models import ExerciseAssignment, ExerciseSubmission, FlagOverride, db
from patient_result_summary import build_patient_result_paragraph
from pose_analysis import analyze_exercise, combine_results
from trend_metrics import exercises_with_trend_data, patient_trend_series
from utils import (
    format_result_items,
    get_display_result,
    get_view_coverage_notes,
    parse_optional_scale,
    require_submission_access,
)

patient_bp = Blueprint("patient", __name__, url_prefix="/patient")

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm"}


def patient_required(f):
    from functools import wraps

    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user.role != "patient":
            flash("Patients only.", "error")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)

    return decorated


def _allowed_file(filename):
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTENSIONS


def _has_upload(file_storage):
    return file_storage and file_storage.filename


def _save_upload(file_storage, dest_path):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    file_storage.save(dest_path)


def _run_analysis(
    video_path,
    output_dir,
    view,
    exercise,
    *,
    threshold_overrides=None,
    threshold_source=None,
):
    return analyze_exercise(
        video_path,
        output_dir,
        view=view,
        exercise=exercise,
        threshold_overrides=threshold_overrides,
        threshold_source=threshold_source,
    )


def _get_own_assignment(assignment_id: int | None) -> ExerciseAssignment | None:
    """Return assignment if it belongs to the current patient; abort on bad ownership."""
    if assignment_id is None:
        return None
    assignment = db.session.get(ExerciseAssignment, assignment_id)
    if assignment is None:
        abort(404)
    if assignment.patient_id != current_user.id:
        abort(403)
    return assignment


def _render_submit(
    *,
    assignment=None,
    status=200,
):
    locked_exercise = assignment.exercise_name if assignment else None
    selected = (locked_exercise or "squat").strip().lower()
    req_view = required_view_for(selected)
    hints = upload_hints_for(selected)

    if locked_exercise:
        exercises = [locked_exercise]
    else:
        from custom_exercise_compile import ready_custom_keys_for_physio

        exercises = list(SELECTABLE_EXERCISE_NAMES)
        if current_user.physio_id:
            exercises = exercises + ready_custom_keys_for_physio(current_user.physio_id)

    return render_template(
        "patient/submit.html",
        exercises=exercises,
        exercise_labels={n: display_name_for(n) for n in exercises},
        side_only_exercises=sorted(SIDE_ONLY_EXERCISES),
        front_only_exercises=sorted(FRONT_ONLY_EXERCISES),
        assignment=assignment,
        locked_exercise=locked_exercise,
        selected_exercise=selected,
        required_view=req_view,
        show_side_upload=req_view in (None, "side"),
        show_front_upload=req_view in (None, "front"),
        show_target_angle=supports_target_angle(selected),
        target_angle_meta=target_angle_meta(selected),
        target_angle_exercises=sorted(TARGET_ANGLE_EXERCISES.keys()),
        target_angle_defaults={
            name: default_target_angle(name) for name in TARGET_ANGLE_EXERCISES
        },
        target_angle_labels={
            name: meta["form_label"] for name, meta in TARGET_ANGLE_EXERCISES.items()
        },
        target_angle_hints={
            name: meta["form_hint"] for name, meta in TARGET_ANGLE_EXERCISES.items()
        },
        upload_hints=hints,
        upload_hints_by_exercise={
            name: upload_hints_for(name) for name in exercises
        },
    ), status


@patient_bp.route("/assignments")
@patient_required
def assignments():
    close_expired_assignments(patient_id=current_user.id)

    rows = (
        ExerciseAssignment.query.filter_by(patient_id=current_user.id)
        .order_by(ExerciseAssignment.created_at.desc())
        .all()
    )
    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=current_user.id).all()
    )

    active_rows = []
    past_rows = []
    for a in rows:
        life = program_lifetime_summary(a, submissions)
        if a.status == ASSIGNMENT_STATUS_ACTIVE:
            wp = week_progress_for_assignment(a, submissions)
            active_rows.append({"assignment": a, "week": wp, "lifetime": life})
        else:
            past_rows.append({"assignment": a, "lifetime": life})

    active_rows.sort(
        key=lambda r: (
            0 if r["week"]["state"] == "behind" else 1,
            -(r["assignment"].created_at.timestamp()),
        )
    )
    past_rows.sort(key=lambda r: -(r["assignment"].created_at.timestamp()))

    return render_template(
        "patient/assignments.html",
        active_rows=active_rows,
        past_rows=past_rows,
    )


@patient_bp.route("/submit", methods=["GET", "POST"])
@patient_required
def submit():
    raw_assignment_id = request.values.get("assignment_id")
    assignment_id = None
    if raw_assignment_id:
        try:
            assignment_id = int(raw_assignment_id)
        except ValueError:
            flash("Invalid assignment.", "error")
            return redirect(url_for("patient.assignments"))

    assignment = _get_own_assignment(assignment_id)
    if assignment is not None and assignment.status != ASSIGNMENT_STATUS_ACTIVE:
        flash("That program has ended.", "error")
        return redirect(url_for("patient.assignments"))

    if request.method == "POST":
        if assignment is not None:
            exercise_name = assignment.exercise_name
        else:
            exercise_name = (
                request.form.get("exercise_name", "squat").strip().lower() or "squat"
            )

        if assignment is not None:
            if not is_known_exercise(exercise_name):
                flash("This assignment’s exercise is no longer available.", "error")
                return redirect(url_for("patient.assignments"))
        else:
            from custom_exercise_compile import ready_custom_keys_for_physio

            allowed = list(SELECTABLE_EXERCISE_NAMES)
            if current_user.physio_id:
                allowed = allowed + ready_custom_keys_for_physio(current_user.physio_id)
            if exercise_name not in allowed:
                flash(
                    "Unsupported exercise. Choose a built-in or a published "
                    "custom exercise from your physiotherapist.",
                    "error",
                )
                return _render_submit(assignment=assignment, status=400)

        side_file = request.files.get("side_video")
        front_file = request.files.get("front_video")

        has_side = _has_upload(side_file)
        has_front = _has_upload(front_file)

        # Single-view exercises: require the clinical plane; ignore the other upload
        req = required_view_for(exercise_name)
        if req == "side":
            if not has_side:
                flash(
                    f"{display_name_for(exercise_name)} requires a side-view video.",
                    "error",
                )
                return _render_submit(assignment=assignment, status=400)
            if has_front:
                flash(
                    f"Front view ignored for {display_name_for(exercise_name)} — "
                    "only the side video is analyzed.",
                    "info",
                )
                has_front = False
        elif req == "front":
            if not has_front:
                flash(
                    f"{display_name_for(exercise_name)} requires a front-view video.",
                    "error",
                )
                return _render_submit(assignment=assignment, status=400)
            if has_side:
                flash(
                    f"Side view ignored for {display_name_for(exercise_name)} — "
                    "only the front video is analyzed.",
                    "info",
                )
                has_side = False

        if not has_side and not has_front:
            flash(
                "Please upload at least one video: side view, front view, or both.",
                "error",
            )
            return _render_submit(assignment=assignment, status=400)

        if has_side and not _allowed_file(side_file.filename):
            flash("Side video must be MP4, MOV, AVI, or WebM.", "error")
            return _render_submit(assignment=assignment, status=400)

        if has_front and not _allowed_file(front_file.filename):
            flash("Front video must be MP4, MOV, AVI, or WebM.", "error")
            return _render_submit(assignment=assignment, status=400)

        # Optional peak-angle target (abduction / extension — see TARGET_ANGLE_EXERCISES)
        patient_target = None
        assignment_target = None
        threshold_overrides = None
        threshold_source = None
        if supports_target_angle(exercise_name):
            if assignment is not None and assignment.target_angle is not None:
                assignment_target = float(assignment.target_angle)
            else:
                try:
                    patient_target = parse_target_angle(
                        request.form.get("target_angle")
                    )
                except ValueError as exc:
                    flash(str(exc), "error")
                    return _render_submit(assignment=assignment, status=400)
            peak_threshold, peak_source = resolve_target_angle(
                exercise_name,
                assignment_target=assignment_target,
                patient_target=patient_target,
            )
            threshold_overrides = threshold_overrides_for_target(
                exercise_name, peak_threshold
            )
            threshold_source = peak_source

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        upload_root = os.path.join(current_app.config["UPLOAD_DIR"], str(current_user.id))
        side_path = None
        front_path = None

        try:
            if has_side:
                side_path = os.path.join(upload_root, f"{timestamp}_side.mp4")
                _save_upload(side_file, side_path)
            if has_front:
                front_path = os.path.join(upload_root, f"{timestamp}_front.mp4")
                _save_upload(front_file, front_path)
        except OSError as exc:
            flash(f"Could not save uploaded video: {exc}", "error")
            return _render_submit(assignment=assignment, status=500)

        try:
            pain_level = parse_optional_scale(
                request.form.get("pain_level"), field_label="Pain level"
            )
            difficulty_level = parse_optional_scale(
                request.form.get("difficulty_level"), field_label="Difficulty"
            )
        except ValueError as exc:
            flash(str(exc), "error")
            return _render_submit(assignment=assignment, status=400)

        submission = ExerciseSubmission(
            patient_id=current_user.id,
            assignment_id=assignment.id if assignment is not None else None,
            exercise_name=exercise_name,
            side_video_path=side_path,
            front_video_path=front_path,
            status="pending",
            pain_level=pain_level,
            difficulty_level=difficulty_level,
        )
        db.session.add(submission)
        db.session.commit()

        side_result = None
        front_result = None
        error_message = None

        try:
            if has_side:
                side_output_dir = os.path.join(upload_root, f"{timestamp}_side_analysis")
                side_result = _run_analysis(
                    side_path,
                    side_output_dir,
                    view="side",
                    exercise=exercise_name,
                    threshold_overrides=threshold_overrides,
                    threshold_source=threshold_source,
                )

            if has_front:
                front_output_dir = os.path.join(
                    upload_root, f"{timestamp}_front_analysis"
                )
                front_result = _run_analysis(
                    front_path,
                    front_output_dir,
                    view="front",
                    exercise=exercise_name,
                    threshold_overrides=threshold_overrides,
                    threshold_source=threshold_source,
                )

            combined = combine_results(side_result, front_result)

            submission.side_result_json = side_result
            submission.front_result_json = front_result
            submission.combined_result_json = combined
            submission.status = "processed"
            # Programs stay active until duration elapses or physio ends them.
        except Exception as exc:
            error_message = str(exc)
            submission.combined_result_json = {"error": error_message}
            submission.status = "error"

        db.session.commit()

        if error_message:
            flash(f"Analysis failed: {error_message}", "error")
        else:
            flash("Analysis complete.", "success")

        return redirect(url_for("patient.view_submission", submission_id=submission.id))

    return _render_submit(assignment=assignment)


@patient_bp.route("/trend-data")
@patient_required
def trend_data():
    exercise = (request.args.get("exercise") or "").strip().lower()
    metric = (request.args.get("metric") or "form").strip().lower()
    if not exercise:
        available = exercises_with_trend_data(current_user.id)
        if not available:
            return jsonify({
                "exercise": "",
                "display_name": "",
                "points": [],
                "count": 0,
                "can_chart": False,
                "available_metrics": [],
            })
        exercise = available[0]
    return jsonify(patient_trend_series(current_user.id, exercise, metric=metric))


@patient_bp.route("/my-submissions")
@patient_required
def my_submissions():
    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=current_user.id)
        .order_by(ExerciseSubmission.created_at.desc())
        .all()
    )
    trend_exercises = exercises_with_trend_data(current_user.id)
    return render_template(
        "patient/my_submissions.html",
        submissions=submissions,
        trend_exercises=trend_exercises,
        trend_data_url=url_for("patient.trend_data"),
    )


@patient_bp.route("/submissions/<int:submission_id>")
@login_required
def view_submission(submission_id):
    submission = db.session.get(ExerciseSubmission, submission_id)
    require_submission_access(current_user, submission)

    display_result = get_display_result(submission)
    summary_items = format_result_items(display_result)
    patient_summary = build_patient_result_paragraph(display_result)
    view_notes = get_view_coverage_notes(submission)
    assignment = submission.assignment
    flag_overrides = {
        row.flag_key: row
        for row in FlagOverride.query.filter_by(submission_id=submission.id).all()
    }

    rep_count = None
    if display_result:
        rep_count = display_result.get("rep_count")
        if rep_count is None and display_result.get("metrics"):
            rep_count = display_result["metrics"].get("total_reps")

    return render_template(
        "submission_detail.html",
        submission=submission,
        summary_items=summary_items,
        patient_summary=patient_summary,
        flag_overrides=flag_overrides,
        view_notes=view_notes,
        side_result=submission.side_result_json,
        front_result=submission.front_result_json,
        assignment=assignment,
        review_mode=False,
        patient_rep_count=rep_count,
    )
