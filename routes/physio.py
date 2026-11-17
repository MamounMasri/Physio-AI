from datetime import date, datetime, timezone

from flask import Blueprint, abort, current_app, flash, jsonify, make_response, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from assignment_schedule import (
    ASSIGNMENT_STATUS_ACTIVE,
    ASSIGNMENT_STATUS_ENDED,
    close_expired_assignments,
    compute_end_date,
    end_assignment_by_physio,
    program_lifetime_summary,
    week_progress_for_assignment,
)
from exercise_config import (
    SELECTABLE_EXERCISE_NAMES,
    TARGET_ANGLE_EXERCISES,
    default_target_angle,
    display_name_for,
    parse_target_angle,
    supports_target_angle,
)
from messaging import unread_counts_by_patient
from models import ExerciseAssignment, ExerciseSubmission, FlagOverride, User, db
from patient_report import (
    build_patient_report_context,
    default_report_range,
    load_report_css,
    parse_report_date_range,
)
from trend_metrics import exercises_with_trend_data, patient_trend_series
from utils import (
    adherence_sort_key,
    compute_patient_progress,
    count_flagged_issues,
    format_result_items,
    get_display_result,
    get_view_coverage_notes,
    mark_high_pain_reviewed,
    patient_belongs_to_physio,
    require_submission_access,
    roster_status_label,
)

physio_bp = Blueprint("physio", __name__, url_prefix="/physio")


def physio_required(f):
    from functools import wraps

    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if current_user.role != "physio":
            flash("Physiotherapists only.", "error")
            return redirect(url_for("dashboard"))
        return f(*args, **kwargs)

    return decorated


def _require_own_patient(patient_id: int) -> User:
    patient = db.session.get(User, patient_id)
    if not patient_belongs_to_physio(patient, current_user):
        abort(403)
    return patient


def _require_own_assignment(assignment_id: int) -> ExerciseAssignment:
    assignment = db.session.get(ExerciseAssignment, assignment_id)
    if assignment is None:
        abort(404)
    if assignment.physio_id != current_user.id:
        abort(403)
    return assignment


@physio_bp.route("/dashboard")
@physio_required
def dashboard():
    # Show submissions from this physio's patients (plus legacy unassigned for visibility)
    submissions = (
        ExerciseSubmission.query.join(User, ExerciseSubmission.patient_id == User.id)
        .filter(User.physio_id == current_user.id)
        .add_columns(User.name.label("patient_name"))
        .order_by(ExerciseSubmission.created_at.desc())
        .all()
    )

    rows = []
    for submission, patient_name in submissions:
        result = get_display_result(submission)
        rows.append({
            "submission": submission,
            "patient_name": patient_name,
            "issue_count": count_flagged_issues(result),
            "has_error": submission.status == "error",
        })

    return render_template("physio/dashboard.html", rows=rows)


@physio_bp.route("/patients")
@physio_required
def patients():
    close_expired_assignments(physio_id=current_user.id)

    sort = (request.args.get("sort") or "needs_attention").strip().lower()
    if sort not in ("needs_attention", "recent_activity", "name"):
        sort = "needs_attention"

    patients_list = (
        User.query.filter_by(role="patient", physio_id=current_user.id)
        .order_by(User.name)
        .all()
    )
    rows = []
    unread_map = unread_counts_by_patient(current_user.id)
    for patient in patients_list:
        assignments = ExerciseAssignment.query.filter_by(
            physio_id=current_user.id,
            patient_id=patient.id,
        ).all()
        active = sum(1 for a in assignments if a.status == ASSIGNMENT_STATUS_ACTIVE)
        ended = sum(1 for a in assignments if a.status == ASSIGNMENT_STATUS_ENDED)
        progress = compute_patient_progress(patient.id, history_days=28)
        progress["_patient_name"] = patient.name
        rows.append({
            "patient": patient,
            "active": active,
            "ended": ended,
            "pending": active,  # template compat
            "completed": ended,
            "total": len(assignments),
            "progress": progress,
            "activity_label": roster_status_label(progress),
            "has_programs": bool(progress.get("programs")),
            "high_pain": bool((progress.get("high_pain") or {}).get("active")),
            "unread_messages": unread_map.get(patient.id, 0),
        })

    rows.sort(key=lambda r: adherence_sort_key(r["progress"], sort))

    return render_template(
        "physio/patients.html",
        rows=rows,
        sort=sort,
    )


@physio_bp.route("/patients/<int:patient_id>")
@physio_required
def patient_detail(patient_id):
    patient = _require_own_patient(patient_id)
    close_expired_assignments(patient_id=patient.id)

    submissions = (
        ExerciseSubmission.query.filter_by(patient_id=patient.id)
        .order_by(ExerciseSubmission.created_at.desc())
        .all()
    )
    assignments = (
        ExerciseAssignment.query.filter_by(
            physio_id=current_user.id,
            patient_id=patient.id,
        )
        .order_by(ExerciseAssignment.created_at.desc())
        .all()
    )
    progress = compute_patient_progress(patient.id)
    trend_exercises = exercises_with_trend_data(patient.id)
    report_start, report_end = default_report_range()

    active_rows = []
    past_rows = []
    for a in assignments:
        life = program_lifetime_summary(a, submissions)
        if a.status == ASSIGNMENT_STATUS_ACTIVE:
            wp = week_progress_for_assignment(a, submissions)
            active_rows.append({"assignment": a, "week": wp, "lifetime": life})
        else:
            past_rows.append({"assignment": a, "lifetime": life})

    return render_template(
        "physio/patient_detail.html",
        patient=patient,
        submissions=submissions,
        assignments=assignments,
        active_rows=active_rows,
        past_rows=past_rows,
        progress=progress,
        trend_exercises=trend_exercises,
        trend_data_url=url_for("physio.trend_data", patient_id=patient.id),
        report_start=report_start.isoformat(),
        report_end=report_end.isoformat(),
    )


def _assignable_exercises_for_physio(physio_id: int) -> list[str]:
    """Selectable built-ins plus this physio's ready customs (draft/archived excluded)."""
    from custom_exercise_compile import ready_custom_keys_for_physio

    return list(SELECTABLE_EXERCISE_NAMES) + ready_custom_keys_for_physio(physio_id)


def _assign_form_context(patient, **extra):
    today = date.today().isoformat()
    exercises = _assignable_exercises_for_physio(current_user.id)
    return {
        "patient": patient,
        "exercises": exercises,
        "exercise_labels": {n: display_name_for(n) for n in exercises},
        "target_angle_exercises": sorted(TARGET_ANGLE_EXERCISES.keys()),
        "target_angle_defaults": {
            name: default_target_angle(name) for name in TARGET_ANGLE_EXERCISES
        },
        "target_angle_labels": {
            name: meta["form_label"] for name, meta in TARGET_ANGLE_EXERCISES.items()
        },
        "target_angle_hints": {
            name: meta["form_hint"] for name, meta in TARGET_ANGLE_EXERCISES.items()
        },
        "form_start_date": today,
        "form_frequency": 3,
        "form_duration_weeks": 4,
        "form_ongoing": False,
        **extra,
    }


def _parse_schedule_fields(form) -> tuple[int, int | None, date]:
    """Parse frequency, duration (None = ongoing), start_date from assign form."""
    raw_freq = (form.get("frequency_per_week") or "1").strip()
    try:
        frequency = int(raw_freq)
    except ValueError as exc:
        raise ValueError("Frequency must be a whole number between 1 and 7.") from exc
    if frequency < 1 or frequency > 7:
        raise ValueError("Frequency must be between 1 and 7 sessions per week.")

    ongoing = form.get("ongoing") in ("1", "on", "true", "yes")
    duration_weeks: int | None
    if ongoing:
        duration_weeks = None
    else:
        raw_dur = (form.get("duration_weeks") or "").strip()
        if not raw_dur:
            raise ValueError("Enter a duration in weeks, or choose Ongoing.")
        try:
            duration_weeks = int(raw_dur)
        except ValueError as exc:
            raise ValueError("Duration must be a whole number of weeks.") from exc
        if duration_weeks < 1 or duration_weeks > 52:
            raise ValueError("Duration must be between 1 and 52 weeks.")

    raw_start = (form.get("start_date") or "").strip()
    if not raw_start:
        start = date.today()
    else:
        try:
            start = date.fromisoformat(raw_start)
        except ValueError as exc:
            raise ValueError("Start date must be YYYY-MM-DD.") from exc

    return frequency, duration_weeks, start


@physio_bp.route("/patients/<int:patient_id>/assign", methods=["GET", "POST"])
@physio_required
def assign_exercise(patient_id):
    patient = _require_own_patient(patient_id)

    if request.method == "POST":
        exercise_name = (request.form.get("exercise_name") or "").strip().lower()
        instructions = (request.form.get("instructions") or "").strip() or None

        assignable = _assignable_exercises_for_physio(current_user.id)
        if exercise_name not in assignable:
            flash(
                "Unsupported exercise. Choose a built-in or one of your published "
                "custom exercises.",
                "error",
            )
            return render_template(
                "physio/assign.html",
                **_assign_form_context(patient),
            ), 400

        target_angle = None
        if supports_target_angle(exercise_name):
            try:
                target_angle = parse_target_angle(request.form.get("target_angle"))
            except ValueError as exc:
                flash(str(exc), "error")
                return render_template(
                    "physio/assign.html",
                    **_assign_form_context(
                        patient,
                        selected_exercise=exercise_name,
                        form_target_angle=request.form.get("target_angle", ""),
                        form_instructions=instructions or "",
                        form_frequency=request.form.get("frequency_per_week", "3"),
                        form_duration_weeks=request.form.get("duration_weeks", "4"),
                        form_ongoing=request.form.get("ongoing") in ("1", "on", "true", "yes"),
                        form_start_date=request.form.get("start_date") or date.today().isoformat(),
                    ),
                ), 400

        try:
            frequency, duration_weeks, start = _parse_schedule_fields(request.form)
        except ValueError as exc:
            flash(str(exc), "error")
            return render_template(
                "physio/assign.html",
                **_assign_form_context(
                    patient,
                    selected_exercise=exercise_name,
                    form_target_angle=request.form.get("target_angle", ""),
                    form_instructions=instructions or "",
                    form_frequency=request.form.get("frequency_per_week", "3"),
                    form_duration_weeks=request.form.get("duration_weeks", "4"),
                    form_ongoing=request.form.get("ongoing") in ("1", "on", "true", "yes"),
                    form_start_date=request.form.get("start_date") or date.today().isoformat(),
                ),
            ), 400

        end = compute_end_date(start, duration_weeks)
        assignment = ExerciseAssignment(
            physio_id=current_user.id,
            patient_id=patient.id,
            exercise_name=exercise_name,
            instructions=instructions,
            target_angle=target_angle,
            frequency_per_week=frequency,
            duration_weeks=duration_weeks,
            start_date=start,
            end_date=end,
            status=ASSIGNMENT_STATUS_ACTIVE,
        )
        db.session.add(assignment)
        db.session.commit()

        if duration_weeks is None:
            schedule_note = f"{frequency}×/week, ongoing"
        else:
            schedule_note = f"{frequency}×/week for {duration_weeks} week{'s' if duration_weeks != 1 else ''}"
        flash(
            f"Assigned {display_name_for(exercise_name)} to {patient.name} "
            f"({schedule_note}).",
            "success",
        )
        return redirect(url_for("physio.patient_detail", patient_id=patient.id))

    return render_template(
        "physio/assign.html",
        **_assign_form_context(patient, selected_exercise="squat"),
    )


@physio_bp.route("/patients/<int:patient_id>/trend-data")
@physio_required
def trend_data(patient_id):
    patient = _require_own_patient(patient_id)
    exercise = (request.args.get("exercise") or "").strip().lower()
    metric = (request.args.get("metric") or "form").strip().lower()
    if not exercise:
        available = exercises_with_trend_data(patient.id)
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
    return jsonify(patient_trend_series(patient.id, exercise, metric=metric))


@physio_bp.route("/patients/<int:patient_id>/report")
@physio_required
def patient_report(patient_id):
    patient = _require_own_patient(patient_id)
    try:
        start_date, end_date = parse_report_date_range(
            request.args.get("start"),
            request.args.get("end"),
        )
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("physio.patient_detail", patient_id=patient.id))

    context = build_patient_report_context(
        patient,
        current_user,
        start_date=start_date,
        end_date=end_date,
    )
    context["report_css"] = load_report_css(current_app.static_folder)
    html = render_template("reports/patient_report.html", **context)
    try:
        from weasyprint import HTML
    except ImportError as exc:
        flash("PDF generation is not available on this server.", "error")
        return redirect(url_for("physio.patient_detail", patient_id=patient.id))

    pdf_bytes = HTML(string=html).write_pdf()

    safe_name = "".join(c if c.isalnum() or c in "-_" else "-" for c in patient.name)
    filename = f"physio-report-{safe_name}-{start_date.isoformat()}-{end_date.isoformat()}.pdf"
    response = make_response(pdf_bytes)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@physio_bp.route("/assignments/<int:assignment_id>/end", methods=["POST"])
@physio_required
def end_program(assignment_id):
    assignment = _require_own_assignment(assignment_id)
    if assignment.status != ASSIGNMENT_STATUS_ACTIVE:
        flash("That program is already ended.", "error")
        return redirect(
            url_for("physio.patient_detail", patient_id=assignment.patient_id)
        )
    end_assignment_by_physio(assignment)
    db.session.commit()
    flash(
        f"Ended {display_name_for(assignment.exercise_name)} program.",
        "success",
    )
    return redirect(url_for("physio.patient_detail", patient_id=assignment.patient_id))


def _flag_overrides_by_key(submission_id: int) -> dict:
    rows = (
        FlagOverride.query.filter_by(submission_id=submission_id)
        .order_by(FlagOverride.created_at.asc())
        .all()
    )
    return {row.flag_key: row for row in rows}


@physio_bp.route("/review/<int:submission_id>", methods=["GET", "POST"])
@physio_required
def review(submission_id):
    submission = db.session.get(ExerciseSubmission, submission_id)
    require_submission_access(current_user, submission)
    mark_high_pain_reviewed(submission, current_user)

    if request.method == "POST":
        submission.physio_notes = request.form.get("physio_notes", "").strip() or None
        if submission.status != "error":
            submission.status = "reviewed"
        db.session.commit()
        flash("Review saved.", "success")
        return redirect(url_for("physio.review", submission_id=submission.id))

    display_result = get_display_result(submission)
    summary_items = format_result_items(display_result)
    view_notes = get_view_coverage_notes(submission)
    assignment = submission.assignment

    return render_template(
        "submission_detail.html",
        submission=submission,
        patient_name=submission.patient.name,
        summary_items=summary_items,
        flag_overrides=_flag_overrides_by_key(submission.id),
        view_notes=view_notes,
        side_result=submission.side_result_json,
        front_result=submission.front_result_json,
        assignment=assignment,
        review_mode=True,
    )


@physio_bp.route(
    "/review/<int:submission_id>/flags/<flag_key>/override",
    methods=["POST"],
)
@physio_required
def upsert_flag_override(submission_id, flag_key):
    submission = db.session.get(ExerciseSubmission, submission_id)
    require_submission_access(current_user, submission)

    flag_key = (flag_key or "").strip()
    if not flag_key or len(flag_key) > 80:
        flash("Invalid flag key.", "error")
        return redirect(url_for("physio.review", submission_id=submission.id))

    # Only allow overriding flags that exist on this submission's result
    display_result = get_display_result(submission) or {}
    flags = display_result.get("flags") or {}
    if flag_key not in flags:
        flash("That flag is not present on this submission.", "error")
        return redirect(url_for("physio.review", submission_id=submission.id))

    note = (request.form.get("note") or "").strip() or None
    existing = FlagOverride.query.filter_by(
        submission_id=submission.id, flag_key=flag_key
    ).first()
    if existing:
        existing.note = note
        existing.physio_id = current_user.id
        existing.created_at = datetime.now(timezone.utc)
        flash("Flag review updated.", "success")
    else:
        db.session.add(
            FlagOverride(
                submission_id=submission.id,
                flag_key=flag_key,
                physio_id=current_user.id,
                note=note,
            )
        )
        flash("Flag marked as reviewed.", "success")
    db.session.commit()
    return redirect(url_for("physio.review", submission_id=submission.id))


@physio_bp.route(
    "/review/<int:submission_id>/flags/<flag_key>/override/remove",
    methods=["POST"],
)
@physio_required
def remove_flag_override(submission_id, flag_key):
    submission = db.session.get(ExerciseSubmission, submission_id)
    require_submission_access(current_user, submission)

    flag_key = (flag_key or "").strip()
    existing = FlagOverride.query.filter_by(
        submission_id=submission.id, flag_key=flag_key
    ).first()
    if existing:
        # Hard-delete: the active clinical stance is "no override". Re-adding
        # creates a fresh row with a new timestamp; we don't keep a soft-deleted
        # audit trail for this lightweight annotation feature.
        db.session.delete(existing)
        db.session.commit()
        flash("Flag review removed.", "success")
    return redirect(url_for("physio.review", submission_id=submission.id))
