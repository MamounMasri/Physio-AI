"""Physio–patient messaging: inbox, thread, send, poll, photo, references."""

from __future__ import annotations

import mimetypes
import os

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required

from messaging import (
    can_access_message_thread,
    fetch_thread_messages,
    inbox_threads_for_physio,
    mark_thread_read,
    message_to_dict,
    reference_picker_items,
    save_message_photo,
    thread_pair_for_user,
    unread_count_for_user,
    validate_message_reference,
    validate_photo_upload,
)
from models import Message, User, db

messages_bp = Blueprint("messages", __name__)


def _wants_json() -> bool:
    return (
        request.accept_mimetypes.best == "application/json"
        or request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.args.get("format") == "json"
        or request.form.get("format") == "json"
    )


def _json_error(message: str, status: int):
    return jsonify({"error": message}), status


@messages_bp.route("/messages")
@login_required
def inbox():
    """Patient: open their physio thread. Physio: inbox of patient threads."""
    if current_user.role == "patient":
        if not current_user.physio_id:
            flash("You are not assigned to a physiotherapist yet.", "error")
            return redirect(url_for("dashboard"))
        return redirect(url_for("messages.thread"))

    if current_user.role == "physio":
        threads = inbox_threads_for_physio(current_user)
        return render_template(
            "messages/inbox.html",
            threads=threads,
            total_unread=unread_count_for_user(current_user),
        )

    abort(403)


@messages_bp.route("/messages/thread")
@login_required
def thread():
    """Patient's conversation with their assigned physio."""
    if current_user.role != "patient":
        return redirect(url_for("messages.inbox"))
    try:
        physio_id, patient_id = thread_pair_for_user(current_user)
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("dashboard"))

    physio = db.session.get(User, physio_id)
    messages = fetch_thread_messages(physio_id, patient_id)
    mark_thread_read(physio_id, patient_id, current_user.id)

    last_id = messages[-1].id if messages else 0
    messages_payload = [
        message_to_dict(m, viewer_id=current_user.id, viewer=current_user)
        for m in messages
    ]
    return render_template(
        "messages/thread.html",
        messages=messages,
        messages_payload=messages_payload,
        counterpart=physio,
        counterpart_role="physio",
        patient_id=patient_id,
        poll_url=url_for("messages.poll"),
        send_url=url_for("messages.send"),
        references_url=url_for("messages.references"),
        last_message_id=last_id,
        viewer_id=current_user.id,
    )


@messages_bp.route("/physio/patients/<int:patient_id>/messages")
@login_required
def physio_thread(patient_id):
    """Physio conversation with one roster patient."""
    if current_user.role != "physio":
        abort(403)
    try:
        physio_id, pid = thread_pair_for_user(current_user, patient_id=patient_id)
    except PermissionError:
        abort(403)
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("messages.inbox"))

    patient = db.session.get(User, pid)
    messages = fetch_thread_messages(physio_id, pid)
    mark_thread_read(physio_id, pid, current_user.id)

    last_id = messages[-1].id if messages else 0
    messages_payload = [
        message_to_dict(m, viewer_id=current_user.id, viewer=current_user)
        for m in messages
    ]
    return render_template(
        "messages/thread.html",
        messages=messages,
        messages_payload=messages_payload,
        counterpart=patient,
        counterpart_role="patient",
        patient_id=pid,
        poll_url=url_for("messages.poll", patient_id=pid),
        send_url=url_for("messages.send"),
        references_url=url_for("messages.references", patient_id=pid),
        last_message_id=last_id,
        viewer_id=current_user.id,
    )


@messages_bp.route("/messages/references")
@login_required
def references():
    """JSON list of recent submissions/assignments attachable in this thread."""
    if current_user.role not in ("patient", "physio"):
        return _json_error("forbidden", 403)

    patient_id = None
    if current_user.role == "physio":
        try:
            patient_id = int(request.args.get("patient_id"))
        except (TypeError, ValueError):
            return _json_error("patient_id required", 400)
    else:
        patient_id = current_user.id

    try:
        items = reference_picker_items(current_user, patient_id=patient_id)
    except PermissionError:
        return _json_error("not authorized", 403)
    except ValueError as exc:
        return _json_error(str(exc), 400)

    return jsonify(items)


@messages_bp.route("/messages/send", methods=["POST"])
@login_required
def send():
    if current_user.role not in ("patient", "physio"):
        abort(403)

    wants_json = _wants_json()
    body = (request.form.get("body") or "").strip()
    photo_file = request.files.get("photo")
    has_photo = bool(photo_file and photo_file.filename)

    ref_type_raw = request.form.get("reference_type")
    ref_id_raw = request.form.get("reference_id")
    reference_id = None
    if ref_id_raw not in (None, ""):
        try:
            reference_id = int(ref_id_raw)
        except (TypeError, ValueError):
            if wants_json:
                return _json_error("Invalid reference id.", 400)
            flash("Invalid reference.", "error")
            return _redirect_after_send(request.form.get("patient_id"))

    if not body and not has_photo:
        msg = "Add a message or a photo."
        if wants_json:
            return _json_error(msg, 400)
        flash(msg, "error")
        return _redirect_after_send(request.form.get("patient_id"))

    if len(body) > 4000:
        msg = "Message is too long (max 4000 characters)."
        if wants_json:
            return _json_error(msg, 400)
        flash(msg, "error")
        return _redirect_after_send(request.form.get("patient_id"))

    patient_id_raw = request.form.get("patient_id")
    patient_id = None
    if current_user.role == "physio":
        try:
            patient_id = int(patient_id_raw)
        except (TypeError, ValueError):
            if wants_json:
                return _json_error("Choose a patient to message.", 400)
            flash("Choose a patient to message.", "error")
            return redirect(url_for("messages.inbox"))

    try:
        physio_id, pid = thread_pair_for_user(
            current_user, patient_id=patient_id
        )
    except PermissionError:
        if wants_json:
            return _json_error("not authorized", 403)
        abort(403)
    except ValueError as exc:
        if wants_json:
            return _json_error(str(exc), 400)
        flash(str(exc), "error")
        return redirect(url_for("dashboard"))

    try:
        ref_type, ref_id = validate_message_reference(
            current_user,
            patient_id=pid,
            reference_type=ref_type_raw,
            reference_id=reference_id,
        )
    except PermissionError:
        if wants_json:
            return _json_error("not authorized", 403)
        abort(403)
    except ValueError as exc:
        if wants_json:
            return _json_error(str(exc), 400)
        flash(str(exc), "error")
        return _redirect_after_send(patient_id_raw)

    photo_ext = None
    photo_bytes = None
    if has_photo:
        try:
            photo_ext, photo_bytes = validate_photo_upload(photo_file)
        except ValueError as exc:
            if wants_json:
                return _json_error(str(exc), 400)
            flash(str(exc), "error")
            return _redirect_after_send(patient_id_raw)

    msg = Message(
        physio_id=physio_id,
        patient_id=pid,
        sender_id=current_user.id,
        body=body,
        reference_type=ref_type,
        reference_id=ref_id,
    )
    db.session.add(msg)
    db.session.flush()

    if photo_bytes is not None and photo_ext is not None:
        upload_dir = current_app.config["UPLOAD_DIR"]
        msg.photo_path = save_message_photo(
            upload_dir, msg.id, photo_ext, photo_bytes
        )

    db.session.commit()

    if wants_json:
        return jsonify({
            "message": message_to_dict(
                msg, viewer_id=current_user.id, viewer=current_user
            )
        })

    if current_user.role == "physio":
        return redirect(url_for("messages.physio_thread", patient_id=pid))
    return redirect(url_for("messages.thread"))


def _redirect_after_send(patient_id_raw):
    if current_user.role == "physio":
        try:
            pid = int(patient_id_raw)
            return redirect(url_for("messages.physio_thread", patient_id=pid))
        except (TypeError, ValueError):
            return redirect(url_for("messages.inbox"))
    return redirect(url_for("messages.thread"))


@messages_bp.route("/messages/photo/<int:message_id>")
@login_required
def serve_photo(message_id):
    """Serve an attached message photo to thread participants only."""
    msg = db.session.get(Message, message_id)
    if msg is None or not msg.photo_path:
        abort(404)
    if not can_access_message_thread(current_user, msg):
        abort(403)
    if not os.path.isfile(msg.photo_path):
        abort(404)

    mime, _ = mimetypes.guess_type(msg.photo_path)
    return send_file(msg.photo_path, mimetype=mime or "image/jpeg")


@messages_bp.route("/messages/poll")
@login_required
def poll():
    """Return new messages since ``after`` (message id). Marks them read."""
    if current_user.role not in ("patient", "physio"):
        return jsonify({"error": "forbidden"}), 403

    after_raw = request.args.get("after") or request.args.get("since") or "0"
    try:
        after_id = int(after_raw)
    except (TypeError, ValueError):
        after_id = 0

    patient_id = None
    if current_user.role == "physio":
        try:
            patient_id = int(request.args.get("patient_id"))
        except (TypeError, ValueError):
            return jsonify({"error": "patient_id required"}), 400

    try:
        physio_id, pid = thread_pair_for_user(
            current_user, patient_id=patient_id
        )
    except PermissionError:
        return jsonify({"error": "not authorized"}), 403
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    new_msgs = fetch_thread_messages(physio_id, pid, after_id=after_id)
    mark_thread_read(physio_id, pid, current_user.id)

    return jsonify({
        "messages": [
            message_to_dict(m, viewer_id=current_user.id, viewer=current_user)
            for m in new_msgs
        ],
        "unread_total": unread_count_for_user(current_user),
    })
