"""Helpers for physio–patient messaging threads."""

from __future__ import annotations

import os
from datetime import datetime, timezone

from flask import url_for
from sqlalchemy import func

from exercise_config import display_name_for
from models import ExerciseAssignment, ExerciseSubmission, Message, User, db
from utils import (
    can_view_assignment,
    can_view_submission,
    count_flagged_issues,
    patient_belongs_to_physio,
)

PHOTO_MAX_BYTES = 10 * 1024 * 1024
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
REFERENCE_TYPES = frozenset({"submission", "assignment"})
REFERENCE_PICKER_LIMIT = 12


def thread_pair_for_user(user: User, *, patient_id: int | None = None) -> tuple[int, int]:
    """
    Resolve (physio_id, patient_id) for the current user's thread.

    Patients: their assigned physio. Physios: must pass patient_id on roster.
    Raises ValueError with a user-facing message on bad state.
    """
    if user.role == "patient":
        if not user.physio_id:
            raise ValueError("You are not assigned to a physiotherapist yet.")
        return user.physio_id, user.id

    if user.role == "physio":
        if patient_id is None:
            raise ValueError("Choose a patient to message.")
        patient = db.session.get(User, patient_id)
        if not patient_belongs_to_physio(patient, user):
            raise PermissionError("not authorized")
        return user.id, patient.id

    raise ValueError("Messaging is only available for patients and physiotherapists.")


def can_access_message_thread(user: User, msg: Message) -> bool:
    """True when user is one of the two participants on this message's thread."""
    if msg is None or user is None:
        return False
    return user.id in (msg.physio_id, msg.patient_id)


def _clock_label(dt: datetime) -> str:
    hour = dt.hour % 12 or 12
    ampm = "AM" if dt.hour < 12 else "PM"
    return f"{hour}:{dt.minute:02d} {ampm}"


def format_relative_time(dt: datetime | None, *, now: datetime | None = None) -> str:
    """Human relative time for inbox / message meta (UTC-based; JS may refine)."""
    if dt is None:
        return ""
    now = now or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    secs = int((now - dt_utc).total_seconds())
    if secs < 0:
        secs = 0
    if secs < 45:
        return "Just now"
    if secs < 3600:
        return f"{max(1, secs // 60)}m ago"
    if now.date() == dt_utc.date():
        if secs < 86400:
            return f"{secs // 3600}h ago"
        return _clock_label(dt_utc)
    if (now.date().toordinal() - dt_utc.date().toordinal()) == 1:
        return f"Yesterday {_clock_label(dt_utc)}"
    if dt_utc.year == now.year:
        return f"{dt_utc.strftime('%b')} {dt_utc.day}, {_clock_label(dt_utc)}"
    return f"{dt_utc.strftime('%b')} {dt_utc.day}, {dt_utc.year}"


def _date_label(dt) -> str:
    if dt is None:
        return ""
    if hasattr(dt, "strftime"):
        return dt.strftime("%b %d, %Y")
    return str(dt)


def _submission_summary(sub: ExerciseSubmission) -> str | None:
    if sub.status == "error":
        return "Processing error"
    if sub.status != "processed":
        return "Pending"
    result = sub.combined_result_json or {}
    if result.get("error"):
        return "Processing error"
    issues = count_flagged_issues(result)
    if issues == 0:
        return "All clear"
    return f"{issues} issue{'s' if issues != 1 else ''}"


def validate_message_reference(
    user: User,
    *,
    patient_id: int,
    reference_type: str | None,
    reference_id: int | None,
) -> tuple[str | None, int | None]:
    """
    Validate a client-supplied reference for this thread.

    Returns normalized (type, id) or (None, None) when unset.
    Raises PermissionError / ValueError on bad input.
    """
    ref_type = (reference_type or "").strip().lower() or None
    if not ref_type and reference_id is None:
        return None, None
    if ref_type not in REFERENCE_TYPES:
        raise ValueError("Invalid reference type.")
    if reference_id is None:
        raise ValueError("Reference id is required.")

    if ref_type == "submission":
        sub = db.session.get(ExerciseSubmission, reference_id)
        if sub is None or sub.patient_id != patient_id:
            raise PermissionError("not authorized")
        if not can_view_submission(user, sub):
            raise PermissionError("not authorized")
        return "submission", sub.id

    assignment = db.session.get(ExerciseAssignment, reference_id)
    if assignment is None or assignment.patient_id != patient_id:
        raise PermissionError("not authorized")
    if not can_view_assignment(user, assignment):
        raise PermissionError("not authorized")
    return "assignment", assignment.id


def reference_preview_for_message(msg: Message, *, viewer: User) -> dict | None:
    """Compact card payload for a message reference, or None."""
    if not msg.reference_type or not msg.reference_id:
        return None

    if msg.reference_type == "submission":
        sub = db.session.get(ExerciseSubmission, msg.reference_id)
        if sub is None or not can_view_submission(viewer, sub):
            return {
                "type": "submission",
                "id": msg.reference_id,
                "title": "Submission unavailable",
                "subtitle": "",
                "summary": None,
                "url": None,
            }
        if viewer.role == "physio":
            url = url_for("physio.review", submission_id=sub.id)
        else:
            url = url_for("patient.view_submission", submission_id=sub.id)
        return {
            "type": "submission",
            "id": sub.id,
            "title": display_name_for(sub.exercise_name),
            "subtitle": _date_label(sub.created_at),
            "summary": _submission_summary(sub),
            "url": url,
        }

    if msg.reference_type == "assignment":
        assignment = db.session.get(ExerciseAssignment, msg.reference_id)
        if assignment is None or not can_view_assignment(viewer, assignment):
            return {
                "type": "assignment",
                "id": msg.reference_id,
                "title": "Program unavailable",
                "subtitle": "",
                "summary": None,
                "url": None,
            }
        if viewer.role == "physio":
            url = url_for("physio.patient_detail", patient_id=assignment.patient_id)
        else:
            url = url_for("patient.assignments")
        status = (assignment.status or "active").replace("_", " ").title()
        return {
            "type": "assignment",
            "id": assignment.id,
            "title": display_name_for(assignment.exercise_name),
            "subtitle": f"Started {_date_label(assignment.start_date)} · {status}",
            "summary": None,
            "url": url,
        }

    return None


def reference_picker_items(user: User, *, patient_id: int) -> dict:
    """Recent submissions + assignments the user may attach in this thread."""
    # Ensure thread access (raises)
    thread_pair_for_user(
        user, patient_id=patient_id if user.role == "physio" else None
    )
    if user.role == "patient" and patient_id != user.id:
        raise PermissionError("not authorized")

    subs = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id)
        .order_by(ExerciseSubmission.created_at.desc())
        .limit(REFERENCE_PICKER_LIMIT)
        .all()
    )
    assignments = (
        ExerciseAssignment.query.filter_by(patient_id=patient_id)
        .order_by(ExerciseAssignment.created_at.desc())
        .limit(REFERENCE_PICKER_LIMIT)
        .all()
    )

    submission_items = []
    for sub in subs:
        if not can_view_submission(user, sub):
            continue
        submission_items.append({
            "id": sub.id,
            "type": "submission",
            "title": display_name_for(sub.exercise_name),
            "subtitle": _date_label(sub.created_at),
            "summary": _submission_summary(sub),
        })

    assignment_items = []
    for assignment in assignments:
        if not can_view_assignment(user, assignment):
            continue
        status = (assignment.status or "active").replace("_", " ").title()
        assignment_items.append({
            "id": assignment.id,
            "type": "assignment",
            "title": display_name_for(assignment.exercise_name),
            "subtitle": f"Started {_date_label(assignment.start_date)} · {status}",
            "summary": None,
        })

    return {"submissions": submission_items, "assignments": assignment_items}


def validate_photo_upload(file_storage) -> tuple[str, bytes]:
    """
    Validate an uploaded image. Returns (safe_extension, raw_bytes).
    Raises ValueError on rejection.
    """
    if file_storage is None or not getattr(file_storage, "filename", None):
        raise ValueError("No photo uploaded.")

    filename = file_storage.filename or ""
    _, ext = os.path.splitext(filename.lower())
    if ext not in PHOTO_EXTENSIONS:
        raise ValueError("Photo must be JPG, PNG, GIF, or WebP.")

    content_type = (file_storage.mimetype or "").lower()
    if content_type and not content_type.startswith("image/"):
        raise ValueError("Photo must be an image file.")

    data = file_storage.read()
    if not data:
        raise ValueError("Photo file is empty.")
    if len(data) > PHOTO_MAX_BYTES:
        raise ValueError("Photo must be 10 MB or smaller.")

    # Light magic-byte check
    if not (
        data[:3] == b"\xff\xd8\xff"  # jpeg
        or data[:8] == b"\x89PNG\r\n\x1a\n"
        or data[:6] in (b"GIF87a", b"GIF89a")
        or (len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    ):
        raise ValueError("File does not look like a valid image.")

    return ext, data


def save_message_photo(upload_dir: str, message_id: int, ext: str, data: bytes) -> str:
    """Write image under uploads/messages/<id>/ and return absolute path."""
    folder = os.path.join(upload_dir, "messages", str(message_id))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"photo{ext}")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


def message_to_dict(msg: Message, *, viewer_id: int, viewer: User | None = None) -> dict:
    sender = msg.sender
    created = msg.created_at
    if created is not None and created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    read_at = msg.read_at
    if read_at is not None and read_at.tzinfo is None:
        read_at = read_at.replace(tzinfo=timezone.utc)

    if viewer is None:
        viewer = db.session.get(User, viewer_id)

    payload = {
        "id": msg.id,
        "body": msg.body or "",
        "sender_id": msg.sender_id,
        "sender_name": sender.name if sender else "",
        "sender_role": sender.role if sender else "",
        "is_mine": msg.sender_id == viewer_id,
        "created_at": created.isoformat() if created else None,
        "created_display": format_relative_time(msg.created_at),
        "read_at": read_at.isoformat() if read_at else None,
        "reference_type": msg.reference_type,
        "reference_id": msg.reference_id,
        "reference": None,
        "has_photo": bool(msg.photo_path),
        "photo_url": None,
    }
    if viewer is not None:
        payload["reference"] = reference_preview_for_message(msg, viewer=viewer)
    if msg.photo_path:
        payload["photo_url"] = url_for("messages.serve_photo", message_id=msg.id)
    return payload


def fetch_thread_messages(
    physio_id: int,
    patient_id: int,
    *,
    after_id: int | None = None,
    limit: int | None = None,
) -> list[Message]:
    q = Message.query.filter_by(physio_id=physio_id, patient_id=patient_id)
    if after_id is not None:
        q = q.filter(Message.id > after_id)
    q = q.order_by(Message.created_at.asc(), Message.id.asc())
    if limit is not None:
        q = q.limit(limit)
    return q.all()


def mark_thread_read(physio_id: int, patient_id: int, recipient_id: int) -> int:
    """Mark unread messages addressed to recipient as read. Returns count updated."""
    now = datetime.now(timezone.utc)
    rows = (
        Message.query.filter_by(physio_id=physio_id, patient_id=patient_id)
        .filter(Message.sender_id != recipient_id)
        .filter(Message.read_at.is_(None))
        .all()
    )
    for msg in rows:
        msg.read_at = now
    if rows:
        db.session.commit()
    return len(rows)


def unread_count_for_user(user: User) -> int:
    """Total unread messages for this user (as recipient)."""
    if user.role == "patient":
        if not user.physio_id:
            return 0
        return (
            Message.query.filter_by(physio_id=user.physio_id, patient_id=user.id)
            .filter(Message.sender_id != user.id)
            .filter(Message.read_at.is_(None))
            .count()
        )
    if user.role == "physio":
        return (
            Message.query.filter_by(physio_id=user.id)
            .filter(Message.sender_id != user.id)
            .filter(Message.read_at.is_(None))
            .count()
        )
    return 0


def unread_counts_by_patient(physio_id: int) -> dict[int, int]:
    """Map patient_id → unread count for a physio inbox/roster."""
    rows = (
        db.session.query(Message.patient_id, func.count(Message.id))
        .filter(Message.physio_id == physio_id)
        .filter(Message.sender_id != physio_id)
        .filter(Message.read_at.is_(None))
        .group_by(Message.patient_id)
        .all()
    )
    return {int(pid): int(cnt) for pid, cnt in rows}


def inbox_threads_for_physio(physio: User) -> list[dict]:
    """
    Patients on roster with last message + unread count (for physio inbox).
    Includes patients with no messages yet (empty thread available).
    """
    patients = (
        User.query.filter_by(role="patient", physio_id=physio.id)
        .order_by(User.name)
        .all()
    )
    unread_map = unread_counts_by_patient(physio.id)
    threads = []
    for patient in patients:
        last = (
            Message.query.filter_by(physio_id=physio.id, patient_id=patient.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .first()
        )
        preview = None
        last_from = None
        if last:
            snippet = (last.body or "").replace("\n", " ").strip()
            if not snippet and last.photo_path:
                snippet = "Photo"
            elif not snippet and last.reference_type:
                snippet = "Shared a reference"
            if len(snippet) > 90:
                snippet = snippet[:90] + "…"
            last_from = "you" if last.sender_id == physio.id else "patient"
            prefix = "You: " if last_from == "you" else ""
            preview = prefix + snippet if snippet else None
        threads.append({
            "patient": patient,
            "unread": unread_map.get(patient.id, 0),
            "last_message": last,
            "last_preview": preview,
            "last_at": last.created_at if last else None,
            "last_at_relative": format_relative_time(last.created_at) if last else None,
            "last_from": last_from,
        })
    threads.sort(
        key=lambda t: (
            0 if t["unread"] else 1,
            -(t["last_at"].timestamp() if t["last_at"] else 0),
            t["patient"].name.lower(),
        )
    )
    return threads
