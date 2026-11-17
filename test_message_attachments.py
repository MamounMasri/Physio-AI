"""E2E tests for message references + photo attachments + auth."""

from __future__ import annotations

import io
import os

from werkzeug.security import generate_password_hash

from app import create_app
from models import ExerciseAssignment, ExerciseSubmission, Message, User, db
from schema_migrate import ensure_schema


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  [OK] {msg}")


def _tiny_png() -> bytes:
    # 1x1 PNG
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f"
        b"\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _login(client, email: str):
    client.get("/logout", follow_redirects=True)
    r = client.post(
        "/login",
        data={"email": email, "password": "pass"},
        follow_redirects=True,
    )
    _assert(r.status_code == 200, f"login {email}")


def run_tests():
    app = create_app()
    client = app.test_client()

    with app.app_context():
        ensure_schema()
        db.create_all()

        patient = User.query.filter_by(email="patient@test.com").one()
        physio = User.query.filter_by(email="physio@test.com").one()
        _assert(patient.physio_id == physio.id, "patient assigned to physio")

        other = User.query.filter_by(email="otherphysio@test.com").first()
        if other is None:
            other = User(
                email="otherphysio@test.com",
                name="Other Physio",
                role="physio",
                password_hash=generate_password_hash("pass"),
            )
            db.session.add(other)
            db.session.commit()
        else:
            other.password_hash = generate_password_hash("pass")
            db.session.commit()

        # Another patient on other physio's roster (for cross-roster denial)
        outsider = User.query.filter_by(email="outsider@test.com").first()
        if outsider is None:
            outsider = User(
                email="outsider@test.com",
                name="Outsider Patient",
                role="patient",
                physio_id=other.id,
                password_hash=generate_password_hash("pass"),
            )
            db.session.add(outsider)
            db.session.commit()
        else:
            outsider.physio_id = other.id
            outsider.password_hash = generate_password_hash("pass")
            db.session.commit()

        sub = (
            ExerciseSubmission.query.filter_by(patient_id=patient.id)
            .order_by(ExerciseSubmission.created_at.desc())
            .first()
        )
        if sub is None:
            sub = ExerciseSubmission(
                patient_id=patient.id,
                exercise_name="squat",
                status="processed",
                combined_result_json={"flags": {}},
            )
            db.session.add(sub)
            db.session.commit()

        foreign_sub = (
            ExerciseSubmission.query.filter_by(patient_id=outsider.id).first()
        )
        if foreign_sub is None:
            foreign_sub = ExerciseSubmission(
                patient_id=outsider.id,
                exercise_name="squat",
                status="processed",
                combined_result_json={"flags": {"knee_valgus": True}},
            )
            db.session.add(foreign_sub)
            db.session.commit()

        assignment = (
            ExerciseAssignment.query.filter_by(
                patient_id=patient.id, physio_id=physio.id
            ).first()
        )
        # assignment optional — skip assignment happy path if none

        print("\n=== Message references + photos ===")

        # --- 1. Patient sends message with submission reference ---
        _login(client, "patient@test.com")
        r = client.post(
            "/messages/send",
            data={
                "body": "Look at this squat submission",
                "format": "json",
                "reference_type": "submission",
                "reference_id": str(sub.id),
            },
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(r.status_code == 200, f"patient send with reference 200 (got {r.status_code})")
        payload = r.get_json()["message"]
        ref_msg_id = payload["id"]
        _assert(payload["reference_type"] == "submission", "reference_type set")
        _assert(payload["reference_id"] == sub.id, "reference_id set")
        _assert(payload["reference"] is not None, "reference preview present")
        _assert(
            "/submissions/" in (payload["reference"].get("url") or ""),
            f"patient reference url: {payload['reference'].get('url')}",
        )
        _assert("title" in payload["reference"], "reference has title")

        # Physio can poll and see the card
        _login(client, "physio@test.com")
        r = client.get(
            f"/messages/poll?after=0&patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        data = r.get_json()
        found = next(m for m in data["messages"] if m["id"] == ref_msg_id)
        _assert(found["reference"] is not None, "physio sees reference preview")
        _assert(
            found["reference"]["url"] and str(sub.id) in found["reference"]["url"],
            f"physio reference links to review: {found['reference'].get('url')}",
        )

        # Physio cannot reference foreign patient's submission in this thread
        r = client.post(
            "/messages/send",
            data={
                "body": "sneaky",
                "format": "json",
                "patient_id": str(patient.id),
                "reference_type": "submission",
                "reference_id": str(foreign_sub.id),
            },
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(
            r.status_code == 403,
            f"physio cannot reference off-roster submission (got {r.status_code})",
        )

        # Other physio cannot open thread / reference this patient's sub
        _login(client, "otherphysio@test.com")
        r = client.get(f"/physio/patients/{patient.id}/messages")
        _assert(r.status_code == 403, "other physio thread 403")
        r = client.post(
            "/messages/send",
            data={
                "body": "nope",
                "format": "json",
                "patient_id": str(patient.id),
                "reference_type": "submission",
                "reference_id": str(sub.id),
            },
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(
            r.status_code == 403,
            f"other physio cannot send/reference this patient (got {r.status_code})",
        )

        # --- 2. Photo attachment ---
        _login(client, "patient@test.com")
        png = _tiny_png()
        r = client.post(
            "/messages/send",
            data={
                "body": "Photo of my knee",
                "format": "json",
                "photo": (io.BytesIO(png), "knee.png"),
            },
            content_type="multipart/form-data",
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(r.status_code == 200, f"patient photo send 200 (got {r.status_code})")
        photo_msg = r.get_json()["message"]
        photo_msg_id = photo_msg["id"]
        _assert(photo_msg["has_photo"] is True, "has_photo true")
        _assert(photo_msg["photo_url"], "photo_url present")

        # Sender can fetch photo
        r = client.get(photo_msg["photo_url"])
        _assert(r.status_code == 200, f"sender photo fetch 200 (got {r.status_code})")
        _assert(r.data[:8] == b"\x89PNG\r\n\x1a\n", "photo bytes are PNG")

        # Recipient (physio) can fetch
        _login(client, "physio@test.com")
        r = client.get(f"/messages/photo/{photo_msg_id}")
        _assert(r.status_code == 200, f"physio photo fetch 200 (got {r.status_code})")

        # Outsider cannot
        _login(client, "otherphysio@test.com")
        r = client.get(f"/messages/photo/{photo_msg_id}")
        _assert(
            r.status_code == 403,
            f"other physio photo 403 (got {r.status_code})",
        )

        _login(client, "outsider@test.com")
        r = client.get(f"/messages/photo/{photo_msg_id}")
        _assert(
            r.status_code == 403,
            f"outsider patient photo 403 (got {r.status_code})",
        )

        # File landed under uploads/messages/<id>/
        with app.app_context():
            stored = db.session.get(Message, photo_msg_id)
            _assert(stored.photo_path and os.path.isfile(stored.photo_path), "photo on disk")
            _assert(
                f"{os.sep}messages{os.sep}{photo_msg_id}{os.sep}" in stored.photo_path
                or f"/messages/{photo_msg_id}/" in stored.photo_path.replace("\\", "/"),
                f"photo path under messages/<id>: {stored.photo_path}",
            )

        # --- 3. Reference + photo together ---
        _login(client, "patient@test.com")
        r = client.post(
            "/messages/send",
            data={
                "body": "Both reference and photo",
                "format": "json",
                "reference_type": "submission",
                "reference_id": str(sub.id),
                "photo": (io.BytesIO(png), "both.png"),
            },
            content_type="multipart/form-data",
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(r.status_code == 200, f"combined send 200 (got {r.status_code})")
        both = r.get_json()["message"]
        _assert(both["reference"] is not None, "combined has reference")
        _assert(both["has_photo"] is True, "combined has photo")
        _assert(both["photo_url"], "combined photo_url")

        # Physio sees both in poll
        _login(client, "physio@test.com")
        r = client.get(
            f"/messages/poll?after={photo_msg_id}&patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        both_poll = next(m for m in r.get_json()["messages"] if m["id"] == both["id"])
        _assert(both_poll["reference"] is not None, "physio poll sees reference")
        _assert(both_poll["has_photo"] is True, "physio poll sees photo")

        # Empty body + no photo rejected
        r = client.post(
            "/messages/send",
            data={
                "body": "   ",
                "format": "json",
                "patient_id": str(patient.id),
            },
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json",
            },
        )
        _assert(r.status_code == 400, f"empty message rejected (got {r.status_code})")

        # References picker for physio returns patient's sub
        r = client.get(
            f"/messages/references?patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        _assert(r.status_code == 200, "references picker 200")
        ids = [x["id"] for x in r.get_json()["submissions"]]
        _assert(sub.id in ids, "picker includes patient submission")

        # Other physio picker denied for this patient
        _login(client, "otherphysio@test.com")
        r = client.get(
            f"/messages/references?patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        _assert(r.status_code == 403, f"other physio picker 403 (got {r.status_code})")

        print("\nAll reference/photo messaging checks passed.\n")


if __name__ == "__main__":
    run_tests()
