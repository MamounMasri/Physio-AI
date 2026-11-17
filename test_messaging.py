"""E2E tests for physio–patient messaging + polling + unread."""

from __future__ import annotations

from werkzeug.security import generate_password_hash

from app import create_app
from messaging import unread_count_for_user, unread_counts_by_patient
from models import Message, User, db
from schema_migrate import ensure_schema


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  [OK] {msg}")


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

        # Clean thread
        Message.query.filter_by(
            physio_id=physio.id, patient_id=patient.id
        ).delete()
        db.session.commit()

        print("\n=== Messaging E2E ===")

        # Patient sends
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.post(
            "/messages/send",
            data={"body": "Hello physio — knee feels sore today.", "format": "json"},
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
        )
        _assert(r.status_code == 200, f"patient send 200 (got {r.status_code})")
        payload = r.get_json()
        msg1_id = payload["message"]["id"]
        _assert(payload["message"]["is_mine"] is True, "patient message is_mine")

        # Physio unread before opening
        _assert(
            unread_count_for_user(physio) == 1,
            "physio has 1 unread after patient send",
        )
        _assert(
            unread_counts_by_patient(physio.id).get(patient.id) == 1,
            "per-patient unread is 1",
        )

        # Physio inbox shows unread
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get("/messages")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "physio inbox 200")
        _assert("unread" in html.lower(), "inbox mentions unread")
        _assert(patient.name in html, "patient listed in inbox")

        # Poll before open still sees message; opening thread marks read
        r = client.get(
            f"/messages/poll?after=0&patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        data = r.get_json()
        _assert(r.status_code == 200, "physio poll 200")
        ids = [m["id"] for m in data["messages"]]
        _assert(msg1_id in ids, "poll returns patient message")
        _assert(
            unread_count_for_user(physio) == 0,
            "unread cleared after poll (viewing)",
        )

        # Open thread page
        r = client.get(f"/physio/patients/{patient.id}/messages")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "physio thread 200")
        _assert("knee feels sore" in html, "message body on thread page")

        # Physio replies
        r = client.post(
            "/messages/send",
            data={
                "body": "Thanks — rest today and message me if it worsens.",
                "patient_id": str(patient.id),
                "format": "json",
            },
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
        )
        _assert(r.status_code == 200, "physio reply 200")
        msg2_id = r.get_json()["message"]["id"]

        # Patient sees unread + poll gets reply
        _assert(
            unread_count_for_user(patient) == 1,
            "patient has 1 unread after physio reply",
        )
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get("/dashboard")
        html = r.get_data(as_text=True)
        _assert('nav-unread' in html or ">1<" in html, "patient nav shows unread")

        r = client.get(
            f"/messages/poll?after={msg1_id}",
            headers={"Accept": "application/json"},
        )
        data = r.get_json()
        _assert(any(m["id"] == msg2_id for m in data["messages"]), "patient poll gets reply")
        _assert(
            unread_count_for_user(patient) == 0,
            "patient unread cleared after poll",
        )

        # Other physio cannot access
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "otherphysio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(
            f"/physio/patients/{patient.id}/messages",
            follow_redirects=False,
        )
        _assert(r.status_code == 403, f"other physio thread 403 (got {r.status_code})")
        r = client.get(
            f"/messages/poll?after=0&patient_id={patient.id}",
            headers={"Accept": "application/json"},
        )
        _assert(r.status_code == 403, f"other physio poll 403 (got {r.status_code})")
        r = client.post(
            "/messages/send",
            data={"body": "Nope", "patient_id": str(patient.id), "format": "json"},
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
        )
        _assert(r.status_code == 403, f"other physio send 403 (got {r.status_code})")

        # Roster message link + unread badge after new unread
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        client.post(
            "/messages/send",
            data={"body": "One more question", "format": "json"},
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"},
        )
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get("/physio/patients")
        html = r.get_data(as_text=True)
        _assert(
            f"/physio/patients/{patient.id}/messages" in html,
            "roster has Message link",
        )
        _assert("unread" in html.lower(), "roster shows unread badge")

        # Opening thread clears roster unread
        client.get(f"/physio/patients/{patient.id}/messages")
        _assert(
            unread_counts_by_patient(physio.id).get(patient.id, 0) == 0,
            "opening thread clears per-patient unread",
        )

        print("\nALL MESSAGING TESTS PASSED")


if __name__ == "__main__":
    run_tests()
