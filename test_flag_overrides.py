"""Test per-flag overrides on submission results."""

from __future__ import annotations

from werkzeug.security import generate_password_hash

from app import create_app
from models import ExerciseSubmission, FlagOverride, User, db
from schema_migrate import ensure_schema
from utils import format_result_items, get_display_result


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  [OK] {msg}")


def _find_failing_flag_sub(patient_id: int):
    subs = (
        ExerciseSubmission.query.filter_by(patient_id=patient_id, status="processed")
        .order_by(ExerciseSubmission.id.desc())
        .all()
    )
    for sub in subs:
        result = get_display_result(sub) or {}
        flags = result.get("flags") or {}
        for key, val in flags.items():
            if val is True:
                return sub, key
    return None, None


def run_tests():
    app = create_app()
    client = app.test_client()

    with app.app_context():
        ensure_schema()
        db.create_all()

        patient = User.query.filter_by(email="patient@test.com").one()
        physio = User.query.filter_by(email="physio@test.com").one()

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

        sub, flag_key = _find_failing_flag_sub(patient.id)
        if sub is None:
            sub = (
                ExerciseSubmission.query.filter_by(
                    patient_id=patient.id, status="processed"
                )
                .order_by(ExerciseSubmission.id.desc())
                .first()
            )
            _assert(sub is not None, "have a processed submission to annotate")
            result = dict(get_display_result(sub) or {})
            flags = dict(result.get("flags") or {})
            flags["insufficient_depth"] = True
            result["flags"] = flags
            if sub.combined_result_json:
                sub.combined_result_json = result
            elif sub.side_result_json:
                sub.side_result_json = result
            else:
                sub.front_result_json = result
            db.session.commit()
            flag_key = "insufficient_depth"
            print(f"\n=== Seeded insufficient_depth=True on submission #{sub.id} ===")
        else:
            print(f"\n=== Using submission #{sub.id} flag={flag_key} ===")

        FlagOverride.query.filter_by(submission_id=sub.id).delete()
        db.session.commit()

        items = format_result_items(get_display_result(sub))
        fail_item = next(
            (i for i in items if i.get("flag_key") == flag_key and i.get("failed")),
            None,
        )
        _assert(fail_item is not None, f"structured item for {flag_key} is failing")

        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        note = "AI flagged this, but video review shows it is fine for this patient."
        r = client.post(
            f"/physio/review/{sub.id}/flags/{flag_key}/override",
            data={"note": note},
            follow_redirects=True,
        )
        _assert(r.status_code == 200, f"upsert override 200 (got {r.status_code})")
        html = r.get_data(as_text=True)
        _assert("badge-fail" in html, "AI fail badge still present")
        _assert(
            "Reviewed by" in html and physio.name in html,
            "annotation shows physio name",
        )
        _assert("not an issue" in html, "annotation says not an issue")
        _assert(note in html, "override note visible on physio review")
        _assert("Remove review" in html, "remove control present")

        row = FlagOverride.query.filter_by(
            submission_id=sub.id, flag_key=flag_key
        ).one()
        _assert(row.physio_id == physio.id, "override owned by physio")
        _assert(row.note == note, "note stored")

        r = client.post(
            f"/physio/review/{sub.id}/flags/{flag_key}/override",
            data={"note": "Updated note."},
            follow_redirects=True,
        )
        _assert(r.status_code == 200, "update override 200")
        rows = FlagOverride.query.filter_by(
            submission_id=sub.id, flag_key=flag_key
        ).all()
        _assert(len(rows) == 1, "still one row after update")
        _assert(rows[0].note == "Updated note.", "note updated")

        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(f"/patient/submissions/{sub.id}")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "patient view 200")
        _assert("badge-fail" in html, "patient still sees AI fail badge")
        _assert(
            "Reviewed by" in html and physio.name in html,
            "patient sees review annotation",
        )
        _assert("Updated note." in html, "patient sees override note")
        _assert("Remove review" not in html, "patient cannot remove override")
        _assert("Mark as reviewed" not in html, "patient cannot add override")

        client.get("/logout", follow_redirects=True)
        login = client.post(
            "/login",
            data={"email": "otherphysio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        _assert(login.status_code == 200, "other physio logged in")
        r = client.post(
            f"/physio/review/{sub.id}/flags/{flag_key}/override",
            data={"note": "Should not work"},
            follow_redirects=False,
        )
        _assert(r.status_code == 403, f"other physio upsert 403 (got {r.status_code})")
        r = client.get(f"/physio/review/{sub.id}", follow_redirects=False)
        _assert(r.status_code == 403, "other physio cannot view review")

        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.post(
            f"/physio/review/{sub.id}/flags/{flag_key}/override/remove",
            follow_redirects=True,
        )
        _assert(r.status_code == 200, "remove override 200")
        _assert(
            FlagOverride.query.filter_by(
                submission_id=sub.id, flag_key=flag_key
            ).first()
            is None,
            "override row deleted",
        )
        html = r.get_data(as_text=True)
        _assert("badge-fail" in html, "fail badge remains after remove")
        _assert("Reviewed by" not in html, "annotation gone after remove")
        _assert("Mark as reviewed" in html, "mark-as-reviewed available again")

        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(f"/patient/submissions/{sub.id}")
        html = r.get_data(as_text=True)
        _assert("Reviewed by" not in html, "patient no longer sees annotation")
        _assert("badge-fail" in html, "patient still sees AI fail")

        print("\nALL FLAG OVERRIDE TESTS PASSED")


if __name__ == "__main__":
    run_tests()
