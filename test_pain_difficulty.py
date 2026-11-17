"""Test pain/difficulty self-report + high-pain roster flagging + review clear."""

from __future__ import annotations

from datetime import datetime, timezone

from app import create_app
from models import ExerciseSubmission, User, db
from schema_migrate import ensure_schema
from utils import HIGH_PAIN_THRESHOLD, adherence_sort_key, compute_patient_progress


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print(f"  [OK] {msg}")


def run_tests():
    app = create_app()
    client = app.test_client()

    with app.app_context():
        ensure_schema()
        patient = User.query.filter_by(email="patient@test.com").one()
        physio = User.query.filter_by(email="physio@test.com").one()

        # Pick two recent processed squat submissions for this patient
        subs = (
            ExerciseSubmission.query.filter_by(
                patient_id=patient.id, exercise_name="squat", status="processed"
            )
            .order_by(ExerciseSubmission.created_at.desc())
            .limit(2)
            .all()
        )
        _assert(len(subs) >= 2, f"need ≥2 squat submissions (found {len(subs)})")

        high_sub, blank_sub = subs[0], subs[1]
        high_sub.pain_level = 8
        high_sub.difficulty_level = 6
        high_sub.pain_reviewed_at = None
        high_sub.created_at = datetime.now(timezone.utc)
        blank_sub.pain_level = None
        blank_sub.difficulty_level = None
        blank_sub.pain_reviewed_at = None
        db.session.commit()
        print(f"\n=== Seeded pain=8 on #{high_sub.id}, blank on #{blank_sub.id} ===")

        # Progress / sort — unreviewed high pain is active
        progress = compute_patient_progress(patient.id)
        hp = progress["high_pain"]
        _assert(hp["active"] is True, "high_pain.active before review")
        _assert(high_sub.id in hp["submission_ids"], "flagged submission id present")
        _assert(hp["max_level"] == 8, f"max_level is 8 (got {hp['max_level']})")

        quiet_progress = {
            "_patient_name": "zzz quiet",
            "activity": {"quiet": True, "days_since_last": 10},
            "programs": [],
            "assignments": {"last_30_days": {"rate": 0.5}},
            "high_pain": {"active": False, "max_level": None},
        }
        behind_progress = {
            "_patient_name": "yyy behind",
            "activity": {"quiet": False, "days_since_last": 1},
            "programs": [{"state": "behind", "target": 3, "done": 0}],
            "assignments": {"last_30_days": {"rate": 0.2}},
            "high_pain": {"active": False, "max_level": None},
        }
        pain_progress = {
            **progress,
            "_patient_name": "aaa pain",
        }
        keys = [
            adherence_sort_key(pain_progress, "needs_attention"),
            adherence_sort_key(behind_progress, "needs_attention"),
            adherence_sort_key(quiet_progress, "needs_attention"),
        ]
        _assert(
            keys == sorted(keys),
            "needs_attention sort: high-pain < behind < quiet",
        )

        # Trend API — pain metric
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(
            f"/physio/patients/{patient.id}/trend-data?exercise=squat&metric=pain"
        )
        _assert(r.status_code == 200, f"pain trend-data 200 (got {r.status_code})")
        payload = r.get_json()
        _assert(payload.get("metric_key") == "pain", "metric_key=pain")
        values = [p["value"] for p in payload.get("points") or []]
        _assert(8.0 in values, "pain series includes 8")
        avail = {m["key"] for m in payload.get("available_metrics") or []}
        _assert("pain" in avail, "available_metrics includes pain")

        # Patient view — high pain display (not yet reviewed)
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(f"/patient/submissions/{high_sub.id}")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "patient high-pain submission 200")
        _assert("8/10" in html, "patient view shows 8/10 pain")
        _assert("6/10" in html, "patient view shows 6/10 difficulty")
        _assert("Reviewed by physio" not in html, "not reviewed yet on patient view")

        r = client.get(f"/patient/submissions/{blank_sub.id}")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "patient blank submission 200")
        _assert(html.count("Not reported") >= 2, "blank shows Not reported twice")
        _assert(">0/10<" not in html.replace(" ", ""), "blank does not show 0/10")

        # Roster shows High pain before review
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get("/physio/patients?sort=needs_attention")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "roster 200 before review")
        _assert("High pain" in html, "roster shows High pain badge before review")
        _assert(
            f"/physio/review/{high_sub.id}" in html,
            "roster links to flagged submission",
        )
        idx_pain = html.find(patient.name)
        quiet = User.query.filter_by(email="quiet@test.com").first()
        if quiet:
            idx_quiet = html.find(quiet.name)
            if idx_quiet >= 0:
                _assert(
                    idx_pain < idx_quiet,
                    "high-pain patient sorts above quiet patient on roster",
                )

        r = client.get(f"/physio/patients/{patient.id}")
        html = r.get_data(as_text=True)
        _assert('id="high-pain"' in html, "patient detail has #high-pain section")
        _assert(f"/physio/review/{high_sub.id}" in html, "detail links flagged sub")

        # Opening review stamps pain_reviewed_at once
        before = datetime.now(timezone.utc)
        r = client.get(f"/physio/review/{high_sub.id}")
        html = r.get_data(as_text=True)
        _assert(r.status_code == 200, "physio review 200")
        _assert("8/10" in html, "physio review shows pain 8/10")
        _assert("Reviewed by physio on" in html, "review page shows reviewed note")

        db.session.refresh(high_sub)
        _assert(high_sub.pain_reviewed_at is not None, "pain_reviewed_at set on view")
        stamped = high_sub.pain_reviewed_at
        if stamped.tzinfo is None:
            stamped = stamped.replace(tzinfo=timezone.utc)
        _assert(stamped >= before, "pain_reviewed_at is recent")

        # Second view does not change stamp
        r = client.get(f"/physio/review/{high_sub.id}")
        _assert(r.status_code == 200, "second review view 200")
        db.session.refresh(high_sub)
        _assert(
            high_sub.pain_reviewed_at == stamped
            or high_sub.pain_reviewed_at.replace(tzinfo=timezone.utc) == stamped,
            "pain_reviewed_at not re-updated on second view",
        )

        r = client.get(f"/physio/review/{blank_sub.id}")
        html = r.get_data(as_text=True)
        _assert("Not reported" in html, "physio review shows Not reported")
        db.session.refresh(blank_sub)
        _assert(
            blank_sub.pain_reviewed_at is None,
            "blank pain does not get pain_reviewed_at",
        )

        # Badge clears after review
        progress = compute_patient_progress(patient.id)
        _assert(
            progress["high_pain"]["active"] is False,
            "high_pain.active false after review",
        )
        _assert(
            high_sub.id not in progress["high_pain"]["submission_ids"],
            "reviewed submission no longer flagged",
        )

        r = client.get("/physio/patients?sort=needs_attention")
        html = r.get_data(as_text=True)
        # This patient's card should not show High pain (other patients might)
        # Check patient detail section gone and card for this patient lacks badge nearby
        r = client.get(f"/physio/patients/{patient.id}")
        html = r.get_data(as_text=True)
        _assert('id="high-pain"' not in html, "patient detail high-pain section gone")

        r = client.get("/physio/patients?sort=needs_attention")
        html = r.get_data(as_text=True)
        # Isolate this patient's card: between their name and next article
        start = html.find(patient.name)
        _assert(start >= 0, "patient still on roster")
        end = html.find("<article", start + 1)
        if end < 0:
            end = start + 800
        card = html[start:end]
        _assert(
            "High pain" not in card,
            "this patient's roster card has no High pain badge after review",
        )

        # Patient page shows reviewed note
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "patient@test.com", "password": "pass"},
            follow_redirects=True,
        )
        r = client.get(f"/patient/submissions/{high_sub.id}")
        html = r.get_data(as_text=True)
        _assert("Reviewed by physio on" in html, "patient sees reviewed note")

        # NEW high-pain submission re-triggers badge
        client.get("/logout", follow_redirects=True)
        client.post(
            "/login",
            data={"email": "physio@test.com", "password": "pass"},
            follow_redirects=True,
        )
        new_sub = ExerciseSubmission(
            patient_id=patient.id,
            exercise_name="squat",
            status="processed",
            pain_level=9,
            difficulty_level=4,
            pain_reviewed_at=None,
            combined_result_json={"flags": {}},
            created_at=datetime.now(timezone.utc),
        )
        db.session.add(new_sub)
        db.session.commit()
        new_id = new_sub.id
        print(f"=== New high-pain submission #{new_id} ===")

        progress = compute_patient_progress(patient.id)
        _assert(progress["high_pain"]["active"] is True, "badge re-triggers for new pain")
        _assert(new_id in progress["high_pain"]["submission_ids"], "new id flagged")
        _assert(
            high_sub.id not in progress["high_pain"]["submission_ids"],
            "old reviewed id stays clear",
        )
        _assert(progress["high_pain"]["max_level"] == 9, "max_level is 9")

        r = client.get("/physio/patients?sort=needs_attention")
        html = r.get_data(as_text=True)
        _assert("High pain" in html, "roster shows High pain again for new submission")
        _assert(f"/physio/review/{new_id}" in html, "roster links to new flagged sub")

        # Optional scale parse
        from utils import parse_optional_scale

        _assert(parse_optional_scale("", field_label="Pain") is None, "empty → None")
        _assert(parse_optional_scale(None, field_label="Pain") is None, "None → None")
        _assert(parse_optional_scale("0", field_label="Pain") == 0, "0 is valid")
        _assert(parse_optional_scale("10", field_label="Pain") == 10, "10 is valid")
        try:
            parse_optional_scale("11", field_label="Pain")
            raise AssertionError("11 should raise")
        except ValueError:
            print("  [OK] 11 rejected")

        print(f"\nHigh-pain threshold: {HIGH_PAIN_THRESHOLD}")
        print("ALL PAIN/DIFFICULTY TESTS PASSED")


if __name__ == "__main__":
    run_tests()
