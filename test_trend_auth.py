"""Authorization tests for trend routes and submission access."""

from __future__ import annotations

from app import create_app
from models import ExerciseSubmission, User


def run_tests():
    app = create_app()
    client = app.test_client()
    results = []

    with app.app_context():
        physio1 = User.query.filter_by(email="physio@test.com").one()
        patient = User.query.filter_by(email="patient@test.com").one()
        other_patient = User.query.filter(
            User.role == "patient", User.physio_id != physio1.id
        ).first()
        own_sub = (
            ExerciseSubmission.query.filter_by(patient_id=patient.id)
            .order_by(ExerciseSubmission.id.desc())
            .first()
        )
        other_sub = (
            ExerciseSubmission.query.filter_by(patient_id=other_patient.id).first()
            if other_patient
            else None
        )

    # Physio — own patient
    client.post(
        "/login", data={"email": "physio@test.com", "password": "pass"}, follow_redirects=True
    )
    results.append((
        "physio own patient detail",
        client.get(f"/physio/patients/{patient.id}").status_code,
        200,
    ))
    results.append((
        "physio own trend-data",
        client.get(
            f"/physio/patients/{patient.id}/trend-data?exercise=squat"
        ).status_code,
        200,
    ))
    if own_sub:
        results.append((
            "physio own patient review",
            client.get(f"/physio/review/{own_sub.id}").status_code,
            200,
        ))
    if other_patient:
        results.append((
            "physio other patient detail",
            client.get(f"/physio/patients/{other_patient.id}").status_code,
            403,
        ))
        results.append((
            "physio other trend-data",
            client.get(
                f"/physio/patients/{other_patient.id}/trend-data?exercise=squat"
            ).status_code,
            403,
        ))
    if other_sub:
        results.append((
            "physio other patient review",
            client.get(f"/physio/review/{other_sub.id}").status_code,
            403,
        ))

    client.get("/logout", follow_redirects=True)

    # Patient — own views
    client.post(
        "/login", data={"email": "patient@test.com", "password": "pass"}, follow_redirects=True
    )
    results.append(("patient dashboard", client.get("/dashboard").status_code, 200))
    results.append((
        "patient my-submissions",
        client.get("/patient/my-submissions").status_code,
        200,
    ))
    results.append((
        "patient trend-data",
        client.get("/patient/trend-data?exercise=squat").status_code,
        200,
    ))
    if own_sub:
        results.append((
            "patient own submission",
            client.get(f"/patient/submissions/{own_sub.id}").status_code,
            200,
        ))
    if other_sub:
        results.append((
            "patient other submission",
            client.get(f"/patient/submissions/{other_sub.id}").status_code,
            403,
        ))

    print("\n=== Trend / submission auth ===")
    failed = []
    for name, got, want in results:
        ok = got == want
        mark = "OK" if ok else "FAIL"
        print(f"  [{mark}] {name}: {got} (expected {want})")
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit(f"Failed: {failed}")
    print("ALL AUTH TESTS PASSED")


if __name__ == "__main__":
    run_tests()
