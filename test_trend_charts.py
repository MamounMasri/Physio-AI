"""Tests for progress trend metrics and chart data endpoints."""

from __future__ import annotations

from app import create_app
from exercise_config import TREND_METRICS
from models import ExerciseSubmission, User, db
from trend_metrics import extract_trend_value, patient_trend_series
from utils import get_display_result


def test_metric_extraction():
    app = create_app()
    with app.app_context():
        sub = (
            ExerciseSubmission.query.filter_by(
                exercise_name="squat", status="processed"
            )
            .order_by(ExerciseSubmission.id.desc())
            .first()
        )
        assert sub is not None
        result = get_display_result(sub)
        val = extract_trend_value("squat", result)
        assert val is not None
        assert 0 <= val <= 100


def test_trend_series_and_routes():
    app = create_app()
    client = app.test_client()
    with app.app_context():
        patient = User.query.filter_by(email="patient@test.com").one()
        physio = User.query.filter_by(email="physio@test.com").one()
        series = patient_trend_series(patient.id, "squat")
        assert series["count"] >= 2, series
        assert series["can_chart"] is True
        assert series["metric"]["label"] == "% reps at depth"
        assert len(series["points"]) >= 2
        print("\n=== Squat trend series ===")
        for p in series["points"]:
            print(f"  {p['date']}: {p['value']}% linked={p['linked']}")

    client.post("/login", data={"email": "patient@test.com", "password": "pass"}, follow_redirects=True)
    r = client.get("/patient/trend-data?exercise=squat")
    assert r.status_code == 200
    data = r.get_json()
    assert data["can_chart"] is True
    assert len(data["points"]) >= 2

    r = client.get("/patient/my-submissions")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "Your progress" in html
    assert "trend-chart" in html
    assert "chart.js" in html.lower()

    r = client.get("/dashboard")
    assert r.status_code == 200
    assert "Your progress" in r.get_data(as_text=True)

    client.get("/logout", follow_redirects=True)
    client.post("/login", data={"email": "physio@test.com", "password": "pass"}, follow_redirects=True)
    r = client.get(f"/physio/patients/{patient.id}/trend-data?exercise=squat")
    assert r.status_code == 200
    assert r.get_json()["can_chart"] is True

    r = client.get(f"/physio/patients/{patient.id}")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "Progress trends" in html
    assert "trend-chart" in html

    print("\n=== Configured trend metrics ===")
    for name, spec in sorted(TREND_METRICS.items()):
        ref = f", ref={spec.reference_value}" if spec.reference_value else ""
        print(f"  {name}: {spec.label} ({spec.direction}){ref}")


if __name__ == "__main__":
    test_metric_extraction()
    test_trend_series_and_routes()
    print("\nALL TREND TESTS PASSED")
