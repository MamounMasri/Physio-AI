"""
Test standing shoulder abduction target-angle priority:
  1) physio assignment target wins
  2) patient submit target when no assignment target
  3) default 147° when neither set

Uses a mocked analyze_exercise so we don't need video / MediaPipe.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from werkzeug.security import generate_password_hash

# Isolate DB before app import
_tmp = tempfile.mkdtemp(prefix="physioai_abd_target_")
os.environ["SECRET_KEY"] = "test-secret"

from exercise_config import (
    ARM_ABDUCTION_DEFAULT_PEAK,
    parse_target_angle,
    resolve_arm_abduction_threshold,
    threshold_source_label,
)
from models import ExerciseAssignment, ExerciseSubmission, User, db
from schema_migrate import ensure_schema
from utils import format_result_summary


def _fake_analyze(
    video_path,
    output_dir,
    view,
    exercise="squat",
    side="right",
    threshold_overrides=None,
    threshold_source=None,
):
    """Return a minimal shoulder-abd result that records the applied threshold."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    min_peak = 147.0
    if threshold_overrides and "arm_abduction_min_peak" in threshold_overrides:
        min_peak = float(threshold_overrides["arm_abduction_min_peak"])
    source = threshold_source or "default"
    return {
        "exercise": exercise,
        "exercise_type": "reps",
        "view": view,
        "side": side,
        "total_frames": 10,
        "detection_rate": 1.0,
        "checks_run": ["arm_abduction_rom"] if view == "front" else [],
        "flags": {"insufficient_arm_abduction": False},
        "metrics": {
            "arm_abduction_min_peak": min_peak,
            "arm_abduction_target_angle": min_peak,
            "max_arm_abduction": min_peak + 10,
            "reps_full_abduction": 1,
            "total_reps": 1,
            "threshold_source": source,
        },
        "threshold_source": source,
        "reps": [],
        "rep_count": 1,
        "annotated_video_path": None,
        "csv_path": None,
    }


def _make_app():
    """Fresh Flask app + SQLite so we don't fight create_app's instance DB binding."""
    from flask import Flask
    from flask_login import LoginManager
    from routes.auth import auth_bp
    from routes.patient import patient_bp
    from routes.physio import physio_bp
    from exercise_config import display_name_for

    db_path = os.path.join(_tmp, f"test_{os.getpid()}.db")
    upload_dir = os.path.join(_tmp, "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), "templates"))
    app.config.update(
        TESTING=True,
        SECRET_KEY="test-secret",
        SQLALCHEMY_DATABASE_URI=f"sqlite:///{db_path}",
        SQLALCHEMY_TRACK_MODIFICATIONS=False,
        UPLOAD_DIR=upload_dir,
        BASE_DIR=os.path.dirname(__file__),
    )
    db.init_app(app)

    login_manager = LoginManager()
    login_manager.login_view = "auth.login"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    app.register_blueprint(auth_bp)
    app.register_blueprint(patient_bp)
    app.register_blueprint(physio_bp)

    @app.template_filter("exercise_label")
    def exercise_label_filter(name):
        return display_name_for(name or "")

    @app.route("/dashboard")
    def dashboard():
        return "ok"

    @app.route("/")
    def index():
        return "ok"

    with app.app_context():
        db.create_all()
        ensure_schema()
        physio = User(
            email="physio@test.com",
            password_hash=generate_password_hash("pass"),
            role="physio",
            name="Dr Test",
        )
        db.session.add(physio)
        db.session.flush()
        patient = User(
            email="patient@test.com",
            password_hash=generate_password_hash("pass"),
            role="patient",
            name="Pat Test",
            physio_id=physio.id,
        )
        db.session.add(patient)
        db.session.commit()
    return app


def _login(client, email, password="pass"):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )



def _tiny_mp4(path: Path):
    """Write a minimal placeholder file accepted as upload (extension only checked)."""
    path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")


def test_resolve_priority_unit():
    t, s = resolve_arm_abduction_threshold(assignment_target=130, patient_target=150)
    assert (t, s) == (130.0, "physio_assigned")
    t, s = resolve_arm_abduction_threshold(assignment_target=None, patient_target=150)
    assert (t, s) == (150.0, "patient_set")
    t, s = resolve_arm_abduction_threshold()
    assert (t, s) == (ARM_ABDUCTION_DEFAULT_PEAK, "default")
    assert parse_target_angle("") is None
    assert parse_target_angle("140") == 140.0
    try:
        parse_target_angle("200")
        assert False, "expected ValueError"
    except ValueError:
        pass
    assert "physio" in threshold_source_label("physio_assigned")


def test_three_paths_via_submit():
    app = _make_app()
    results = {}

    with app.app_context():
        patient = User.query.filter_by(email="patient@test.com").one()
        patient_id = patient.id

    with patch("routes.patient.analyze_exercise", side_effect=_fake_analyze):
        client = app.test_client()

        # --- Path 1: physio assigns 130°, patient submits against assignment ---
        resp = _login(client, "physio@test.com")
        assert b"Welcome back" in resp.data or resp.status_code == 200
        resp = client.post(
            f"/physio/patients/{patient_id}/assign",
            data={
                "exercise_name": "standing_shoulder_abduction",
                "instructions": "Raise to 130",
                "target_angle": "130",
                "frequency_per_week": "3",
                "duration_weeks": "2",
                "start_date": "2026-07-13",
            },
            follow_redirects=True,
        )
        assert resp.status_code == 200
        with app.app_context():
            a1 = (
                ExerciseAssignment.query.filter_by(patient_id=patient_id)
                .order_by(ExerciseAssignment.id.desc())
                .first()
            )
            assert a1 is not None, "assignment not created"
            assert a1.target_angle == 130.0
            assert a1.status == "active"
            assignment_id = a1.id

        client.get("/logout", follow_redirects=True)
        _login(client, "patient@test.com")
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            video = Path(tf.name)
        _tiny_mp4(video)
        with open(video, "rb") as fh:
            resp = client.post(
                f"/patient/submit?assignment_id={assignment_id}",
                data={
                    "assignment_id": str(assignment_id),
                    "exercise_name": "standing_shoulder_abduction",
                    "target_angle": "150",  # should be ignored — physio wins
                    "front_video": (fh, "front.mp4"),
                },
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        assert resp.status_code == 200
        with app.app_context():
            sub1 = ExerciseSubmission.query.order_by(
                ExerciseSubmission.id.desc()
            ).first()
            assert sub1 is not None and sub1.status == "processed", sub1.status if sub1 else None
            r1 = sub1.combined_result_json or sub1.front_result_json
            results["physio"] = {
                "threshold": r1["metrics"]["arm_abduction_min_peak"],
                "source": r1.get("threshold_source") or r1["metrics"]["threshold_source"],
                "summary": format_result_summary(r1),
            }

        # --- Path 2: free submit, patient sets 150° ---
        with open(video, "rb") as fh:
            resp = client.post(
                "/patient/submit",
                data={
                    "exercise_name": "standing_shoulder_abduction",
                    "target_angle": "150",
                    "front_video": (fh, "front.mp4"),
                },
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        assert resp.status_code == 200
        with app.app_context():
            sub2 = ExerciseSubmission.query.order_by(
                ExerciseSubmission.id.desc()
            ).first()
            r2 = sub2.combined_result_json or sub2.front_result_json
            results["patient"] = {
                "threshold": r2["metrics"]["arm_abduction_min_peak"],
                "source": r2.get("threshold_source") or r2["metrics"]["threshold_source"],
                "summary": format_result_summary(r2),
            }

        # --- Path 3: free submit, no target → default 147 ---
        with open(video, "rb") as fh:
            resp = client.post(
                "/patient/submit",
                data={
                    "exercise_name": "standing_shoulder_abduction",
                    "front_video": (fh, "front.mp4"),
                },
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        assert resp.status_code == 200
        with app.app_context():
            sub3 = ExerciseSubmission.query.order_by(
                ExerciseSubmission.id.desc()
            ).first()
            r3 = sub3.combined_result_json or sub3.front_result_json
            results["default"] = {
                "threshold": r3["metrics"]["arm_abduction_min_peak"],
                "source": r3.get("threshold_source") or r3["metrics"]["threshold_source"],
                "summary": format_result_summary(r3),
            }

        video.unlink(missing_ok=True)

    # Assertions
    assert results["physio"]["threshold"] == 130.0
    assert results["physio"]["source"] == "physio_assigned"
    assert any("Target: 130" in line and "physio" in line for line in results["physio"]["summary"])

    assert results["patient"]["threshold"] == 150.0
    assert results["patient"]["source"] == "patient_set"
    assert any("Target: 150" in line and "patient" in line for line in results["patient"]["summary"])

    assert results["default"]["threshold"] == ARM_ABDUCTION_DEFAULT_PEAK
    assert results["default"]["source"] == "default"
    assert any("Target: 147" in line and "default" in line for line in results["default"]["summary"])

    print("\n=== Three-path target angle results ===")
    for name, row in results.items():
        print(f"  {name}: threshold={row['threshold']} source={row['source']}")
        for line in row["summary"]:
            if "Target:" in line:
                print(f"    summary: {line}")
    print("ALL PASSED")
    return results


if __name__ == "__main__":
    test_resolve_priority_unit()
    print("unit resolve OK")
    test_three_paths_via_submit()
