"""Generate and validate a patient PDF report."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import date, timedelta

from app import create_app
from models import ExerciseSubmission, User
from patient_report import build_patient_report_context, default_report_range


def run_tests():
    app = create_app()
    out_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(out_dir, exist_ok=True)

    with app.app_context():
        physio = User.query.filter_by(email="physio@test.com").one()
        patient = User.query.filter_by(email="patient@test.com").one()
        start, end = default_report_range()

        ctx = build_patient_report_context(
            patient,
            physio,
            start_date=start,
            end_date=end,
        )

        print("\n=== Report context spot-check ===")
        print(f"Patient: {patient.name}")
        print(f"Range: {start} – {end}")
        print(f"Submissions in range: {ctx['range_counts']['submissions']}")
        print(f"Active days: {ctx['range_counts']['active_days']}")
        print(f"Streak current/longest: {ctx['progress']['streak']['current']}/{ctx['progress']['streak']['longest']}")
        print(f"Programs in range: {len(ctx['programs_in_range'])}")
        print(f"Exercise sections: {len(ctx['exercise_sections'])}")
        for sec in ctx["exercise_sections"]:
            stats = sec.get("stats")
            chart = "yes" if sec.get("chart_uri") else "no"
            print(
                f"  - {sec['display_name']}: {sec['submission_count']} subs, "
                f"chart={chart}, stats={stats}"
            )
        print(f"Notes entries: {len(ctx['notes_entries'])}")

        # Cross-check submission count against manual filter
        manual_count = sum(
            1
            for s in ExerciseSubmission.query.filter_by(patient_id=patient.id).all()
            if s.created_at and start <= s.created_at.date() <= end
        )
        assert ctx["range_counts"]["submissions"] == manual_count, (
            f"count mismatch: {ctx['range_counts']['submissions']} vs {manual_count}"
        )
        print("[OK] submission count matches manual filter")

        with app.test_request_context(base_url="http://127.0.0.1:5000/"):
            from flask import render_template
            from patient_report import load_report_css

            ctx["report_css"] = load_report_css(app.static_folder)
            html = render_template("reports/patient_report.html", **ctx)
        assert "Patient Progress Report" in html
        assert patient.name in html
        print("[OK] HTML template renders")

        try:
            from weasyprint import HTML
        except ImportError:
            print("[SKIP] WeasyPrint not importable — PDF bytes not generated")
            return

        pdf_path = os.path.join(
            out_dir,
            f"test-report-{patient.id}-{start.isoformat()}-{end.isoformat()}.pdf",
        )
        pdf_bytes = HTML(string=html).write_pdf()
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)
        print(f"[OK] PDF written: {pdf_path} ({len(pdf_bytes):,} bytes)")

        # Verify PDF header
        assert pdf_bytes[:4] == b"%PDF"
        print("[OK] PDF header valid")

        # Optional: verify via file command
        try:
            proc = subprocess.run(
                ["file", pdf_path],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.stdout:
                print(f"file(1): {proc.stdout.strip()}")
        except FileNotFoundError:
            pass

    print("\nALL REPORT TESTS PASSED")


if __name__ == "__main__":
    run_tests()
