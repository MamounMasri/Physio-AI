# Physio AI

A local web app that connects physiotherapists with their patients and reviews
exercise form from video. Patients film an exercise and submit it. MediaPipe
extracts body landmarks from the video, and rule-based checks score the form.
Physiotherapists review the results, assign exercises, track progress over
time and message their patients.

Physio AI is a research and learning prototype. Its form checks are starting
points calibrated on public motion datasets, and a qualified physiotherapist
makes every clinical decision.

## What the app does

**Patients**
- Submit side-view or front-view exercise videos, either freely or against an
  assignment from their physiotherapist.
- Read a plain-language summary of each result ("what looked good" and
  "something to work on"), with filming tips when the footage limited the analysis.
- Follow progress with trend charts and log pain and difficulty after each set.
- Message their physiotherapist, including photo attachments.

**Physiotherapists**
- See every linked patient, review each submission with per-rep detail and
  annotated video, and override individual flags with notes.
- Assign exercises with a weekly schedule and set per-patient target angles
  for shoulder abduction and extension.
- Build custom exercises from a check builder, preview them on a sample video,
  then publish or archive them.
- Export a date-ranged PDF progress report for a patient.

## Supported exercises

Squat, Lunge, Side Lunge, Plank, Sit to Stand, Standing Active Straight Leg
Raise, Standing Shoulder Abduction, Standing Shoulder Extension, Push-up and
Scapular W Raise. Shoulder Y-W Raise is archived: it stays available in
history, trends and reviews and is hidden from new selections.

Each exercise declares the camera view it needs (side or front) in
`exercise_config.py`, together with its checks and thresholds.

## How it works

| Piece | Where |
|-------|-------|
| Flask app, auth, role-based routes | `app.py`, `routes/` |
| Database models (SQLite via SQLAlchemy) | `models.py`, `schema_migrate.py` |
| Pose extraction and form checks | `pose_analysis.py`, `movement_analysis.py` |
| Exercise definitions and thresholds | `exercise_config.py` |
| Custom exercise builder | `custom_exercise_*.py`, `custom_check_evaluator.py` |
| Patient-facing result paragraph | `patient_result_summary.py` |
| Trend metrics and charts | `trend_metrics.py`, `trend_chart_image.py` |
| PDF reports | `patient_report.py` |
| Threshold calibration scripts | `ml/` |

Pose estimation uses MediaPipe Pose. Repetitions are found with peak and
trough detection (SciPy `find_peaks`) on joint-angle signals, and each rep is
scored against the thresholds for its exercise. A rep whose key frame is
missing or invalid is skipped and left unscored.

## Setup

Requirements: Python 3.12, and the system libraries WeasyPrint needs for PDF
reports (see the WeasyPrint install guide for your OS).

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`mediapipe` is pinned to `0.10.14`, the last line that ships the classic
`mp.solutions.pose` API this project uses.

## Run the app

```bash
export SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
flask --app app run --port 5001
```

Open http://127.0.0.1:5001 and sign up. Create a physiotherapist account
first, then a patient account that picks that physiotherapist. The database
(`instance/physioai.db`) and uploaded videos (`uploads/`) are created on
first run and stay on your machine.

Running `python app.py` also works for local development. It starts Flask in
debug mode on port 5000, which macOS reserves for AirPlay/ControlCenter, so
the `flask run` command above is the smoother route on a Mac.

### Local development only

This repository is set up for running on your own machine:

- `python app.py` enables Flask debug mode. Use a production WSGI server for
  anything beyond local use.
- Without a `SECRET_KEY` environment variable the app falls back to the
  placeholder key `dev-change-me-in-production`. Always set a real
  `SECRET_KEY` before exposing the app to anyone else.
- SQLite and local file storage suit a single-user prototype. A deployment
  needs a proper database, storage, HTTPS and a privacy review for health
  video data.

## Command-line analysis

The original Phase 1 script still works on its own, without the web app:

```bash
python3 pose_analysis.py --input path/to/video.mp4 --output_dir output --view side --side right
```

It writes an annotated video and a per-frame angle CSV to the output
directory and prints a summary. Use `--view front` for front-on exercises and
`--side left` when the left side of the body faces the camera. Film with the
full body in frame, steady lighting and form-fitting clothing.

## Tests

The tests are plain Python modules. Import a module and call its test
functions, or run a module directly where it has a `__main__` block:

```bash
MPLCONFIGDIR=/tmp/mpl python3 test_trend_auth.py
MPLCONFIGDIR=/tmp/mpl python3 -c "import test_arm_vw, test_scapular_w, test_patient_result_summary"
```

The first import of `pose_analysis` takes a moment while matplotlib builds
its font cache.

## Data and thresholds

Several form-check thresholds come from public motion datasets (REHAB24-6,
UI-PRMD, EC3D). Dataset licenses, citations and what is kept locally are
listed in [`DATASETS.md`](DATASETS.md). The datasets themselves are excluded
from this repository. REHAB24-6 is licensed CC BY-NC 4.0, so check its terms
before using thresholds derived from it commercially.

## License

The code in this repository is released under the [MIT License](LICENSE).
Third-party datasets keep their own licenses.
