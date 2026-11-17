# physioAI handoff report

Date of this write-up: 17 November 2026.
Repo: `/Users/mamoun/Desktop/physioAI`
Stack: Flask + SQLAlchemy + SQLite (`instance/physioai.db`) + MediaPipe pose (`pose_analysis.py`) + scipy `find_peaks`.
Python: project venv at `./venv` (Python 3.12). Pytest is not installed. Tests were run by importing the test modules and calling the test functions, with `MPLCONFIGDIR=/tmp/mpl` so matplotlib can write a font cache.

This report covers the work done in the recent development thread on Shoulder Y-W Raise (`arm_vw`), Scapular W Raise (`scapular_w`), archiving `arm_vw` from new selection, and the patient-facing plain-language results paragraph. It is written so another model can continue without re-deriving the decisions.

Do not treat this as a request to change code. Nothing in this file is an instruction to commit, push, or rewrite exercises.

---

## 1. What the product is

physioAI is a local physio/patient web app. Patients submit exercise videos. MediaPipe extracts pose landmarks. Rule-based checks in `pose_analysis.py` score form against thresholds in `exercise_config.py`. Results are stored as JSON on `exercise_submissions` (`front_result_json`, `side_result_json`, `combined_result_json`).

Roles: `physio` and `patient`. Auth is email + password. Passwords are Werkzeug hashes (`generate_password_hash` / `check_password_hash` in `routes/auth.py`). Plaintext is not stored.

Built-in exercises live in `EXERCISES` in `exercise_config.py`. Custom exercises are a separate builder (`custom_exercise_schema.py`, `custom_exercise_compile.py`, `custom_check_evaluator.py`, `routes/custom_exercises.py`).

View policy:

- Side-only: plank, sit_to_stand, standing_aslr, standing_shoulder_extension, push_up.
- Front-only: standing_shoulder_abduction, side_lunge, arm_vw, scapular_w.

Configurable peak-angle targets exist only for standing shoulder abduction (default 147°) and standing shoulder extension (default 21°, low-confidence UI-PRMD).

Convention used throughout recent work: if a frame is missing or invalid, skip that rep. Do not fail it. Same idea as the push-up visibility gate.

---

## 2. Work completed in this thread, in order

### 2.1 Diagnosis of Shoulder Y-W Raise (`arm_vw`) on submission #41

User submitted a real Y-T-W raise as the built-in exercise `arm_vw` (display name "Shoulder Y-W Raise"). Every rep was labeled and scored as the "W" phase, including frames that were clearly Y (arms up and out, elbows not bent down).

Request was diagnosis only, before any fix:

1. Pull raw per-frame mean bilateral arm elevation (`rep_signal`) and which frames were selected as trough / W evaluation points.
2. Pull annotated frames at those selected W points and describe the actual arm position.
3. Decide whether trough-finding picks the wrong local minimum (Y producing similar or lower elevation than true W) or whether the UI always says "W".
4. Report actual elevation at representative true V, Y, T, and W frames, to see whether mean bilateral elevation can distinguish those positions.

Clip: `uploads/5/20260719_145737_front.mp4`
Submission: `exercise_submissions` id 41, patient_id 5, created 2026-07-19 14:57:37, exercise `arm_vw`, front view.
Diagnostic stills and CSV were written under `uploads/5/20260719_145737_front_analysis/phase_diag/` (`elev_mean.csv`, annotated stills `W_selected_*`, `band_*`, `flexW_cand_*`, peaks).

Findings:

- Elevation on this clip ranged about 0.8° to 140.6°. There was no classic overhead V above 145°. Max was 140.6°.
- The old trough finder treated the minimum elevation inside each cycle as W. Those selected frames had elevation about 0.8–19.3° and mostly straight elbows (about 160°+). Visually the arms were hanging. They were not Y and not clinical W.
- True W examples on the same clip: frame 716, elevation about 76°, elbows about 107°. Frame 1235, elevation about 74°, elbows about 85°.
- Y example: frame 111, elevation about 141°, straight elbows.
- T examples: frames 156 and 835, elevation about 90–93°, straight elbows.
- Hang examples: frames 127 and 576, elevation about 1–4°.
- Mean bilateral elevation does separate hang / W / T / Y on this clip (roughly 5° / 75° / 90° / 140°). Y is not numerically confused with W.
- Root cause was two things together: the trough finder picks hang when the person returns arms to the sides between reps, and the UI hardcoded the label "(W)" on every scored frame.

This is normal use, not an edge case. If arms return to full rest between reps, the elevation minimum is hang, not W. True W is mid-elevation plus high elbow flexion.

### 2.2 Fix: elbow-flexion-guided W detection for `arm_vw`

`arm_vw` was kept as a V-to-W cycle exercise. It was not retired or redefined as a different movement. The later Scapular W exercise is a separate definition.

New W selection, in `pose_analysis._select_arm_vw_w_frame`:

- Inside each cycle between consecutive elevation peaks, pick the frame of maximum bilateral elbow flexion. That is the minimum of the mean of left and right elbow angles (shoulder–elbow–wrist). A smaller elbow angle means a more bent elbow.
- Sanity band: the candidate's mean bilateral arm elevation must be inside `[w_elevation_min, w_elevation_max]` = `[35°, 105°]`.
- If no frame is both in band and has a usable bilateral elbow angle, skip the rep. Do not fall back to the elevation minimum. Skip fields: `w_status="skipped"`, `w_skip_reason="no_valid_w_frame"`. Elbow and wrist metrics on a skipped rep are `None`, so they do not fail the flags.

Where the band came from:

- Floor 35° is from REHAB24-6 front camera c17. Correct-rep `elev_at_W`, when W is defined as the elbow-angle minimum, sat about 40–52° (sample series 51.7°). 35° is margin above hang (about 0–20°). Full validation on labeled windows: 109/109 front/c17 windows matched the band elbow-min exactly. `elev_at_W` on that set: min 35, median 46.4, max 101.2.
- Ceiling 105° is a reasoned placeholder, not a Youden cut. It sits above typical T (about 90°) and the phone W on clip #41 (about 74–76°), and below Y (about 125–141°). Config comment and metric `w_elevation_band_source` say this explicitly: `"rehab24_6_front_c17_elev_at_w_floor_plus_reasoned_ceiling"`.

Cycle segmentation, in `movement_analysis.segment_arm_vw_cycles`:

- `find_peaks` on mean bilateral arm elevation, `min_prominence=15`, `min_distance=35`.
- A cycle is the span between consecutive peaks. Need at least two peaks or the function returns `[]`.
- `bottom_frame` is initially the midpoint. After W selection, `pose_analysis` overwrites `bottom_frame` to the selected W frame, or clears it when the rep is skipped.
- Peak V elevation is metrics only (`v_frame`, `v_elevation`). REHAB AUC for peak elevation as a form check was about 0.59, so it is not pass/fail.
- Fluency / jerk is intentionally omitted. The REHAB note called it a soft mocap-scale signal. Do not invent a hard threshold.

Checks, evaluated only at the selected W frame, unchanged from the REHAB24-6 front/c17 Youden cuts:

- Bilateral elbow asymmetry: flag `elbow_asymmetry_w_break` if any scored rep has `|left − right|` elbow angle above `elbow_asym_max_deg = 6.03` (Youden 6.027965, sensitivity about 0.77, specificity about 0.67, AUC about 0.78). Placeholder pending phone film.
- Wrist height: flag `wrist_height_w_break` if any scored rep has mean bilateral wrist height above hip, divided by torso length, below `wrist_height_min = 0.893` (Youden 0.893126, sensitivity about 0.96, specificity about 0.48, AUC about 0.77). Placeholder pending phone film.

A flag is true only when at least one rep was scored and not all scored reps passed. Skipped reps are excluded from the scored counts.

UI labeling, in `utils.py` W-phase formatter:

- The string "(W)" is shown only when `w_status == "ok"`.
- Skipped reps render as `Rep N: W not detected — skipped (no_valid_w_frame)`.
- Copy says "rep(s) skipped", not "cycle(s) skipped". `test_arm_vw.py` was updated to match.

Result dict key for this exercise remains `per_rep_arm_vw`.

### 2.3 Re-validation of the `arm_vw` fix

Two validations were required.

**(a) Submission #41, the Y-T-W phone clip.**

Full MediaPipe re-run outside the sandbox (inside the sandbox, MediaPipe dies with `RuntimeError` / `kGpuService` / `NSOpenGLPixelFormat`). About 129 seconds. Output JSON was `/tmp/arm_vw_reval41.json`. Annotated output dir: `uploads/5/20260719_145737_front_analysis_reval`.

Results:

- 22 peak-to-peak cycles.
- 22 W frames detected.
- 0 hang frames scored (selected elevations 35.0–100.3°, all inside the band).
- Nearest selected frame to the hand-picked true W at f716 was f729 (13 frames away).
- Nearest to f1235 was f1238 (3 frames away).

The database row for submission 41 was overwritten: both `front_result_json` and `combined_result_json` were replaced with this new result. Form checks at the new frames often fail asymmetry and/or wrist height. That is expected. The clip is a Y-T-W pattern, not a clean Arm VW form set. The fix was about which frame is scored, not about making this clip pass.

**(b) REHAB24-6 Ex2, the pattern the thresholds were built for.**

Script: `datasets/rehab24-6/analyze_ex2_arm_vw.py`. Notes: `datasets/rehab24-6/EX2_ARM_VW_ANALYSIS.md`. Front camera c17 is the informative view. Files look like `datasets/rehab24-6/Ex2/*-c17-30fps.npy`.

On labeled windows, defining W as the elbow-angle minimum inside the elevation band matched the reference elbow-min frame on 109/109 front/c17 windows. That dataset does not drop to full hang between reps the way the phone clip does. The band still selects the same W the old elbow-min definition used, so the original calibration was not broken.

Trajectory notes only have n=3 correct front `elev_at_W` values (52, 40, 41). The 109-window check is the real validation.

### 2.4 New exercise: Scapular W Raise (`scapular_w`)

User asked for a separate exercise: pure repeated W. Arms start extended or relaxed, pull into a goalpost W (elbows bent, shoulder blades squeezed), release, repeat. This is architecturally simpler than `arm_vw`: one phase, like squat bottom, not a two-phase V-to-W cycle.

`arm_vw` was kept. It is a legitimate different pattern. Do not collapse the two.

Definition in `exercise_config.py`, `SCAPULAR_W`:

- `name`: `scapular_w`
- `display_name`: `Scapular W Raise`
- `exercise_type`: `reps`
- `rep_signal`: `scapular_w`
- `side_checks`: `[]`
- `front_checks`: `["elbow_asymmetry_w", "wrist_height_w"]`
- Same four thresholds as `ARM_VW`: asym 6.03, wrist 0.893, elevation band 35–105.
- Front only. Listed in `FRONT_ONLY_EXERCISES`.
- Trend metric: `% reps with even elbows at W`, strategy `pct_reps_elbow_asym_ok`, higher is better. `arm_vw` keeps its own trend spec with the same strategy.

Segmentation in `pose_analysis.py` when `rep_signal == "scapular_w"`:

- Build a bilateral mean elbow-angle series.
- Interpolate gaps.
- `segment_reps(..., mode="trough", value_key="min_elbow_angle", min_prominence=20, min_distance=30)`.
- Then the same `_select_arm_vw_w_frame` / `_evaluate_arm_vw_per_rep` refines the evaluation frame to the max-flexion frame inside the elevation band, and skips if none.

Storage:

- The evaluator still returns the key `per_rep_arm_vw` internally.
- The pipeline remaps it to `per_rep_scapular_w` on the result dict when the exercise name is `scapular_w`.
- `rep_count_note` is overwritten to: "Rep counting for Scapular W Raise uses elbow-flexion troughs with a mid-elevation W gate; validate on phone footage of W-only sets."
- `combine_results` copies `per_rep_scapular_w`.

UI:

- `utils.py` W-phase formatter treats `per_rep_arm_vw` or `per_rep_scapular_w`. Exercise label in the low-confidence note is "Scapular W Raise" vs "Shoulder Y-W Raise".
- Coverage notes: front required; side alone cannot score it.
- Submit form (`templates/patient/submit.html`): front-only, filming tip element `scapularw-filming-tip`, JS tips key `scapular_w`. Guidance: squeeze shoulder blades, elbows pull down and back.
- Assignment dropdown includes it via `SELECTABLE_EXERCISE_NAMES`.
- `custom_exercise_ui.py` tuple label for the cycle signal was changed to "Arm elevation cycle (peak↔W)" during the arm_vw work. Minor.

Test on submission #41's pose series, run as `scapular_w` (this was NOT written into the database as a scapular_w submission):

- Elbow-trough segmentation over-segments a mixed Y-T-W clip: 30 troughs, 30 W frames, 0 hang. Elevations 35.3–100.3°.
- Nearest to hand-picked f1235 was f1253 (18 frames away).
- Nearest to f716 was f767 (51 frames away).
- Debug: the local elbow minimum near f716 is f729 (mean elbow 81.6°, elevation 66.4°), but the trough window is wide, and max-flexion-in-band inside that window picks f646 because a more collapsed elbow exists in-band.
- Honest conclusion: hang is never scored. A mixed Y-T-W clip is a poor validation video for pure W. Over-segmentation and wide windows can pick a more-flexed frame that is not the visual goalpost. A clean W-only video is required before tuning prominence or window width.

Full MediaPipe debug output for that experiment: `/tmp/scapular_w_41.json` and `/tmp/scapular_w_41_reval`. Not stored as a submission.

Filming instructions that were given to the user for a clean test, before they filmed:

- Landscape, camera at chest height, true front-on.
- Head to hips in frame, both arms visible the whole time.
- Start with arms relaxed or lightly extended, pull into W / goalpost (elbows down and back, hands near ears, squeeze scapulae), hold about 1 second, release, repeat.
- Do not raise into Y, T, or overhead V.
- 8–12 slow reps.
- A consistent rest-to-W is cleaner than dropping to a fully limp hang. Hang is gated out by the elevation floor, so a limp hang between reps is skipped rather than scored, which can look like missing reps.
- Submit as Scapular W Raise.

The user later filmed. Real `scapular_w` submissions exist:

- #44: asymmetry fail, wrist height ok, 7 reps. Patient-facing paragraph was generated (see section 2.6).
- #45: both asymmetry and wrist height fail, 14 reps. Not re-reviewed in detail beyond the flags.

Those two belong to patient_id 5 (`nn@g.com`).

Unit tests: `test_scapular_w.py` covers config, elbow-trough then band select, and `format_result_items` for `scapular_w`. It asserts `arm_vw` is still in `SUPPORTED_EXERCISE_NAMES` but not in `SELECTABLE_EXERCISE_NAMES`, and that `scapular_w` is selectable.

### 2.5 Archive `arm_vw` from future selection

User asked to remove "Shoulder Y-W Raise" from future selection while keeping all history intact, same idea as archiving a custom exercise.

What changed:

- `ARCHIVED_BUILTIN_EXERCISES = frozenset({"arm_vw"})` in `exercise_config.py`.
- `SELECTABLE_EXERCISE_NAMES` is `SUPPORTED_EXERCISE_NAMES` minus that set.
- Freeform submit GET and POST in `routes/patient.py` use `SELECTABLE_EXERCISE_NAMES`, not the full supported list.
- Physio assignment dropdown `_assignable_exercises_for_physio` in `routes/physio.py` returns selectable built-ins plus that physio's ready custom keys.
- `get_exercise("arm_vw")` still works. CLI, history, trends, PDF, physio review, and re-analysis still resolve the definition.
- An existing assignment that is already locked to `arm_vw` can still be submitted against, because the assignment-locked submit path uses `is_known_exercise`, which still includes archived names.

Active-assignment check, done before the archive change: zero rows in `exercise_assignments` with exercise `arm_vw` and status active. Nothing was ended. Three `arm_vw` submissions remain: #41, #42, #43.

The two-check logic and the cycle-based V/W detection are still in the code. They are just not offered for a new freeform submission or a new assignment.

### 2.6 Patient-facing plain-language results paragraph

User asked to replace the patient view of a single submission's results with a plain-language paragraph. Deterministic. No LLM. No new dependencies. Physio review page stays completely unchanged (badges, numbers, per-rep breakdowns, thresholds).

Scope is only the patient's own per-submission results page.

Explicitly not touched:

- Trend charts and the progress dashboard.
- Physio notes and flag-override annotations. They stay visible to the patient, separate from the paragraph.
- Physio review page.
- PDF reports (physio-facing).

Module: `patient_result_summary.py`.
API: `build_patient_result_paragraph(result) -> str`.
Test helper: `assert_no_digits`.

Wiring:

- `routes/patient.py` `view_submission` calls `build_patient_result_paragraph(display_result)` and passes `patient_summary`, `patient_rep_count` (from `rep_count` or `metrics.total_reps`), and `review_mode=False`.
- `routes/physio.py` review passes `review_mode=True` and does not use the paragraph as the analysis.
- `templates/submission_detail.html` branches on `review_mode`. Physio branch keeps the analysis list, badges, target-angle badge, view notes, and override forms. Patient branch shows date, optional "N reps detected", a reviewed badge only if status is reviewed, and a "How you did" card with `patient_summary`. Flag overrides sit in a separate "Notes from your physiotherapist" card. Physio notes card is unchanged. Patient error state hides the raw error string.
- CSS: `.patient-result-summary` in `static/style.css` (margin 0, line-height 1.55, font-size 1.05rem, max-width 42rem).

How the paragraph is built:

- `_collect_verdicts` returns three lists of clause fragments: positives, improvements, filming notes.
- `_opening` picks one sentence from how many good vs work items exist. It is encouraging but not falsely positive when there are real issues.
- Then up to one "What looked good:" sentence (max 3 clauses), one "Something to work on:" sentence (max 3 clauses), and filming notes.
- Capped at about 2–4 sentences. If more than 4, the tail is joined.
- Hard digit strip: if `_DIGIT_RE` (`\d`) matches, digits are removed and double spaces collapsed. This is a safety net. The clauses themselves are written without numbers.

Qualitative buckets:

- `_ratio_bucket(ok, total)`: ≥0.95 "all", ≥0.7 "most", ≥0.45 "about half", >0 "a few", else "none".
- `_pct_bucket` for hold percent: ≥85 "most", ≥55 "much", ≥30 "some", else "little".

Coverage implemented:

- Squat depth: `insufficient_depth` when `knee_depth_in_range` is not the metric in use. Fail: "try to squat a bit deeper next time…". Pass: "you reached a solid depth on your squats".
- Lunge and side-lunge depth band via `knee_depth_in_range` or `reps_in_range`.
- Excessive knee flexion, forward/torso lean, knee valgus, knee over toe.
- Standing shoulder abduction and extension. If `metrics.threshold_source` is `physio_assigned`, `physio_set`, or `patient`, wording refers to "the range your physiotherapist set" with no degrees. Otherwise a generic full-range phrase. "Most" bucket uses "you're getting close…".
- Plank / hold: `exercise_type == "hold"` or `pct_hold_correct`. `arched_back` → hips dropping. `hunch_back` → hips rising.
- Push-up body line (`body_line_break`) and elbow depth. If skipped reps are at least 20% of scored+skipped, add filming guidance about staying true side-on. Informational-only metrics are not narrated.
- Scapular W and Arm VW: evenness ("both sides moved evenly" vs "one side seemed to work harder") and hand height in the W. If at least 20% of reps have `reps_w_skipped`, filming note about staying square with both arms in frame.
- Custom checks: iterate `custom_check_results`. Skip `severity == "informational"`. Use the check's `label` (fallback `check_key`). Fail: "focus on {label} — it didn’t quite meet what your physiotherapist set". Pass: "your {label} looked on target". No numbers.
- Empty result: a short "results aren’t available yet" sentence.
- `result.error`: a short refilm sentence. No raw exception text.

Known leftover numbers on the patient page, called out so they are not "fixed" by accident unless asked:

- "N reps detected" is still numeric. The user explicitly allowed basic non-judgmental info including rep count.
- The existing "How it felt" card still shows pain and difficulty as N/10. That card was left as self-report, separate from the analysis paragraph.
- Submission id is hidden on the patient view.

Paragraphs generated from real submissions (digits were checked absent):

- #35 squat, all checks passing: "Nice work on this set — overall your form looked solid. What looked good: you reached a solid depth on your squats, and you kept a nice upright posture."
- #39 push-up, body line and elbow depth failing, with skips: tidy-up opening; work on a straight body line and bending the elbows more; filming note to stay true side-on.
- #1 shoulder abduction, fail against a physio target: "try to lift a little higher toward the range your physiotherapist set."
- #33 shoulder extension, all pass: "you took your arms back through a solid extension."
- #37 custom exercise id 6 "E2E Knee Depth Custom", check label "Knee depth" failed: "focus on knee depth — it didn’t quite meet what your physiotherapist set."
- #44 scapular_w, hands ok, asymmetry fail: hands up in the W looked good; "one side seemed to work harder than the other — try to keep both elbows even."
- Synthetic plank (no plank rows exist in the DB): "try to keep your hips from rising so your body stays in a straight line."

Unit tests in `test_patient_result_summary.py`: squat pass, push-up fail plus skips, abduction with a physio target (asserts the strings "147" and "134" are absent), plank hips, custom knee-depth label, scapular evenness, digit guard. All passed when imported and run.

The patient page was not verified in a browser. Verification was unit tests plus offline generation of the paragraphs above. The long-running Flask process may also be serving code from before these template changes. See section 5.

---

## 3. Files that matter

Created:

- `patient_result_summary.py`
- `test_patient_result_summary.py`
- `test_scapular_w.py`

Modified (this thread):

- `movement_analysis.py` — added `segment_arm_vw_cycles`.
- `pose_analysis.py` — `_series_at`, `_select_arm_vw_w_frame`, `_evaluate_arm_vw_per_rep` rewritten to select W inside the window; frame loop computes elevation, both elbows, and wrist height when `rep_signal` is `arm_elevation_cycle` or `scapular_w`; segmentation branches; eval block remaps `per_rep_scapular_w`; `combine_results` copies that key.
- `exercise_config.py` — `ARM_VW` thresholds and comments, `SCAPULAR_W`, trend spec, `EXERCISES`, `ARCHIVED_BUILTIN_EXERCISES`, `SELECTABLE_EXERCISE_NAMES`, `FRONT_ONLY_EXERCISES`, upload hint and intro for scapular_w.
- `utils.py` — shared W-phase formatter and coverage notes.
- `routes/patient.py` — selectable exercises on freeform submit; patient summary on view.
- `routes/physio.py` — assignable list uses selectable built-ins.
- `templates/patient/submit.html` — scapular filming tip.
- `templates/submission_detail.html` — `review_mode` split.
- `static/style.css` — `.patient-result-summary`.
- `custom_exercise_ui.py` — cycle signal label string.
- `test_arm_vw.py` — band thresholds, hang is rejected, skip copy, archive assertions.

Reference, not product code:

- `datasets/rehab24-6/analyze_ex2_arm_vw.py`
- `datasets/rehab24-6/EX2_ARM_VW_ANALYSIS.md`
- `datasets/rehab24-6/ex2_arm_vw_features.json`
- `datasets/rehab24-6/ex2_sample_series.json`
- `datasets/rehab24-6/Ex2/*.npy`

Database writes in this thread:

- `UPDATE exercise_submissions` for id 41: `front_result_json` and `combined_result_json` replaced with the post-fix `arm_vw` MediaPipe result. No other submission JSON was rewritten for this work. The scapular re-run of #41 was not saved as a submission. No assignments were ended.

---

## 4. Database snapshot useful for testing

Users (password is `pass` only where the hash was checked and matched; other passwords are not recoverable):

| id | role | email | name | password |
|----|------|-------|------|----------|
| 1 | physio | physio@test.com | Dr Test | pass |
| 2 | patient | patient@test.com | Pat Test | pass |
| 3 | physio | balls@g.com | balls | unknown (not `pass`) |
| 4 | patient | yy@g.com | yo | unknown (not `pass`) |
| 5 | patient | nn@g.com | nn | unknown (not `pass`) |
| 6 | patient | quiet@test.com | Quiet Patient | pass |
| 7 | physio | otherphysio@test.com | Other Physio | pass |
| 8 | patient | outsider@test.com | Outsider Patient | pass |

Submission ownership that matters:

- patient_id 2 (`patient@test.com`): includes #37 custom, #34 squat, #25 squat with insufficient depth, and many other squats.
- patient_id 5 (`nn@g.com`): #35 squat all-pass, #39 push-up, #41 arm_vw, #44 scapular_w. Also related: #40 push-up, #42 and #43 arm_vw, #45 scapular_w. Password for this account is not the seed password.

Other submissions mentioned while sampling paragraphs:

- #1 abduction fail.
- #2 and #36 side lunge, torso lean fail.
- #3 and #33 extension, all pass.
- #22 empty / no flags (progress-like).
- #23–#31 and #35 squats of various quality.
- #24 and #25 insufficient depth.
- #32 knee valgus.
- #38 push-up all pass, 4 reps.
- #39 and #40 push-up body line and elbow depth fail, with skips.
- No plank submissions in the database. Plank paragraph coverage was tested with a synthetic result.

Custom exercises table at last query:

| id | status | name |
|----|--------|------|
| 1 | draft | UI Walkthrough Knee Depth |
| 2 | archived | lamodneic |
| 3 | draft | push ups |
| 4 | draft | Simplify Walkthrough |
| 5 | draft | pull ups |
| 6 | draft | E2E Knee Depth Custom |
| 7 | ready | kkkkkk |

Submission #37 exists against custom exercise 6 even though that custom's status was `draft` at query time. The stored check label used by the paragraph was "Knee depth".

Active `arm_vw` assignments: 0.

---

## 5. How to run, and a stale-server caveat

`app.py` `if __name__` calls `app.run(debug=True)`, which defaults to port 5000. On this machine port 5000 is taken by macOS ControlCenter (`commplex-main`), not Flask.

The process that was actually serving the app was Python PID 5560 on `127.0.0.1:5001` (`commplex-link`). It was started on 2026-07-17 with `debug=False` and `use_reloader=False`, long before the patient-summary, archive, and scapular changes. It will not pick up later code until it is restarted.

`curl` returned 200 for `http://127.0.0.1:5001/` and `http://127.0.0.1:5001/login` at the time of the URL check. That only proves a server is up. It does not prove the patient page is the new paragraph UI.

Restart command if the page still shows old badges:

```bash
cd /Users/mamoun/Desktop/physioAI && ./venv/bin/python -c "from app import app; app.run(host='127.0.0.1', port=5001, debug=True)"
```

Stop the old PID first if the port is busy.

URLs:

- Login: http://127.0.0.1:5001/login
- Patient dashboard: http://127.0.0.1:5001/dashboard
- My submissions: http://127.0.0.1:5001/patient/my_submissions
- Patient results that work with `patient@test.com` / `pass`: `/patient/submissions/37`, `/patient/submissions/34`, `/patient/submissions/25`
- Physio review of the custom example: http://127.0.0.1:5001/physio/review/37 with `physio@test.com` / `pass`

MediaPipe must be run outside the sandbox. A sandboxed run fails on GPU / OpenGL. A pipe to `tail` can also hide a non-zero Python exit; check the log, do not trust the shell exit code alone.

---

## 6. Decisions that should not be reopened without asking

- Do not remove `arm_vw` from `EXERCISES`, `get_exercise`, history, trends, PDF, or review. Archive means hidden from new dropdowns only.
- Do not redefine `arm_vw` as Scapular W. They are different movements. `arm_vw` is peak-to-peak elevation cycles with a W frame inside each cycle. `scapular_w` is elbow-flexion troughs, then the same W-frame gate.
- Do not score hang. Elevation below 35° must never be a W frame. If nothing in band qualifies, skip.
- Do not add an LLM to the patient paragraph. It must stay a pure function of the result dict.
- Do not put degrees, percentages, thresholds, or rep fractions in the patient paragraph. Rep count on the page and the pain/difficulty self-report card are the only numeric leftovers, and they were left on purpose.
- Do not change the physio review template path, PDF, or trend charts as part of the patient-paragraph work.
- `w_elevation_max = 105` is a placeholder. Retune only with new labeled phone footage. Do not present it as a Youden threshold.
- Asymmetry 6.03° and wrist height 0.893 are REHAB mocap placeholders. Specificity on wrist height is weak (about 0.48). They are shared by both exercises on purpose.

---

## 7. Open issues, in priority order if someone continues

1. Restart the server on 5001 and browser-check the patient results page against a physio review of the same submission. Confirm the patient page has the paragraph and no analysis badges, and the physio page still has numbers. This was never done in a browser.
2. Scapular W segmentation on mixed movement over-counts and can pick a more-collapsed elbow inside a wide trough window (f716 → f767 on clip #41, while the local goalpost-like elbow min was f729). Submissions #44 and #45 are real W-only films and have not been frame-audited. A frame audit of those two (selected W frame vs visual goalpost, elevation, elbow angle, whether hang was scored) is the right next validation. Do not tune `min_prominence` / `min_distance` until that audit.
3. `w_elevation_max = 105` may clip a high but still-valid W on some bodies. Phone W on #41 was 74–76°, so 105 did not bind there. Watch for skipped reps whose true W sits just above 105.
4. Patient page still shows pain/difficulty as N/10 and "N reps detected". Leave them unless the user asks to strip every number from the whole page.
5. Accounts `nn@g.com`, `yy@g.com`, and `balls@g.com` cannot be logged into with `pass`. The interesting scapular and arm_vw videos are on `nn@g.com`. Resetting that password requires an explicit ask. Do not dump password hashes.
6. Custom exercise 6 is still `draft` in `custom_exercises` while submission #37 references it. The paragraph uses the label stored on the result, so this is fine for display. Do not "fix" the status unless asked.

---

## 8. Test commands that already passed

No pytest. From the repo root:

```bash
MPLCONFIGDIR=/tmp/mpl ./venv/bin/python -c "import test_arm_vw; import test_scapular_w; import test_patient_result_summary"
```

Adjust if those modules only define functions and do not run on import. The session called the `test_*` functions directly after import. `test_arm_vw` asserts the elevation band, that a flexed mid-elevation frame beats hang, that a hang-only window skips, peak-to-peak cycles, asymmetry at the selected frame, skip labeling ("rep(s) skipped", and that "Rep 3 (W)" is absent for a skip), and that `arm_vw` is archived but `get_exercise("arm_vw")` still works. `test_scapular_w` asserts selectability. `test_patient_result_summary` asserts wording and the absence of digits, including the strings 147 and 134.

First import of `pose_analysis` is slow because matplotlib builds a font cache.

---

## 9. User constraints that still apply

- Do not create a git commit unless the user explicitly asks.
- Do not update git config, force-push, or skip hooks.
- Prefer affirmative wording. Avoid contrastive "not X" clarifications.
- When the user asks for a diagnosis, report findings before changing code.
- UI changes should be verified in the browser when browser tools are available. The patient paragraph was not.
- Do not print or crack `password_hash` values.
