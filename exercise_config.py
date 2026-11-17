"""
Exercise definitions and form-check configuration.

Each exercise declares which checks run per camera view and its own threshold
values. Exercises are either type="reps" (segment into repetitions) or
type="hold" (evaluate consistency of one or more measurements across the clip).

Rep segmentation is joint-agnostic via ``rep_signal`` (knee, thigh raise, arm
abduction, or none for holds) — the pipeline must not assume hip/knee/ankle.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CustomCheckSpec:
    """One compiled custom check (physio-authored primitive)."""

    check_key: str
    check_id: int
    label: str
    primitive: str
    severity: str
    view: str
    evaluate_when: str
    joints: dict[str, Any]
    compare: dict[str, Any]
    gate: dict[str, Any] | None = None
    sort_order: int = 0


@dataclass(frozen=True)
class ExerciseDefinition:
    """Configuration for one supported exercise."""

    name: str
    display_name: str
    # "reps" = repeating movement (squat, lunge); "hold" = sustained position (plank)
    exercise_type: str = "reps"
    # Which 1D signal drives rep segmentation (joint-agnostic):
    #   knee_flexion | thigh_raise | arm_abduction | arm_extension |
    #   elbow_flexion | arm_elevation_cycle | scapular_w | none
    rep_signal: str = "knee_flexion"
    side_checks: list[str] = field(default_factory=list)
    front_checks: list[str] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    # --- Custom exercise adapter fields (built-ins leave defaults) ---
    is_custom: bool = False
    custom_exercise_id: int | None = None
    custom_checks: tuple[CustomCheckSpec, ...] = ()
    # "builtin" | "physio_set"
    threshold_provenance: str = "builtin"
    # For customs: left | right | auto_more_flexed
    tracked_side: str = "right"
    # For customs: side | front. Built-ins use SIDE_ONLY/FRONT_ONLY sets instead.
    required_view: str | None = None
    filming_hint: str | None = None


@dataclass(frozen=True)
class TrendMetricSpec:
    """
    Headline trend metric for progress charts.

    ``strategy`` selects the extractor in trend_metrics.py. ``direction`` is the
    clinical "improving" direction for copy/tooltips — not Chart.js axis inversion.
    """

    label: str
    unit: str
    direction: str  # "higher" | "lower"
    strategy: str
    description: str
    reference_value: float | None = None
    reference_label: str | None = None


# Landmark families used across exercises (documentation / future config).
# Lower-body checks use hip/knee/ankle; upper-body uses shoulder/elbow/wrist.
LOWER_BODY_LANDMARKS = ("hip", "knee", "ankle", "shoulder", "opposite_hip")
UPPER_BODY_LANDMARKS = ("shoulder", "elbow", "wrist", "hip", "opposite_shoulder")
STANDARD_LANDMARKS = LOWER_BODY_LANDMARKS  # legacy alias


SQUAT = ExerciseDefinition(
    name="squat",
    display_name="Squat",
    exercise_type="reps",
    rep_signal="knee_flexion",
    # Stance width is measured on front view as an informational metric only
    # (not a pass/fail check) — see feet_width_* thresholds below.
    side_checks=["depth", "back_lean"],
    front_checks=["knee_valgus"],
    thresholds={
        "depth_angle_threshold": 110,
        # Torso lean vs vertical (0° = upright, larger = more forward lean).
        # PLACEHOLDER — set from sample videos after replacing shoulder-hip-knee.
        "back_lean_threshold": 45,
        # Soft reference band for stance width (ankle–ankle / hip–hip).
        # Informational only — not a scored form error. Widened beyond EC3D
        # correct median (~1.72) because anatomy/mobility/goals vary.
        "feet_width_typical_min": 1.5,
        "feet_width_typical_max": 2.8,
        # Lateral knee vs hip–ankle line / hip width (front view).
        # Geometric idea matches EC3D knees-inward; 0.06 kept — scales differ (2D px vs 3D).
        "valgus_threshold_px_ratio": 0.06,
    },
)

# Lunge architecture:
#   1) Shared form checks (depth, knee-over-toe, lean, valgus) — primary clinical output.
#      Base depth/KOT calibrated from EC3D (ml/calibrate_lunge_thresholds.py).
#   2) Variant type (forward / reverse / walking) — parallel metadata from trajectory
#      heuristics; does not gate whether form runs.
#   3) Optional mild overlays when variant is known with high confidence (e.g. reverse
#      depth max). Same checks, slightly different numbers — not a second pipeline.
LUNGE = ExerciseDefinition(
    name="lunge",
    display_name="Lunge",
    exercise_type="reps",
    rep_signal="knee_flexion",
    side_checks=["knee_depth_range", "knee_over_toe", "torso_lean"],
    front_checks=["knee_valgus"],
    thresholds={
        # Shared depth band at bottom. Max from EC3D forward-style data (p90≈86°);
        # min set to 45° to allow deeper reps (EC3D correct p05 was ≈67°).
        "knee_depth_min": 45,
        "knee_depth_max": 87,
        # Mild reverse overlay when variant=reverse_lunge with high confidence.
        # PLACEHOLDER from live reverse #9 (one good rep at 89°). Re-calibrate when
        # more reverse ground truth exists — do not merge into the shared max.
        "knee_depth_max_reverse": 92,
        # Knee past ankle / shank. EC3D correct p90 ≈0.40 (along-foot 3D proxy).
        "knee_over_toe_ratio": 0.40,
        # Torso lean vs vertical (0° = upright, larger = more lean). PLACEHOLDER.
        "torso_lean_threshold": 55,
        "valgus_threshold_px_ratio": 0.06,
    },
)

# Plank: sustained hold (no rep segmentation). Form = sagittal spine alignment —
# signed hip deviation from the shoulder–ankle line (see pose_analysis).
# EC3D filmed with 4 cameras, but arched/hunch mistakes are sagittal; live
# analysis uses side view only (ml/calibrate_plank_thresholds.py).
PLANK = ExerciseDefinition(
    name="plank",
    display_name="Plank",
    exercise_type="hold",
    rep_signal="none",
    side_checks=["spine_alignment"],
    front_checks=[],
    thresholds={
        # Signed hip deviation / torso length (clinical convention):
        #   − = hip toward floor of the shoulder–ankle line → sag / arched_back
        #   + = hip toward ceiling → pike / hunch_back
        #   ~0 = on the line (correct)
        #
        # arched_max: EC3D-informed (± widen); little headroom before arched median.
        # hunch_min: JUDGMENT override (n=1 expert-good live clip), NOT EC3D-derived.
        #   Trainer-confirmed good form measured median ≈ +0.079 under portrait /
        #   elevated / 3⁄4 framing (MediaPipe surface landmarks + view bias).
        #   Boundary set to +0.095 so that clip clears with ~0.016 margin.
        #   TENSION: +0.079 already ≈ EC3D hunch_back p25 (+0.082); +0.095 sits
        #   past that soft edge but still below EC3D hunch median (+0.133).
        #   Means live “correct” under phone framing overlaps EC3D’s mild-hunch
        #   region — revisit when more well-filmed + bad-form planks exist.
        "spine_dev_arched_max": -0.050,
        "spine_dev_hunch_min": 0.095,
    },
)

# Sit-to-stand (UI-PRMD m05): side-view torso lean only.
# Calibrated from Kinect absolute poses (ml/calibrate_uiprmd_sts_aslr.py).
# Labels are binary "arbitrarily suboptimal" — no typed errors, no video QA.
# max_torso_lean separated well (Cohen's d ≈ −1.25); knee ROM / jerkiness did not.
SIT_TO_STAND = ExerciseDefinition(
    name="sit_to_stand",
    display_name="Sit to Stand",
    exercise_type="reps",
    rep_signal="knee_flexion",
    side_checks=["torso_lean"],
    front_checks=[],
    thresholds={
        # Flag when lean from vertical exceeds threshold (deg).
        # UI-PRMD: correct median≈7.6°, incorrect≈13.9°; 11° keeps ~97% correct
        # and catches ~68% incorrect. MODERATE confidence — binary labels +
        # Kinect→MediaPipe scale shift likely; re-check with live good/bad film.
        "torso_lean_threshold": 11,
    },
)

# Standing active straight leg raise (UI-PRMD m06): registered for filming /
# rep tracking, but NO production form checks yet.
# Peak hip flexion |d|≈0.4 with heavy overlap; trunk compensation features
# essentially flat (|d|<0.2). Forcing a check would be noise.
STANDING_ASLR = ExerciseDefinition(
    name="standing_aslr",
    display_name="Standing ASLR",
    exercise_type="reps",
    rep_signal="thigh_raise",
    side_checks=[],
    front_checks=[],
    thresholds={},
)

# Standing shoulder abduction (UI-PRMD m07): front-view peak arm raise only.
# Calibrated in ml/calibrate_uiprmd_shoulder_abd.py. Peak abduction vs torso
# axis separated strongly (d≈+1.9). Elbow bend and shoulder-hike did NOT
# separate in the expected clinical direction under binary labels — omitted.
STANDING_SHOULDER_ABDUCTION = ExerciseDefinition(
    name="standing_shoulder_abduction",
    display_name="Standing Shoulder Abduction",
    exercise_type="reps",
    rep_signal="arm_abduction",
    side_checks=[],
    front_checks=["arm_abduction_rom"],
    thresholds={
        # Peak upper-arm angle vs torso-down axis (0°=hanging, ~90°=horizontal).
        # UI-PRMD correct p05≈147°; incorrect median≈129°. Flag peak < 147°.
        # Keeps ~95% correct, catches ~83% incorrect. MODERATE–HIGH confidence
        # for ROM; still binary labels / no video QA — re-check with live film.
        "arm_abduction_min_peak": 147,
    },
)

# Side lunge (UI-PRMD m04): FRONT view — mediolateral geometry.
# Torso-lean-from-vertical was removed: on a front camera it conflates normal
# lateral trunk tilt with sagittal "forward lean" (see live film diagnosis).
# Depth: UI-PRMD knee_min separates weakly (d≈−0.30; correct median≈90°).
# Band below is PLACEHOLDER informed by that distribution + live good-form
# film (~95°) — re-validate with more patient footage.
# Lateral step: informational only (UI-PRMD |d|<0.25).
SIDE_LUNGE = ExerciseDefinition(
    name="side_lunge",
    display_name="Side Lunge",
    exercise_type="reps",
    rep_signal="knee_flexion",
    side_checks=[],
    front_checks=["knee_depth_range", "knee_valgus"],
    thresholds={
        # PLACEHOLDER — UI-PRMD correct knee_min median≈90°, wide spread;
        # live good-form sample bottom≈95°. Needs patient-film validation.
        "knee_depth_min": 75,
        "knee_depth_max": 120,
        "valgus_threshold_px_ratio": 0.06,
        # Informational lateral step (ankle–mid-hip / person height). UI-PRMD
        # used torso length (p10–p90 ≈ 0.47–1.28); live MediaPipe uses full
        # shoulder–ankle height so ratios run ~half that. Band below is a
        # PLACEHOLDER for live scale — not pass/fail.
        "lateral_step_typical_min": 0.20,
        "lateral_step_typical_max": 0.65,
    },
)

# Standing shoulder extension (UI-PRMD m08): SIDE view — sagittal arm path.
# Calibrated in ml/calibrate_uiprmd_shoulder_ext.py. Omnidirectional arm-vs-torso
# angle is weak (|d|≈0.26); sagittal-behind angle better (|d|≈0.46) but still
# noisy. Default is a soft floor; physio/patient targets are preferred.
STANDING_SHOULDER_EXTENSION = ExerciseDefinition(
    name="standing_shoulder_extension",
    display_name="Standing Shoulder Extension",
    exercise_type="reps",
    rep_signal="arm_extension",
    side_checks=["arm_extension_rom"],
    front_checks=[],
    thresholds={
        # Peak extension: upper arm behind torso, angle from torso-down (deg).
        # UI-PRMD sagittal p10≈21°. Keeps ~90% correct, catches only ~47%
        # incorrect. LOW confidence — use configurable target when possible.
        "arm_extension_min_peak": 21,
    },
)

# Push-up (incline / table-supported): SIDE view only.
# Calibrated from REHAB24-6 Ex3 mocap 2D joints (datasets/rehab24-6/EX3_PUSHUPS_ANALYSIS.md).
# Camera: dataset filmed facing the vertical cam → informative plane is profile
# (cam17). Front projection reverses elbow depth — not offered.
# Body-line abs deviation separated strongly (AUC≈0.94) — PRIMARY.
# Elbow depth moderate (AUC≈0.70–0.71) and flips within some subjects —
# SECONDARY pass/fail only after validity gate (visibility + anatomical floor).
PUSH_UP = ExerciseDefinition(
    name="push_up",
    display_name="Push-up",
    exercise_type="reps",
    rep_signal="elbow_flexion",
    side_checks=["body_line", "elbow_depth"],
    front_checks=[],
    thresholds={
        # Abs hip deviation from mid-shoulder→mid-ankle line / torso length.
        # Same signed geometry as plank (pose_analysis.signed_spine_deviation);
        # threshold is ABS magnitude, NOT plank's asymmetric arched/hunch band.
        #
        # REHAB24-6 mocap (Ex3, side): correct median≈0.10, incorrect≈0.28;
        # Youden ≈0.16 → ~91% sens / ~84% spec on GT skeletons.
        # PLACEHOLDER pending MediaPipe retune on phone footage (landmark
        # surface + incline framing will shift the scale).
        "body_line_abs_max": 0.16,
        # Elbow angle at rep bottom (shoulder–elbow–wrist), deg. Fail when
        # deeper-than / at-or-under is NOT met: angle > ceil. REHAB24-6 correct
        # IQR≈68–83°; ~91° Youden cut. MODERATE confidence (AUC≈0.70; flips
        # within some subjects) — PLACEHOLDER pending more phone film.
        # Validity gate (see pose_analysis): skip sample if angle < anatomical
        # floor or landmark visibility below min (MediaPipe collapse / rear drift).
        "elbow_depth_ref_max": 91,
        "elbow_anatomical_floor_deg": 25,
        "elbow_min_visibility": 0.5,
    },
)

# Arm VW: FRONT view only (true front — not half-profile).
# Calibrated from REHAB24-6 Ex2 (datasets/rehab24-6/EX2_ARM_VW_ANALYSIS.md).
# Cycle = peak-to-peak mean bilateral arm elevation (V-like peaks). W is NOT
# the elevation minimum — hang/rest between reps is lower than true W. W is
# selected as max bilateral elbow flexion inside a mid-elevation band.
# Peak V elevation is metrics-only (AUC≈0.59). Fluency/jerk omitted.
ARM_VW = ExerciseDefinition(
    name="arm_vw",
    display_name="Shoulder Y-W Raise",
    exercise_type="reps",
    rep_signal="arm_elevation_cycle",
    side_checks=[],
    front_checks=["elbow_asymmetry_w", "wrist_height_w"],
    thresholds={
        # |left−right| elbow angle (shoulder–elbow–wrist) at W, deg.
        # REHAB24-6 front/c17 Youden on elb_asym_at_w: thr=6.027965
        # (sens≈0.77, spec≈0.67, AUC≈0.78). PLACEHOLDER pending MediaPipe phone film.
        "elbow_asym_max_deg": 6.03,
        # Mean bilateral wrist height above hip / torso length at W.
        # REHAB24-6 front/c17 Youden on wrist_h_at_w: thr=0.893126
        # (sens≈0.96, spec≈0.48, AUC≈0.77). PLACEHOLDER pending phone film.
        "wrist_height_min": 0.893,
        # Mid-elevation band for W selection (reject hang and Y/overhead).
        # Floor: REHAB24-6 front/c17 correct elev_at_W (elbow-min) ≈40–52°
        # (sample series 51.7°); 35° leaves margin above hang (~0–20°).
        "w_elevation_min": 35.0,
        # Ceiling: reasoned mid-band upper — above typical T (~90°) / phone W
        # (~74–76°), below Y (~125–141°). Not from a Youden cut; retune if needed.
        "w_elevation_max": 105.0,
    },
)

# Scapular W Raise: FRONT only. Pure repeated W (goalpost) — not V↔W.
# Reps = bilateral elbow-flexion troughs; evaluation frame = max flexion inside
# the same mid-elevation band as arm_vw (reject hang). Checks reuse arm_vw's
# REHAB24-6 Youden thresholds at W.
SCAPULAR_W = ExerciseDefinition(
    name="scapular_w",
    display_name="Scapular W Raise",
    exercise_type="reps",
    rep_signal="scapular_w",
    side_checks=[],
    front_checks=["elbow_asymmetry_w", "wrist_height_w"],
    thresholds={
        # Same W-phase thresholds as ARM_VW (REHAB24-6 front/c17 Youden).
        "elbow_asym_max_deg": 6.03,
        "wrist_height_min": 0.893,
        "w_elevation_min": 35.0,
        "w_elevation_max": 105.0,
    },
)

# Per-exercise trend metric choices (judgment calls documented in trend_metrics.py).
TREND_METRICS: dict[str, TrendMetricSpec] = {
    "squat": TrendMetricSpec(
        label="% reps at depth",
        unit="%",
        direction="higher",
        strategy="pct_reps_at_depth",
        description=(
            "Share of detected reps whose bottom knee angle meets the depth threshold "
            "(not raw min angle — deeper isn't always better)."
        ),
        reference_value=100.0,
        reference_label="All reps at depth",
    ),
    "lunge": TrendMetricSpec(
        label="% reps in depth range",
        unit="%",
        direction="higher",
        strategy="pct_reps_in_depth_range",
        description="Share of reps whose knee depth falls in the calibrated target band.",
        reference_value=100.0,
        reference_label="All reps in range",
    ),
    "side_lunge": TrendMetricSpec(
        label="% reps in depth range",
        unit="%",
        direction="higher",
        strategy="pct_reps_in_depth_range",
        description=(
            "Share of side-lunge reps whose working-knee depth falls in the "
            "target band (PLACEHOLDER thresholds — validate on live film)."
        ),
        reference_value=100.0,
        reference_label="All reps in range",
    ),
    "plank": TrendMetricSpec(
        label="% time in correct position",
        unit="%",
        direction="higher",
        strategy="pct_hold_correct",
        description="Percentage of hold frames with spine alignment inside the correct band.",
        reference_value=80.0,
        reference_label="Strong hold (80%)",
    ),
    "sit_to_stand": TrendMetricSpec(
        label="Max torso lean",
        unit="°",
        direction="lower",
        strategy="max_torso_lean",
        description="Peak forward lean during the transfer — lower is more controlled.",
        reference_value=float(SIT_TO_STAND.thresholds["torso_lean_threshold"]),
        reference_label="Lean threshold",
    ),
    "standing_aslr": TrendMetricSpec(
        label="Peak leg raise",
        unit="°",
        direction="higher",
        strategy="peak_thigh_raise",
        description=(
            "Highest detected thigh raise in the clip — ROM activity proxy until "
            "live form checks are calibrated."
        ),
    ),
    "standing_shoulder_abduction": TrendMetricSpec(
        label="% of target reached",
        unit="%",
        direction="higher",
        strategy="pct_of_abduction_target",
        description="Peak abduction as a percentage of the applied target angle.",
        reference_value=100.0,
        reference_label="Target",
    ),
    "standing_shoulder_extension": TrendMetricSpec(
        label="% of target reached",
        unit="%",
        direction="higher",
        strategy="pct_of_extension_target",
        description="Peak extension as a percentage of the applied target angle.",
        reference_value=100.0,
        reference_label="Target",
    ),
    "push_up": TrendMetricSpec(
        label="% reps with straight body line",
        unit="%",
        direction="higher",
        strategy="pct_reps_body_line_ok",
        description=(
            "Share of push-up reps whose body-line abs deviation at the bottom "
            "stays under the REHAB24-6–informed placeholder threshold."
        ),
        reference_value=100.0,
        reference_label="All reps straight",
    ),
    "arm_vw": TrendMetricSpec(
        label="% reps with even elbows at W",
        unit="%",
        direction="higher",
        strategy="pct_reps_elbow_asym_ok",
        description=(
            "Share of Shoulder Y-W Raise cycles whose W-phase elbow asymmetry stays under "
            "the REHAB24-6–informed placeholder (primary check)."
        ),
        reference_value=100.0,
        reference_label="All reps even at W",
    ),
    "scapular_w": TrendMetricSpec(
        label="% reps with even elbows at W",
        unit="%",
        direction="higher",
        strategy="pct_reps_elbow_asym_ok",
        description=(
            "Share of Scapular W Raise reps whose W-phase elbow asymmetry stays under "
            "the REHAB24-6–informed placeholder (primary check)."
        ),
        reference_value=100.0,
        reference_label="All reps even at W",
    ),
}


def trend_metric_for(exercise: ExerciseDefinition | str) -> TrendMetricSpec | None:
    name = exercise if isinstance(exercise, str) else exercise.name
    return TREND_METRICS.get(name.strip().lower())


EXERCISES: dict[str, ExerciseDefinition] = {
    "squat": SQUAT,
    "lunge": LUNGE,
    "plank": PLANK,
    "sit_to_stand": SIT_TO_STAND,
    "standing_aslr": STANDING_ASLR,
    "standing_shoulder_abduction": STANDING_SHOULDER_ABDUCTION,
    "side_lunge": SIDE_LUNGE,
    "standing_shoulder_extension": STANDING_SHOULDER_EXTENSION,
    "push_up": PUSH_UP,
    "arm_vw": ARM_VW,
    "scapular_w": SCAPULAR_W,
}

SUPPORTED_EXERCISE_NAMES = list(EXERCISES.keys())

# Built-ins hidden from new assign / freeform-submit dropdowns (like archiving a
# custom). Definitions stay in EXERCISES so get_exercise / history / re-analysis
# keep working for past submissions and any leftover assignments.
ARCHIVED_BUILTIN_EXERCISES = frozenset({
    "arm_vw",  # replaced for new work by scapular_w; V↔W logic retained for history
})

SELECTABLE_EXERCISE_NAMES = [
    name for name in SUPPORTED_EXERCISE_NAMES if name not in ARCHIVED_BUILTIN_EXERCISES
]

# View policy: which camera angle is required / exclusively used for form.
SIDE_ONLY_EXERCISES = frozenset({
    "plank",
    "sit_to_stand",
    "standing_aslr",
    "standing_shoulder_extension",
    "push_up",
})
FRONT_ONLY_EXERCISES = frozenset({
    "standing_shoulder_abduction",
    "side_lunge",
    "arm_vw",
    "scapular_w",
})

# Exercises that support a configurable peak-angle target (assignment / submit).
# Maps exercise name → threshold key written into analyze_exercise overrides.
TARGET_ANGLE_EXERCISES: dict[str, dict] = {
    "standing_shoulder_abduction": {
        "threshold_key": "arm_abduction_min_peak",
        "form_label": "Target peak abduction angle (degrees)",
        "form_hint": (
            "Optional. Minimum peak arm raise for a pass. "
            "Leave blank to use the default (147°)."
        ),
        "metric_keys": ("arm_abduction_target_angle", "arm_abduction_min_peak"),
        "summary_noun": "abduction",
    },
    "standing_shoulder_extension": {
        "threshold_key": "arm_extension_min_peak",
        "form_label": "Target peak extension angle (degrees)",
        "form_hint": (
            "Optional. Minimum peak arm extension (behind the body) for a pass. "
            "Leave blank to use the default (21°). Low-confidence UI-PRMD default — "
            "prefer a physio-set target when possible."
        ),
        "metric_keys": ("arm_extension_target_angle", "arm_extension_min_peak"),
        "summary_noun": "extension",
    },
}


def display_name_for(name: str) -> str:
    """Human-readable exercise label for UI dropdowns."""
    key = name.strip().lower()
    if key in EXERCISES:
        return EXERCISES[key].display_name
    if key.startswith("custom_"):
        try:
            return get_exercise(key).display_name
        except ValueError:
            return name.replace("_", " ").title()
    return name.replace("_", " ").title()


def supports_target_angle(exercise: ExerciseDefinition | str) -> bool:
    name = exercise if isinstance(exercise, str) else exercise.name
    return name.strip().lower() in TARGET_ANGLE_EXERCISES


def target_angle_meta(exercise: ExerciseDefinition | str) -> dict | None:
    name = exercise if isinstance(exercise, str) else exercise.name
    return TARGET_ANGLE_EXERCISES.get(name.strip().lower())


def default_target_angle(exercise: ExerciseDefinition | str) -> float:
    meta = target_angle_meta(exercise)
    if meta is None:
        raise ValueError(f"{exercise!r} does not support a target angle")
    name = exercise if isinstance(exercise, str) else exercise.name
    return float(EXERCISES[name.strip().lower()].thresholds[meta["threshold_key"]])


def required_view_for(exercise: ExerciseDefinition | str) -> str | None:
    """
    Return 'side', 'front', or None (either/both OK).

    None means dual-view exercises like squat/lunge.
    """
    if isinstance(exercise, str):
        try:
            exercise = get_exercise(exercise)
        except ValueError:
            name = exercise.strip().lower()
            if name in SIDE_ONLY_EXERCISES:
                return "side"
            if name in FRONT_ONLY_EXERCISES:
                return "front"
            return None
    if exercise.is_custom and exercise.required_view in ("side", "front"):
        return exercise.required_view
    name = exercise.name
    if name in SIDE_ONLY_EXERCISES:
        return "side"
    if name in FRONT_ONLY_EXERCISES:
        return "front"
    return None


def upload_hints_for(exercise: ExerciseDefinition | str) -> dict[str, str]:
    """
    Human-readable upload labels for the submit form.

    Driven by required_view_for() so single-view exercises never show
    squat/lunge copy on the unused camera angle.
    """
    if isinstance(exercise, str):
        try:
            exercise_def = get_exercise(exercise)
            name = exercise_def.name
        except ValueError:
            exercise_def = None
            name = exercise.strip().lower()
    else:
        exercise_def = exercise
        name = exercise.name
    req = required_view_for(exercise_def if exercise_def is not None else name)

    if exercise_def is not None and exercise_def.is_custom:
        tip = exercise_def.filming_hint or "Follow your physiotherapist's filming instructions."
        if req == "side":
            return {
                "side": f"Required — {tip}",
                "front": "Not used for this exercise — side view only",
                "intro": (
                    f"{exercise_def.display_name} uses side view only. "
                    "Targets are physio-set (not AI-calibrated)."
                ),
            }
        if req == "front":
            return {
                "side": "Not used for this exercise — front view only",
                "front": f"Required — {tip}",
                "intro": (
                    f"{exercise_def.display_name} uses front view only. "
                    "Targets are physio-set (not AI-calibrated)."
                ),
            }

    if req == "side":
        side = "Required — landscape, hip-height, true side-on if possible"
        front = "Not used for this exercise — side view only"
        if name == "plank":
            side = "Required — landscape, hip-height, true side-on (spine alignment)"
        elif name == "sit_to_stand":
            side = "Required — landscape, hip-height, true side-on (torso lean)"
        elif name == "standing_aslr":
            side = "Required — landscape, hip-height, true side-on (leg raise)"
        elif name == "standing_shoulder_extension":
            side = (
                "Required — landscape, chest-height, true side-on "
                "(extension range of motion)"
            )
        elif name == "push_up":
            side = (
                "Required — landscape, hip-to-chest height, true side-on "
                "beside the table/incline throughout the set "
                "(body line + elbow bend; avoid drifting rear-facing)"
            )
        return {"side": side, "front": front, "intro": _intro_for(name, req)}

    if req == "front":
        front = "Required — front view"
        if name == "standing_shoulder_abduction":
            front = (
                "Required — landscape, chest-height, true front-on "
                "(abduction range of motion)"
            )
        elif name == "side_lunge":
            front = (
                "Required — landscape, hip-height, true front-on "
                "(working-knee depth, step width, knee alignment)"
            )
        elif name == "arm_vw":
            front = (
                "Required — landscape, chest-height, TRUE front-on "
                "(not angled / half-profile). Both arms and torso in frame "
                "through each V↔W cycle"
            )
        elif name == "scapular_w":
            front = (
                "Required — landscape, chest-height, TRUE front-on "
                "(not angled / half-profile). Both arms and torso in frame "
                "through each W raise"
            )
        return {
            "side": "Not used for this exercise — front view only",
            "front": front,
            "intro": _intro_for(name, req),
        }

    # Dual-view (squat / forward lunge)
    return {
        "side": "Recommended for depth and back lean accuracy",
        "front": "Recommended for knee valgus accuracy",
        "intro": "Upload at least one video — side view, front view, or both.",
    }


def _intro_for(name: str, req: str | None) -> str:
    if name == "plank":
        return (
            "Plank needs a side-view video (spine alignment is sagittal). "
            "Front view is not used."
        )
    if name == "sit_to_stand":
        return "Sit to stand needs a side-view video (torso lean). Front view is not used."
    if name == "standing_aslr":
        return (
            "Standing ASLR needs a side-view video. "
            "Form checks pending live calibration."
        )
    if name == "standing_shoulder_abduction":
        return (
            "Standing shoulder abduction needs a front-view video "
            "(arm raise is coronal). Side view is not used."
        )
    if name == "standing_shoulder_extension":
        return (
            "Standing shoulder extension needs a side-view video "
            "(arm moving behind the body is sagittal). Front view is not used."
        )
    if name == "push_up":
        return (
            "Push-ups need a side-view video filmed beside the table or incline "
            "(body-line and elbow depth are sagittal). Stay profile throughout — "
            "drifting rear-facing degrades elbow tracking. Front view is not used."
        )
    if name == "side_lunge":
        return (
            "Side lunge needs a front-view video (working-knee depth and "
            "alignment are frontal-plane). Side view is not used."
        )
    if name == "arm_vw":
        return (
            "Shoulder Y-W Raise needs a true front-on video (both arms in the coronal "
            "plane). Half-profile / angled shots are not reliable. Side view "
            "is not used."
        )
    if name == "scapular_w":
        return (
            "Scapular W Raise needs a true front-on video (both arms in the coronal "
            "plane). Half-profile / angled shots are not reliable. Side view "
            "is not used."
        )
    return "Upload at least one video — side view, front view, or both."


# Human-readable labels for on-video overlays and summaries
CHECK_LABELS = {
    "depth": "INSUFFICIENT DEPTH",
    "back_lean": "EXCESSIVE FORWARD LEAN",
    "torso_lean": "EXCESSIVE FORWARD LEAN",
    "knee_valgus": "KNEE VALGUS",
    "knee_over_toe": "KNEE OVER TOE",
    "knee_depth_range": "IMPROPER KNEE DEPTH",
    "spine_alignment": "SPINE MISALIGNMENT",
    "arched_back": "ARCHED BACK (SAG)",
    "hunch_back": "HUNCH BACK (PIKE)",
    "body_line": "BODY LINE BREAK",
    "body_line_break": "BODY LINE BREAK",
    "arm_abduction_rom": "INSUFFICIENT ARM RAISE",
    "arm_extension_rom": "INSUFFICIENT ARM EXTENSION",
    # Elbow depth is scored at rep bottoms only (not every-frame overlay) —
    # lockout frames would otherwise look "shallow" constantly.
    "elbow_depth": "SHALLOW ELBOW DEPTH",
    "insufficient_elbow_depth": "SHALLOW ELBOW DEPTH",
    "elbow_asymmetry_w": "UNEVEN ELBOWS (W)",
    "elbow_asymmetry_w_break": "UNEVEN ELBOWS (W)",
    "wrist_height_w": "HANDS TOO LOW (W)",
    "wrist_height_w_break": "HANDS TOO LOW (W)",
}

SUMMARY_LABELS = {
    "insufficient_depth": ("Depth", "reached full depth", "insufficient"),
    "excessive_knee_flexion": ("Knee depth", "within target range", "too deep (below range)"),
    "improper_knee_depth": ("Knee depth", "within target range", "outside target range"),
    "excessive_forward_lean": ("Forward lean", "normal", "excessive"),
    "excessive_torso_lean": ("Torso lean", "normal", "excessive"),
    "knee_over_toe": ("Knee tracking", "over ankle", "past toes"),
    "knee_valgus": ("Knee valgus", "not detected", "detected"),
    "arched_back": ("Spine", "aligned", "arched back (hips sagging)"),
    "hunch_back": ("Spine", "aligned", "hunch back (hips piked)"),
    "body_line_break": ("Body line", "straight", "sagging or piking"),
    "insufficient_arm_abduction": ("Arm raise", "full abduction", "insufficient"),
    "insufficient_arm_extension": ("Arm extension", "full extension", "insufficient"),
    "insufficient_elbow_depth": ("Elbow depth", "deep enough", "too shallow"),
    "elbow_asymmetry_w_break": ("Elbow evenness at W", "even", "uneven"),
    "wrist_height_w_break": ("Hand height at W", "hands up", "hands too low"),
    "reached_full_depth": None,  # metric only for squat
}

# Soft reference band for stance-width informational metric (not a pass/fail flag)
FEET_WIDTH_TYPICAL_MIN = 1.5
FEET_WIDTH_TYPICAL_MAX = 2.8

# Flag keys that must never count toward "issues flagged" (legacy + safety)
INFORMATIONAL_FLAG_KEYS = frozenset({"feet_too_wide"})

# Configurable peak-angle targets (degrees) — shared bounds for abd / extension
TARGET_ANGLE_MIN = 0.0
TARGET_ANGLE_MAX = 180.0
# Back-compat aliases
ARM_ABDUCTION_TARGET_MIN = TARGET_ANGLE_MIN
ARM_ABDUCTION_TARGET_MAX = TARGET_ANGLE_MAX
ARM_ABDUCTION_DEFAULT_PEAK = float(
    STANDING_SHOULDER_ABDUCTION.thresholds["arm_abduction_min_peak"]
)
THRESHOLD_SOURCE_LABELS = {
    "physio_assigned": "set by physio",
    "patient_set": "set by patient",
    "default": "default",
}


def parse_target_angle(raw) -> float | None:
    """
    Parse an optional peak-angle target from form input.

    Returns None for blank input. Raises ValueError if non-numeric or outside 0–180°.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("Target peak angle must be a number.") from exc
    if not (TARGET_ANGLE_MIN <= value <= TARGET_ANGLE_MAX):
        raise ValueError(
            f"Target peak angle must be between "
            f"{TARGET_ANGLE_MIN:.0f}° and {TARGET_ANGLE_MAX:.0f}°."
        )
    return value


def resolve_target_angle(
    exercise: ExerciseDefinition | str,
    *,
    assignment_target: float | None = None,
    patient_target: float | None = None,
) -> tuple[float, str]:
    """
    Priority: physio assignment target → patient submit target → exercise default.

    Returns (threshold_degrees, threshold_source).
    """
    if assignment_target is not None:
        return float(assignment_target), "physio_assigned"
    if patient_target is not None:
        return float(patient_target), "patient_set"
    return default_target_angle(exercise), "default"


def resolve_arm_abduction_threshold(
    *,
    assignment_target: float | None = None,
    patient_target: float | None = None,
) -> tuple[float, str]:
    """Back-compat wrapper — prefer resolve_target_angle()."""
    return resolve_target_angle(
        "standing_shoulder_abduction",
        assignment_target=assignment_target,
        patient_target=patient_target,
    )


def threshold_overrides_for_target(
    exercise: ExerciseDefinition | str,
    target: float,
) -> dict[str, float]:
    """Build analyze_exercise threshold_overrides for a resolved target angle."""
    meta = target_angle_meta(exercise)
    if meta is None:
        raise ValueError(f"{exercise!r} does not support a target angle")
    return {meta["threshold_key"]: float(target)}


def threshold_source_label(source: str | None) -> str:
    if not source:
        return "unknown"
    return THRESHOLD_SOURCE_LABELS.get(source, source)



def get_exercise(name: str) -> ExerciseDefinition:
    """
    Single lookup for built-in and custom exercises.

    Built-ins come from EXERCISES. Customs use custom_{id} and compile from DB
    (requires Flask app context).
    """
    key = name.strip().lower()
    if key in EXERCISES:
        return EXERCISES[key]
    if key.startswith("custom_"):
        from custom_exercise_compile import load_custom_exercise

        return load_custom_exercise(key)
    raise ValueError(
        f"Unsupported exercise {name!r}. Supported: {', '.join(SUPPORTED_EXERCISE_NAMES)}"
        " (or custom_{id} for physio-authored exercises)"
    )


def is_known_exercise(name: str) -> bool:
    """True when get_exercise would succeed (built-in or loadable custom)."""
    try:
        get_exercise(name)
        return True
    except ValueError:
        return False


def is_hold_exercise(exercise: ExerciseDefinition | str) -> bool:
    if isinstance(exercise, str):
        exercise = get_exercise(exercise)
    return exercise.exercise_type == "hold"


def checks_for_view(exercise: ExerciseDefinition, view: str) -> list[str]:
    if view == "side":
        return exercise.side_checks
    if view == "front":
        return exercise.front_checks
    raise ValueError(f"view must be 'side' or 'front', got {view!r}")


def resolve_lunge_depth_band(
    thresholds: dict,
    variant: str | None = None,
    variant_confidence: str | None = None,
) -> tuple[float, float, str]:
    """
    Shared form depth band, with an optional reverse overlay.

    Form always uses the EC3D-calibrated shared min/max. If the trajectory
    classifier reports reverse_lunge with high confidence, widen only the max
    via knee_depth_max_reverse. Returns (depth_min, depth_max, band_source).
    """
    depth_min = float(thresholds["knee_depth_min"])
    depth_max = float(thresholds["knee_depth_max"])
    source = "shared_ec3d"

    if (
        variant == "reverse_lunge"
        and variant_confidence == "high"
        and thresholds.get("knee_depth_max_reverse") is not None
    ):
        depth_max = float(thresholds["knee_depth_max_reverse"])
        source = "shared_ec3d+reverse_overlay"

    return depth_min, depth_max, source
