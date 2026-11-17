from datetime import date, datetime, timezone

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class User(UserMixin, db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)  # "patient" or "physio"
    name = db.Column(db.String(120), nullable=False)
    # Assigned physio for patients only; null for physios / unassigned patients
    physio_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    submissions = db.relationship(
        "ExerciseSubmission",
        backref="patient",
        lazy=True,
        foreign_keys="ExerciseSubmission.patient_id",
    )
    physio = db.relationship(
        "User",
        remote_side=[id],
        foreign_keys=[physio_id],
        backref=db.backref("patients", lazy=True),
    )

    def __repr__(self):
        return f"<User {self.email} ({self.role})>"


class ExerciseSubmission(db.Model):
    __tablename__ = "exercise_submissions"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    # Null = free/unscheduled submit; set when submitted against a program
    assignment_id = db.Column(
        db.Integer, db.ForeignKey("exercise_assignments.id"), nullable=True, index=True
    )
    exercise_name = db.Column(db.String(80), nullable=False)
    side_video_path = db.Column(db.String(512), nullable=True)
    front_video_path = db.Column(db.String(512), nullable=True)
    side_result_json = db.Column(db.JSON, nullable=True)
    front_result_json = db.Column(db.JSON, nullable=True)
    combined_result_json = db.Column(db.JSON, nullable=True)
    status = db.Column(db.String(20), nullable=False, default="pending")
    physio_notes = db.Column(db.Text, nullable=True)
    # Optional self-report scales (0–10). Null = not reported (distinct from 0).
    pain_level = db.Column(db.Integer, nullable=True)
    difficulty_level = db.Column(db.Integer, nullable=True)
    # Set when owning physio opens the review page for a high-pain submission
    pain_reviewed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    assignment = db.relationship(
        "ExerciseAssignment",
        back_populates="submissions",
        foreign_keys=[assignment_id],
    )
    flag_overrides = db.relationship(
        "FlagOverride",
        back_populates="submission",
        lazy=True,
        cascade="all, delete-orphan",
    )

    def __repr__(self):
        return f"<ExerciseSubmission {self.id} {self.exercise_name} ({self.status})>"


class FlagOverride(db.Model):
    """Physio dismissal of a specific AI flag on one submission."""

    __tablename__ = "flag_overrides"
    __table_args__ = (
        db.UniqueConstraint(
            "submission_id", "flag_key", name="uq_flag_override_submission_key"
        ),
    )

    id = db.Column(db.Integer, primary_key=True)
    submission_id = db.Column(
        db.Integer, db.ForeignKey("exercise_submissions.id"), nullable=False, index=True
    )
    flag_key = db.Column(db.String(80), nullable=False)
    physio_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    note = db.Column(db.Text, nullable=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    submission = db.relationship("ExerciseSubmission", back_populates="flag_overrides")
    physio = db.relationship("User", foreign_keys=[physio_id])

    def __repr__(self):
        return (
            f"<FlagOverride {self.id} sub={self.submission_id} "
            f"flag={self.flag_key}>"
        )


class ExerciseAssignment(db.Model):
    __tablename__ = "exercise_assignments"

    id = db.Column(db.Integer, primary_key=True)
    physio_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    patient_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    exercise_name = db.Column(db.String(80), nullable=False)
    instructions = db.Column(db.Text, nullable=True)
    # Optional physio-set peak angle for target-angle exercises
    target_angle = db.Column(db.Float, nullable=True)

    # Scheduled program fields
    frequency_per_week = db.Column(db.Integer, nullable=False, default=1)
    duration_weeks = db.Column(db.Integer, nullable=True)  # Null = open-ended
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=True)  # Null while open-ended and active
    # active | ended
    status = db.Column(db.String(20), nullable=False, default="active")
    ended_at = db.Column(db.DateTime, nullable=True)
    # duration_elapsed | physio_ended | legacy_completed
    ended_reason = db.Column(db.String(40), nullable=True)

    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    # Legacy column may still exist in SQLite; ORM no longer maps it.
    # Prefer assignment_id on ExerciseSubmission for the one-to-many link.

    physio = db.relationship(
        "User",
        foreign_keys=[physio_id],
        backref=db.backref("assignments_created", lazy=True),
    )
    patient = db.relationship(
        "User",
        foreign_keys=[patient_id],
        backref=db.backref("assignments", lazy=True),
    )
    submissions = db.relationship(
        "ExerciseSubmission",
        back_populates="assignment",
        foreign_keys="ExerciseSubmission.assignment_id",
        lazy=True,
        order_by="ExerciseSubmission.created_at",
    )

    @property
    def is_open_ended(self) -> bool:
        return self.duration_weeks is None and self.status == "active"

    def __repr__(self):
        return (
            f"<ExerciseAssignment {self.id} {self.exercise_name} "
            f"patient={self.patient_id} ({self.status})>"
        )


class CustomExercise(db.Model):
    """Physio-authored exercise definition (library asset, not per-patient)."""

    __tablename__ = "custom_exercises"
    __table_args__ = (
        db.Index("ix_custom_exercises_physio_status", "physio_id", "status"),
    )

    id = db.Column(db.Integer, primary_key=True)
    physio_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    display_name = db.Column(db.String(120), nullable=False)
    # reps | hold
    exercise_type = db.Column(db.String(20), nullable=False)
    # knee_flexion | thigh_raise | arm_abduction | arm_extension | none
    rep_signal = db.Column(db.String(40), nullable=False)
    # side | front (v1: single view)
    required_view = db.Column(db.String(20), nullable=False)
    # left | right | auto_more_flexed
    tracked_side = db.Column(db.String(20), nullable=False, default="right")
    filming_hint = db.Column(db.Text, nullable=True)
    # draft | ready | archived
    status = db.Column(db.String(20), nullable=False, default="draft")
    # Set only after a successful preview run; required before status=ready
    preview_passed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    physio = db.relationship("User", foreign_keys=[physio_id])
    checks = db.relationship(
        "CustomCheck",
        back_populates="exercise",
        lazy=True,
        cascade="all, delete-orphan",
        order_by="CustomCheck.sort_order",
    )

    @property
    def exercise_name(self) -> str:
        """Stable key used like built-in slugs on assignments/submissions."""
        return f"custom_{self.id}"

    def revert_to_draft(self) -> None:
        """Editing a ready exercise clears preview and returns it to draft."""
        self.status = "draft"
        self.preview_passed_at = None

    def __repr__(self):
        return (
            f"<CustomExercise {self.id} {self.display_name!r} "
            f"physio={self.physio_id} ({self.status})>"
        )


class CustomCheck(db.Model):
    """One form check on a CustomExercise (primitive + joints/compare JSON)."""

    __tablename__ = "custom_checks"

    id = db.Column(db.Integer, primary_key=True)
    custom_exercise_id = db.Column(
        db.Integer,
        db.ForeignKey("custom_exercises.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    label = db.Column(db.String(120), nullable=False)
    # joint_angle | axis_angle | line_deviation | distance_ratio
    primitive = db.Column(db.String(40), nullable=False)
    # pass_fail | informational
    severity = db.Column(db.String(20), nullable=False)
    # side | front (v1: must match parent required_view)
    view = db.Column(db.String(20), nullable=False)
    # every_frame | rep_bottom | rep_peak | hold_median
    evaluate_when = db.Column(db.String(40), nullable=False)
    # Primitive-specific landmark slots — validated in custom_exercise_schema
    joints = db.Column(db.JSON, nullable=False)
    # {op, threshold?} or {op: between, min, max}
    compare = db.Column(db.JSON, nullable=False)
    # Optional joint_angle gate; null = no gate
    gate = db.Column(db.JSON, nullable=True)
    sort_order = db.Column(db.Integer, nullable=False, default=0)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    exercise = db.relationship("CustomExercise", back_populates="checks")

    @property
    def check_key(self) -> str:
        """Stable flag/result key for overrides and display."""
        return f"custom_check_{self.id}"

    def __repr__(self):
        return (
            f"<CustomCheck {self.id} {self.label!r} "
            f"ex={self.custom_exercise_id} ({self.primitive})>"
        )


class Message(db.Model):
    """One message in the physio–patient conversation thread."""

    __tablename__ = "messages"

    id = db.Column(db.Integer, primary_key=True)
    physio_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    patient_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    sender_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    # Empty string allowed when the message is photo-only
    body = db.Column(db.Text, nullable=False, default="")
    # Optional deep-link into this thread's clinical context
    reference_type = db.Column(db.String(20), nullable=True)  # submission | assignment
    reference_id = db.Column(db.Integer, nullable=True)
    # Absolute or app-relative path to an attached image (not exercise video)
    photo_path = db.Column(db.String(512), nullable=True)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    read_at = db.Column(db.DateTime, nullable=True)

    physio = db.relationship("User", foreign_keys=[physio_id])
    patient = db.relationship("User", foreign_keys=[patient_id])
    sender = db.relationship("User", foreign_keys=[sender_id])

    def __repr__(self):
        return f"<Message {self.id} physio={self.physio_id} patient={self.patient_id}>"
