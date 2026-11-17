"""Lightweight SQLite schema patches for databases created before new columns/tables.

Flask's create_all() does not ALTER existing tables. Call ensure_schema() after
create_all() so upgrades pick up physio_id, target_angle, and scheduled programs.
"""

from __future__ import annotations

from sqlalchemy import inspect, text

from models import db


def ensure_schema() -> None:
    """Add missing columns/tables on the live SQLite (or other) engine."""
    engine = db.engine
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    if "users" in tables:
        user_cols = {c["name"] for c in inspector.get_columns("users")}
        if "physio_id" not in user_cols:
            with engine.begin() as conn:
                conn.execute(
                    text("ALTER TABLE users ADD COLUMN physio_id INTEGER REFERENCES users(id)")
                )

    # Submission columns must exist before any ORM query on ExerciseSubmission
    # (e.g. migrate_assignment_schedule_schema).
    if "exercise_submissions" in tables:
        sub_cols = {c["name"] for c in inspector.get_columns("exercise_submissions")}
        with engine.begin() as conn:
            if "pain_level" not in sub_cols:
                conn.execute(
                    text("ALTER TABLE exercise_submissions ADD COLUMN pain_level INTEGER")
                )
            if "difficulty_level" not in sub_cols:
                conn.execute(
                    text(
                        "ALTER TABLE exercise_submissions ADD COLUMN difficulty_level INTEGER"
                    )
                )
            if "pain_reviewed_at" not in sub_cols:
                conn.execute(
                    text(
                        "ALTER TABLE exercise_submissions ADD COLUMN pain_reviewed_at DATETIME"
                    )
                )

    if "exercise_assignments" in tables:
        assign_cols = {c["name"] for c in inspector.get_columns("exercise_assignments")}
        if "target_angle" not in assign_cols:
            with engine.begin() as conn:
                conn.execute(
                    text("ALTER TABLE exercise_assignments ADD COLUMN target_angle REAL")
                )

        from assignment_schedule import migrate_assignment_schedule_schema

        migrate_assignment_schedule_schema()

    if "messages" in tables:
        msg_cols = {c["name"] for c in inspector.get_columns("messages")}
        with engine.begin() as conn:
            if "reference_type" not in msg_cols:
                conn.execute(
                    text("ALTER TABLE messages ADD COLUMN reference_type VARCHAR(20)")
                )
            if "reference_id" not in msg_cols:
                conn.execute(text("ALTER TABLE messages ADD COLUMN reference_id INTEGER"))
            if "photo_path" not in msg_cols:
                conn.execute(
                    text("ALTER TABLE messages ADD COLUMN photo_path VARCHAR(512)")
                )

    # Custom exercise rule-builder tables (ORM create_all creates them on
    # fresh DBs; this path covers existing DBs that already ran create_all
    # before the models existed).
    _ensure_custom_exercise_tables(engine, tables)


def _ensure_custom_exercise_tables(engine, tables: set[str]) -> None:
    """Idempotently create custom_exercises / custom_checks if missing."""
    # Import models so metadata is registered even if unused elsewhere yet.
    from models import CustomCheck, CustomExercise  # noqa: F401

    missing = [
        name
        for name in ("custom_exercises", "custom_checks")
        if name not in tables
    ]
    if not missing:
        return
    # create_all is a no-op for tables that already exist.
    db.metadata.create_all(
        bind=engine,
        tables=[
            db.metadata.tables["custom_exercises"],
            db.metadata.tables["custom_checks"],
        ],
    )
