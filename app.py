import os

from flask import Flask, abort, render_template, send_file, url_for
from flask_login import LoginManager, current_user, login_required

from models import ExerciseSubmission, User, db
from routes.auth import auth_bp
from routes.messages import messages_bp
from routes.patient import patient_bp
from routes.physio import physio_bp
from schema_migrate import ensure_schema
from utils import require_submission_access

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-change-me-in-production")
    app.config["SQLALCHEMY_DATABASE_URI"] = (
        "sqlite:///" + os.path.join(INSTANCE_DIR, "physioai.db")
    )
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["UPLOAD_DIR"] = UPLOAD_DIR
    app.config["BASE_DIR"] = BASE_DIR

    os.makedirs(INSTANCE_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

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
    app.register_blueprint(messages_bp)

    from routes.custom_exercises import custom_exercises_bp

    app.register_blueprint(custom_exercises_bp)

    from exercise_config import display_name_for

    @app.template_filter("exercise_label")
    def exercise_label_filter(name):
        return display_name_for(name or "")

    @app.context_processor
    def inject_unread_messages():
        if current_user.is_authenticated and current_user.role in ("patient", "physio"):
            from messaging import unread_count_for_user

            return {"unread_message_count": unread_count_for_user(current_user)}
        return {"unread_message_count": 0}

    @app.route("/")
    def index():
        if current_user.is_authenticated:
            progress = None
            if current_user.role == "patient":
                from utils import compute_patient_progress

                progress = compute_patient_progress(current_user.id)
            return render_template("dashboard.html", progress=progress)
        return render_template("index.html")

    @app.route("/dashboard")
    @login_required
    def dashboard():
        progress = None
        trend_exercises = []
        trend_data_url = None
        if current_user.role == "patient":
            from trend_metrics import exercises_with_trend_data
            from utils import compute_patient_progress

            progress = compute_patient_progress(current_user.id)
            trend_exercises = exercises_with_trend_data(current_user.id)
            trend_data_url = url_for("patient.trend_data")
        return render_template(
            "dashboard.html",
            progress=progress,
            trend_exercises=trend_exercises,
            trend_data_url=trend_data_url,
        )

    @app.route("/media/<int:submission_id>/<video_type>")
    @login_required
    def serve_media(submission_id, video_type):
        submission = db.session.get(ExerciseSubmission, submission_id)
        require_submission_access(current_user, submission)

        path = None
        if video_type == "side":
            path = submission.side_video_path
        elif video_type == "front":
            path = submission.front_video_path
        elif video_type == "annotated_side":
            if submission.side_result_json:
                path = submission.side_result_json.get("annotated_video_path")
        elif video_type == "annotated_front":
            if submission.front_result_json:
                path = submission.front_result_json.get("annotated_video_path")
        else:
            abort(404)

        if not path or not os.path.isfile(path):
            abort(404)

        return send_file(
            path,
            mimetype="video/mp4",
            conditional=True,
            as_attachment=False,
        )

    with app.app_context():
        db.create_all()
        ensure_schema()

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
