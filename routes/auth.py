from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import login_user, logout_user
from werkzeug.security import check_password_hash, generate_password_hash

from models import User, db

auth_bp = Blueprint("auth", __name__)


def _physios():
    return User.query.filter_by(role="physio").order_by(User.name).all()


@auth_bp.route("/signup", methods=["GET", "POST"])
def signup():
    physios = _physios()

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        role = request.form.get("role", "")

        if not name or not email or not password:
            flash("Name, email, and password are required.", "error")
            return render_template("signup.html", physios=physios), 400

        if role not in ("patient", "physio"):
            flash("Please choose a valid role.", "error")
            return render_template("signup.html", physios=physios), 400

        if User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "error")
            return render_template("signup.html", physios=physios), 409

        physio_id = None
        if role == "patient":
            if not physios:
                flash(
                    "No physios registered yet — ask your clinic to have your physio sign up first.",
                    "error",
                )
                return render_template("signup.html", physios=physios), 400
            raw_physio = request.form.get("physio_id", "").strip()
            if not raw_physio:
                flash("Please select your physiotherapist.", "error")
                return render_template("signup.html", physios=physios), 400
            try:
                physio_id = int(raw_physio)
            except ValueError:
                flash("Please select a valid physiotherapist.", "error")
                return render_template("signup.html", physios=physios), 400
            physio = db.session.get(User, physio_id)
            if physio is None or physio.role != "physio":
                flash("Please select a valid physiotherapist.", "error")
                return render_template("signup.html", physios=physios), 400

        user = User(
            name=name,
            email=email,
            password_hash=generate_password_hash(password),
            role=role,
            physio_id=physio_id,
        )
        db.session.add(user)
        db.session.commit()

        flash("Account created. Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("signup.html", physios=physios)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = User.query.filter_by(email=email).first()
        if user is None or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "error")
            return render_template("login.html"), 401

        login_user(user)
        flash(f"Welcome back, {user.name}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@auth_bp.route("/logout")
def logout():
    logout_user()
    flash("You have been logged out.", "success")
    return redirect(url_for("auth.login"))
