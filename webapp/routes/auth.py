import re

from flask import Blueprint, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

from webapp import db

bp = Blueprint("auth", __name__)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        err = None
        if not name:
            err = "Please enter your name."
        elif not EMAIL.match(email):
            err = "Please enter a valid email."
        elif len(pw) < 6:
            err = "Password must be at least 6 characters."
        elif db.query("SELECT 1 FROM users WHERE email = ?", (email,), one=True):
            err = "An account with this email already exists."
        if err:
            flash(err, "error")
        else:
            uid = db.execute("INSERT INTO users (name, email, password_hash, created_at) VALUES (?,?,?,?)",
                             (name, email, generate_password_hash(pw), db.now()))
            session.clear()
            session["user_id"] = uid
            return redirect(url_for("pages.dashboard"))
    return render_template("auth.html", mode="register")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        user = db.query("SELECT * FROM users WHERE email = ?", (email,), one=True)
        if not user or not check_password_hash(user["password_hash"], pw):
            flash("Incorrect email or password.", "error")
        else:
            session.clear()
            session["user_id"] = user["id"]
            nxt = request.args.get("next", "")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("pages.dashboard"))
    return render_template("auth.html", mode="login")


@bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
