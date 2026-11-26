from flask import Blueprint, render_template, redirect, url_for, g, abort

from core.feature_schema import DISEASES
from genai.chatbot import SUGGESTED_QUESTIONS
from webapp import db, login_required

bp = Blueprint("pages", __name__)


@bp.route("/")
def home():
    return redirect(url_for("pages.dashboard") if g.get("user") else url_for("auth.login"))


@bp.route("/dashboard")
@login_required
def dashboard():
    uid = g.user["id"]
    preds = db.query("SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 12", (uid,))
    reports = db.query("SELECT id, filename, method, created_at FROM reports WHERE user_id = ? ORDER BY id DESC LIMIT 8", (uid,))
    chats = db.query("SELECT id, title, created_at FROM chats WHERE user_id = ? ORDER BY id DESC LIMIT 6", (uid,))
    latest = {}
    for p in db.query("SELECT disease, probability, risk, created_at FROM predictions WHERE user_id = ? ORDER BY id DESC", (uid,)):
        latest.setdefault(p["disease"], p)
    stats = {
        "predictions": db.query("SELECT COUNT(*) c FROM predictions WHERE user_id = ?", (uid,), one=True)["c"],
        "reports": db.query("SELECT COUNT(*) c FROM reports WHERE user_id = ?", (uid,), one=True)["c"],
        "chats": db.query("SELECT COUNT(*) c FROM chats WHERE user_id = ?", (uid,), one=True)["c"],
    }
    return render_template("dashboard.html", preds=preds, reports=reports, chats=chats, latest=latest, stats=stats)


@bp.route("/predict")
@bp.route("/predict/<disease>")
@login_required
def predict(disease="diabetes"):
    if disease not in DISEASES:
        abort(404)
    from core.predictor import DiseasePredictor
    defaults = {d: DiseasePredictor.get().defaults(d) for d in DISEASES}
    return render_template("predict.html", active=disease, defaults=defaults)


@bp.route("/upload")
@login_required
def upload():
    return render_template("report.html", report_id=None)


@bp.route("/reports/<int:report_id>")
@login_required
def report(report_id):
    r = db.query("SELECT id FROM reports WHERE id = ? AND user_id = ?", (report_id, g.user["id"]), one=True)
    if not r:
        abort(404)
    return render_template("report.html", report_id=report_id)


@bp.route("/chat")
@bp.route("/chat/<int:chat_id>")
@login_required
def chat(chat_id=None):
    uid = g.user["id"]
    chats = db.query("SELECT id, title, report_id, created_at FROM chats WHERE user_id = ? ORDER BY id DESC LIMIT 30", (uid,))
    reports = db.query("SELECT id, filename, created_at FROM reports WHERE user_id = ? ORDER BY id DESC LIMIT 20", (uid,))
    if chat_id and not db.query("SELECT 1 FROM chats WHERE id = ? AND user_id = ?", (chat_id, uid), one=True):
        abort(404)
    return render_template("chat.html", chats=chats, reports=reports, chat_id=chat_id,
                           suggestions=SUGGESTED_QUESTIONS)


@bp.route("/about")
def about():
    return render_template("about.html")
