"""Flask application factory."""
import logging
from functools import wraps

from flask import Flask, session, redirect, url_for, request, jsonify, g

from config import config
from webapp import db


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not g.get("user"):
            if request.path.startswith("/api/") or request.path.startswith("/predict/"):
                return jsonify({"error": "Please log in."}), 401
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def create_app(test_config=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = Flask(__name__, template_folder=str(config.BASE_DIR / "templates"),
                static_folder=str(config.BASE_DIR / "static"))
    app.config.update(SECRET_KEY=config.SECRET_KEY, MAX_CONTENT_LENGTH=config.MAX_CONTENT_LENGTH,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
    if test_config:
        app.config.update(test_config)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_db(app)

    @app.before_request
    def load_user():
        uid = session.get("user_id")
        g.user = db.query("SELECT id, name, email FROM users WHERE id = ?", (uid,), one=True) if uid else None

    @app.context_processor
    def inject():
        from core.feature_schema import DISEASES
        return {"current_user": g.get("user"), "DISEASES": DISEASES}

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": f"File too large (max {config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB)."}), 413

    from webapp.routes.auth import bp as auth_bp
    from webapp.routes.pages import bp as pages_bp
    from webapp.routes.api import bp as api_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp)
    return app
