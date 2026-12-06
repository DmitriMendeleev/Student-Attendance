#!/usr/bin/env python3
"""
dashboard/app.py
Slim application entrypoint for the Face Attendance & Review Dashboard.
"""

import os
import sys
from flask import Flask

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import db

from dashboard.state import APP_CONFIG, close_db
from dashboard.auth import LOGIN_ATTEMPTS, get_csrf_token, csrf_protect, register_auth_routes
from dashboard.pages.sessions import register_session_routes
from dashboard.pages.review import register_review_routes
from dashboard.pages.enrollment import register_enrollment_routes

app = Flask(__name__)
app.secret_key = APP_CONFIG["secret_key"]
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,  # Bound to local loopback (127.0.0.1)
)


@app.context_processor
def inject_globals():
    return dict(
        csrf_token=get_csrf_token,
        active_recognizer=APP_CONFIG.get("recognizer_name", "ArcFace"),
        embedding_dim=APP_CONFIG.get("embedding_dim", 512),
    )


app.before_request(csrf_protect)
app.teardown_appcontext(close_db)

register_auth_routes(app)
register_session_routes(app)
register_review_routes(app)
register_enrollment_routes(app)

with app.app_context():
    db.init_db(APP_CONFIG["db_path"])


if __name__ == "__main__":
    host = "127.0.0.1"
    port = APP_CONFIG["port"]
    print(f"[*] Starting Face Attendance Dashboard on http://{host}:{port} (debug=False, loopback-only)")
    app.run(host=host, port=port, debug=False)
