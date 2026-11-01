#!/usr/bin/env python3
"""
dashboard/app.py
Phase 6: Human-in-the-Loop Attendance & Review Dashboard.

Requirements:
  - Single Flask file with inline Jinja2 templates and self-contained inline CSS (no external CDN).
  - Password-protected authentication (password from config.yaml).
  - Localhost binding only.
  - Per-request database connection via flask.g.
  - Full support for the built schema (attendance, needs_review, students, sessions, audit_log, rejected_faces).
  - Contact sheet of unresolved needs_review faces in context (crop + click-through to full source photo).
  - Review actions: Assign (attendance manual=1 + audit_log), Defer (no DB write), Reject (rejected_faces + audit_log).
  - Session sheet: present/needs-review/derived-absent counts, zero-candidate list, manual=1 highlighting,
    active calibration display with synthetic warning.
  - Manual attendance status edit requiring typed reason -> audit_log.
  - Streamed CSV export via generator (fetchmany, never fetchall).
"""

import os
import io
import re
import csv
import sys
import json
import base64
import datetime
import tempfile
import time
import secrets
import hmac
import functools
import subprocess
import numpy as np
import cv2
import yaml
from PIL import Image
from werkzeug.security import check_password_hash
from flask import (
    Flask,
    g,
    request,
    session,
    redirect,
    url_for,
    render_template_string,
    Response,
    abort,
    flash,
    jsonify,
)

# Ensure parent directory is in Python path to import db and models
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import db
import enroll
import process_batch
from models import get_models

# Configuration Loading
DEFAULT_CONFIG_PATH = os.path.join(PARENT_DIR, "config.yaml")
DEFAULT_CALIBRATION_PATH = os.path.join(PARENT_DIR, "calibration.json")


def load_app_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    dash_cfg = cfg.get("dashboard", {})
    batch_cfg = cfg.get("batch", {})

    # Secret key must come from environment or config, never hardcoded default
    secret_key = os.environ.get("FLASK_SECRET_KEY") or dash_cfg.get("secret_key")
    if not secret_key:
        secret_key = secrets.token_hex(32)
        print("[SECURITY NOTICE] No secret_key in config or env. Generated random in-memory secret_key.", file=sys.stderr)

    return {
        "password_hash": dash_cfg.get("password_hash"),
        "password": dash_cfg.get("password"),
        "secret_key": str(secret_key),
        "host": "127.0.0.1",
        "port": int(dash_cfg.get("port", 5001)),
        "db_path": os.path.join(PARENT_DIR, cfg.get("database", {}).get("path", "attendance.db")),
        "min_face_px": int(batch_cfg.get("min_face_px", 48)),
        "blur_threshold": float(batch_cfg.get("blur_threshold", 50.0)),
    }


APP_CONFIG = load_app_config()

app = Flask(__name__)
app.secret_key = APP_CONFIG["secret_key"]
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,  # Bound to local loopback (127.0.0.1)
)

# -----------------------------------------------------------------------------
# Rate Limiting & CSRF Protection
# -----------------------------------------------------------------------------
LOGIN_ATTEMPTS = {}  # ip -> list of float timestamps
MAX_FAILED_LOGINS = 5
LOCKOUT_WINDOW_SECONDS = 300  # 5 minutes


def verify_password(entered_password: str) -> bool:
    """Verify password against pbkdf2 hash, with safe fallback for legacy plain text."""
    pwd_hash = APP_CONFIG.get("password_hash")
    if pwd_hash:
        try:
            return check_password_hash(pwd_hash, entered_password)
        except Exception:
            return False
    raw_pwd = APP_CONFIG.get("password")
    if raw_pwd:
        return hmac.compare_digest(str(raw_pwd), str(entered_password))
    return False


def get_csrf_token() -> str:
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(24)
    return session["csrf_token"]


@app.context_processor
def inject_csrf_token():
    return dict(csrf_token=get_csrf_token)


@app.before_request
def csrf_protect():
    if request.method == "POST":
        # Allow testing bypass unless CSRF is explicitly enforced in tests
        if app.config.get("TESTING") and not app.config.get("ENFORCE_CSRF", False):
            return
        json_data = request.get_json(silent=True) or {}
        submitted = (
            request.form.get("csrf_token")
            or request.headers.get("X-CSRFToken")
            or request.headers.get("X-CSRF-Token")
            or (json_data.get("csrf_token") if isinstance(json_data, dict) else None)
        )
        expected = session.get("csrf_token")
        if not expected or not submitted or not hmac.compare_digest(submitted, expected):
            if (
                request.is_json
                or request.headers.get("X-Requested-With") == "XMLHttpRequest"
                or "application/json" in request.headers.get("Accept", "")
            ):
                return jsonify({"success": False, "error": "CSRF validation failed: token missing or invalid."}), 403
            abort(403, description="CSRF validation failed: token missing or invalid.")


# -----------------------------------------------------------------------------
# Database Connection Lifecycle (per-request via flask.g)
# -----------------------------------------------------------------------------

def get_db():
    if "db" not in g:
        g.db = db.get_connection(APP_CONFIG["db_path"])
    return g.db


@app.teardown_appcontext
def close_db(error):
    db_conn = g.pop("db", None)
    if db_conn is not None:
        db_conn.close()


# Ensure tables are initialized on launch
with app.app_context():
    db.init_db(APP_CONFIG["db_path"])


# -----------------------------------------------------------------------------
# Authentication Helpers
# -----------------------------------------------------------------------------

def login_required(view):
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login", next=request.path))
        return view(**kwargs)
    return wrapped_view


def get_active_calibration() -> dict:
    if os.path.exists(DEFAULT_CALIBRATION_PATH):
        try:
            with open(DEFAULT_CALIBRATION_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "mode": "UNKNOWN",
        "threshold": 0.79,
        "margin": 0.15,
        "warning": "No calibration file found.",
    }


# -----------------------------------------------------------------------------
# Base CSS Style Block (Inline, Self-Contained, Modern Aesthetic)
# -----------------------------------------------------------------------------

BASE_CSS = """
:root {
  --bg: #0f172a;
  --surface: #1e293b;
  --surface-hover: #334155;
  --border: #334155;
  --border-light: #475569;
  --text: #f8fafc;
  --text-muted: #94a3b8;
  --primary: #38bdf8;
  --primary-hover: #0ea5e9;
  --success: #10b981;
  --warning: #f59e0b;
  --danger: #ef4444;
  --badge-manual: #8b5cf6;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

header {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 1rem 2rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.header-title { font-size: 1.25rem; font-weight: 700; color: var(--primary); display: flex; align-items: center; gap: 0.5rem; }
.nav-links { display: flex; gap: 1rem; align-items: center; }
.nav-links a { color: var(--text-muted); text-decoration: none; font-size: 0.9rem; transition: color 0.15s; }
.nav-links a:hover { color: var(--text); }
.nav-links a.active { color: var(--primary); font-weight: 600; }

main { flex: 1; padding: 2rem; max-width: 1300px; margin: 0 auto; width: 100%; }

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  padding: 1.5rem;
  margin-bottom: 1.5rem;
  box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 1rem;
  margin-bottom: 1.5rem;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  padding: 1.25rem;
  text-align: center;
}
.kpi-num { font-size: 2.25rem; font-weight: 800; line-height: 1.1; margin-top: 0.25rem; }
.kpi-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); }

.banner-warning {
  background: rgba(245, 158, 11, 0.12);
  border: 1px solid var(--warning);
  color: #fde68a;
  padding: 0.85rem 1.25rem;
  border-radius: 0.5rem;
  margin-bottom: 1.5rem;
  font-size: 0.9rem;
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td { padding: 0.75rem 1rem; text-align: left; border-bottom: 1px solid var(--border); }
th { background: rgba(15, 23, 42, 0.5); color: var(--text-muted); font-weight: 600; text-transform: uppercase; font-size: 0.75rem; letter-spacing: 0.05em; }
tr:hover td { background: rgba(51, 65, 85, 0.3); }

.badge {
  display: inline-block;
  padding: 0.2rem 0.55rem;
  border-radius: 9999px;
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
}
.badge-present { background: rgba(16, 185, 129, 0.2); color: var(--success); border: 1px solid var(--success); }
.badge-absent { background: rgba(239, 68, 68, 0.2); color: var(--danger); border: 1px solid var(--danger); }
.badge-review { background: rgba(245, 158, 11, 0.2); color: var(--warning); border: 1px solid var(--warning); }
.badge-manual { background: rgba(139, 92, 246, 0.25); color: #c4b5fd; border: 1px solid #8b5cf6; }

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 0.5rem 1rem;
  border-radius: 0.5rem;
  font-weight: 600;
  font-size: 0.875rem;
  cursor: pointer;
  border: 1px solid transparent;
  transition: all 0.15s;
  text-decoration: none;
  gap: 0.35rem;
}
.btn-primary { background: var(--primary); color: #0f172a; }
.btn-primary:hover { background: var(--primary-hover); }
.btn-secondary { background: var(--surface-hover); color: var(--text); border-color: var(--border-light); }
.btn-secondary:hover { background: #475569; }
.btn-success { background: var(--success); color: #0f172a; }
.btn-danger { background: var(--danger); color: white; }
.btn-warning { background: var(--warning); color: #0f172a; }
.btn-sm { padding: 0.25rem 0.6rem; font-size: 0.75rem; border-radius: 0.35rem; }

.form-group { margin-bottom: 1rem; }
.form-label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.35rem; color: var(--text-muted); }
.form-control {
  width: 100%;
  padding: 0.55rem 0.75rem;
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 0.35rem;
  color: var(--text);
  font-size: 0.9rem;
}
.form-control:focus { outline: none; border-color: var(--primary); }

.review-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  gap: 1.5rem;
}
.review-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.review-header {
  padding: 0.75rem 1rem;
  background: rgba(15, 23, 42, 0.6);
  border-bottom: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.review-body { padding: 1rem; flex: 1; }
.review-crop-container {
  text-align: center;
  margin-bottom: 1rem;
  background: #090d16;
  padding: 0.75rem;
  border-radius: 0.5rem;
}
.review-crop {
  max-width: 140px;
  max-height: 140px;
  border-radius: 0.35rem;
  border: 2px solid var(--border-light);
  box-shadow: 0 4px 6px rgba(0,0,0,0.4);
}
.review-actions {
  padding: 1rem;
  background: rgba(15, 23, 42, 0.4);
  border-top: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.flash-msg {
  padding: 0.75rem 1rem;
  border-radius: 0.5rem;
  margin-bottom: 1rem;
  font-size: 0.875rem;
}
.flash-success { background: rgba(16, 185, 129, 0.2); border: 1px solid var(--success); color: #a7f3d0; }
.flash-error { background: rgba(239, 68, 68, 0.2); border: 1px solid var(--danger); color: #fca5a5; }

.modal-backdrop {
  position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
  background: rgba(0, 0, 0, 0.75); display: none; align-items: center; justify-content: center; z-index: 1000;
}
.modal-backdrop.active { display: flex; }
.modal-box {
  background: var(--surface); border: 1px solid var(--border-light);
  border-radius: 0.75rem; width: 100%; max-width: 480px; padding: 1.5rem;
}

/* Enrollment & Camera UI */
.enroll-container {
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 1.5rem;
  align-items: start;
}
@media (max-width: 960px) {
  .enroll-container { grid-template-columns: 1fr; }
}

.tab-bar {
  display: flex;
  gap: 0.5rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid var(--border);
  padding-bottom: 0.75rem;
}
.tab-btn {
  background: var(--surface-hover);
  border: 1px solid var(--border-light);
  color: var(--text-muted);
  padding: 0.5rem 1rem;
  border-radius: 0.5rem;
  cursor: pointer;
  font-weight: 600;
  font-size: 0.85rem;
  transition: all 0.15s;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
}
.tab-btn:hover { color: var(--text); background: #475569; }
.tab-btn.active {
  background: var(--primary);
  color: #0f172a;
  border-color: var(--primary);
}
.tab-panel { display: none; }
.tab-panel.active { display: block; }

.webcam-wrapper {
  background: #090d16;
  border: 1px solid var(--border);
  border-radius: 0.75rem;
  padding: 1rem;
  margin-bottom: 1.25rem;
  text-align: center;
}
.webcam-viewport {
  position: relative;
  width: 100%;
  max-width: 440px;
  aspect-ratio: 4/3;
  margin: 0 auto 0.75rem;
  background: #000;
  border-radius: 0.5rem;
  overflow: hidden;
  border: 2px solid var(--border-light);
  display: flex;
  align-items: center;
  justify-content: center;
}
.webcam-viewport video {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transform: scaleX(-1);
}
.webcam-viewport .face-oval {
  position: absolute;
  width: 52%;
  height: 72%;
  border: 2px dashed rgba(56, 189, 248, 0.65);
  border-radius: 50%;
  pointer-events: none;
  box-shadow: 0 0 0 9999px rgba(0, 0, 0, 0.25);
  display: flex;
  align-items: center;
  justify-content: center;
}
.face-oval-prompt {
  font-size: 0.75rem;
  font-weight: 700;
  color: #38bdf8;
  background: rgba(15, 23, 42, 0.85);
  padding: 0.25rem 0.6rem;
  border-radius: 9999px;
  border: 1px solid rgba(56, 189, 248, 0.4);
}
.webcam-overlay-msg {
  position: absolute;
  bottom: 10px;
  left: 10px;
  right: 10px;
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid var(--border);
  padding: 0.35rem 0.6rem;
  border-radius: 0.35rem;
  font-size: 0.8rem;
  color: var(--text);
  pointer-events: none;
}
.webcam-actions {
  display: flex;
  gap: 0.5rem;
  justify-content: center;
  flex-wrap: wrap;
}

.dropzone-box {
  border: 2px dashed var(--border-light);
  border-radius: 0.75rem;
  padding: 2rem 1.5rem;
  text-align: center;
  background: rgba(15, 23, 42, 0.4);
  cursor: pointer;
  transition: all 0.2s;
  margin-bottom: 1.25rem;
}
.dropzone-box:hover, .dropzone-box.dragover {
  border-color: var(--primary);
  background: rgba(56, 189, 248, 0.05);
}

.slots-grid {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 0.6rem;
  margin-bottom: 1.25rem;
}
@media (max-width: 600px) {
  .slots-grid { grid-template-columns: repeat(3, 1fr); }
}

.slot-card {
  background: rgba(15, 23, 42, 0.6);
  border: 2px dashed var(--border);
  border-radius: 0.5rem;
  padding: 0.4rem;
  text-align: center;
  position: relative;
  min-height: 120px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: space-between;
  transition: all 0.2s;
}
.slot-card.filled {
  border-style: solid;
  border-color: var(--success);
  background: rgba(16, 185, 129, 0.06);
}
.slot-card.active-target {
  border-color: var(--primary);
  box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.4);
}
.slot-thumb {
  width: 100%;
  aspect-ratio: 1;
  object-fit: cover;
  border-radius: 0.3rem;
  display: none;
}
.slot-card.filled .slot-thumb { display: block; }
.slot-empty-icon {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  color: var(--text-muted);
  font-size: 0.75rem;
  gap: 0.2rem;
  padding: 0.5rem 0;
}
.slot-card.filled .slot-empty-icon { display: none; }
.slot-del-btn {
  position: absolute;
  top: -6px;
  right: -6px;
  background: var(--danger);
  color: #fff;
  border: 1px solid rgba(255,255,255,0.4);
  border-radius: 50%;
  width: 20px;
  height: 20px;
  font-size: 11px;
  line-height: 1;
  cursor: pointer;
  display: none;
  align-items: center;
  justify-content: center;
  font-weight: bold;
}
.slot-card.filled .slot-del-btn { display: flex; }
.slot-title {
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--text-muted);
}
.slot-card.filled .slot-title { color: var(--success); }

.quality-box {
  background: rgba(15, 23, 42, 0.5);
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  padding: 0.75rem 1rem;
  font-size: 0.8rem;
  margin-bottom: 1.25rem;
}
.quality-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.4rem;
}
.q-pill {
  background: rgba(51, 65, 85, 0.5);
  border: 1px solid var(--border-light);
  border-radius: 4px;
  padding: 0.15rem 0.45rem;
  font-size: 0.72rem;
  color: var(--text);
}

.student-avatar {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  object-fit: cover;
  border: 2px solid var(--border-light);
  background: #0f172a;
}

/* Photo Uploader Grid & Previews */
.photo-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 1rem;
  margin-top: 1rem;
}
.photo-preview-card {
  position: relative;
  background: #0f172a;
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  overflow: hidden;
  padding: 0.5rem;
  transition: all 0.2s;
}
.photo-preview-card:hover {
  border-color: var(--primary);
}
.photo-preview-card img {
  width: 100%;
  height: 120px;
  object-fit: cover;
  border-radius: 0.35rem;
}
.photo-preview-card .remove-btn {
  position: absolute;
  top: 8px;
  right: 8px;
  background: var(--danger);
  color: white;
  border: 1px solid rgba(255, 255, 255, 0.4);
  border-radius: 50%;
  width: 22px;
  height: 22px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: bold;
  font-size: 13px;
  line-height: 1;
}
.photo-preview-meta {
  font-size: 0.75rem;
  color: var(--text-muted);
  margin-top: 0.35rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Zero-Candidate Card Grid & Biometric Previews */
.zero-candidate-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 0.85rem;
  margin-top: 1rem;
}
.zero-candidate-card {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  background: rgba(15, 23, 42, 0.7);
  border: 1px solid rgba(239, 68, 68, 0.3);
  border-radius: 0.5rem;
  padding: 0.75rem;
  transition: all 0.2s ease;
}
.zero-candidate-card:hover {
  border-color: var(--danger);
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15);
}
.zero-candidate-thumb {
  width: 52px;
  height: 52px;
  border-radius: 0.375rem;
  object-fit: cover;
  border: 2px solid rgba(239, 68, 68, 0.4);
  background: #1e293b;
  flex-shrink: 0;
}
"""


# -----------------------------------------------------------------------------
# Route: Authentication (/login, /logout)
# -----------------------------------------------------------------------------

LOGIN_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Login | Face Attendance Dashboard</title>
  <style>{{ css|safe }}</style>
</head>
<body style="align-items: center; justify-content: center;">
  <div class="card" style="width: 100%; max-width: 400px; padding: 2rem;">
    <div style="text-align: center; margin-bottom: 1.5rem;">
      <h1 class="header-title" style="justify-content: center; font-size: 1.5rem;">Face Attendance</h1>
      <p style="color: var(--text-muted); font-size: 0.85rem; margin-top: 0.25rem;">Professor / Admin Login</p>
    </div>

    {% if error %}
    <div class="flash-msg flash-error" id="login-error">{{ error }}</div>
    {% endif %}

    <form method="POST" action="/login" id="login-form">
      <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
      <input type="hidden" name="next" value="{{ next_url }}">
      <div class="form-group">
        <label class="form-label" for="password">System Password</label>
        <input type="password" id="password" name="password" class="form-control" placeholder="Enter password from config.yaml" required autofocus>
      </div>
      <button type="submit" id="login-btn" class="btn btn-primary" style="width: 100%; margin-top: 0.5rem;">Sign In</button>
    </form>
  </div>
</body>
</html>
"""

@app.route("/login", methods=["GET", "POST"])
def login():
    ip = request.remote_addr or "127.0.0.1"
    now = time.time()
    # Clean expired rate limit attempts
    attempts = [t for t in LOGIN_ATTEMPTS.get(ip, []) if now - t < LOCKOUT_WINDOW_SECONDS]
    LOGIN_ATTEMPTS[ip] = attempts

    if request.method == "POST":
        if len(attempts) >= MAX_FAILED_LOGINS:
            wait_time = int(LOCKOUT_WINDOW_SECONDS - (now - attempts[0]))
            err = f"Too many failed login attempts. Temporarily locked out for {max(1, wait_time)} seconds."
            return render_template_string(LOGIN_HTML, css=BASE_CSS, error=err, next_url=""), 429

        entered_pass = request.form.get("password", "")
        next_url = request.form.get("next") or url_for("sessions_list")
        if verify_password(entered_pass):
            LOGIN_ATTEMPTS.pop(ip, None)
            session["logged_in"] = True
            return redirect(next_url)

        LOGIN_ATTEMPTS[ip].append(now)
        rem = MAX_FAILED_LOGINS - len(LOGIN_ATTEMPTS[ip])
        err = f"Invalid password. ({rem} attempt{'s' if rem != 1 else ''} remaining before lockout)"
        return render_template_string(LOGIN_HTML, css=BASE_CSS, error=err, next_url=next_url), 401

    next_url = request.args.get("next", "")
    return render_template_string(LOGIN_HTML, css=BASE_CSS, error=None, next_url=next_url)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# -----------------------------------------------------------------------------
# Route: Sessions List (/)
# -----------------------------------------------------------------------------

SESSIONS_LIST_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Sessions | Attendance Dashboard</title>
  <style>{{ css|safe }}</style>
</head>
<body>
  <header>
    <div class="header-title">Face Attendance Dashboard</div>
    <div class="nav-links">
      <a href="/sessions" class="active">Sessions</a>
      <a href="/session/new">New Session</a>
      <a href="/enroll">Enroll Student</a>
      <a href="/logout">Logout</a>
    </div>
  </header>

  <main>
    <div class="card">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.25rem; flex-wrap: wrap; gap: 0.75rem;">
        <div>
          <h2 style="font-size: 1.25rem; font-weight: 700;">Attendance Sessions</h2>
          <p style="color: var(--text-muted); font-size: 0.85rem;">View past lectures or process new class photos</p>
        </div>
        <a href="/session/new" class="btn btn-primary" id="btn-new-session" style="font-size: 0.85rem;">
          <span>📸</span> New Session (Upload Class Photos)
        </a>
      </div>
      {% if sessions %}
      <table>
        <thead>
          <tr>
            <th>Session ID</th>
            <th>Name</th>
            <th>Session Date</th>
            <th>Present</th>
            <th>Needs Review</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          {% for s in sessions %}
          <tr>
            <td><strong>#{{ s.id }}</strong></td>
            <td><a href="/session/{{ s.id }}" style="color: var(--primary); text-decoration: none; font-weight: 600;">{{ s.session_name }}</a></td>
            <td>{{ s.session_date }}</td>
            <td><span class="badge badge-present">{{ s.present_count }} Present</span></td>
            <td>
              {% if s.review_count > 0 %}
                <span class="badge badge-review">{{ s.review_count }} Pending</span>
              {% else %}
                <span style="color: var(--text-muted);">0 pending</span>
              {% endif %}
            </td>
            <td style="display: flex; gap: 0.5rem;">
              <a href="/session/{{ s.id }}" class="btn btn-secondary btn-sm" id="btn-session-{{ s.id }}">Session Sheet</a>
              {% if s.review_count > 0 %}
                <a href="/session/{{ s.id }}/review" class="btn btn-warning btn-sm" id="btn-review-{{ s.id }}">Review ({{ s.review_count }})</a>
              {% endif %}
              <a href="/session/{{ s.id }}/export-csv" class="btn btn-secondary btn-sm">Export CSV</a>
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
      {% else %}
      <p style="color: var(--text-muted);">No attendance sessions found in database.</p>
      {% endif %}
    </div>
  </main>
</body>
</html>
"""

@app.route("/")
@login_required
def index():
    return redirect(url_for("sessions_list"))


@app.route("/sessions")
@login_required
def sessions_list():
    conn = get_db()
    rows = conn.execute(
        """
        SELECT s.id, s.session_name, s.session_date,
               COUNT(DISTINCT CASE WHEN a.status = 'PRESENT' THEN a.student_ref_id END) as present_count,
               COUNT(DISTINCT CASE WHEN nr.status = 'UNRESOLVED' THEN nr.id END) as review_count
        FROM sessions s
        LEFT JOIN attendance a ON s.id = a.session_id
        LEFT JOIN needs_review nr ON s.id = nr.session_id
        GROUP BY s.id
        ORDER BY s.id DESC;
        """
    ).fetchall()
    return render_template_string(SESSIONS_LIST_HTML, css=BASE_CSS, sessions=rows)


# -----------------------------------------------------------------------------
# Route: Session Sheet (/session/<id>)
# -----------------------------------------------------------------------------

SESSION_SHEET_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Session Sheet: {{ session.session_name }}</title>
  <style>{{ css|safe }}</style>
</head>
<body>
  <header>
    <div class="header-title">Face Attendance Dashboard</div>
    <div class="nav-links">
      <a href="/sessions">All Sessions</a>
      <a href="/session/new">New Session</a>
      <a href="/session/{{ session.id }}" class="active">Session #{{ session.id }}</a>
      {% if unresolved_count > 0 %}
        <a href="/session/{{ session.id }}/review" style="color: var(--warning);">Needs Review ({{ unresolved_count }})</a>
      {% endif %}
      <a href="/enroll">Enroll Student</a>
      <a href="/session/{{ session.id }}/export">Export CSV</a>
      <a href="/logout">Logout</a>
    </div>
  </header>

  <main>
    <!-- Active Calibration Banner -->
    <div class="banner-warning" id="calibration-banner">
      <div style="font-size: 1.25rem;">⚠️</div>
      <div>
        <strong>Active Calibration:</strong> Threshold = <code>{{ calib.threshold }}</code> | Margin = <code>{{ calib.margin }}</code>
        <span style="margin-left: 0.5rem; opacity: 0.85;">(Mode: {{ calib.mode }})</span>
        {% if "SYNTHETIC" in calib.mode %}
          <div style="margin-top: 0.2rem; font-size: 0.8rem; color: #fde68a;">
            WARNING: Calibration is SYNTHETIC — DO NOT SHIP. Calibrated exclusively on synthetic augmentation dataset. Must be re-calibrated on real data in Phase 7.
          </div>
        {% endif %}
      </div>
    </div>

    <!-- Flash Messages -->
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for cat, msg in messages %}
          <div class="flash-msg flash-{{ 'success' if cat == 'success' else 'error' }}">{{ msg }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 1.5rem;">
      <div>
        <h1 style="font-size: 1.75rem; font-weight: 800;">{{ session.session_name }}</h1>
        <p style="color: var(--text-muted); font-size: 0.9rem;">Date: {{ session.session_date }} | Session ID: #{{ session.id }}</p>
      </div>
      <div style="display: flex; gap: 0.75rem;">
        {% if unresolved_count > 0 %}
          <a href="/session/{{ session.id }}/review" class="btn btn-warning" id="review-link-btn">Review Flagged Faces ({{ unresolved_count }})</a>
        {% endif %}
        <a href="/session/{{ session.id }}/export" class="btn btn-secondary" id="export-csv-btn">Export CSV</a>
      </div>
    </div>

    <!-- Live Attendance Summary Banner -->
    <div class="banner-summary" id="live-attendance-banner" style="background: rgba(30, 41, 59, 0.7); border: 1px solid var(--border); padding: 0.85rem 1.25rem; border-radius: 0.5rem; margin-bottom: 1.5rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.75rem;">
      <div style="display: flex; align-items: center; gap: 0.75rem;">
        <span style="font-size: 1.25rem;">📊</span>
        <div>
          <strong style="color: var(--text);">Live Attendance Summary:</strong>
          <span style="color: var(--text-muted); margin-left: 0.5rem;">
            <span style="color: var(--success); font-weight: 700;">{{ kpi.confirmed_present }} Confirmed Present</span> &bull; 
            <span style="color: var(--warning); font-weight: 700;">{{ kpi.to_be_verified }} To Be Verified</span> &bull; 
            <span style="color: var(--danger); font-weight: 700;">{{ kpi.derived_absent }} Derived Absent</span>
          </span>
        </div>
      </div>
      <div style="font-size: 0.85rem; color: var(--text-muted);">
        Total Enrolled Cohort: <strong style="color: var(--text);">{{ kpi.enrolled }} Students</strong>
      </div>
    </div>

    <!-- KPI Summary Grid: Three Metric Cards -->
    <div class="kpi-grid" style="grid-template-columns: repeat(3, 1fr); margin-bottom: 1.5rem;">
      <div class="kpi-card" style="border-top: 3px solid var(--success);">
        <div class="kpi-label">Confirmed Present</div>
        <div class="kpi-num" style="color: var(--success);" id="kpi-present">{{ kpi.confirmed_present }}</div>
        <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">Confirmed by Face Recognition</div>
      </div>
      <div class="kpi-card" style="border-top: 3px solid var(--warning);">
        <div class="kpi-label">To Be Verified</div>
        <div class="kpi-num" style="color: var(--warning);" id="kpi-review">{{ kpi.to_be_verified }}</div>
        <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">Flagged in Needs Review Queue</div>
      </div>
      <div class="kpi-card" style="border-top: 3px solid var(--danger);">
        <div class="kpi-label">Derived Absent</div>
        <div class="kpi-num" style="color: var(--danger);" id="kpi-absent">{{ kpi.derived_absent }}</div>
        <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">Total Enrolled Cohort: {{ kpi.enrolled }}</div>
      </div>
    </div>
    <div style="display: none;" id="kpi-enrolled">{{ kpi.enrolled }}</div>

    <!-- Zero-Candidate Enrolled Students (Never Appeared in Photo Candidates) -->
    {% if zero_candidates %}
    <div class="card" style="border-left: 4px solid var(--danger); margin-bottom: 1.5rem;">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; flex-wrap: wrap; gap: 0.5rem;">
        <div>
          <h3 style="font-size: 1.05rem; font-weight: 700; color: #fca5a5; margin-bottom: 0.25rem; display: flex; align-items: center; gap: 0.5rem;">
            <span>🚫</span> Zero-Candidate Enrolled Students (Never Appeared in Photo Candidates)
          </h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 0;">
            These {{ zero_candidates|length }} enrolled student(s) never appeared in any candidate matches or review items for this session:
          </p>
        </div>
        <span class="badge badge-absent" style="padding: 0.3rem 0.65rem; font-size: 0.78rem;">
          {{ zero_candidates|length }} Absent
        </span>
      </div>

      <div class="zero-candidate-grid">
        {% for z in zero_candidates %}
        <div class="zero-candidate-card" id="zero-cand-{{ z.roll_no }}">
          <img src="/student/{{ z.roll_no }}/thumbnail" 
               alt="{{ z.name }}" 
               class="zero-candidate-thumb"
               loading="lazy">
          <div style="overflow: hidden; flex: 1;">
            <div style="font-weight: 700; font-size: 0.9rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="{{ z.name }}">
              {{ z.name }}
            </div>
            <div style="font-size: 0.8rem; color: var(--text-muted); font-family: monospace; margin-top: 0.15rem;">
              Roll: {{ z.roll_no }}
            </div>
            <div style="margin-top: 0.35rem; display: flex; align-items: center; justify-content: space-between; gap: 0.35rem;">
              <span class="badge badge-absent" style="font-size: 0.68rem; padding: 0.1rem 0.45rem;" id="badge-absent-{{ z.roll_no }}">
                ABSENT
              </span>
              <button type="button" class="btn btn-success btn-sm btn-mark-present" 
                      style="font-size: 0.72rem; padding: 0.2rem 0.5rem;" 
                      id="btn-mark-present-{{ z.roll_no }}"
                      onclick="markZeroCandidatePresent('{{ z.roll_no }}', '{{ session.id }}')">
                Mark Present
              </button>
            </div>
          </div>
        </div>
        {% endfor %}
      </div>
    </div>
    {% endif %}

    <!-- Manually Approved Faces Section (Session View) -->
    {% if approved_reviews %}
    <div class="card" style="border-left: 4px solid var(--success); margin-bottom: 1.5rem;" id="approved-faces-section">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; flex-wrap: wrap; gap: 0.5rem;">
        <div>
          <h3 style="font-size: 1.05rem; font-weight: 700; color: #86efac; margin-bottom: 0.25rem; display: flex; align-items: center; gap: 0.5rem;">
            <span>✓</span> Manually Approved Faces ({{ approved_reviews|length }})
          </h3>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 0;">
            Flagged faces that were human-verified and assigned to enrolled students:
          </p>
        </div>
        <span class="badge badge-present" style="padding: 0.3rem 0.65rem; font-size: 0.78rem;">
          {{ approved_reviews|length }} Approved
        </span>
      </div>

      <div class="zero-candidate-grid" id="approved-reviews-grid">
        {% for item in approved_reviews %}
        <div class="zero-candidate-card" id="approved-rev-{{ item.id }}" style="border-left: 3px solid var(--success);">
          <img src="/review/{{ item.id }}/chip" 
               alt="{{ item.resolved_name or item.resolved_roll_no }}" 
               class="zero-candidate-thumb"
               loading="lazy">
          <div style="overflow: hidden; flex: 1;">
            <div style="font-weight: 700; font-size: 0.9rem; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="{{ item.resolved_name }}">
              {{ item.resolved_name or item.resolved_roll_no }}
            </div>
            <div style="font-size: 0.8rem; color: var(--text-muted); font-family: monospace; margin-top: 0.15rem;">
              Roll: <strong>{{ item.resolved_roll_no }}</strong>
            </div>
            <div style="margin-top: 0.35rem; display: flex; align-items: center; justify-content: space-between;">
              <span class="badge badge-present" style="font-size: 0.68rem; padding: 0.1rem 0.45rem;">
                ✓ Approved
              </span>
              <button type="button" class="btn btn-secondary btn-sm" style="font-size: 0.68rem; padding: 0.12rem 0.45rem;" onclick="undoApprovedFace('{{ item.id }}', '{{ session.id }}')">
                ↩ Undo
              </button>
            </div>
          </div>
        </div>
        {% endfor %}
      </div>
    </div>
    {% endif %}

    <!-- Attendance Table -->
    <div class="card">
      <h3 style="font-size: 1.15rem; font-weight: 700; margin-bottom: 1rem;">Attendance Roster</h3>
      <table id="attendance-table">
        <thead>
          <tr>
            <th>Roll No</th>
            <th>Name</th>
            <th>Status</th>
            <th>Mode</th>
            <th>Confidence</th>
            <th>Marked At</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          {% for r in attendance %}
          <tr id="att-row-{{ r.roll_no }}">
            <td><strong>{{ r.roll_no }}</strong></td>
            <td>{{ r.name }}</td>
            <td>
              <span class="badge badge-{{ 'present' if r.status == 'PRESENT' else ('absent' if r.status == 'ABSENT' else 'review') }}">
                {{ r.status }}
              </span>
            </td>
            <td>
              {% if r.manual %}
                <span class="badge badge-manual" id="manual-badge-{{ r.roll_no }}">MANUAL (STICKY)</span>
              {% else %}
                <span style="color: var(--text-muted); font-size: 0.75rem;">AUTO</span>
              {% endif %}
            </td>
            <td><code>{{ "%.4f"|format(r.confidence) }}</code></td>
            <td style="font-size: 0.8rem; color: var(--text-muted);">{{ r.timestamp }}</td>
            <td>
              <button type="button" class="btn btn-secondary btn-sm" onclick="openEditModal('{{ r.roll_no }}', '{{ r.name }}', '{{ r.status }}')">
                Edit
              </button>
              {% if r.manual and r.status == 'PRESENT' %}
              <button type="button" class="btn btn-danger btn-sm" style="font-size: 0.72rem; padding: 0.2rem 0.45rem; margin-left: 0.35rem;" id="btn-unmark-{{ r.roll_no }}" onclick="unmarkStudentPresent('{{ r.roll_no }}', '{{ session.id }}')">
                Undo
              </button>
              {% endif %}
            </td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </main>

  <!-- Manual Edit Modal -->
  <div class="modal-backdrop" id="edit-modal">
    <div class="modal-box">
      <h3 style="font-size: 1.15rem; font-weight: 700; margin-bottom: 1rem;" id="modal-title">Manual Attendance Override</h3>
      <form method="POST" action="/session/{{ session.id }}/attendance/edit">
        <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
        <input type="hidden" id="modal-roll-no" name="roll_no" value="">
        <div class="form-group">
          <label class="form-label">Student</label>
          <input type="text" id="modal-student-name" class="form-control" readonly disabled>
        </div>
        <div class="form-group">
          <label class="form-label" for="modal-status">Attendance Status</label>
          <select id="modal-status" name="new_status" class="form-control">
            <option value="PRESENT">PRESENT</option>
            <option value="ABSENT">ABSENT</option>
          </select>
        </div>
        <div class="form-group">
          <label class="form-label" for="modal-reason">Reason for Manual Change (Optional)</label>
          <input type="text" id="modal-reason" name="reason" class="form-control" placeholder="Optional remark (e.g. Student arrived late with doctor note)">
        </div>
        <div style="display: flex; justify-content: flex-end; gap: 0.5rem; margin-top: 1.25rem;">
          <button type="button" class="btn btn-secondary" onclick="closeEditModal()">Cancel</button>
          <button type="submit" class="btn btn-primary" id="modal-save-btn">Save Override</button>
        </div>
      </form>
    </div>
  </div>

  <script>
    function openEditModal(rollNo, name, curStatus) {
      document.getElementById('modal-roll-no').value = rollNo;
      document.getElementById('modal-student-name').value = rollNo + ' - ' + name;
      document.getElementById('modal-status').value = curStatus;
      document.getElementById('modal-reason').value = '';
      document.getElementById('edit-modal').classList.add('active');
    }
    function closeEditModal() {
      document.getElementById('edit-modal').classList.remove('active');
    }

    function markZeroCandidatePresent(rollNo, sessionId) {
      const btn = document.getElementById('btn-mark-present-' + rollNo);
      if (btn) {
        btn.disabled = true;
        btn.textContent = 'Marking...';
      }

      fetch('/session/' + sessionId + '/student/' + rollNo + '/mark_present', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'XMLHttpRequest'
        },
        body: JSON.stringify({
          csrf_token: '{{ csrf_token() }}'
        })
      })
      .then(res => res.json())
      .then(data => {
        if (data.status === 'success') {
          const card = document.getElementById('zero-cand-' + rollNo);
          if (card) {
            card.style.transition = 'all 0.3s ease';
            card.style.opacity = '0';
            card.style.transform = 'scale(0.9)';
            setTimeout(() => {
              card.remove();
              const grid = document.querySelector('.zero-candidate-grid');
              if (grid && grid.children.length === 0) {
                const container = grid.closest('.card');
                if (container) container.remove();
              }
            }, 300);
          }
          const kpiPres = document.getElementById('kpi-present');
          if (kpiPres && data.confirmed_present !== undefined) kpiPres.textContent = data.confirmed_present;
          const kpiAbs = document.getElementById('kpi-absent');
          if (kpiAbs && data.derived_absent !== undefined) kpiAbs.textContent = data.derived_absent;
          const kpiRev = document.getElementById('kpi-review');
          if (kpiRev && data.to_be_verified !== undefined) kpiRev.textContent = data.to_be_verified;

          const tbody = document.querySelector('#attendance-table tbody');
          if (tbody) {
            let existingRow = document.getElementById('att-row-' + rollNo);
            if (!existingRow) {
              const tr = document.createElement('tr');
              tr.id = 'att-row-' + rollNo;
              tr.innerHTML = `
                <td><strong>${rollNo}</strong></td>
                <td>${data.name || ''}</td>
                <td><span class="badge badge-present">PRESENT</span></td>
                <td><span class="badge badge-manual">MANUAL (STICKY)</span></td>
                <td><code>1.0000</code></td>
                <td style="font-size: 0.8rem; color: var(--text-muted);">Just now</td>
                <td><span style="font-size: 0.75rem; color: var(--success);">✓ Marked</span></td>
              `;
              tbody.prepend(tr);
            } else {
              existingRow.querySelector('td:nth-child(3)').innerHTML = '<span class="badge badge-present">PRESENT</span>';
              existingRow.querySelector('td:nth-child(4)').innerHTML = '<span class="badge badge-manual">MANUAL (STICKY)</span>';
            }
          }
        } else {
          alert('Error marking present: ' + (data.error || 'Server error'));
          if (btn) {
            btn.disabled = false;
            btn.textContent = 'Mark Present';
          }
        }
      })
      .catch(err => {
        console.error(err);
        alert('Request failed: ' + err);
        if (btn) {
          btn.disabled = false;
          btn.textContent = 'Mark Present';
        }
      });
    }

    function unmarkStudentPresent(rollNo, sessionId) {
      const btn = document.getElementById('btn-unmark-' + rollNo);
      if (btn) {
        btn.disabled = true;
        btn.textContent = 'Undoing...';
      }

      fetch('/session/' + sessionId + '/student/' + rollNo + '/unmark_present', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'XMLHttpRequest'
        },
        body: JSON.stringify({
          csrf_token: '{{ csrf_token() }}'
        })
      })
      .then(res => res.json())
      .then(data => {
        if (data.success || data.status === 'success') {
          const row = document.getElementById('att-row-' + rollNo);
          if (row) {
            row.querySelector('td:nth-child(3)').innerHTML = '<span class="badge badge-absent">ABSENT</span>';
            row.querySelector('td:nth-child(4)').innerHTML = '<span style="color: var(--text-muted); font-size: 0.75rem;">ABSENT</span>';
            const actCell = row.querySelector('td:nth-child(7)');
            if (actCell) {
              const uBtn = document.getElementById('btn-unmark-' + rollNo);
              if (uBtn) uBtn.remove();
            }
          }
          const kpiPres = document.getElementById('kpi-present');
          if (kpiPres && (data.present !== undefined || data.confirmed_present !== undefined)) {
            kpiPres.textContent = data.present !== undefined ? data.present : data.confirmed_present;
          }
          const kpiAbs = document.getElementById('kpi-absent');
          if (kpiAbs && (data.absent !== undefined || data.derived_absent !== undefined)) {
            kpiAbs.textContent = data.absent !== undefined ? data.absent : data.derived_absent;
          }
          const kpiRev = document.getElementById('kpi-review');
          if (kpiRev && (data.review !== undefined || data.to_be_verified !== undefined)) {
            kpiRev.textContent = data.review !== undefined ? data.review : data.to_be_verified;
          }
        } else {
          alert('Error rolling back attendance: ' + (data.error || 'Server error'));
          if (btn) {
            btn.disabled = false;
            btn.textContent = 'Undo';
          }
        }
      })
      .catch(err => {
        console.error(err);
        alert('Request failed: ' + err);
        if (btn) {
          btn.disabled = false;
          btn.textContent = 'Undo';
        }
      });
    }

    function undoApprovedFace(reviewId, sessionId) {
      const card = document.getElementById('approved-rev-' + reviewId);
      if (card) card.style.opacity = '0.5';

      fetch('/review/' + reviewId + '/unassign', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'XMLHttpRequest'
        },
        body: JSON.stringify({
          csrf_token: '{{ csrf_token() }}'
        })
      })
      .then(res => res.json())
      .then(data => {
        if (data.success || data.status === 'success') {
          if (card) {
            card.style.transition = 'all 0.3s ease';
            card.style.opacity = '0';
            card.style.transform = 'scale(0.9)';
            setTimeout(() => {
              card.remove();
              const grid = document.getElementById('approved-reviews-grid');
              if (grid && grid.children.length === 0) {
                const section = document.getElementById('approved-faces-section');
                if (section) section.remove();
              }
            }, 300);
          }
          const kpiPres = document.getElementById('kpi-present');
          if (kpiPres && (data.present !== undefined || data.confirmed_present !== undefined)) {
            kpiPres.textContent = data.present !== undefined ? data.present : data.confirmed_present;
          }
          const kpiAbs = document.getElementById('kpi-absent');
          if (kpiAbs && (data.absent !== undefined || data.derived_absent !== undefined)) {
            kpiAbs.textContent = data.absent !== undefined ? data.absent : data.derived_absent;
          }
          const kpiRev = document.getElementById('kpi-review');
          if (kpiRev && (data.review !== undefined || data.to_be_verified !== undefined)) {
            kpiRev.textContent = data.review !== undefined ? data.review : data.to_be_verified;
          }
        } else {
          alert('Error unassigning review face: ' + (data.error || 'Server error'));
          if (card) card.style.opacity = '1';
        }
      })
      .catch(err => {
        console.error(err);
        alert('Request failed: ' + err);
        if (card) card.style.opacity = '1';
      });
    }
  </script>
</body>
</html>
"""

@app.route("/session/<int:session_id>")
@login_required
def session_sheet(session_id: int):
    conn = get_db()
    sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
    if not sess_row:
        abort(404, description=f"Session #{session_id} not found.")

    # All enrolled students
    enrolled_students = conn.execute("SELECT roll_no, name, student_ref_id FROM students ORDER BY roll_no ASC;").fetchall()
    enrolled_count = len(enrolled_students)

    # Attendance records
    att_rows = conn.execute(
        """
        SELECT a.roll_no, s.name, a.status, a.manual, a.confidence, a.timestamp
        FROM attendance a
        JOIN students s ON a.student_ref_id = s.student_ref_id
        WHERE a.session_id = ?
        ORDER BY a.roll_no ASC;
        """,
        (session_id,)
    ).fetchall()

    # Confirmed Present count
    confirmed_present = conn.execute(
        "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
        (session_id,)
    ).fetchone()["cnt"]

    # To Be Verified count (needs_review with PENDING or UNRESOLVED status)
    to_be_verified = conn.execute(
        "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
        (session_id,)
    ).fetchone()["cnt"]

    # Derived Absent: Total Enrolled Cohort - (Present + To Be Verified)
    derived_absent = max(0, enrolled_count - (confirmed_present + to_be_verified))

    # Candidates seen in needs_review or attendance
    seen_candidates = set(r["roll_no"] for r in att_rows)
    review_candidates = conn.execute(
        "SELECT candidate_roll_no FROM needs_review WHERE session_id = ? AND candidate_roll_no IS NOT NULL;",
        (session_id,)
    ).fetchall()
    for rc in review_candidates:
        if rc["candidate_roll_no"]:
            seen_candidates.add(rc["candidate_roll_no"])

    zero_candidates = [s for s in enrolled_students if s["roll_no"] not in seen_candidates]

    # Query resolved/approved needs_review faces
    approved_reviews = conn.execute(
        """
        SELECT nr.id, nr.resolved_roll_no, nr.resolved_at, nr.reason, nr.confidence, s.name as resolved_name
        FROM needs_review nr
        LEFT JOIN students s ON nr.resolved_roll_no = s.roll_no
        WHERE nr.session_id = ? AND nr.status = 'RESOLVED'
        ORDER BY nr.resolved_at DESC, nr.id DESC;
        """,
        (session_id,)
    ).fetchall()

    kpi = {
        "enrolled": enrolled_count,
        "present": confirmed_present,
        "confirmed_present": confirmed_present,
        "review": to_be_verified,
        "to_be_verified": to_be_verified,
        "absent": derived_absent,
        "derived_absent": derived_absent,
    }

    calib = get_active_calibration()

    return render_template_string(
        SESSION_SHEET_HTML,
        css=BASE_CSS,
        session=sess_row,
        kpi=kpi,
        attendance=att_rows,
        unresolved_count=to_be_verified,
        zero_candidates=zero_candidates,
        approved_reviews=approved_reviews,
        calib=calib,
    )


# -----------------------------------------------------------------------------
# Route: Contact Sheet (/session/<id>/review)
# -----------------------------------------------------------------------------

REVIEW_CONTACT_SHEET_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Review Faces | {{ session.session_name }}</title>
  <style>{{ css|safe }}</style>
</head>
<body>
  <header>
    <div class="header-title">Face Attendance Dashboard</div>
    <div class="nav-links">
      <a href="/sessions">All Sessions</a>
      <a href="/session/new">New Session</a>
      <a href="/session/{{ session.id }}">Session #{{ session.id }}</a>
      <a href="/session/{{ session.id }}/review" class="active">Review Queue</a>
      <a href="/enroll">Enroll Student</a>
      <a href="/logout">Logout</a>
    </div>
  </header>

  <main>
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;">
      <div>
        <h1 style="font-size: 1.5rem; font-weight: 800;">Review Flagged Faces</h1>
        <p style="color: var(--text-muted); font-size: 0.9rem;">
          Session: {{ session.session_name }} (ID #{{ session.id }}) | <span id="pending-count">{{ items|length }}</span> face(s) require human resolution
        </p>
      </div>
      <a href="/session/{{ session.id }}" class="btn btn-secondary btn-sm">&larr; Back to Session Sheet</a>
    </div>

    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for cat, msg in messages %}
          <div class="flash-msg flash-{{ 'success' if cat == 'success' else 'error' }}">{{ msg }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <!-- Section 1: Pending Flagged Faces -->
    <h2 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem;">
      <span>⚠️</span> Pending Review Queue
    </h2>

    {% if items %}
    <div class="review-grid" id="pending-grid">
      {% for item in items %}
      <div class="review-card" id="review-card-{{ item.id }}">
        <div class="review-header">
          <div>
            <span class="badge badge-review">{{ item.reason }}</span>
            <span style="font-size: 0.8rem; color: var(--text-muted); margin-left: 0.35rem;">Review #{{ item.id }}</span>
          </div>
          <a href="/photo/{{ item.id }}" target="_blank" class="btn btn-secondary btn-sm" style="font-size: 0.7rem;">
            View Full Photo ↗
          </a>
        </div>

        <div class="review-body">
          <div class="review-crop-container">
            <img src="/review/{{ item.id }}/chip" class="review-crop" alt="Flagged Face Crop" id="crop-img-{{ item.id }}">
          </div>

          <div style="font-size: 0.85rem; line-height: 1.6;">
            <div><strong>Source:</strong> <span style="font-family: monospace; font-size: 0.75rem;">{{ item.source_photo_name }}</span></div>
            <div><strong>Box:</strong> [x={{ item.face_x }}, y={{ item.face_y }}, w={{ item.face_w }}, h={{ item.face_h }}]</div>
            <div>
              <strong>Best Candidate:</strong>
              {% if item.candidate_roll_no %}
                {{ item.candidate_roll_no }} ({{ item.candidate_name or "Unknown" }})
              {% else %}
                <em style="color: var(--text-muted);">None detected</em>
              {% endif %}
            </div>
            <div><strong>Similarity Score:</strong> <code>{{ "%.4f"|format(item.confidence) }}</code></div>
            <div><strong>Margin:</strong> <code>{{ "%.4f"|format(item.margin) }}</code></div>
          </div>
        </div>

        <div class="review-actions">
          <div style="display: flex; gap: 0.35rem;">
            <select class="form-control" style="padding: 0.35rem; font-size: 0.8rem;" id="select-roll-{{ item.id }}">
              <option value="" disabled selected>Select Student...</option>
              {% for s in students %}
                <option value="{{ s.roll_no }}" {% if s.roll_no == item.candidate_roll_no %}selected{% endif %}>
                  {{ s.roll_no }} - {{ s.name }}
                </option>
              {% endfor %}
            </select>
            <button type="button" class="btn btn-success btn-sm" id="btn-assign-{{ item.id }}" onclick="submitReviewAction('{{ item.id }}', 'assign', '{{ session.id }}')">
              Assign
            </button>
          </div>

          <div style="display: flex; gap: 0.35rem; margin-top: 0.25rem;">
            <button type="button" class="btn btn-danger btn-sm" style="flex: 1;" id="btn-reject-{{ item.id }}" onclick="submitReviewAction('{{ item.id }}', 'reject', '{{ session.id }}')">
              Reject
            </button>
            <button type="button" class="btn btn-secondary btn-sm" style="flex: 1;" id="btn-defer-{{ item.id }}" onclick="submitReviewAction('{{ item.id }}', 'defer', '{{ session.id }}')">
              Defer
            </button>
          </div>
        </div>
      </div>
      {% endfor %}
    </div>
    {% else %}
    <div class="card" id="no-pending-box" style="text-align: center; padding: 2.5rem; margin-bottom: 2rem;">
      <h3 style="color: var(--success); margin-bottom: 0.5rem;">🎉 No Pending Reviews!</h3>
      <p style="color: var(--text-muted); font-size: 0.9rem;">All flagged faces for this session have been resolved or accepted.</p>
    </div>
    {% endif %}

    <!-- Section 2: Manually Approved Faces -->
    <div style="margin-top: 2.5rem;" id="approved-section">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; flex-wrap: wrap; gap: 0.5rem;">
        <div>
          <h2 style="font-size: 1.25rem; font-weight: 700; color: #86efac; display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem;">
            <span>✓</span> Manually Approved Faces (<span id="approved-count">{{ approved_items|length }}</span>)
          </h2>
          <p style="color: var(--text-muted); font-size: 0.85rem; margin-bottom: 0;">
            Flagged faces that were human-verified and assigned to enrolled students:
          </p>
        </div>
        <span class="badge badge-present" style="padding: 0.3rem 0.65rem; font-size: 0.78rem;">
          Verified
        </span>
      </div>

      <div class="review-grid" id="approved-grid">
        {% for item in approved_items %}
        <div class="review-card approved-card" id="approved-card-{{ item.id }}" style="border-top: 3px solid var(--success);">
          <div class="review-header" style="background: rgba(16, 185, 129, 0.08);">
            <div>
              <span class="badge badge-present" style="background: rgba(16, 185, 129, 0.2); color: var(--success); border: 1px solid var(--success);">✓ Approved</span>
              <span style="font-size: 0.8rem; color: var(--text-muted); margin-left: 0.35rem;">Review #{{ item.id }}</span>
            </div>
            <span style="font-size: 0.75rem; color: var(--text-muted);">{{ item.resolved_at or 'Resolved' }}</span>
          </div>
          <div class="review-body">
            <div class="review-crop-container">
              <img src="/review/{{ item.id }}/chip" class="review-crop" alt="Approved Face Chip">
            </div>
            <div style="font-size: 0.85rem; line-height: 1.6; margin-top: 0.5rem;">
              <div style="font-weight: 700; font-size: 0.95rem; color: var(--text);">
                {{ item.resolved_name or item.resolved_roll_no }}
              </div>
              <div style="font-size: 0.8rem; color: var(--text-muted); font-family: monospace;">
                Roll: <strong>{{ item.resolved_roll_no }}</strong>
              </div>
              <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">
                Reason: {{ item.reason or 'Manual assignment by instructor' }}
              </div>
            </div>
          </div>
          <div class="review-actions" style="margin-top: 0.5rem;">
            <button type="button" class="btn btn-secondary btn-sm" style="width: 100%; font-size: 0.8rem;" id="btn-undo-{{ item.id }}" onclick="undoReviewAssign('{{ item.id }}', '{{ session.id }}')">
              ↩ Undo Approval
            </button>
          </div>
        </div>
        {% endfor %}
      </div>
      <div id="no-approved-msg" style="{% if approved_items %}display: none;{% endif %} text-align: center; padding: 2rem; color: var(--text-muted); border: 1px dashed var(--border); border-radius: 8px; margin-top: 0.5rem;">
        No faces manually approved yet for this session.
      </div>
    </div>
  </main>

  <script>
    window.cardCache = window.cardCache || {};

    async function submitReviewAction(reviewId, action, sessionId) {
      const csrfToken = '{{ csrf_token() }}';
      let rollNo = '';
      let studentName = '';

      if (action === 'assign') {
        const select = document.getElementById('select-roll-' + reviewId);
        if (!select || !select.value) {
          if (select) {
            select.style.borderColor = 'var(--danger)';
            select.focus();
          }
          alert('Please select a student to assign this face.');
          return;
        }
        rollNo = select.value;
        const opt = select.options[select.selectedIndex];
        studentName = opt ? (opt.text.split(' - ')[1] || opt.text) : rollNo;
      }

      const card = document.getElementById('review-card-' + reviewId);
      const assignBtn = document.getElementById('btn-assign-' + reviewId);
      const rejectBtn = document.getElementById('btn-reject-' + reviewId);
      const deferBtn = document.getElementById('btn-defer-' + reviewId);
      if (assignBtn) assignBtn.disabled = true;
      if (rejectBtn) rejectBtn.disabled = true;
      if (deferBtn) deferBtn.disabled = true;
      if (card) card.style.opacity = '0.6';

      try {
        const res = await fetch('/review/' + reviewId + '/resolve', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Requested-With': 'XMLHttpRequest',
            'X-CSRFToken': csrfToken,
            'X-CSRF-Token': csrfToken
          },
          body: JSON.stringify({
            action: action,
            roll_no: rollNo,
            session_id: sessionId,
            csrf_token: csrfToken
          })
        });

        const contentType = res.headers.get("content-type") || "";
        if (!contentType.includes("application/json")) {
          const errorText = await res.text();
          console.error("Non-JSON Server Response:", errorText);
          alert(`Server error (${res.status}): Please check terminal logs.`);
          if (card) card.style.opacity = "1";
          if (assignBtn) assignBtn.disabled = false;
          if (rejectBtn) rejectBtn.disabled = false;
          if (deferBtn) deferBtn.disabled = false;
          return;
        }

        const data = await res.json();
        if (data.success || data.status === 'success') {
          if (action === 'assign') {
            const resolvedName = data.student_name || studentName || rollNo;
            const approvedGrid = document.getElementById('approved-grid');
            const noApprovedMsg = document.getElementById('no-approved-msg');
            if (noApprovedMsg) noApprovedMsg.style.display = 'none';

            const approvedCard = document.createElement('div');
            approvedCard.className = 'review-card approved-card';
            approvedCard.id = 'approved-card-' + reviewId;
            approvedCard.style.borderTop = '3px solid var(--success)';
            approvedCard.innerHTML = `
              <div class="review-header" style="background: rgba(16, 185, 129, 0.08);">
                <div>
                  <span class="badge badge-present" style="background: rgba(16, 185, 129, 0.2); color: var(--success); border: 1px solid var(--success);">✓ Approved</span>
                  <span style="font-size: 0.8rem; color: var(--text-muted); margin-left: 0.35rem;">Review #${reviewId}</span>
                </div>
                <span style="font-size: 0.75rem; color: var(--text-muted);">Just now</span>
              </div>
              <div class="review-body">
                <div class="review-crop-container">
                  <img src="/review/${reviewId}/chip" class="review-crop" alt="Approved Face Chip">
                </div>
                <div style="font-size: 0.85rem; line-height: 1.6; margin-top: 0.5rem;">
                  <div style="font-weight: 700; font-size: 0.95rem; color: var(--text);">
                    ${resolvedName}
                  </div>
                  <div style="font-size: 0.8rem; color: var(--text-muted); font-family: monospace;">
                    Roll: <strong>${rollNo}</strong>
                  </div>
                  <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.25rem;">
                    Reason: Manual assignment by instructor
                  </div>
                </div>
              </div>
              <div class="review-actions" style="margin-top: 0.5rem;">
                <button type="button" class="btn btn-secondary btn-sm" style="width: 100%; font-size: 0.8rem;" id="btn-undo-${reviewId}" onclick="undoReviewAssign('${reviewId}', '${sessionId}')">
                  ↩ Undo Approval
                </button>
              </div>
            `;
            if (approvedGrid) {
              approvedGrid.prepend(approvedCard);
            }
            const appCnt = document.getElementById('approved-count');
            if (appCnt) appCnt.textContent = parseInt(appCnt.textContent || '0') + 1;
          }

          if (card) {
            window.cardCache[reviewId] = card.outerHTML;
            card.style.transition = 'all 0.3s ease';
            card.style.opacity = '0';
            card.style.transform = 'scale(0.9)';
            setTimeout(() => {
              card.remove();
              const pCnt = document.getElementById('pending-count');
              if (pCnt) {
                const newCnt = Math.max(0, parseInt(pCnt.textContent || '1') - 1);
                pCnt.textContent = newCnt;
                if (newCnt === 0) {
                  const pGrid = document.getElementById('pending-grid');
                  if (pGrid) {
                    pGrid.innerHTML = '<div class="card" id="no-pending-box" style="text-align: center; padding: 2.5rem; grid-column: 1 / -1;"><h3 style="color: var(--success); margin-bottom: 0.5rem;">🎉 No Pending Reviews!</h3><p style="color: var(--text-muted); font-size: 0.9rem;">All flagged faces for this session have been resolved or accepted.</p></div>';
                  }
                }
              }
            }, 300);
          }
        } else {
          alert('Error resolving face: ' + (data.error || 'Server error'));
          if (card) card.style.opacity = '1';
          if (assignBtn) assignBtn.disabled = false;
          if (rejectBtn) rejectBtn.disabled = false;
          if (deferBtn) deferBtn.disabled = false;
        }
      } catch (err) {
        console.error(err);
        alert('Request failed: ' + err);
        if (card) card.style.opacity = '1';
        if (assignBtn) assignBtn.disabled = false;
        if (rejectBtn) rejectBtn.disabled = false;
        if (deferBtn) deferBtn.disabled = false;
      }
    }

    async function undoReviewAssign(reviewId, sessionId) {
      const csrfToken = '{{ csrf_token() }}';
      const appCard = document.getElementById('approved-card-' + reviewId);
      const undoBtn = document.getElementById('btn-undo-' + reviewId);
      if (undoBtn) undoBtn.disabled = true;
      if (appCard) appCard.style.opacity = '0.5';

      try {
        const res = await fetch('/review/' + reviewId + '/unassign', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Requested-With': 'XMLHttpRequest',
            'X-CSRFToken': csrfToken,
            'X-CSRF-Token': csrfToken
          },
          body: JSON.stringify({
            csrf_token: csrfToken
          })
        });

        const data = await res.json();
        if (data.success || data.status === 'success') {
          if (appCard) {
            appCard.style.transition = 'all 0.3s ease';
            appCard.style.opacity = '0';
            appCard.style.transform = 'scale(0.9)';
            setTimeout(() => {
              appCard.remove();
              const appCnt = document.getElementById('approved-count');
              if (appCnt) {
                const newAppCnt = Math.max(0, parseInt(appCnt.textContent || '1') - 1);
                appCnt.textContent = newAppCnt;
                if (newAppCnt === 0) {
                  const noAppMsg = document.getElementById('no-approved-msg');
                  if (noAppMsg) noAppMsg.style.display = 'block';
                }
              }
            }, 300);
          }

          let pendingGrid = document.getElementById('pending-grid');
          const noPendBox = document.getElementById('no-pending-box');
          if (noPendBox) noPendBox.remove();

          if (!pendingGrid) {
            pendingGrid = document.createElement('div');
            pendingGrid.className = 'review-grid';
            pendingGrid.id = 'pending-grid';
            const heading = document.querySelector('h2');
            if (heading && heading.nextSibling) {
              heading.parentNode.insertBefore(pendingGrid, heading.nextSibling);
            }
          }

          if (window.cardCache && window.cardCache[reviewId]) {
            const tempDiv = document.createElement('div');
            tempDiv.innerHTML = window.cardCache[reviewId];
            const restoredCard = tempDiv.firstElementChild;
            restoredCard.style.opacity = '1';
            const aBtn = restoredCard.querySelector('#btn-assign-' + reviewId);
            if (aBtn) aBtn.disabled = false;
            const rBtn = restoredCard.querySelector('#btn-reject-' + reviewId);
            if (rBtn) rBtn.disabled = false;
            const dBtn = restoredCard.querySelector('#btn-defer-' + reviewId);
            if (dBtn) dBtn.disabled = false;
            pendingGrid.prepend(restoredCard);
          } else {
            const newCard = document.createElement('div');
            newCard.className = 'review-card';
            newCard.id = 'review-card-' + reviewId;
            newCard.innerHTML = `
              <div class="review-header">
                <div>
                  <span class="badge badge-review">REOPENED</span>
                  <span style="font-size: 0.8rem; color: var(--text-muted); margin-left: 0.35rem;">Review #${reviewId}</span>
                </div>
                <a href="/photo/${reviewId}" target="_blank" class="btn btn-secondary btn-sm" style="font-size: 0.7rem;">
                  View Full Photo ↗
                </a>
              </div>
              <div class="review-body">
                <div class="review-crop-container">
                  <img src="/review/${reviewId}/chip" class="review-crop" alt="Flagged Face Crop">
                </div>
                <div style="font-size: 0.85rem; line-height: 1.6; margin-top: 0.35rem;">
                  <div><strong>Status:</strong> Returned to pending review</div>
                </div>
              </div>
              <div class="review-actions">
                <div style="display: flex; gap: 0.35rem;">
                  <select class="form-control" style="padding: 0.35rem; font-size: 0.8rem;" id="select-roll-${reviewId}">
                    <option value="" disabled selected>Select Student...</option>
                    {% for s in students %}
                      <option value="{{ s.roll_no }}">{{ s.roll_no }} - {{ s.name }}</option>
                    {% endfor %}
                  </select>
                  <button type="button" class="btn btn-success btn-sm" id="btn-assign-${reviewId}" onclick="submitReviewAction('${reviewId}', 'assign', '${sessionId}')">
                    Assign
                  </button>
                </div>
                <div style="display: flex; gap: 0.35rem; margin-top: 0.25rem;">
                  <button type="button" class="btn btn-danger btn-sm" style="flex: 1;" id="btn-reject-${reviewId}" onclick="submitReviewAction('${reviewId}', 'reject', '${sessionId}')">
                    Reject
                  </button>
                </div>
              </div>
            `;
            pendingGrid.prepend(newCard);
          }

          const pCnt = document.getElementById('pending-count');
          if (pCnt) {
            pCnt.textContent = parseInt(pCnt.textContent || '0') + 1;
          }
        } else {
          alert('Error rolling back approval: ' + (data.error || 'Server error'));
          if (undoBtn) undoBtn.disabled = false;
          if (appCard) appCard.style.opacity = '1';
        }
      } catch (err) {
        console.error(err);
        alert('Request failed: ' + err);
        if (undoBtn) undoBtn.disabled = false;
        if (appCard) appCard.style.opacity = '1';
      }
    }
  </script>
</body>
</html>
"""

@app.route("/session/<int:session_id>/review")
@login_required
def review_contact_sheet(session_id: int):
    conn = get_db()
    sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
    if not sess_row:
        abort(404, description=f"Session #{session_id} not found.")

    items = db.get_unresolved_needs_review(session_id, APP_CONFIG["db_path"])
    for item in items:
        item["source_photo_name"] = os.path.basename(item["source_photo_path"])

    students = conn.execute("SELECT roll_no, name FROM students ORDER BY roll_no ASC;").fetchall()

    # Pre-populate manually approved faces
    approved_items = conn.execute(
        """
        SELECT nr.*, s.name as resolved_name
        FROM needs_review nr
        LEFT JOIN students s ON nr.resolved_roll_no = s.roll_no
        WHERE nr.session_id = ? AND nr.status = 'RESOLVED'
        ORDER BY nr.resolved_at DESC, nr.id DESC;
        """,
        (session_id,)
    ).fetchall()

    return render_template_string(
        REVIEW_CONTACT_SHEET_HTML,
        css=BASE_CSS,
        session=sess_row,
        items=items,
        students=students,
        approved_items=approved_items,
    )


# -----------------------------------------------------------------------------
# Review Actions: Assign, Defer, Reject, and Resolve
# -----------------------------------------------------------------------------

@app.route("/review/<int:review_id>/resolve", methods=["POST"])
@login_required
def action_resolve_review(review_id: int):
    """
    Unified endpoint to resolve a flagged face review item.
    Always returns JSON response (never redirect or rendered HTML).
    Verification remarks are optional; defaults to 'Manual assignment by instructor' or 'Manual reject by instructor'.
    Commits action, previous state, new state, and reason to audit_log.
    """
    try:
        req_json = request.get_json(silent=True) or {}
        action = (request.form.get("action") or req_json.get("action") or "").strip().lower()
        reason = (request.form.get("reason") or req_json.get("reason") or "").strip()
        roll_no = (request.form.get("roll_no") or req_json.get("roll_no") or "").strip()
        session_id_val = request.form.get("session_id") or req_json.get("session_id")

        conn = get_db()
        item = conn.execute("SELECT * FROM needs_review WHERE id = ?;", (review_id,)).fetchone()
        if not item:
            return jsonify({"success": False, "error": f"Review item #{review_id} not found."}), 404

        session_id = session_id_val or item["session_id"]
        if not action:
            action = "assign" if roll_no else "reject"

        if action == "assign":
            if not roll_no:
                return jsonify({"success": False, "error": "Roll number is required for assignment."}), 400

            if not reason:
                reason = "Manual assignment by instructor"

            st_row = conn.execute("SELECT name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
            student_name = st_row["name"] if st_row else roll_no

            db.resolve_needs_review_assigned(
                review_id=review_id,
                session_id=session_id,
                roll_no=roll_no,
                reason=reason,
                performed_by="admin",
                db_path=APP_CONFIG["db_path"],
            )
            flash(f"Face #{review_id} successfully assigned to {roll_no} (Attendance marked PRESENT, manual=1).", "success")
            return jsonify({
                "success": True,
                "status": "success",
                "action": "assign",
                "review_id": review_id,
                "roll_no": roll_no,
                "student_name": student_name,
                "reason": reason,
                "chip_url": f"/review/{review_id}/chip",
            }), 200

        elif action == "reject":
            if not reason:
                reason = "Manual reject by instructor"

            emb = None
            if item["source_photo_path"] and os.path.exists(item["source_photo_path"]):
                try:
                    from models import get_models
                    models = get_models()
                    img = cv2.imread(item["source_photo_path"])
                    if img is not None:
                        fb = (item["face_x"], item["face_y"], item["face_w"], item["face_h"])
                        chip = models.align_face(img, fb)
                        feat = models.recognizer.extract_embedding(chip).flatten().astype(np.float32)
                        norm = np.linalg.norm(feat)
                        if norm > 1e-6:
                            emb = feat / norm
                except Exception:
                    pass

            db.resolve_needs_review_rejected(
                review_id=review_id,
                session_id=session_id,
                reason=reason,
                embedding=emb,
                performed_by="admin",
                db_path=APP_CONFIG["db_path"],
            )
            flash(f"Face #{review_id} rejected as visitor/impostor (stored into rejected_faces & audit_log).", "success")
            return jsonify({
                "success": True,
                "status": "success",
                "action": "reject",
                "review_id": review_id,
                "reason": reason,
            }), 200

        elif action == "defer":
            flash(f"Review #{review_id} deferred.", "success")
            return jsonify({
                "success": True,
                "status": "success",
                "action": "defer",
                "review_id": review_id,
            }), 200

        else:
            return jsonify({
                "success": False,
                "error": f"Invalid action '{action}'. Must be 'assign', 'reject', or 'defer'."
            }), 400

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/session/<int:session_id>/review/<int:review_id>/assign", methods=["POST"])
@login_required
def action_assign(session_id: int, review_id: int):
    try:
        req_json = request.get_json(silent=True) or {}
        roll_no = (request.form.get("roll_no") or req_json.get("roll_no") or "").strip()
        reason = (request.form.get("reason") or req_json.get("reason") or "").strip()
        if not roll_no:
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"success": False, "error": "Roll number is required."}), 400
            flash("Roll number is required.", "error")
            return redirect(url_for("review_contact_sheet", session_id=session_id))

        if not reason:
            reason = "Manual assignment by instructor"

        st_row = get_db().execute("SELECT name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
        student_name = st_row["name"] if st_row else roll_no

        db.resolve_needs_review_assigned(
            review_id=review_id,
            session_id=session_id,
            roll_no=roll_no,
            reason=reason,
            performed_by="admin",
            db_path=APP_CONFIG["db_path"],
        )
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({
                "success": True,
                "status": "success",
                "action": "assign",
                "review_id": review_id,
                "roll_no": roll_no,
                "student_name": student_name,
                "reason": reason,
                "chip_url": f"/review/{review_id}/chip"
            }), 200
        flash(f"Face #{review_id} successfully assigned to {roll_no} (Attendance marked PRESENT, manual=1).", "success")
        return redirect(url_for("review_contact_sheet", session_id=session_id))
    except Exception as e:
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": str(e)}), 500
        flash(f"Error assigning face #{review_id}: {e}", "error")
        return redirect(url_for("review_contact_sheet", session_id=session_id))


@app.route("/session/<int:session_id>/review/<int:review_id>/defer", methods=["POST"])
@login_required
def action_defer(session_id: int, review_id: int):
    # Defer makes NO database write — stays UNRESOLVED per spec
    flash(f"Review item #{review_id} was deferred (remains UNRESOLVED in review queue).", "success")
    return redirect(url_for("review_contact_sheet", session_id=session_id))


@app.route("/session/<int:session_id>/review/<int:review_id>/reject", methods=["POST"])
@login_required
def action_reject(session_id: int, review_id: int):
    reason = request.form.get("reason", "").strip()
    if not reason:
        reason = "Manual reject by instructor"

    try:
        # Extract face embedding if possible for feedstock
        item = db.get_needs_review_item(review_id, APP_CONFIG["db_path"])
        emb = None
        if item and os.path.exists(item["source_photo_path"]):
            try:
                from models import get_models
                models = get_models()
                img = cv2.imread(item["source_photo_path"])
                if img is not None:
                    fb = (item["face_x"], item["face_y"], item["face_w"], item["face_h"])
                    chip = models.align_face(img, fb)
                    feat = models.recognizer.extract_embedding(chip).flatten().astype(np.float32)
                    norm = np.linalg.norm(feat)
                    if norm > 1e-6:
                        emb = feat / norm
            except Exception:
                pass

        db.resolve_needs_review_rejected(
            review_id=review_id,
            session_id=session_id,
            reason=reason,
            embedding=emb,
            performed_by="admin",
            db_path=APP_CONFIG["db_path"],
        )
        flash(f"Face #{review_id} rejected as visitor/impostor (stored into rejected_faces & audit_log).", "success")
    except Exception as e:
        flash(f"Error rejecting face #{review_id}: {e}", "error")

    return redirect(url_for("review_contact_sheet", session_id=session_id))


@app.route("/review/<int:review_id>/unassign", methods=["POST"])
@login_required
def unassign_review(review_id: int):
    """
    Rolls back an approved review item:
    - Deletes corresponding attendance record from attendance for this session.
    - Resets needs_review.status = 'PENDING'.
    - Deletes any embedding with source IN ('review_approval', 'review_confirmed') tied to this review item.
    - Records 'MANUAL_UNASSIGN' in audit_log.
    - Returns JSON with success: True and updated session metrics (present, review, absent).
    """
    try:
        res = db.unassign_review_item(review_id=review_id, performed_by="admin", db_path=APP_CONFIG["db_path"])
        return jsonify({
            "success": True,
            "status": "success",
            "present": res["present"],
            "review": res["review"],
            "absent": res["absent"],
            "confirmed_present": res["confirmed_present"],
            "to_be_verified": res["to_be_verified"],
            "derived_absent": res["derived_absent"],
            "review_id": review_id,
            "session_id": res["session_id"],
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/session/<int:session_id>/student/<roll_no>/mark_present", methods=["POST"])
@login_required
def mark_student_present(session_id: int, roll_no: str):
    """
    Directly marks a student (e.g. from zero-candidate cards) as PRESENT (manual=1).
    Does not require a reason parameter; automatically populates
    'Manual override (zero-candidate)' to maintain audit log integrity.
    """
    conn = get_db()
    st = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
    if not st:
        abort(404, description=f"Student '{roll_no}' not found.")

    student_ref_id = st["student_ref_id"]
    req_json = request.get_json(silent=True) or {}
    reason = request.form.get("reason") or req_json.get("reason", "")
    reason = reason.strip() if (reason and reason.strip()) else "Manual override (zero-candidate)"

    prev_att = conn.execute(
        "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
        (session_id, student_ref_id)
    ).fetchone()
    prev_status = prev_att["status"] if prev_att else "UNRECORDED"

    with conn:
        conn.execute(
            """
            INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP, 1.0, 'PRESENT', 1)
            ON CONFLICT(session_id, student_ref_id) DO UPDATE SET
                status = 'PRESENT',
                manual = 1,
                timestamp = CURRENT_TIMESTAMP;
            """,
            (session_id, roll_no, student_ref_id)
        )
        conn.execute(
            """
            INSERT INTO audit_log (
                session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
            ) VALUES (?, 'MANUAL_ATTENDANCE_OVERRIDE', 'STUDENT', ?, ?, 'status=PRESENT,manual=1', ?, 'admin');
            """,
            (session_id, roll_no, f"status={prev_status}", reason)
        )

    # Re-calculate counts
    confirmed_present = conn.execute(
        "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
        (session_id,)
    ).fetchone()["cnt"]
    to_be_verified = conn.execute(
        "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
        (session_id,)
    ).fetchone()["cnt"]
    total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
    derived_absent = max(0, total_enrolled - (confirmed_present + to_be_verified))

    if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or not request.form.get("redirect"):
        return jsonify({
            "status": "success",
            "roll_no": roll_no,
            "session_id": session_id,
            "name": st["name"],
            "confirmed_present": confirmed_present,
            "to_be_verified": to_be_verified,
            "derived_absent": derived_absent,
            "message": f"{roll_no} ({st['name']}) marked PRESENT.",
        }), 200

    flash(f"Student {roll_no} ({st['name']}) marked PRESENT.", "success")
    return redirect(url_for("session_sheet", session_id=session_id))


@app.route("/session/<int:session_id>/student/<roll_no>/unmark_present", methods=["POST"])
@login_required
def unmark_student_present_route(session_id: int, roll_no: str):
    """
    Rolls back attendance marking for a student in a session:
    - Deletes the student's attendance row for this session.
    - Records 'MANUAL_UNMARK_PRESENT' in audit_log.
    - Returns JSON with updated session metrics.
    """
    try:
        res = db.unmark_student_present(session_id=session_id, roll_no=roll_no, performed_by="admin", db_path=APP_CONFIG["db_path"])
        return jsonify({
            "success": True,
            "status": "success",
            "present": res["present"],
            "review": res["review"],
            "absent": res["absent"],
            "confirmed_present": res["confirmed_present"],
            "to_be_verified": res["to_be_verified"],
            "derived_absent": res["derived_absent"],
            "session_id": session_id,
            "roll_no": roll_no,
        }), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# -----------------------------------------------------------------------------
# Route: Manual Attendance Edit (POST /session/<id>/attendance/edit)
# -----------------------------------------------------------------------------

@app.route("/session/<int:session_id>/attendance/edit", methods=["POST"])
@login_required
def edit_attendance(session_id: int):
    roll_no = request.form.get("roll_no", "").strip()
    new_status = request.form.get("new_status", "PRESENT").strip()
    reason = request.form.get("reason", "").strip()

    if not roll_no:
        flash("Roll number is required.", "error")
        return redirect(url_for("session_sheet", session_id=session_id))
    if not reason:
        reason = "Manual override by instructor"

    try:
        db.update_attendance_manual(
            session_id=session_id,
            roll_no=roll_no,
            new_status=new_status,
            reason=reason,
            performed_by="admin",
            db_path=APP_CONFIG["db_path"],
        )
        flash(f"Attendance for {roll_no} updated to {new_status} (marked manual=1).", "success")
    except Exception as e:
        flash(f"Failed to update attendance: {e}", "error")

    return redirect(url_for("session_sheet", session_id=session_id))


# -----------------------------------------------------------------------------
# Route: Streamed CSV Export (GET /session/<id>/export and /session/<id>/export-csv)
# -----------------------------------------------------------------------------

@app.route("/session/<int:session_id>/export")
@app.route("/session/<int:session_id>/export-csv")
@login_required
def export_csv(session_id: int):
    conn = get_db()
    sess = conn.execute("SELECT session_name, session_date FROM sessions WHERE id = ?;", (session_id,)).fetchone()
    if not sess:
        abort(404, description="Session not found.")

    date_str = str(sess["session_date"] or datetime.date.today().isoformat())
    filename = f"attendance_session_{session_id}_{date_str}.csv"
    headers = {
        "Content-Disposition": f"attachment; filename={filename}",
        "Content-Type": "text/csv; charset=utf-8",
    }
    return Response(db.stream_session_export_csv(session_id, APP_CONFIG["db_path"]), headers=headers)


# -----------------------------------------------------------------------------
# Route: Dynamic Crop & Photo Serving
# -----------------------------------------------------------------------------

@app.route("/review/<int:review_id>/chip")
@app.route("/crop/<int:review_id>")
@login_required
def serve_review_chip(review_id: int):
    """
    Serves the detected face crop BLOB from needs_review.face_chip as image/jpeg.
    If face_chip is not yet stored, dynamically extracts it from source_photo_path,
    caches it into needs_review.face_chip, and streams the JPEG bytes.
    """
    conn = get_db()
    cols = [c[1] for c in conn.execute("PRAGMA table_info(needs_review);").fetchall()]
    has_chip_col = "face_chip" in cols

    row = conn.execute(
        f"SELECT id, session_id, source_photo_path, face_x, face_y, face_w, face_h {', face_chip' if has_chip_col else ''} FROM needs_review WHERE id = ?;",
        (review_id,)
    ).fetchone()

    if not row:
        abort(404, description=f"Review item #{review_id} not found.")

    if has_chip_col and row["face_chip"]:
        return Response(row["face_chip"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    src_path = row["source_photo_path"]
    chip_bytes = None

    if src_path and os.path.exists(src_path):
        ext = os.path.splitext(src_path)[1].lower()
        read_path = src_path
        temp_file = None
        if ext in [".heic", ".hif"]:
            tfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temp_file = tfile.name
            tfile.close()
            cmd = ["/usr/bin/sips", "-s", "format", "jpeg", src_path, "--out", temp_file]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            read_path = temp_file

        try:
            img = cv2.imread(read_path)
            if img is not None:
                fx, fy, fw, fh = row["face_x"], row["face_y"], row["face_w"], row["face_h"]
                h, w = img.shape[:2]
                pad_x = int(fw * 0.15)
                pad_y = int(fh * 0.15)
                x1 = max(0, fx - pad_x)
                y1 = max(0, fy - pad_y)
                x2 = min(w, fx + fw + pad_x)
                y2 = min(h, fy + fh + pad_y)
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    success, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if success:
                        chip_bytes = buffer.tobytes()
        except Exception:
            pass
        finally:
            if temp_file and os.path.exists(temp_file):
                os.remove(temp_file)

    if chip_bytes is None:
        placeholder = np.zeros((112, 112, 3), dtype=np.uint8)
        placeholder[:] = (35, 30, 25)
        cv2.circle(placeholder, (56, 45), 20, (140, 130, 120), -1)
        cv2.ellipse(placeholder, (56, 95), (32, 22), 0, 0, 360, (140, 130, 120), -1)
        _, enc = cv2.imencode(".jpg", placeholder, [cv2.IMWRITE_JPEG_QUALITY, 85])
        chip_bytes = enc.tobytes()

    if has_chip_col and chip_bytes:
        try:
            with conn:
                conn.execute("UPDATE needs_review SET face_chip = ? WHERE id = ?;", (chip_bytes, review_id))
        except Exception:
            pass

    return Response(chip_bytes, mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.route("/photo/<int:review_id>")
@login_required
def view_photo(review_id: int):
    """Serves the full source photo for a review item."""
    item = db.get_needs_review_item(review_id, APP_CONFIG["db_path"])
    if not item:
        abort(404)
    src_path = item["source_photo_path"]
    if not os.path.exists(src_path):
        abort(404)

    ext = os.path.splitext(src_path)[1].lower()
    read_path = src_path
    temp_file = None
    if ext in [".heic", ".hif"]:
        tfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp_file = tfile.name
        tfile.close()
        cmd = ["/usr/bin/sips", "-s", "format", "jpeg", src_path, "--out", temp_file]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        read_path = temp_file

    try:
        img = cv2.imread(read_path)
        if img is None:
            abort(500)

        # Draw bounding box on full photo for immediate context
        fx, fy, fw, fh = item["face_x"], item["face_y"], item["face_w"], item["face_h"]
        display_img = img.copy()
        cv2.rectangle(display_img, (fx, fy), (fx + fw, fy + fh), (0, 165, 255), 4)

        success, buffer = cv2.imencode(".jpg", display_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            abort(500)
        return Response(buffer.tobytes(), mimetype="image/jpeg")
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


# -----------------------------------------------------------------------------
# Route: Student Enrollment Template
# -----------------------------------------------------------------------------

ENROLL_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Student Enrollment | Face Attendance</title>
  <style>{{ css|safe }}</style>
</head>
<body>
  <header>
    <div class="header-title">Face Attendance Dashboard</div>
    <div class="nav-links">
      <a href="/sessions">Sessions</a>
      <a href="/session/new">New Session</a>
      <a href="/enroll" class="active">Enroll Student</a>
      <a href="/logout">Logout</a>
    </div>
  </header>

  <main>
    <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 1.5rem; flex-wrap: wrap; gap: 0.5rem;">
      <div>
        <h1 style="font-size: 1.75rem; font-weight: 800;">Student Biometric Enrollment</h1>
        <p style="color: var(--text-muted); font-size: 0.9rem;">
          In-memory YuNet Face Detection + SFace 128-d Embedding Extraction &bull; Strictly Offline-First
        </p>
      </div>
      <div>
        <span class="badge badge-present">Gallery: {{ total_students }} Students ({{ total_students * 5 }} Templates)</span>
      </div>
    </div>

    <!-- Flash Messages -->
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for cat, msg in messages %}
          <div class="flash-msg flash-{{ 'success' if cat == 'success' else 'error' }}">{{ msg }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <div id="alert-box" class="flash-msg" style="display: none;"></div>

    <div class="enroll-container">
      <!-- Left Column: Enrollment Form & Intake Widget -->
      <div class="card">
        <h2 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 0.5rem;">
          <span>👤</span> Enroll New Student
        </h2>

        <form id="enroll-form" method="POST" action="/enroll" enctype="multipart/form-data" onsubmit="handleEnrollSubmit(event)">
          <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="roll_no">Roll Number <span style="color: var(--danger);">*</span></label>
              <input type="text" id="roll_no" name="roll_no" class="form-control" placeholder="e.g. CS11" required autofocus style="text-transform: uppercase;">
            </div>
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="name">Student Full Name <span style="color: var(--danger);">*</span></label>
              <input type="text" id="name" name="name" class="form-control" placeholder="e.g. Ananya Sharma" required>
            </div>
          </div>

          <div style="margin-top: 1.5rem; margin-bottom: 0.75rem;">
            <label class="form-label" style="font-size: 0.95rem; font-weight: 700; color: var(--text);">
              Face Intake (Exactly 5 Captures Required)
            </label>
            <p style="color: var(--text-muted); font-size: 0.8rem; margin-bottom: 0.75rem;">
              Capture 5 distinct shots with slight pose/angle variation for high intra-identity accuracy.
            </p>
          </div>

          <!-- Intake Mode Tabs -->
          <div class="tab-bar">
            <button type="button" id="tab-btn-file" class="tab-btn active" onclick="switchTab('file')">
              <span>📁</span> File Upload
            </button>
            <button type="button" id="tab-btn-cam" class="tab-btn" onclick="switchTab('webcam')">
              <span>📷</span> Live Webcam
            </button>
          </div>

          <!-- Tab 1: File Upload Dropzone -->
          <div id="panel-file" class="tab-panel active">
            <div class="dropzone-box" id="dropzone" onclick="document.getElementById('photo-input').click()">
              <input type="file" id="photo-input" multiple accept="image/*,.heic,.HEIC" style="display: none;" onchange="handleFiles(this.files)">
              <div style="font-size: 2rem; margin-bottom: 0.5rem;">📂</div>
              <p style="font-weight: 600; font-size: 0.95rem; margin-bottom: 0.25rem;">
                Drop 5 photos here or <span style="color: var(--primary); text-decoration: underline;">click to browse</span>
              </p>
              <p style="color: var(--text-muted); font-size: 0.8rem;">
                Supports JPG, PNG, WebP, or iPhone HEIC &bull; Select multiple files at once
              </p>
            </div>
          </div>

          <!-- Tab 2: Live Webcam Widget -->
          <div id="panel-cam" class="tab-panel">
            <div class="webcam-wrapper">
              <div class="webcam-viewport">
                <video id="webcam-video" autoplay playsinline muted></video>
                <div class="face-oval">
                  <div class="face-oval-prompt">Align Face Inside</div>
                </div>
                <div id="webcam-countdown" style="position: absolute; font-size: 3.5rem; font-weight: 900; color: #fff; text-shadow: 0 0 10px rgba(0,0,0,0.8); display: none; align-items: center; justify-content: center; width: 100%; height: 100%; pointer-events: none;">3</div>
                <div id="webcam-overlay-msg" class="webcam-overlay-msg">
                  Camera inactive. Click 'Start Camera' below.
                </div>
              </div>

              <div class="webcam-actions">
                <button type="button" id="btn-toggle-cam" class="btn btn-primary btn-sm" onclick="toggleCamera()">
                  Start Camera
                </button>
                <button type="button" id="btn-snap-single" class="btn btn-secondary btn-sm" onclick="snapSingle()" disabled>
                  📸 Capture Frame
                </button>
                <button type="button" id="btn-snap-burst" class="btn btn-warning btn-sm" onclick="startBurstMode()" disabled>
                  ⚡ Auto 5-Burst Sequence
                </button>
              </div>
              <canvas id="webcam-canvas" style="display: none;"></canvas>
            </div>
          </div>

          <!-- 5 Capture Slots -->
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
            <div id="slot-counter-text" style="font-size: 0.85rem; font-weight: 700; color: var(--text-muted);">
              0 of 5 photos captured
            </div>
            <button type="button" class="btn btn-secondary btn-sm" onclick="clearAllSlots()" style="font-size: 0.72rem; padding: 0.15rem 0.5rem;">
              Clear All Slots
            </button>
          </div>

          <div class="progress-container" style="background: rgba(15, 23, 42, 0.8); border: 1px solid var(--border); border-radius: 9999px; height: 6px; overflow: hidden; margin-bottom: 1rem;">
            <div id="slot-progress-bar" class="progress-bar" style="background: var(--primary); height: 100%; width: 0%; transition: width 0.3s ease;"></div>
          </div>

          <div class="slots-grid">
            {% for i in range(5) %}
            <div class="slot-card" id="slot-card-{{ i }}" onclick="targetSlot({{ i }})">
              <span class="slot-title">Shot #{{ i + 1 }}</span>
              <img id="slot-img-{{ i }}" class="slot-thumb" alt="Capture #{{ i + 1 }}">
              <div class="slot-empty-icon">
                <span style="font-size: 1.25rem; opacity: 0.5;">📷</span>
                <span>Slot {{ i + 1 }}</span>
              </div>
              <button type="button" class="slot-del-btn" id="slot-del-{{ i }}" onclick="removeSlot({{ i }}, event)" title="Remove this photo">&times;</button>
            </div>
            {% endfor %}
          </div>

          <!-- Quality Gates Box -->
          <div class="quality-box">
            <strong style="color: var(--primary); font-size: 0.85rem;">🛡️ Automated Quality Gates Enforced:</strong>
            <div class="quality-pills">
              <span class="q-pill">Single Face Asserted</span>
              <span class="q-pill">Min Width &ge; {{ min_face_px }}px</span>
              <span class="q-pill">Laplacian Blur Var &ge; {{ blur_threshold }}</span>
              <span class="q-pill">5x5 Cosine Similarity &ge; 0.50</span>
            </div>
          </div>

          <!-- Submit Button -->
          <button type="submit" id="btn-submit-enroll" class="btn btn-success" style="width: 100%; padding: 0.75rem; font-size: 1rem;" disabled>
            Verify Quality & Enroll Student
          </button>
        </form>
      </div>

      <!-- Right Column: Gallery of Enrolled Students -->
      <div>
        <div class="kpi-grid" style="grid-template-columns: repeat(2, 1fr); margin-bottom: 1rem;">
          <div class="kpi-card" style="padding: 1rem;">
            <div class="kpi-label">Enrolled Students</div>
            <div class="kpi-num" style="font-size: 1.8rem; color: var(--primary);">{{ total_students }}</div>
          </div>
          <div class="kpi-card" style="padding: 1rem;">
            <div class="kpi-label">128-d Templates</div>
            <div class="kpi-num" style="font-size: 1.8rem; color: var(--success);">{{ total_students * 5 }}</div>
          </div>
        </div>

        <div class="card">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <h2 style="font-size: 1.15rem; font-weight: 700;">Student Gallery</h2>
            <span style="font-size: 0.78rem; color: var(--text-muted);">{{ total_students }} Registered</span>
          </div>

          <div style="margin-bottom: 1rem;">
            <input type="text" id="gallery-search" class="form-control" placeholder="Search students by roll or name..." oninput="filterGallery()" style="font-size: 0.85rem; padding: 0.45rem 0.65rem;">
          </div>

          {% if students %}
          <div style="max-height: 520px; overflow-y: auto;">
            <table>
              <thead>
                <tr>
                  <th style="width: 52px;">Photo</th>
                  <th>Student Info</th>
                  <th>Enrolled</th>
                  <th style="text-align: right;">Action</th>
                </tr>
              </thead>
              <tbody id="gallery-tbody">
                {% for s in students %}
                <tr class="gallery-row" id="student-row-{{ s.roll_no }}">
                  <td>
                    <img src="/student/{{ s.roll_no }}/thumbnail" class="student-avatar" alt="{{ s.name }}" onerror="this.src='data:image/svg+xml;utf8,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'44\\' height=\\'44\\'><rect width=\\'100%\\' height=\\'100%\\' fill=\\'%23334155\\'/><text x=\\'50%\\' y=\\'55%\\' fill=\\'%2394a3b8\\' font-size=\\'14\\' text-anchor=\\'middle\\' dominant-baseline=\\'middle\\'>👤</text></svg>'">
                  </td>
                  <td>
                    <div style="font-weight: 700; color: var(--primary); font-size: 0.9rem;">{{ s.roll_no }}</div>
                    <div style="font-size: 0.85rem; color: var(--text);">{{ s.name }}</div>
                  </td>
                  <td style="font-size: 0.75rem; color: var(--text-muted);">
                    {{ s.created_at[:10] if s.created_at else 'Active' }}
                  </td>
                  <td style="text-align: right;">
                    <form method="POST" action="/student/{{ s.roll_no }}/delete" style="display: inline; margin: 0;" onsubmit="return confirmDelete('{{ s.roll_no }}', '{{ s.name }}');">
                      <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                      <button type="submit" class="btn btn-danger btn-sm" style="padding: 0.2rem 0.5rem; font-size: 0.72rem;">Delete</button>
                    </form>
                  </td>
                </tr>
                {% endfor %}
              </tbody>
            </table>
          </div>
          {% else %}
          <div style="text-align: center; padding: 2.5rem 1rem; color: var(--text-muted);">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎓</div>
            <p style="font-weight: 600;">No students enrolled yet.</p>
            <p style="font-size: 0.8rem; margin-top: 0.25rem;">Use the intake form on the left to enroll your first student.</p>
          </div>
          {% endif %}
        </div>
      </div>
    </div>
  </main>

  <script>
    const TOTAL_SLOTS = 5;
    const slots = [null, null, null, null, null];
    let mediaStream = null;
    let currentTargetSlot = 0;

    function switchTab(tab) {
      const tabBtnFile = document.getElementById("tab-btn-file");
      const tabBtnCam = document.getElementById("tab-btn-cam");
      const panelFile = document.getElementById("panel-file");
      const panelCam = document.getElementById("panel-cam");

      if (tab === "file") {
        tabBtnFile.classList.add("active");
        tabBtnCam.classList.remove("active");
        panelFile.classList.add("active");
        panelCam.classList.remove("active");
      } else {
        tabBtnCam.classList.add("active");
        tabBtnFile.classList.remove("active");
        panelCam.classList.add("active");
        panelFile.classList.remove("active");
        if (!mediaStream) {
          startCamera();
        }
      }
    }

    async function startCamera() {
      const video = document.getElementById("webcam-video");
      const overlay = document.getElementById("webcam-overlay-msg");
      const toggleBtn = document.getElementById("btn-toggle-cam");

      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
          audio: false
        });
        video.srcObject = mediaStream;
        overlay.textContent = "Camera active. Align face inside the guide oval.";
        toggleBtn.textContent = "Stop Camera";
        toggleBtn.classList.remove("btn-primary");
        toggleBtn.classList.add("btn-secondary");
        document.getElementById("btn-snap-single").disabled = false;
        document.getElementById("btn-snap-burst").disabled = false;
      } catch (err) {
        overlay.textContent = "Camera error: " + (err.message || "Permission denied or no webcam found.");
        showAlert("Camera access error: " + (err.message || "Permission denied"), "error");
      }
    }

    function stopCamera() {
      const video = document.getElementById("webcam-video");
      const overlay = document.getElementById("webcam-overlay-msg");
      const toggleBtn = document.getElementById("btn-toggle-cam");

      if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
      }
      if (video) video.srcObject = null;
      overlay.textContent = "Camera preview stopped.";
      toggleBtn.textContent = "Start Camera";
      toggleBtn.classList.add("btn-primary");
      toggleBtn.classList.remove("btn-secondary");
      document.getElementById("btn-snap-single").disabled = true;
      document.getElementById("btn-snap-burst").disabled = true;
    }

    function toggleCamera() {
      if (mediaStream) {
        stopCamera();
      } else {
        startCamera();
      }
    }

    function captureCurrentFrame() {
      const video = document.getElementById("webcam-video");
      if (!video || !video.videoWidth || !video.videoHeight) return null;

      const canvas = document.getElementById("webcam-canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");

      ctx.save();
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      ctx.restore();

      return new Promise(resolve => {
        canvas.toBlob(blob => {
          const dataUrl = canvas.toDataURL("image/jpeg", 0.95);
          resolve({ blob, dataUrl });
        }, "image/jpeg", 0.95);
      });
    }

    function getNextEmptySlot() {
      for (let i = 0; i < TOTAL_SLOTS; i++) {
        if (!slots[i]) return i;
      }
      return -1;
    }

    function targetSlot(idx) {
      currentTargetSlot = idx;
      for (let i = 0; i < TOTAL_SLOTS; i++) {
        const card = document.getElementById(`slot-card-${i}`);
        if (i === idx) card.classList.add("active-target");
        else card.classList.remove("active-target");
      }
    }

    async function snapSingle() {
      const nextIdx = getNextEmptySlot();
      const targetIdx = nextIdx !== -1 ? nextIdx : currentTargetSlot;

      const frame = await captureCurrentFrame();
      if (!frame) return;

      setSlot(targetIdx, frame.blob, frame.dataUrl, `webcam_shot_${targetIdx + 1}.jpg`);
      flashSlot(targetIdx);
    }

    const burstPrompts = [
      "Frontal View (Direct)",
      "Turn head slightly Left",
      "Turn head slightly Right",
      "Tilt head slightly Upward",
      "Neutral / Smile"
    ];

    async function startBurstMode() {
      if (!mediaStream) {
        await startCamera();
      }
      const burstBtn = document.getElementById("btn-snap-burst");
      const singleBtn = document.getElementById("btn-snap-single");
      const overlay = document.getElementById("webcam-overlay-msg");
      const countdownEl = document.getElementById("webcam-countdown");

      burstBtn.disabled = true;
      singleBtn.disabled = true;

      for (let shot = 0; shot < TOTAL_SLOTS; shot++) {
        const promptText = burstPrompts[shot] || `Shot ${shot + 1}`;

        for (let c = 3; c > 0; c--) {
          overlay.textContent = `[Shot ${shot + 1}/5] ${promptText} — Snapping in ${c}...`;
          countdownEl.style.display = "flex";
          countdownEl.textContent = c;
          await new Promise(r => setTimeout(r, 650));
        }

        countdownEl.textContent = "📸";
        overlay.textContent = `[Shot ${shot + 1}/5] Captured!`;
        const frame = await captureCurrentFrame();
        if (frame) {
          setSlot(shot, frame.blob, frame.dataUrl, `webcam_burst_${shot + 1}.jpg`);
          flashSlot(shot);
        }
        await new Promise(r => setTimeout(r, 400));
        countdownEl.style.display = "none";
      }

      overlay.textContent = "All 5 shots captured! Review captures below and submit.";
      burstBtn.disabled = false;
      singleBtn.disabled = false;
    }

    function setSlot(idx, blob, dataUrl, name) {
      slots[idx] = { blob, dataUrl, name };
      updateSlotsUI();
    }

    function removeSlot(idx, e) {
      if (e) e.stopPropagation();
      slots[idx] = null;
      updateSlotsUI();
    }

    function clearAllSlots() {
      for (let i = 0; i < TOTAL_SLOTS; i++) {
        slots[i] = null;
      }
      updateSlotsUI();
    }

    function flashSlot(idx) {
      const card = document.getElementById(`slot-card-${idx}`);
      if (card) {
        card.classList.add("active-target");
        setTimeout(() => card.classList.remove("active-target"), 400);
      }
    }

    function updateSlotsUI() {
      let filledCount = 0;
      for (let i = 0; i < TOTAL_SLOTS; i++) {
        const card = document.getElementById(`slot-card-${i}`);
        const img = document.getElementById(`slot-img-${i}`);
        if (slots[i]) {
          filledCount++;
          card.classList.add("filled");
          img.src = slots[i].dataUrl;
        } else {
          card.classList.remove("filled");
          img.src = "";
        }
      }

      const counterText = document.getElementById("slot-counter-text");
      const progressBar = document.getElementById("slot-progress-bar");
      const submitBtn = document.getElementById("btn-submit-enroll");

      counterText.textContent = `${filledCount} of 5 photos captured`;
      const pct = (filledCount / 5) * 100;
      progressBar.style.width = pct + "%";
      if (filledCount === 5) {
        progressBar.classList.add("complete");
        submitBtn.disabled = false;
      } else {
        progressBar.classList.remove("complete");
        submitBtn.disabled = true;
      }
    }

    // Dropzone handlers
    const dropzone = document.getElementById("dropzone");
    if (dropzone) {
      ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.add('dragover');
        }, false);
      });
      ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.remove('dragover');
        }, false);
      });
      dropzone.addEventListener('drop', e => {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
      }, false);
    }

    function handleFiles(files) {
      const imageFiles = Array.from(files).filter(f => f.type.startsWith("image/") || f.name.toLowerCase().endsWith(".heic"));
      if (imageFiles.length === 0) return;

      imageFiles.forEach(file => {
        const nextIdx = getNextEmptySlot();
        if (nextIdx === -1) return;

        const reader = new FileReader();
        reader.onload = e => {
          setSlot(nextIdx, file, e.target.result, file.name);
        };
        reader.readAsDataURL(file);
      });
    }

    async function handleEnrollSubmit(e) {
      e.preventDefault();
      const rollNoInput = document.getElementById("roll_no");
      const nameInput = document.getElementById("name");
      const submitBtn = document.getElementById("btn-submit-enroll");
      const rollNo = rollNoInput.value.trim().toUpperCase();
      const name = nameInput.value.trim();

      if (!rollNo || !name) {
        showAlert("Please enter both Roll Number and Student Name.", "error");
        return;
      }

      for (let i = 0; i < TOTAL_SLOTS; i++) {
        if (!slots[i]) {
          showAlert(`Capture Slot #${i + 1} is empty. Exactly 5 photos are required.`, "error");
          return;
        }
      }

      submitBtn.disabled = true;
      submitBtn.textContent = "Extracting 128-d Embeddings...";
      showAlert("Running YuNet face detection & SFace alignment...", "info");

      const formData = new FormData();
      formData.append("roll_no", rollNo);
      formData.append("name", name);

      // Include CSRF token
      const csrfInput = document.querySelector('input[name="csrf_token"]');
      const csrfVal = (csrfInput && csrfInput.value) ? csrfInput.value : '{{ csrf_token() }}';
      formData.append("csrf_token", csrfVal);

      slots.forEach((s, idx) => {
        formData.append("photos", s.blob, s.name || `capture_${idx + 1}.jpg`);
      });

      try {
        const res = await fetch("/enroll", {
          method: "POST",
          body: formData,
          headers: {
            "X-Requested-With": "XMLHttpRequest",
            "X-CSRFToken": csrfVal
          }
        });
        const data = await res.json();

        if (res.ok && data.success) {
          showAlert(data.message || "Student enrolled successfully!", "success");
          stopCamera();
          setTimeout(() => {
            window.location.reload();
          }, 1200);
        } else {
          showAlert(data.error || "Enrollment rejected. Please verify quality rules.", "error");
          submitBtn.disabled = false;
          submitBtn.textContent = "Verify Quality & Enroll Student";
        }
      } catch (err) {
        showAlert("Server or network error during enrollment: " + err.message, "error");
        submitBtn.disabled = false;
        submitBtn.textContent = "Verify Quality & Enroll Student";
      }
    }

    function showAlert(msg, type) {
      const box = document.getElementById("alert-box");
      box.style.display = "block";
      box.className = "flash-msg flash-" + (type === "error" ? "error" : (type === "success" ? "success" : "info"));
      box.textContent = msg;
    }

    function confirmDelete(rollNo, name) {
      return confirm(`Are you sure you want to delete student "${name}" (${rollNo})?\\n\\nThis will remove their 5x128-d biometric templates and delete all associated attendance records.`);
    }

    function filterGallery() {
      const query = document.getElementById("gallery-search").value.toLowerCase();
      const rows = document.querySelectorAll(".gallery-row");
      rows.forEach(row => {
        const text = row.textContent.toLowerCase();
        row.style.display = text.includes(query) ? "" : "none";
      });
    }
  </script>
</body>
</html>
"""


# -----------------------------------------------------------------------------
# In-Memory Image Decoding & Quality Validation Helpers
# -----------------------------------------------------------------------------

def decode_image_in_memory(raw_bytes: bytes, filename: str = "") -> np.ndarray:
    """
    Decodes an image from in-memory byte buffer without saving to disk.
    Supports JPEG, PNG, WebP, and handles HEIC via macOS sips when needed.
    Corrects EXIF orientation tag 6/3/8 to guarantee upright face detection.
    """
    if not raw_bytes or len(raw_bytes) == 0:
        raise ValueError("Image buffer is empty.")

    ext = os.path.splitext(filename)[1].lower() if filename else ""
    is_heic = ext in [".heic", ".hif"] or (len(raw_bytes) > 12 and (b"ftyp" in raw_bytes[:16] or b"heic" in raw_bytes[:32] or b"mif1" in raw_bytes[:32]))

    if is_heic:
        temp_heic = tempfile.NamedTemporaryFile(suffix=".heic", delete=False)
        temp_jpg = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp_heic_path = temp_heic.name
        temp_jpg_path = temp_jpg.name
        temp_heic.write(raw_bytes)
        temp_heic.close()
        temp_jpg.close()
        try:
            cmd = ["/usr/bin/sips", "-s", "format", "jpeg", temp_heic_path, "--out", temp_jpg_path]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode != 0 or not os.path.exists(temp_jpg_path):
                raise RuntimeError("macOS sips failed to convert HEIC image buffer.")
            img_bgr = cv2.imread(temp_jpg_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError("Failed to read converted HEIC JPEG buffer.")
            return img_bgr
        finally:
            if os.path.exists(temp_heic_path):
                os.remove(temp_heic_path)
            if os.path.exists(temp_jpg_path):
                os.remove(temp_jpg_path)

    # Standard in-memory decode
    nparr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("cv2 failed to decode image buffer. Supported formats: JPEG, PNG, WebP.")

    # Check EXIF orientation
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            exif = pil_img.getexif()
            if exif:
                orientation = exif.get(0x0112, 1)
                if orientation == 6:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 3:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
                elif orientation == 8:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except Exception:
        pass

    return img_bgr


# -----------------------------------------------------------------------------
# Routes: Student Enrollment & Management
# -----------------------------------------------------------------------------

DEFAULT_AVATAR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="112" height="112" viewBox="0 0 112 112" fill="none">
  <rect width="112" height="112" rx="12" fill="#1e293b"/>
  <circle cx="56" cy="40" r="18" fill="#64748b"/>
  <path d="M26 94c0-16.569 13.431-30 30-30s30 13.431 30 30" fill="#64748b"/>
</svg>"""

@app.route("/student/<roll_no>/thumbnail", endpoint="serve_student_thumbnail")
@app.route("/student/id/<int:student_id>/thumbnail", endpoint="serve_student_thumbnail_by_id")
@login_required
def serve_student_thumbnail(roll_no: str = None, student_id: int = None):
    """
    Streams the downsampled JPEG thumbnail BLOB from face_embeddings (where is_primary = 1)
    with an inline SVG fallback if missing.
    Prioritizes matching by roll_no. Only falls back to student_ref_id if roll_no yields no student.
    """
    conn = get_db()

    # 1. If explicit integer student_id route used
    if student_id is not None:
        row = conn.execute(
            """
            SELECT fe.thumbnail
            FROM face_embeddings fe
            WHERE fe.student_id = ? AND fe.thumbnail IS NOT NULL
            ORDER BY fe.is_primary DESC, fe.id DESC
            LIMIT 1;
            """,
            (student_id,)
        ).fetchone()
        if not row or not row["thumbnail"]:
            row = conn.execute("SELECT thumbnail FROM students WHERE student_ref_id = ?;", (student_id,)).fetchone()
        if row and row["thumbnail"]:
            return Response(row["thumbnail"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
        return Response(DEFAULT_AVATAR_SVG, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    lookup = str(roll_no).strip()

    # 2. Match strictly by roll_no first (primary student identifier)
    row = conn.execute(
        """
        SELECT fe.thumbnail
        FROM face_embeddings fe
        JOIN students s ON fe.student_id = s.student_ref_id
        WHERE s.roll_no = ?
          AND fe.is_primary = 1
          AND fe.thumbnail IS NOT NULL
        LIMIT 1;
        """,
        (lookup,)
    ).fetchone()

    # Fallback 2a: any thumbnail for this roll_no in face_embeddings
    if not row or not row["thumbnail"]:
        row = conn.execute(
            """
            SELECT fe.thumbnail
            FROM face_embeddings fe
            JOIN students s ON fe.student_id = s.student_ref_id
            WHERE s.roll_no = ?
              AND fe.thumbnail IS NOT NULL
            ORDER BY fe.is_primary DESC, fe.id DESC
            LIMIT 1;
            """,
            (lookup,)
        ).fetchone()

    # Fallback 2b: students table thumbnail for this roll_no
    if not row or not row["thumbnail"]:
        row = conn.execute(
            "SELECT thumbnail FROM students WHERE roll_no = ?;",
            (lookup,)
        ).fetchone()

    # 3. Only if no student has this roll_no AND lookup is numeric, try student_ref_id
    if not row or not row["thumbnail"]:
        if lookup.isdigit():
            row = conn.execute(
                """
                SELECT fe.thumbnail
                FROM face_embeddings fe
                WHERE fe.student_id = ?
                  AND fe.thumbnail IS NOT NULL
                ORDER BY fe.is_primary DESC, fe.id DESC
                LIMIT 1;
                """,
                (int(lookup),)
            ).fetchone()

            if not row or not row["thumbnail"]:
                row = conn.execute(
                    "SELECT thumbnail FROM students WHERE student_ref_id = ?;",
                    (int(lookup),)
                ).fetchone()

    if row and row["thumbnail"]:
        return Response(row["thumbnail"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    return Response(DEFAULT_AVATAR_SVG, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.route("/student/<roll_no>/delete", methods=["POST"])
@login_required
def delete_student_route(roll_no: str):
    """Deletes student from database; cascades to embeddings and attendance."""
    roll_no = roll_no.strip()
    conn = get_db()
    student = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
    if not student:
        flash(f"Student with roll number '{roll_no}' not found.", "error")
        return redirect(url_for("enroll_page"))

    try:
        with conn:
            conn.execute(
                """
                INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                VALUES (NULL, 'DELETE_STUDENT', 'STUDENT', ?, ?, NULL, 'Student deleted via web dashboard', 'admin');
                """,
                (roll_no, f"Deleted student {roll_no} - {student['name']}")
            )
    except Exception:
        pass

    db.delete_student(roll_no, APP_CONFIG["db_path"])
    flash(f"Successfully deleted student {student['name']} ({roll_no}). All embeddings and records cascaded.", "success")
    return redirect(url_for("enroll_page"))


@app.route("/enroll", methods=["GET", "POST"])
@login_required
def enroll_page():
    if request.method == "POST":
        is_ajax = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or request.is_json
            or "application/json" in request.headers.get("Accept", "")
        )

        roll_no = request.form.get("roll_no", "").strip().upper()
        name = request.form.get("name", "").strip()

        if not roll_no:
            err = "Student Roll Number is required (e.g., CS11)."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        if not name:
            err = "Student Full Name is required."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        # Extract 5 images from files or base64 inputs
        raw_images = []
        uploaded_files = request.files.getlist("photos")
        for f in uploaded_files:
            if f and f.filename:
                b = f.read()
                if len(b) > 0:
                    raw_images.append((b, f.filename))

        # Check individual file inputs if list was not used
        if len(raw_images) < 5:
            for i in range(5):
                f = request.files.get(f"photo_{i}")
                if f and f.filename:
                    b = f.read()
                    if len(b) > 0:
                        raw_images.append((b, f.filename))

        # Check base64 inputs
        captures_b64 = request.form.getlist("captures_b64")
        for c_b64 in captures_b64:
            if c_b64 and len(c_b64.strip()) > 0:
                s = c_b64.strip()
                if "," in s:
                    s = s.split(",", 1)[1]
                try:
                    b = base64.b64decode(s)
                    raw_images.append((b, "capture.jpg"))
                except Exception:
                    pass

        for i in range(5):
            c_b64 = request.form.get(f"capture_b64_{i}")
            if c_b64 and len(c_b64.strip()) > 0:
                s = c_b64.strip()
                if "," in s:
                    s = s.split(",", 1)[1]
                try:
                    b = base64.b64decode(s)
                    raw_images.append((b, f"capture_{i+1}.jpg"))
                except Exception:
                    pass

        if len(raw_images) != 5:
            err = f"Enrollment requires exactly 5 face captures (received {len(raw_images)}). Please capture or upload all 5 photos."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        # Decode directly in memory
        decoded_images = []
        for idx, (raw_b, fname) in enumerate(raw_images):
            try:
                img_bgr = decode_image_in_memory(raw_b, fname)
                decoded_images.append(img_bgr)
            except Exception as e:
                err = f"Capture #{idx + 1} decoding error: {e}"
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 400
                flash(err, "error")
                return redirect(url_for("enroll_page"))

        # Run enrollment pipeline with quality gates and outlier check
        try:
            models = get_models(DEFAULT_CONFIG_PATH)
            res = enroll.enroll_student_from_captures(
                roll_no=roll_no,
                name=name,
                images=decoded_images,
                models=models,
                db_path=APP_CONFIG["db_path"],
                verbose=False,
                min_face_px=APP_CONFIG["min_face_px"],
                blur_threshold=APP_CONFIG["blur_threshold"],
            )
        except Exception as e:
            err = f"Enrollment processing error: {e}"
            if is_ajax:
                return jsonify({"success": False, "error": err}), 500
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        status = res.get("status")
        if status == "ENROLLED":
            student_ref_id = res["student_ref_id"]
            try:
                conn = get_db()
                with conn:
                    conn.execute(
                        """
                        INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                        VALUES (NULL, 'ENROLL_STUDENT', 'STUDENT', ?, NULL, ?, 'Web enrollment via dashboard', 'admin');
                        """,
                        (roll_no, f"Enrolled student {roll_no} - {name} (ID #{student_ref_id})")
                    )
            except Exception:
                pass

            msg = f"Successfully enrolled student {name} ({roll_no})! Generated 5x128-d biometric templates and 112x112 thumbnail."
            if is_ajax:
                return jsonify({
                    "success": True,
                    "message": msg,
                    "student_ref_id": student_ref_id,
                    "roll_no": roll_no,
                    "name": name,
                    "thumbnail_url": url_for("serve_student_thumbnail", roll_no=roll_no),
                })
            flash(msg, "success")
            return redirect(url_for("enroll_page"))

        elif status == "FAILED_DUPLICATE":
            err = f"Roll Number '{roll_no}' already exists in database. Please delete the existing student first or use a distinct roll number."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 409
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        elif status == "FAILED_DUPLICATE_FACE":
            err = res.get("reason", f"Face matches an existing enrolled student above the noise floor (0.5096).")
            if is_ajax:
                return jsonify({"success": False, "error": err}), 409
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        elif status == "FAILED_OUTLIER":
            dropped = res.get("dropped_captures", [])
            err = (
                f"Biometric Outlier Alert: Capture(s) {dropped} failed intra-identity consistency check "
                f"(mean cosine similarity < 0.50). Policy: Outliers are NEVER silently accepted. "
                f"Please ensure all 5 captures are of the same individual."
            )
            if is_ajax:
                return jsonify({"success": False, "error": err, "outliers": res.get("outliers", [])}), 422
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        else:
            err = res.get("reason", "Enrollment failed quality checks.")
            if is_ajax:
                return jsonify({"success": False, "error": err}), 422
            flash(f"Enrollment Rejected: {err}", "error")
            return redirect(url_for("enroll_page"))

    # GET request: render enrolled gallery
    conn = get_db()
    students = conn.execute(
        """
        SELECT student_ref_id, roll_no, name,
               length(embeddings) as emb_bytes,
               length(thumbnail) as thumb_bytes,
               created_at
        FROM students
        ORDER BY student_ref_id DESC;
        """
    ).fetchall()

    return render_template_string(
        ENROLL_HTML,
        css=BASE_CSS,
        students=students,
        total_students=len(students),
        min_face_px=APP_CONFIG["min_face_px"],
        blur_threshold=APP_CONFIG["blur_threshold"],
    )


# -----------------------------------------------------------------------------
# Route: New Attendance Session (Classroom HD Photos Upload)
# -----------------------------------------------------------------------------

NEW_SESSION_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>New Attendance Session | Face Attendance</title>
  <style>{{ css|safe }}</style>
</head>
<body>
  <header>
    <div class="header-title">Face Attendance Dashboard</div>
    <div class="nav-links">
      <a href="/sessions">Sessions</a>
      <a href="/session/new" class="active">New Session</a>
      <a href="/enroll">Enroll Student</a>
      <a href="/logout">Logout</a>
    </div>
  </header>

  <main>
    <div style="display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 1.5rem; flex-wrap: wrap; gap: 0.5rem;">
      <div>
        <h1 style="font-size: 1.75rem; font-weight: 800;">New Attendance Session</h1>
        <p style="color: var(--text-muted); font-size: 0.9rem;">
          Upload 1 to 5+ high-resolution classroom photos to detect students and log attendance automatically
        </p>
      </div>
      <div>
        <span class="badge badge-present">{{ total_enrolled }} Enrolled Students in Gallery</span>
      </div>
    </div>

    <!-- Flash Messages -->
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for cat, msg in messages %}
          <div class="flash-msg flash-{{ 'success' if cat == 'success' else 'error' }}">{{ msg }}</div>
        {% endfor %}
      {% endif %}
    {% endwith %}

    <div class="card" style="max-width: 900px; margin: 0 auto;">
      <h2 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 0.5rem;">
        <span>📸</span> Session Setup & Classroom Photos Intake
      </h2>

      <form id="session-form" method="POST" action="/session/new" enctype="multipart/form-data" onsubmit="handleSessionSubmit(event)">
        <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
        <div style="display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 1rem; margin-bottom: 1.25rem;">
          <div class="form-group" style="margin-bottom: 0;">
            <label class="form-label" for="session_name">Session / Lecture Name <span style="color: var(--danger);">*</span></label>
            <input type="text" id="session_name" name="session_name" class="form-control" placeholder="e.g. Lecture 10 - Computer Vision" required autofocus>
          </div>
          <div class="form-group" style="margin-bottom: 0;">
            <label class="form-label" for="session_date">Session Date <span style="color: var(--danger);">*</span></label>
            <input type="date" id="session_date" name="session_date" class="form-control" value="{{ today_date }}" required>
          </div>
        </div>

        <div style="margin-top: 1.5rem; margin-bottom: 0.5rem;">
          <label class="form-label" style="font-size: 0.95rem; font-weight: 700; color: var(--text);">
            Classroom Photos (1 to 5+ HD Images) <span style="color: var(--danger);">*</span>
          </label>
          <p style="color: var(--text-muted); font-size: 0.8rem; margin-bottom: 0.75rem;">
            Upload high-resolution classroom photos taken from different angles (e.g. left, center, right) to capture all seated students.
          </p>
        </div>

        <!-- Dropzone Area -->
        <div class="dropzone-box" id="class-dropzone" onclick="document.getElementById('class-photos-input').click()">
          <input type="file" id="class-photos-input" name="class_photos" multiple accept="image/*,.heic,.HEIC" style="display: none;" onchange="handleClassPhotos(this.files)">
          <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📂</div>
          <p style="font-weight: 600; font-size: 1rem; margin-bottom: 0.25rem;">
            Drag & drop classroom photos here or <span style="color: var(--primary); text-decoration: underline;">click to browse</span>
          </p>
          <p style="color: var(--text-muted); font-size: 0.8rem;">
            Supports JPG, PNG, WebP, and iPhone HEIC &bull; Select 1 to 5+ HD images based on class size
          </p>
        </div>

        <!-- Selected Photos Status & Previews -->
        <div id="photos-status" style="display: none; margin-bottom: 1.25rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
            <span id="photos-count-badge" class="badge badge-present" style="font-size: 0.8rem;">0 Photos Selected</span>
            <button type="button" class="btn btn-secondary btn-sm" onclick="clearSelectedPhotos()" style="font-size: 0.72rem; padding: 0.2rem 0.5rem;">
              Clear All Photos
            </button>
          </div>
          <div class="photo-grid" id="photo-preview-grid"></div>
        </div>

        <!-- Pipeline Information Card -->
        <div class="quality-box" style="margin-top: 1rem; margin-bottom: 1.5rem;">
          <strong style="color: var(--primary); font-size: 0.85rem;">⚡ Automated Local Pipeline Architecture:</strong>
          <div class="quality-pills" style="margin-top: 0.5rem;">
            <span class="q-pill">100% Offline (Local CPU)</span>
            <span class="q-pill">YuNet Face Detector (conf &ge; 0.80)</span>
            <span class="q-pill">SFace Landmark Alignment</span>
            <span class="q-pill">Active Threshold: {{ calib.threshold }} | Margin: {{ calib.margin }}</span>
            <span class="q-pill">Auto-Deduplication Across Multi-Shots</span>
          </div>
        </div>

        <!-- Submit Button -->
        <button type="submit" id="btn-process-session" class="btn btn-success" style="width: 100%; padding: 0.85rem; font-size: 1rem;" disabled>
          🚀 Run Face Attendance Pipeline
        </button>
      </form>
    </div>
  </main>

  <script>
    let selectedFiles = [];

    const dropzone = document.getElementById("class-dropzone");
    if (dropzone) {
      ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.add('dragover');
        }, false);
      });
      ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, e => {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.remove('dragover');
        }, false);
      });
      dropzone.addEventListener('drop', e => {
        const dt = e.dataTransfer;
        handleClassPhotos(dt.files);
      }, false);
    }

    function handleClassPhotos(files) {
      const validImages = Array.from(files).filter(f => f.type.startsWith("image/") || f.name.toLowerCase().endsWith(".heic"));
      if (validImages.length === 0) return;

      selectedFiles = selectedFiles.concat(validImages);
      renderPhotoPreviews();
    }

    function removePhoto(idx) {
      selectedFiles.splice(idx, 1);
      renderPhotoPreviews();
    }

    function clearSelectedPhotos() {
      selectedFiles = [];
      document.getElementById("class-photos-input").value = "";
      renderPhotoPreviews();
    }

    function renderPhotoPreviews() {
      const container = document.getElementById("photos-status");
      const grid = document.getElementById("photo-preview-grid");
      const badge = document.getElementById("photos-count-badge");
      const submitBtn = document.getElementById("btn-process-session");

      if (selectedFiles.length === 0) {
        container.style.display = "none";
        submitBtn.disabled = true;
        submitBtn.textContent = "🚀 Run Face Attendance Pipeline";
        return;
      }

      container.style.display = "block";
      badge.textContent = `${selectedFiles.length} Classroom Photo${selectedFiles.length > 1 ? 's' : ''} Ready`;
      submitBtn.disabled = false;
      grid.innerHTML = "";

      selectedFiles.forEach((file, idx) => {
        const card = document.createElement("div");
        card.className = "photo-preview-card";

        const img = document.createElement("img");
        img.src = URL.createObjectURL(file);

        const removeBtn = document.createElement("button");
        removeBtn.type = "button";
        removeBtn.className = "remove-btn";
        removeBtn.innerHTML = "&times;";
        removeBtn.title = "Remove photo";
        removeBtn.onclick = () => removePhoto(idx);

        const meta = document.createElement("div");
        meta.className = "photo-preview-meta";
        const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
        meta.textContent = `${file.name} (${sizeMb} MB)`;

        card.appendChild(img);
        card.appendChild(removeBtn);
        card.appendChild(meta);
        grid.appendChild(card);
      });
    }

    function handleSessionSubmit(e) {
      const submitBtn = document.getElementById("btn-process-session");
      if (selectedFiles.length === 0) {
        e.preventDefault();
        alert("Please select at least 1 classroom photo.");
        return;
      }

      // Sync FileList into form input via DataTransfer
      const dt = new DataTransfer();
      selectedFiles.forEach(f => dt.items.add(f));
      document.getElementById("class-photos-input").files = dt.files;

      submitBtn.disabled = true;
      submitBtn.innerHTML = "⏳ Processing " + selectedFiles.length + " Classroom Photos with YuNet & SFace (Running 100% Locally)...";
    }
  </script>
</body>
</html>
"""


@app.route("/session/new", methods=["GET", "POST"])
@login_required
def new_session():
    if request.method == "POST":
        session_id_input = request.form.get("session_id") or request.form.get("session")
        session_name = request.form.get("session_name", "").strip()
        session_date = request.form.get("session_date", "").strip()

        if not session_name:
            session_name = f"Session_{datetime.date.today().strftime('%Y%m%d_%H%M%S')}"

        if not session_date:
            session_date = datetime.date.today().isoformat()

        files = request.files.getlist("class_photos")
        valid_files = [f for f in files if f and f.filename]

        if len(valid_files) == 0:
            flash("Please upload at least 1 classroom photo (3 to 5 HD photos recommended for full coverage).", "error")
            return redirect(url_for("new_session"))

        # Create session directory under data/sessions/
        safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", session_name)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"session_{timestamp}_{safe_name}"
        folder_path = os.path.join(PARENT_DIR, "data", "sessions", folder_name)
        os.makedirs(folder_path, exist_ok=True)

        saved_paths = []
        for idx, f in enumerate(valid_files):
            fname = f"class_photo_{idx+1}_{os.path.basename(f.filename)}"
            dest = os.path.join(folder_path, fname)
            f.save(dest)
            saved_paths.append(dest)

        try:
            res = process_batch.process_batch(
                folder_path=folder_path,
                session_name=session_name,
                session_date=session_date,
                db_path=APP_CONFIG["db_path"],
                config_path=DEFAULT_CONFIG_PATH,
                calibration_path=DEFAULT_CALIBRATION_PATH,
                min_face_px=APP_CONFIG["min_face_px"],
                blur_threshold=APP_CONFIG["blur_threshold"],
            )

            # Safely resolve session_id without throwing KeyError
            sess_id = None
            if isinstance(res, dict):
                sess_id = res.get("session_id")
                if sess_id is None and isinstance(res.get("session"), dict):
                    sess_id = res.get("session", {}).get("id")
            if sess_id is None and session_id_input:
                try:
                    sess_id = int(session_id_input)
                except ValueError:
                    sess_id = session_id_input

            if sess_id is None:
                raise KeyError("Could not determine session_id from batch processing result or request form.")

            sess_id = int(sess_id)

            conn = get_db()
            confirmed_present = conn.execute(
                "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
                (sess_id,)
            ).fetchone()["cnt"]

            to_be_verified = conn.execute(
                "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
                (sess_id,)
            ).fetchone()["cnt"]

            total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
            derived_absent = max(0, total_enrolled - (confirmed_present + to_be_verified))

            # Audit log
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                        VALUES (?, 'PROCESS_BATCH_SESSION', 'SESSION', ?, NULL, ?, 'Web session upload & batch execution', 'admin');
                        """,
                        (sess_id, str(sess_id), f"Processed {len(saved_paths)} photos: {confirmed_present} confirmed present, {to_be_verified} to be verified, {derived_absent} derived absent")
                    )
            except Exception:
                pass

            flash(
                f"✅ Session #{sess_id} ('{session_name}') processed successfully! "
                f"Live Attendance: {confirmed_present} Confirmed Present &bull; {to_be_verified} To Be Verified &bull; {derived_absent} Derived Absent "
                f"(Total Enrolled Cohort: {total_enrolled}).",
                "success"
            )
            return redirect(url_for("session_sheet", session_id=sess_id))

        except Exception as e:
            flash(f"Error processing session photos: {e}", "error")
            return redirect(url_for("new_session"))

    # GET request
    conn = get_db()
    total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
    calib = get_active_calibration()
    today_date = datetime.date.today().isoformat()

    return render_template_string(
        NEW_SESSION_HTML,
        css=BASE_CSS,
        today_date=today_date,
        total_enrolled=total_enrolled,
        calib=calib,
    )


# -----------------------------------------------------------------------------
# Main Entry Point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    host = "127.0.0.1"
    port = APP_CONFIG["port"]
    print(f"[*] Starting Face Attendance Dashboard on http://{host}:{port} (debug=False, loopback-only)")
    app.run(host=host, port=port, debug=False)
