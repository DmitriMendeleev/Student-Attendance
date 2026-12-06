"""
dashboard/auth.py
Admin authentication, rate limiting, CSRF protection, and login/logout routes.
"""
import time
import hmac
import secrets
import functools
from flask import (
    Blueprint,
    current_app,
    request,
    session,
    redirect,
    url_for,
    render_template_string,
    jsonify,
    flash,
    abort,
)
from werkzeug.security import check_password_hash
from dashboard.state import APP_CONFIG
from dashboard.components.styles import BASE_CSS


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




def csrf_protect():
    if request.method == "POST":
        # Allow testing bypass unless CSRF is explicitly enforced in tests
        if current_app.config.get("TESTING") and not current_app.config.get("ENFORCE_CSRF", False):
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


def login_required(view):
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        if not session.get("logged_in"):
            return redirect(url_for("login", next=request.path))
        return view(**kwargs)
    return wrapped_view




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



def register_auth_routes(app):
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

