"""
dashboard/pages/review.py
Contact sheet review queue, face crop/photo serving, and assign/defer/reject/unassign actions.
"""
import os
import cv2
import numpy as np
from flask import request, redirect, url_for, render_template_string, jsonify, flash, abort, Response
import db
from models import get_models
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, get_db, get_active_calibration
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS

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



def register_review_routes(app):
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

