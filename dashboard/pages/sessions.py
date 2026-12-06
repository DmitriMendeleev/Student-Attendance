"""
dashboard/pages/sessions.py
Session list, session attendance sheet, manual attendance overrides, CSV export, and new session creation.
"""
import os
import re
import datetime
from flask import request, redirect, url_for, render_template_string, jsonify, flash, abort, Response, stream_with_context
from werkzeug.utils import secure_filename
import db
import process_batch
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, DEFAULT_CALIBRATION_PATH, PARENT_DIR, get_db, get_active_calibration
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS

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

    <!-- Quick Manual Roll Call & Opt-Out Attendance Section -->
    <div class="card" style="margin-bottom: 1.5rem; background: rgba(30, 41, 59, 0.8); border: 1px solid var(--border); border-left: 4px solid var(--primary);">
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem; flex-wrap: wrap; gap: 0.5rem;">
        <div>
          <h3 style="font-size: 1.05rem; font-weight: 700; color: var(--primary); display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.15rem;">
            <span>📝</span> Manual Attendance & Opt-Out Roll Call
          </h3>
          <p style="color: var(--text-muted); font-size: 0.82rem; margin-bottom: 0;">
            Manually mark attendance for students who opted out of facial recognition (DPDP Act) or require manual check-in:
          </p>
        </div>
      </div>
      <div style="display: flex; gap: 0.75rem; flex-wrap: wrap; align-items: flex-end;">
        <div style="flex: 1.5; min-width: 250px;">
          <label class="form-label" for="quick-roll-select" style="font-size: 0.78rem; margin-bottom: 0.25rem;">Select Student to Mark Present</label>
          <select id="quick-roll-select" class="form-control" style="font-size: 0.85rem; padding: 0.45rem 0.65rem;">
            <option value="" disabled selected>Choose student from roster...</option>
            {% for s in absent_students %}
              {% set c_stat = consent_map.get(s.roll_no) if consent_map else None %}
              {% set is_opt = (c_stat in ['WITHDRAWN', 'REFUSED'] or (s.emb_bytes is defined and s.emb_bytes == 0)) %}
              <option value="{{ s.roll_no }}">
                {{ s.roll_no }} - {{ s.name }} {% if is_opt %}🛡️ [OPT-OUT MANUAL]{% endif %}
              </option>
            {% endfor %}
          </select>
        </div>
        <div style="flex: 2; min-width: 240px;">
          <label class="form-label" for="quick-reason-input" style="font-size: 0.78rem; margin-bottom: 0.25rem;">Verification Note / Audit Reason</label>
          <input type="text" id="quick-reason-input" class="form-control" placeholder="e.g. Manual roll call (Non-biometric / Opt-out)" value="Manual roll call (Non-biometric / Opt-out)" style="font-size: 0.85rem; padding: 0.45rem 0.65rem;">
        </div>
        <div>
          <button type="button" class="btn btn-success" style="padding: 0.45rem 1rem; font-size: 0.85rem; height: 38px;" onclick="submitQuickManualAttendance('{{ session.id }}')">
            + Mark Present
          </button>
        </div>
      </div>
    </div>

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
            <div style="margin-top: 0.35rem; display: flex; align-items: center; justify-content: space-between; gap: 0.35rem; flex-wrap: wrap;">
              <div style="display: flex; gap: 0.25rem; align-items: center;">
                <span class="badge badge-absent" style="font-size: 0.68rem; padding: 0.1rem 0.45rem;" id="badge-absent-{{ z.roll_no }}">
                  ABSENT
                </span>
                {% set c_stat = consent_map.get(z.roll_no) if consent_map else None %}
                {% if c_stat in ['WITHDRAWN', 'REFUSED'] or (z.emb_bytes is defined and z.emb_bytes == 0) %}
                  <span class="badge" style="background: rgba(139, 92, 246, 0.2); color: #c084fc; border: 1px solid rgba(139, 92, 246, 0.4); font-size: 0.65rem; padding: 0.05rem 0.35rem;">🛡️ OPT-OUT</span>
                {% endif %}
              </div>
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

    function submitQuickManualAttendance(sessionId) {
      const rollSelect = document.getElementById('quick-roll-select');
      const reasonInput = document.getElementById('quick-reason-input');
      const rollNo = rollSelect ? rollSelect.value : '';
      const reason = reasonInput ? (reasonInput.value.trim() || 'Manual roll call (Non-biometric / Opt-out)') : 'Manual roll call (Non-biometric / Opt-out)';

      if (!rollNo) {
        alert('Please select a student from the dropdown roster.');
        return;
      }

      fetch('/session/' + sessionId + '/student/' + rollNo + '/mark_present', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Requested-With': 'XMLHttpRequest'
        },
        body: JSON.stringify({
          csrf_token: '{{ csrf_token() }}',
          reason: reason
        })
      })
      .then(res => res.json())
      .then(data => {
        if (data.status === 'success') {
          window.location.reload();
        } else {
          alert('Error: ' + (data.error || 'Server error'));
        }
      })
      .catch(err => {
        console.error(err);
        alert('Request failed: ' + err);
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
            <span class="q-pill">{{ active_recognizer }} {{ embedding_dim }}-d Embeddings</span>
            <span class="q-pill">5-Point Landmark Affine Alignment</span>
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
      submitBtn.innerHTML = "⏳ Processing " + selectedFiles.length + " Classroom Photos with YuNet & " + '{{ active_recognizer }}' + " (Running 100% Locally)...";
    }
  </script>
</body>
</html>
"""




def register_session_routes(app):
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

    @app.route("/session/<int:session_id>")
    @login_required
    def session_sheet(session_id: int):
        conn = get_db()
        sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if not sess_row:
            abort(404, description=f"Session #{session_id} not found.")

        # All enrolled students
        enrolled_students = conn.execute(
            "SELECT roll_no, name, student_ref_id, length(embeddings) as emb_bytes FROM students ORDER BY roll_no ASC;"
        ).fetchall()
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

        # Absent students list for quick manual attendance
        present_rolls = set(r["roll_no"] for r in att_rows if r["status"] == "PRESENT")
        absent_students = [s for s in enrolled_students if s["roll_no"] not in present_rolls]
        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])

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
            absent_students=absent_students,
            consent_map=consent_map,
        )


    # -----------------------------------------------------------------------------
    # Route: Contact Sheet (/session/<id>/review)
    # -----------------------------------------------------------------------------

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
                "success": True,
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
