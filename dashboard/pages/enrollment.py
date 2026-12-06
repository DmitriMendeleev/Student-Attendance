"""
dashboard/pages/enrollment.py
Student biometric & opt-out enrollment, consent toggling, thumbnail serving, and deletion.
"""
import os
import io
import base64
import sqlite3
import tempfile
import subprocess
import numpy as np
import cv2
from PIL import Image
from flask import request, redirect, url_for, render_template_string, jsonify, flash, Response
import db
import enroll
from models import get_models
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, get_db
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS, DEFAULT_AVATAR_SVG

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
          In-memory YuNet Face Detection + {{ active_recognizer }} {{ embedding_dim }}-d Embedding Extraction &bull; Strictly Offline-First
        </p>
      </div>
      <div>
        <span class="badge badge-present">Gallery: {{ total_students }} Students ({{ (bio_students if bio_students is defined else total_students) * 5 }} {{ active_recognizer }} Templates)</span>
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
      <div style="display: flex; flex-direction: column; gap: 1.5rem;">
        <div class="card">
          <h2 style="font-size: 1.25rem; font-weight: 700; margin-bottom: 1.25rem; display: flex; align-items: center; gap: 0.5rem;">
            <span>👤</span> Enroll New Student (Biometric)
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
              <span class="q-pill">5x5 Cosine Consistency &ge; 0.50</span>
              <span class="q-pill">{{ embedding_dim }}-d {{ active_recognizer }} Vectors</span>
            </div>
          </div>

          <!-- Submit Button -->
          <button type="submit" id="btn-submit-enroll" class="btn btn-success" style="width: 100%; padding: 0.75rem; font-size: 1rem;" disabled>
            Verify Quality & Enroll Student
          </button>
        </form>
      </div>

      <!-- Opt-Out / Non-Biometric Student Registration Card -->
      <div class="card" style="border-left: 4px solid #8b5cf6; background: rgba(30, 41, 59, 0.7);">
        <div style="display: flex; justify-content: space-between; align-items: center; cursor: pointer;" onclick="toggleOptOutCard()">
          <div>
            <h2 style="font-size: 1.1rem; font-weight: 700; display: flex; align-items: center; gap: 0.5rem; color: #c084fc; margin-bottom: 0.2rem;">
              <span>🛡️</span> Non-Biometric Student (DPDP Act Opt-Out)
            </h2>
            <p style="color: var(--text-muted); font-size: 0.8rem; margin: 0;">
              Register student without face photos for manual attendance only. Excluded from camera recognition.
            </p>
          </div>
          <span id="optout-toggle-arrow" style="font-size: 1.2rem; color: #c084fc; transition: transform 0.2s;">▼</span>
        </div>

        <form id="optout-form" method="POST" action="/enroll/opt_out" style="margin-top: 1.25rem; display: none;" onsubmit="handleOptOutSubmit(event)">
          <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="opt_roll_no">Roll Number <span style="color: var(--danger);">*</span></label>
              <input type="text" id="opt_roll_no" name="roll_no" class="form-control" placeholder="e.g. CS99" required style="text-transform: uppercase;">
            </div>
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="opt_name">Student Full Name <span style="color: var(--danger);">*</span></label>
              <input type="text" id="opt_name" name="name" class="form-control" placeholder="e.g. Rohan Verma" required>
            </div>
          </div>

          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="opt_guardian">Parent / Guardian Name (Optional)</label>
              <input type="text" id="opt_guardian" name="guardian_name" class="form-control" placeholder="e.g. S. Verma">
            </div>
            <div class="form-group" style="margin-bottom: 0;">
              <label class="form-label" for="opt_reason">Reason / Verification Note</label>
              <input type="text" id="opt_reason" name="reason" class="form-control" value="Student opted out under DPDP Act 2023">
            </div>
          </div>

          <div style="background: rgba(139, 92, 246, 0.1); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 6px; padding: 0.65rem 0.85rem; margin-bottom: 1rem; font-size: 0.78rem; color: #d8b4fe;">
            <strong>ℹ️ DPDP Act Privacy Rule:</strong> Non-biometric students are never enrolled into the camera facial recognition gallery. Their presence is tracked exclusively via the manual roll call tool on the session sheet.
          </div>

          <button type="submit" id="btn-submit-optout" class="btn" style="width: 100%; padding: 0.65rem; background: #8b5cf6; color: white; font-weight: 600;">
            Register Non-Biometric Student
          </button>
        </form>
      </div>
    </div>

      <!-- Right Column: Gallery of Enrolled Students -->
      <div>
        <div class="kpi-grid" style="grid-template-columns: repeat(2, 1fr); margin-bottom: 1rem;">
          <div class="kpi-card" style="padding: 1rem;">
            <div class="kpi-label">Total Enrolled</div>
            <div class="kpi-num" style="font-size: 1.8rem; color: var(--primary);">{{ total_students }}</div>
          </div>
          <div class="kpi-card" style="padding: 1rem;">
            <div class="kpi-label">{{ embedding_dim }}-d Templates</div>
            <div class="kpi-num" style="font-size: 1.8rem; color: var(--success);">{{ (bio_students if bio_students is defined else total_students) * 5 }}</div>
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
                {% set c_stat = consent_map.get(s.roll_no) if consent_map else None %}
                {% set is_opt = (c_stat in ['WITHDRAWN', 'REFUSED'] or (s.emb_bytes is defined and s.emb_bytes == 0)) %}
                <tr class="gallery-row" id="student-row-{{ s.roll_no }}">
                  <td>
                    <img src="/student/{{ s.roll_no }}/thumbnail" class="student-avatar" alt="{{ s.name }}" onerror="this.src='data:image/svg+xml;utf8,<svg xmlns=\\'http://www.w3.org/2000/svg\\' width=\\'44\\' height=\\'44\\'><rect width=\\'100%\\' height=\\'100%\\' fill=\\'%23334155\\'/><text x=\\'50%\\' y=\\'55%\\' fill=\\'%2394a3b8\\' font-size=\\'14\\' text-anchor=\\'middle\\' dominant-baseline=\\'middle\\'>👤</text></svg>'">
                  </td>
                  <td>
                    <div style="display: flex; align-items: center; gap: 0.4rem;">
                      <span style="font-weight: 700; color: var(--primary); font-size: 0.9rem;">{{ s.roll_no }}</span>
                      {% if is_opt %}
                        <span class="badge" style="background: rgba(139, 92, 246, 0.2); color: #c084fc; border: 1px solid rgba(139, 92, 246, 0.4); font-size: 0.62rem; padding: 0.05rem 0.35rem;">🛡️ OPT-OUT</span>
                      {% else %}
                        <span class="badge" style="background: rgba(16, 185, 129, 0.15); color: #34d399; font-size: 0.62rem; padding: 0.05rem 0.35rem;">BIOMETRIC</span>
                      {% endif %}
                    </div>
                    <div style="font-size: 0.85rem; color: var(--text);">{{ s.name }}</div>
                  </td>
                  <td style="font-size: 0.75rem; color: var(--text-muted);">
                    {{ s.created_at[:10] if s.created_at else 'Active' }}
                  </td>
                  <td style="text-align: right; white-space: nowrap;">
                    {% if s.emb_bytes and s.emb_bytes > 0 %}
                      <form method="POST" action="/student/{{ s.roll_no }}/toggle_consent" style="display: inline; margin: 0 0.25rem 0 0;">
                        <input type="hidden" name="csrf_token" value="{{ csrf_token() }}">
                        {% if is_opt %}
                          <button type="submit" class="btn btn-secondary btn-sm" style="padding: 0.2rem 0.45rem; font-size: 0.7rem;" title="Restore biometric participation">Re-Consent</button>
                        {% else %}
                          <button type="submit" class="btn btn-warning btn-sm" style="padding: 0.2rem 0.45rem; font-size: 0.7rem; background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4);" title="Student opts out of facial recognition">Opt-Out</button>
                        {% endif %}
                      </form>
                    {% endif %}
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
      submitBtn.textContent = "Extracting {{ embedding_dim }}-d {{ active_recognizer }} Embeddings...";
      showAlert("Running YuNet face detection & {{ active_recognizer }} alignment...", "info");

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
      return confirm(`Are you sure you want to delete student "${name}" (${rollNo})?\\n\\nThis will remove their 5x{{ embedding_dim }}-d {{ active_recognizer }} biometric templates and delete all associated attendance records.`);
    }

    function filterGallery() {
      const query = document.getElementById("gallery-search").value.toLowerCase();
      const rows = document.querySelectorAll(".gallery-row");
      rows.forEach(row => {
        const text = row.textContent.toLowerCase();
        row.style.display = text.includes(query) ? "" : "none";
      });
    }

    function toggleOptOutCard() {
      const form = document.getElementById("optout-form");
      const arrow = document.getElementById("optout-toggle-arrow");
      if (form.style.display === "none" || form.style.display === "") {
        form.style.display = "block";
        arrow.style.transform = "rotate(180deg)";
      } else {
        form.style.display = "none";
        arrow.style.transform = "rotate(0deg)";
      }
    }

    async function handleOptOutSubmit(e) {
      e.preventDefault();
      const rollInput = document.getElementById("opt_roll_no");
      const nameInput = document.getElementById("opt_name");
      const guardianInput = document.getElementById("opt_guardian");
      const reasonInput = document.getElementById("opt_reason");
      const submitBtn = document.getElementById("btn-submit-optout");

      const rollNo = rollInput.value.trim().toUpperCase();
      const name = nameInput.value.trim();
      const guardian = guardianInput.value.trim();
      const reason = reasonInput.value.trim();

      if (!rollNo || !name) {
        showAlert("Roll Number and Name are required.", "error");
        return;
      }

      submitBtn.disabled = true;
      submitBtn.textContent = "Registering...";

      const csrfInput = document.querySelector('input[name="csrf_token"]');
      const csrfVal = (csrfInput && csrfInput.value) ? csrfInput.value : '{{ csrf_token() }}';

      const formData = new FormData();
      formData.append("roll_no", rollNo);
      formData.append("name", name);
      formData.append("guardian_name", guardian);
      formData.append("reason", reason);
      formData.append("csrf_token", csrfVal);

      try {
        const res = await fetch("/enroll/opt_out", {
          method: "POST",
          body: formData,
          headers: {
            "X-Requested-With": "XMLHttpRequest",
            "X-CSRFToken": csrfVal
          }
        });
        const data = await res.json();
        if (res.ok && data.success) {
          showAlert(data.message, "success");
          setTimeout(() => {
            window.location.reload();
          }, 1000);
        } else {
          showAlert(data.error || "Failed to register opt-out student.", "error");
          submitBtn.disabled = false;
          submitBtn.textContent = "Register Non-Biometric Student";
        }
      } catch (err) {
        showAlert("Network error registering student: " + err.message, "error");
        submitBtn.disabled = false;
        submitBtn.textContent = "Register Non-Biometric Student";
      }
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



def register_enrollment_routes(app):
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


    @app.route("/student/<roll_no>/toggle_consent", methods=["POST"])
    @login_required
    def toggle_student_consent(roll_no: str):
        """Toggle DPDP consent status between GRANTED and WITHDRAWN for an enrolled student."""
        roll_no = roll_no.strip()
        conn = get_db()
        student = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
        if not student:
            flash(f"Student '{roll_no}' not found.", "error")
            return redirect(url_for("enroll_page"))

        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])
        current_status = consent_map.get(roll_no, "UNKNOWN")

        is_ajax = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or request.is_json
            or "application/json" in request.headers.get("Accept", "")
        )

        if current_status in ["WITHDRAWN", "REFUSED", "REVOKED"]:
            db.grant_student_consent(roll_no, APP_CONFIG["db_path"], purpose="Biometric consent re-granted via web dashboard")
            new_status = "GRANTED"
            msg = f"Consent granted for {student['name']} ({roll_no}). Biometric templates restored for recognition."
        else:
            db.withdraw_student_consent(roll_no, APP_CONFIG["db_path"], reason="Biometric consent withdrawn via web dashboard")
            new_status = "WITHDRAWN"
            msg = f"Consent withdrawn for {student['name']} ({roll_no}). Excluded from facial recognition."

        if is_ajax:
            return jsonify({"success": True, "status": new_status, "message": msg})
        flash(msg, "success")
        return redirect(url_for("enroll_page"))


    @app.route("/enroll/opt_out", methods=["POST"])
    @login_required
    def enroll_opt_out_route():
        """Enroll a student without biometrics (DPDP Act opt-out / non-biometric student)."""
        is_ajax = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or request.is_json
            or "application/json" in request.headers.get("Accept", "")
        )
        roll_no = request.form.get("roll_no", "").strip().upper()
        name = request.form.get("name", "").strip()
        guardian_name = request.form.get("guardian_name", "").strip()
        reason = request.form.get("reason", "").strip() or "Student opted out under DPDP Act 2023"

        if not roll_no:
            err = "Roll Number is required."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        if not name:
            err = "Student Name is required."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        try:
            ref_id = db.enroll_opt_out_student(
                roll_no=roll_no,
                name=name,
                db_path=APP_CONFIG["db_path"],
                guardian_name=guardian_name,
                notes=reason,
            )
        except sqlite3.IntegrityError:
            err = f"Roll Number '{roll_no}' already exists in database."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 409
            flash(err, "error")
            return redirect(url_for("enroll_page"))
        except Exception as e:
            err = f"Failed to register opt-out student: {e}"
            if is_ajax:
                return jsonify({"success": False, "error": err}), 500
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        msg = f"Successfully registered {name} ({roll_no}) as Non-Biometric / Opt-Out student under DPDP Act."
        if is_ajax:
            return jsonify({"success": True, "message": msg, "roll_no": roll_no, "name": name, "student_ref_id": ref_id})
        flash(msg, "success")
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

                msg = f"Successfully enrolled student {name} ({roll_no})! Generated 5x{APP_CONFIG['embedding_dim']}-d {APP_CONFIG['recognizer_name']} templates and 112x112 thumbnail."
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
        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])
        bio_students = sum(1 for s in students if s["emb_bytes"] and s["emb_bytes"] > 0)

        return render_template_string(
            ENROLL_HTML,
            css=BASE_CSS,
            students=students,
            total_students=len(students),
            bio_students=bio_students,
            consent_map=consent_map,
            min_face_px=APP_CONFIG["min_face_px"],
            blur_threshold=APP_CONFIG["blur_threshold"],
        )


    # -----------------------------------------------------------------------------
    # Route: New Attendance Session (Classroom HD Photos Upload)
    # -----------------------------------------------------------------------------

