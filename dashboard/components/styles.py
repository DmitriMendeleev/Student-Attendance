"""
dashboard/components/styles.py
Shared inline CSS and fallback SVG assets.
"""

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



DEFAULT_AVATAR_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="112" height="112" viewBox="0 0 112 112" fill="none">
  <rect width="112" height="112" rx="12" fill="#1e293b"/>
  <circle cx="56" cy="40" r="18" fill="#64748b"/>
  <path d="M26 94c0-16.569 13.431-30 30-30s30 13.431 30 30" fill="#64748b"/>
</svg>"""

