# Classroom Face-Recognition Attendance System

An automated, privacy-first classroom attendance pipeline powered by **ArcFace** 512-d embeddings, top-1/top-2 margin gating, human-in-the-loop review queues, and a modular web dashboard.

---

## Key Features

- **High-Accuracy ArcFace Recognition (`recognizers/arcface.py`):** Extracts 512-dimensional face embeddings with calibrated similarity and margin thresholds (`calibration.json`) to eliminate identity confusion across large student cohorts. (Legacy SFace 128-d is retained solely for historical benchmarking in `eval/benchmark_recognizers.py`.)
- **Confidence & Margin Gating (`eval/margin.py`, `process_batch.py`):** Distinguishes high-confidence matches from ambiguous detections using calibrated top-1 vs. top-2 score margins, routing uncertain cases to a review queue instead of recording false positives.
- **Human-in-the-Loop Review Workflow (`dashboard/`, `scripts/reconcile_review_queue.py`):** Provides an admin interface to inspect, confirm, or reassign borderline detections, manage DPDP Act opt-outs, and reconcile attendance records.
- **Built-In Evaluation & Drift Tooling (`eval/`):** Includes offline replay (`replay.py`), threshold calibration (`calibrate.py`), embedding drift monitoring (`drift_monitor.py`), cluster inspection (`clustering.py`), and recognizer benchmarking (`benchmark_recognizers.py`).
- **Privacy & Compliance Controls (`docs/`):** Local SQLite storage, encrypted backups (`scripts/backup_encrypted.py`), configurable data retention cleanup (`scripts/cleanup_retention.py`), and documented DPDP compliance and threat models.

---

## Project Structure

```text
├── calibration.json           # Active ArcFace threshold & margin configuration
├── config.example.yaml        # Example runtime settings
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Development & test dependencies
├── detect.py                  # Face detection module
├── enroll.py                  # Student enrollment workflow
├── intake.py                  # Classroom photo/frame intake
├── models.py                  # Core data models
├── process_batch.py           # Batch session recognition & attendance logging
├── recognize.py               # Face recognition & scoring engine
├── download_models.py         # Model weight downloader
├── run_batch.sh               # Batch processing launcher
├── run_dashboard.sh           # Web dashboard launcher
├── db/                        # Modular SQLite persistence package
├── dashboard/                 # Modular web UI (auth, state, components, pages)
├── recognizers/               # Recognizer interface (ArcFace active, SFace benchmark-only)
├── eval/                      # Calibration, replay, drift, and distance metrics
├── migrations/                # Schema versioning and migration runner
├── scripts/                   # Backup, retention, admin setup, and synthetic demo scripts
├── tests/                     # Automated test suite
└── docs/                      # Model card, DPDP compliance, threat model, encryption notes
```

---

## Quickstart

### 1. Clone and Install Dependencies
```bash
git clone git@github.com:DmitriMendeleev/Student-Attendence.git
cd Student-Attendence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Settings and Admin Credentials
```bash
cp config.example.yaml config.yaml
python scripts/set_admin_password.py
```

### 3. Download Model Weights
```bash
python download_models.py
```

### 4. Initialize the Database
```bash
python -m migrations.runner
```

### 5. One-Command Demo Setup (Optional)
If you do not have classroom images on hand, bootstrap `config.yaml`, initialize `attendance.db`, and populate a synthetic demo cohort in one step:
```bash
./setup_demo.sh
./run_dashboard.sh
```

---

## Core Workflows

### Enroll Students
Register student profiles and compute baseline ArcFace embeddings:
```bash
python enroll.py --import-folder enrollments/
# Or live webcam enrollment:
python enroll.py --live-cam --roll-no CS101 --name "Student Name"
```
*(Or enroll directly through the web dashboard's Enrollment view.)*

### Process a Classroom Session
Run batch detection, recognition, deduplication, and attendance logging:
```bash
./run_batch.sh
# Or invoke directly:
python process_batch.py data/session_folder --config config.yaml
```

### Launch the Admin & Review Dashboard
```bash
./run_dashboard.sh
```
- **Command Palette:** Press `Cmd+K` (or `Ctrl+K`) to jump between sessions and views.
- **Review Queue Keyboard Triage:** Use `J`/`K` (or `ArrowRight`/`ArrowLeft`) to navigate cards, `A` to Assign, `R` to Reject, `D` to Defer, and `Z` to Undo the last approval.

### Maintenance & Privacy Scripts
```bash
python scripts/sanity_check_gallery.py
python scripts/set_admin_password.py
python scripts/cleanup_retention.py
python scripts/backup_encrypted.py
```

### Calibrate Thresholds & Evaluate
Recalibrate similarity and margin thresholds on a validation set or benchmark recognizers:
```bash
python -m eval.calibrate --config config.yaml
python -m eval.benchmark_recognizers
```

### Run the Test Suite
```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

---

## Documentation

- **[Model Card](docs/model_card.md):** Architecture details, intended use, and ArcFace migration notes.
- **[DPDP Compliance](docs/dpdp_compliance.md):** Data minimization, consent, retention, and deletion workflows.
- **[Threat Model](docs/threat_model.md):** Attack surface analysis and operational mitigations.
- **[Encryption Evaluation](docs/encryption_evaluation.md):** Storage and backup encryption design.
- **[Phase Walkthroughs](docs/phase_walkthroughs.md):** Engineering history and design evolution.
- **[Viva & Interview Q&A](docs/viva_qa.md):** Technical deep-dives and cross-question preparation.
