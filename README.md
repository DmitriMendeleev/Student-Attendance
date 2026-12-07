![Tests](https://github.com/dmitrimendeleev/student-attendance/actions/workflows/test.yml/badge.svg)

# Classroom Face-Recognition Attendance

Offline face-recognition attendance system built with OpenCV DNN, YuNet, 512-d MobileFaceNet-ArcFace embeddings, SQLite, and Flask.

## How It Works

1. **Detection (`detect.py`):** Tiled sliding-window YuNet (`face_detection_yunet_2023mar.onnx`) splits high-resolution classroom photos into overlapping 1024x1024 tiles and merges detections via NMS.
2. **Alignment & Embedding (`recognizers/arcface.py`):** Each detected face is warped to 112x112 via 5-point landmark affine alignment and embedded into an L2-normalized 512-d float32 vector (`models/w600k_mbf.onnx`).
3. **Matching & Threshold Gating (`recognize.py`, `process_batch.py`):** Query vectors are scored against enrolled student templates in SQLite (`db/`) using cosine similarity. A match is accepted only when both the top-1 score (`>= 0.50`) and the top-1 vs. top-2 student margin (`>= 0.08`) clear the thresholds in `calibration.json` and `config.yaml`.
4. **Review Queue & Opt-Out (`dashboard/`):** Low-confidence detections (`< 0.50`, tagged `UNIDENTIFIED_VISITOR`) and thin-margin matches go to a Flask review queue for manual assignment or rejection. Students who opt out of biometrics are excluded from recognition and marked via manual roll call.

## Why ArcFace Replaced SFace

The active recognizer is 512-d MobileFaceNet-ArcFace (`models/w600k_mbf.onnx`), which replaced 128-d SFace (`face_recognition_sface_2021dec.onnx`) to widen impostor separation (`noise_floor = 0.3822`) on small back-row classroom crops. Existing enrollments were migrated in place from stored 112x112 face thumbnails via `scripts/migrate_to_arcface.py` without re-enrolling students. Legacy SFace (`recognizers/sface.py`) is retained solely for benchmarking in `eval/benchmark_recognizers.py`. See [docs/model_card.md](docs/model_card.md) for the full migration and re-embedding breakdown.

## Screenshots

### Session attendance view
![Session attendance view](docs/images/session_detail.png)

### Manual review queue
![Manual review queue](docs/images/review_queue.png)

## Quickstart

```bash
git clone git@github.com:DmitriMendeleev/Student-Attendance.git
cd Student-Attendance
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

To initialize `config.yaml`, `attendance.db`, and a synthetic demo cohort in one step:

```bash
./setup_demo.sh
./run_dashboard.sh
```

Open `http://127.0.0.1:5001` in a browser (press `Ctrl+C` in the terminal to stop).

## Usage

- **Enroll students:**
  ```bash
  python enroll.py --import-folder enrollments/
  python enroll.py --live-cam --roll-no CS101 --name "Student Name"
  ```
- **Process a classroom session:**
  ```bash
  python process_batch.py data/session_folder --config config.yaml
  ```
- **Launch the dashboard:**
  ```bash
  ./run_dashboard.sh
  ```
  Shortcuts: `Cmd+K` / `Ctrl+K` for navigation; `J`/`K` (next/prev card), `A` (assign), `R` (reject), `D` (defer), `Z` (undo) in the review queue.
- **Maintenance & evaluation:**
  ```bash
  python scripts/sanity_check_gallery.py
  python scripts/set_admin_password.py
  python scripts/cleanup_retention.py
  python scripts/backup_encrypted.py
  python -m eval.calibrate --config config.yaml
  python -m eval.benchmark_recognizers
  ```
- **Run tests:**
  ```bash
  .venv/bin/python -m unittest discover -s tests -p "test_*.py"
  ```

## Directory Layout

- `db/` — SQLite persistence layer (`connection.py`, `students.py`, `sessions.py`, `attendance.py`, `review_queue.py`)
- `dashboard/` — Flask app (`app.py`, `auth.py`, `state.py`, `pages/`, `templates/`, `static/`)
- `recognizers/` — `ArcFaceRecognizer` (active) and `SFaceRecognizer` (benchmarking only)
- `eval/` — Calibration, replay, clustering, drift monitoring, and recognizer benchmarks
- `migrations/` — Schema migrations (`runner.py`, `migration_001.py`–`004.py`)
- `scripts/` — Setup, backup, retention cleanup, and synthetic data scripts
- `tests/` — `unittest` suite
- `docs/` — Model card, DPDP compliance notes, threat model, and walkthroughs
