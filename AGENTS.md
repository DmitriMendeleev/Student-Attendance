# AGENTS.md — Repository Rules & Architecture Guide

## Project Overview
This repository implements an end-to-end classroom face-recognition attendance system:
1. **Enrollment & Intake** (`enroll.py`, `intake.py`)
2. **Detection & Alignment** (`detect.py`)
3. **Embedding & Recognition** (`recognize.py`, `recognizers/`)
4. **Batch Processing & Threshold Gating** (`process_batch.py`, `calibration.json`)
5. **Persistence & Migrations** (`db/`, `migrations/`)
6. **Admin & Review Dashboard** (`dashboard/`)
7. **Evaluation & Drift Monitoring** (`eval/`)

---

## Critical Guardrails (Non-Negotiable)

1. **Zero Student Data Exposure**
   - Never read, modify, delete, log, or stage local SQLite databases (`*.db`, `*.sqlite*`), encrypted backups (`*.enc`), enrolled student photo galleries, `.env`, or local `config.yaml`.
   - Always use `scripts/synthetic_data.py` or temporary in-memory/tempdir SQLite instances inside automated tests.
   - Preserve all privacy, encryption, and retention mechanisms (`scripts/backup_encrypted.py`, `scripts/cleanup_retention.py`, `docs/dpdp_compliance.md`, `docs/threat_model.md`).

2. **ArcFace Is the Sole Active Recognizer**
   - `ArcFace` (`recognizers/arcface.py`) is the required default across `config.example.yaml`, `calibration.json`, `download_models.py`, `enroll.py`, `recognize.py`, and `process_batch.py`.
   - Keep `recognizers/sface.py` and `scripts/migrate_to_arcface.py` intact **only** for historical reproducibility and `eval/benchmark_recognizers.py`. Never revert default configs or enrollment pipelines to SFace.

3. **Immutable Database Migrations**
   - Never modify existing files in `migrations/migration_00*.py`.
   - Any schema change must be added as a new sequential migration and applied via `migrations/runner.py`.

---

## Repository Structure

```text
├── AGENTS.md                  # Agent rules and architectural boundaries
├── README.md                  # Setup, workflows, and project overview
├── calibration.json           # Calibrated ArcFace similarity & margin thresholds
├── config.example.yaml        # Template configuration (copy to config.yaml)
├── requirements.txt           # Pinned runtime dependencies
├── requirements-dev.txt       # Testing and linting dependencies
├── detect.py                  # Face detection pipeline
├── enroll.py                  # Student enrollment CLI/logic
├── intake.py                  # Session media intake and validation
├── models.py                  # Core domain dataclasses / schemas
├── process_batch.py           # End-to-end batch attendance processor
├── recognize.py               # Embedding extraction and matching logic
├── download_models.py         # Fetches required ONNX weights
├── run_batch.sh               # Entry script for batch attendance runs
├── run_dashboard.sh           # Entry script for launching the web dashboard
├── db/                        # Modular SQLite persistence layer
│   ├── __init__.py            # Re-exports public DB functions for compatibility
│   ├── connection.py          # DB connection, pragmas, and encryption helpers
│   ├── students.py            # Student records and embedding storage
│   ├── sessions.py            # Attendance session metadata
│   ├── attendance.py          # Attendance logs and deduplication queries
│   └── review_queue.py        # Low-confidence / margin-review queue operations
├── dashboard/                 # Modular web dashboard
│   ├── app.py                 # Slim application entrypoint
│   ├── auth.py                # Admin authentication and session checks
│   ├── state.py               # Shared state and caching helpers
│   ├── components/            # Reusable UI widgets and tables
│   └── pages/                 # Route/page modules (enrollment, sessions, review)
├── recognizers/               # Recognizer abstraction & implementations
│   ├── base.py                # Abstract recognizer interface
│   ├── arcface.py             # Active production recognizer
│   └── sface.py               # Legacy recognizer (benchmarking only)
├── eval/                      # Calibration, benchmarking, and drift analysis
│   ├── benchmark_recognizers.py
│   ├── calibrate.py
│   ├── clustering.py
│   ├── dataset.py
│   ├── distance_eval.py
│   ├── drift_monitor.py
│   ├── inventory.py
│   ├── margin.py
│   └── replay.py
├── migrations/                # Ordered database schema migrations
│   ├── runner.py
│   └── migration_001.py ... migration_004.py
├── scripts/                   # Operational, maintenance, and demo scripts
│   ├── backup_encrypted.py
│   ├── cleanup_retention.py
│   ├── migrate_to_arcface.py
│   ├── reconcile_review_queue.py
│   ├── sanity_check_gallery.py
│   ├── set_admin_password.py
│   └── synthetic_data.py
├── tests/                     # Automated pytest suite (feature-named)
└── docs/                      # Compliance, security, model card, and walkthroughs
```

---

## Coding Conventions

- **SQL Isolation:** Keep all SQL queries inside `db/` submodules. `dashboard/`, `scripts/`, and CLI entrypoints must call `db` functions rather than executing raw SQL.
- **Dashboard Modularity:** Keep `dashboard/app.py` under ~300 lines as a routing/layout entrypoint. Place reusable UI blocks in `dashboard/components/` and view logic in `dashboard/pages/`.
- **Backward-Compatible Exports:** Any function moved out of `db.py` into `db/*.py` must remain re-exported in `db/__init__.py`.
- **Test Naming:** Add new tests under `tests/test_<feature>.py`. Do not create `test_phase*.py` files or place test files in the root directory.

---

## Verification Checklist Before Finishing Any Task

1. Run `pytest` and ensure all unit and integration tests pass.
2. Run `ruff check .` (if installed) to verify there are no unused imports or lint errors.
3. Run `git status --short` to confirm no `.db`, `.onnx`, `.enc`, `.env`, or `config.yaml` files are untracked or staged.
