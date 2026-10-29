# Face Attendance System - Agent Specification

## Overview & Architecture
This project is an automated face recognition attendance system built with OpenCV DNN models:
- **YuNet**: Lightweight face detection (`face_detection_yunet_2023mar.onnx`)
- **SFace**: 128-dimensional face recognition (`face_recognition_sface_2021dec.onnx`)

Development is organized into sequential, isolated phases:
- **Phase 1 (Completed)**: Core Foundation & Ingestion Pipeline (Models loader, Database schema, Download/checksums, Image intake with HEIC and EXIF orientation handling).
- **Phase 2 (Current)**: Synthetic Data Generation (`synthetic_data.py` - sample images augmentation into `enrollments/<roll_no>_<name>/` with 5 shots each, 4–5 synthetic class-photo composites, contact sheet generation, all outputs labeled synthetic).
- **Phase 3**: Real-time Recognition, Student Enrollment & Attendance Logging UI (Do not begin until Phase 2 is finalized).

---

## Approved Dependency Stack
To preserve system stability and avoid dependency bloat, dependencies are strictly constrained to:
- `python >= 3.9`
- `opencv-python` (OpenCV DNN with YuNet and SFace support)
- `numpy` (Tensor and embedding matrix operations)
- `pyyaml` (Configuration loading)
- `pillow` (EXIF orientation extraction and fallback preprocessing)
- `sqlite3` (Built-in standard library database engine)

No additional dependencies may be added without explicit approval.

---

## Data Model & Applied Patches

### Schema
```sql
PRAGMA foreign_keys = ON;

CREATE TABLE students (
    roll_no TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no TEXT NOT NULL,
    embedding BLOB NOT NULL,
    image_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (roll_no) REFERENCES students(roll_no) ON DELETE CASCADE
);

CREATE TABLE sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name TEXT NOT NULL,
    session_date DATE NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE attendance (
    session_id INTEGER NOT NULL,
    roll_no TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    confidence REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'PRESENT',
    PRIMARY KEY (session_id, roll_no),
    FOREIGN KEY (roll_no) REFERENCES students(roll_no) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
```

### Noted Patches
1. **Foreign Key Enforcement**: SQLite requires `PRAGMA foreign_keys = ON;` per connection.
2. **Cascade Deletions**: Deleting a student cascades to remove corresponding embeddings and attendance records.
3. **Natural Composite Primary Key**: `PRIMARY KEY (session_id, roll_no)` prevents accidental duplicate marks within the same attendance session.
4. **BLOB Optimization**: 128-d float32 embeddings are packed as raw binary BLOBs (`.tobytes()`), unpacked via `np.frombuffer`.

---

## Model Checksums
- **YuNet**: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **SFace**: `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`

Every download URL (primary and fallback) must carry identical SHA256 verification and fail loudly on missing or corrupted files.

---

## Intake Guidelines
1. **HEIC Handling**: Convert via native macOS `sips` or fail loudly. **Never silently skip**.
2. **Orientation Tag 6**: OpenCV 5.0 `cv2.imread(..., IMREAD_COLOR)` auto-rotates EXIF orientation 6 images. If decoded unrotated, manual clockwise rotation must be applied. Single-person intake requires exactly 1 detected face.
3. **Phase Boundary**: `intake.py` does not write to the `students` table — enrollment belongs to Phase 3.
