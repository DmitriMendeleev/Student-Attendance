# Face Attendance System

An automated, strictly offline-first facial recognition attendance system engineered with OpenCV DNN models (**YuNet** for tiled detection and **MobileFaceNet-ArcFace** for 512-dimensional recognition). Designed with biometric privacy safeguards, mathematical quality gates, human-in-the-loop review, and a zero-cloud local SQLite schema.

---

## System Architecture

```mermaid
graph TD
    A[Classroom 4K / HD Photos] -->|Web UI or CLI| B[Tiled Sliding-Window YuNet Detection]
    B -->|Offset Mapping & Global NMS| C{Quality Gates}
    C -->|Min Width < 48px| H[Needs Review Queue]
    C -->|Laplacian Blur < 50.0| H
    C -->|Passed Gates| D[Landmark alignCrop 112x112]
    D --> E[MobileFaceNet-ArcFace 512-d L2 Extraction]
    
    E --> F{GEMV Cohort Gallery Dot Product}
    F -->|Score >= 0.5000 AND Margin >= 0.0800| G[Auto-Marked PRESENT]
    F -->|Low Score, Thin Margin, or Duplicate| H
    
    H -->|Web Review Dashboard| I[Human Professor Review]
    I -->|Assign & Gallery Learn| G
    I -->|Reject & Negative Evidence| J[(Rejected Faces Table & Feedstock)]
    I -->|Defer / Override| H
```

---

## Technology Stack Breakdown

### 1. Computer Vision & Neural Networks
* **OpenCV DNN Engine (`cv2.dnn`)**: High-performance local neural network inference executing directly on CPU hardware without external runtime bloat or cloud connectivity.
* **YuNet Face Detector (`face_detection_yunet_2023mar.onnx`)**:
  * Single-stage convolutional face detector optimized for edge architectures (Shiqi Yu / OpenCV Zoo, Apache 2.0).
  * **Tiled Sliding-Window Inference**: High-resolution 4K images ($3840 \times 2160$) are partitioned into overlapping $1024 \times 1024$ windows with 20% overlap. Preserves small facial details lost during full-frame downsampling and **rescues +14.4% of faces** in dense lecture halls.
  * Outputs a 15-element tensor per detected face ($[x, y, w, h, x_{re}, y_{re}, x_{le}, y_{le}, x_{nt}, y_{nt}, x_{rc}, y_{rc}, x_{lc}, y_{lc}, \text{score}]$).
  * Predicts 5 facial landmarks (right eye, left eye, nose tip, right mouth corner, left mouth corner).
  * Fast Non-Maximum Suppression (NMS IoU 0.45) merges duplicate detections across tile boundaries.
* **MobileFaceNet-ArcFace Recognizer (`w600k_mbf.onnx`)**:
  * Deep convolutional network with Additive Angular Margin loss (InsightFace / DeepInsight, MIT License).
  * **Affine Landmark Alignment (`alignCrop`)**: Standardizes face crops to a canonical $112 \times 112$ RGB chip, guaranteeing rotational invariance.
  * **512-Dimensional Embedding**: Maps aligned face chips to a 512-d unit hypersphere ($\mathbb{S}^{511}$, $\|v\|_2 = 1.0$).
  * Delivers an empirical extraction latency of **8.34 ms/face on CPU**, an impostor mean similarity $\mu = 0.1219$ ($\sigma = 0.0868$), and an impostor noise floor of $0.3822$ (maximum observed impostor: $0.4678$).
* **Abstract Recognizer Interface**:
  * Extensible `BaseFaceRecognizer` interface supports both ArcFace 512-d (primary) and legacy SFace 128-d with seamless backward compatibility.
* **Format & Orientation Intake**:
  * **EXIF Orientation Tag `0x0112`**: Reads metadata to decode upright frames regardless of mobile camera orientation.
  * **Native macOS `sips`**: Converts Apple `.heic` / `.hif` images without third-party dependencies.

---

### 2. Edge Quality Gates & Mathematical Decision Logic

1. **Discrete Laplacian Focus Gate ($\nabla^2 I$)**:
   * Sharpness is measured using the discrete 2nd-order Laplacian operator:
     $$\text{Focus Score} = \text{Var}(\nabla^2 I) = \frac{1}{HW}\sum_{x,y} \left( \nabla^2 I(x,y) - \mu_{\nabla^2 I} \right)^2$$
   * Faces with $\text{Var} < 50.0$ (motion blur, defocus, camera shake) are quarantined to the review queue.
2. **Spatial Resolution Filter**:
   * Minimum bounding box width: $\text{Width} \ge 48\text{px}$ (`min_face_px`). Discards micro-faces and distant background artifacts.
3. **Strict 1:1 Intra-Photo Constraint**:
   * A student identity can only be claimed once per image frame. If multiple crops yield the same top match, only the highest similarity is kept; duplicates are flagged for review.
4. **Student-Level Margin Gate**:
   * Aggregates similarity per student: $S_i = \max_j(\text{sim}(q, t_{ij}))$.
   * Requires:
     - **Score Gate**: $S_{\text{best}} \ge 0.5000$ (well above the $0.3822$ noise floor).
     - **Margin Gate**: $S_{\text{best}} - S_{\text{second\_best}} \ge 0.0800$.
5. **Human-in-the-Loop Gallery Learning & Hard Caps**:
   * Confirmed review items enrich the student's gallery (up to a hard cap of 10 templates, evicting the oldest non-primary template). Primary enrollment templates are immutable.
6. **Negative Evidence Feedstock**:
   * Rejected review crops are saved to `rejected_faces` to suppress recurring impostors.

---

### 3. Statistical Reliability: FAR vs. FPIR

In biometric verification (1:1), the **False Accept Rate (FAR)** measures the probability that a comparison between two different individuals erroneously exceeds the threshold:
$$\text{FAR} = P(\text{Score} \ge \theta \mid \text{Impostor})$$

In open-set classroom identification (1:N), an unconstrained query is compared against an entire gallery of $N$ distinct students. The **False Positive Identification Rate (FPIR)** represents the probability that an impostor falsely matches *at least one* identity in the gallery:
$$\text{FPIR} = 1 - (1 - \text{FAR})^N$$

As classroom size $N$ increases, raw thresholding alone causes FPIR to inflate exponentially:
- At $\text{FAR} = 0.01$ and $N = 80$, unmitigated $\text{FPIR} \approx 1 - (0.99)^{80} \approx 55.2\%$.
- **The System's Mathematical Defense**:
  1. **High Dimensional Margin**: In 512-d hyperspherical space, the empirical impostor distribution exhibits $\mu = 0.1219, \sigma = 0.0868$. At $\theta = 0.50$, the comparison-level $\text{FAR} \approx 0$.
  2. **Student-Level Margin Gate ($m = 0.08$)**: Eliminates ambiguity when multiple students fall near the threshold boundary.
  3. **Cohort Filtering**: Recognition is scoped strictly to students enrolled in the active `course_id`, reducing effective gallery size $N$ and bounding FPIR.

---

### 4. Database Architecture (SQLite Schema v4)

Configured with WAL mode (`PRAGMA journal_mode = WAL;`) and enforced referential integrity (`PRAGMA foreign_keys = ON;`).

```sql
CREATE TABLE schema_version (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE students (
    roll_no TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE courses (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE course_enrollments (
    course_id TEXT NOT NULL,
    student_id TEXT NOT NULL,
    enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (course_id, student_id),
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE,
    FOREIGN KEY (student_id) REFERENCES students(roll_no) ON DELETE CASCADE
);

CREATE TABLE face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    embedding BLOB NOT NULL,     -- 512-d float32 packed BLOB (2,048 bytes)
    thumbnail BLOB,             -- Downsampled 112x112 JPEG chip
    model_name TEXT NOT NULL DEFAULT 'arcface',
    model_version TEXT NOT NULL DEFAULT 'w600k_mbf',
    is_primary INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'web_enroll',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(roll_no) ON DELETE CASCADE
);

CREATE TABLE sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_name TEXT NOT NULL,
    session_date DATE NOT NULL,
    course_id TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE SET NULL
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

CREATE TABLE needs_review (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    face_chip BLOB NOT NULL,
    top_candidate TEXT,
    confidence REAL,
    margin REAL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE rejected_faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    face_chip BLOB NOT NULL,
    embedding BLOB,
    rejection_reason TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE student_consents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id TEXT NOT NULL,
    consent_version TEXT NOT NULL DEFAULT 'v1.0',
    status TEXT NOT NULL CHECK(status IN ('GRANTED', 'REVOKED')),
    granted_at TIMESTAMP,
    revoked_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(roll_no) ON DELETE CASCADE
);

CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    previous_state TEXT,
    new_state TEXT,
    reason TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## Privacy, Security & Data Sovereignty

* **Biometric Templates vs. One-Way Hashes**:
  512-dimensional facial embeddings are **sensitive biometric data**, not one-way mathematical hashes. Inversion techniques could potentially reconstruct approximate facial representations from raw vectors. Consequently, the system treats stored embeddings as PII and protects them through:
  - **Operating System Full-Disk Encryption (FDE)**: Required at rest via Apple FileVault (macOS) or LUKS (Linux).
  - **Restrictive POSIX Permissions**: Database and configurations enforced at `chmod 0600`.
  - **Ephemeral RAM Ingestion**: Raw classroom captures are purged automatically after 7 days via `eval/retention.py`.
* **Zero Cloud Architecture**:
  Inference, template storage, matching, and review occur 100% locally on host hardware. Zero telemetry, zero cloud analytics, and zero external CDNs.
* **Realistic Fraud Mitigation ("Buddy Punching")**:
  No 2D vision system can claim buddy punching is "impossible" without physiological 3D liveness sensors. However, the system **substantially mitigates and deters proxy attendance** through:
  1. *Strict 1:1 intra-photo matching* (a student cannot be counted twice in a single lecture photo).
  2. *Laplacian focus and resolution gates* (rejecting blurred screen glare and low-res printed copies).
  3. *Ambient proctored capture* (attempting to hold up a physical photo or tablet in a lit lecture hall is socially prohibitive and evident to instructors).
  4. *Immutable audit trail* for all overrides.
* **India DPDP Act Alignment**:
  Compliant with informed consent tracking (`student_consents` v1.0), purpose and storage limitation (`eval/retention.py`), and cascading right-to-erasure (`POST /student/<roll_no>/delete`). See [DPDP Compliance Guide](docs/dpdp_compliance.md) for full statutory alignment.

---

## Comparison: Biometric Ambient vs. Alternative Systems

| Feature | Ambient Face Recognition (Ours) | Bluetooth LE Beacons | Static QR Codes / Pin | GPS Geofencing |
| :--- | :--- | :--- | :--- | :--- |
| **Buddy Punching Deterrence** | **High** (1:1 photo match + quality gates) | Low (Phone/token sharing) | Low (Screenshot sharing) | Low (GPS spoofing app) |
| **Classroom Friction** | **Zero** (Ambient capture) | Medium (App backgrounding) | High (Queue to scan) | Medium (App permissions) |
| **Presence vs Proximity** | **Proves physical person** | Proves device proximity | Proves code possession | Proves device location |
| **Data Sovereignty** | **100% Offline (Local SQLite)** | Requires local radio | Requires local server | Requires cloud GPS API |

---

## Quickstart Guide

### 1. Installation & Environment Setup

```bash
# 1. Clone repository and initialize Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install approved dependencies (OpenCV DNN, NumPy, Pillow, PyYAML, Flask)
pip install -r requirements.txt

# 3. Download model weights with verified SHA-256 checksums
python download_models.py
```

### 2. Database Migrations

Apply schema migrations up to version 4 with automated `.bak` snapshot generation:
```bash
python migrations/runner.py up
```

### 3. Run Test Suite

Run the full automated test suite (37 unit, integration, and regression tests):
```bash
python -m unittest discover -s . -p "test_*.py"
```

### 4. Launch Local Review Dashboard

Start the local administrative dashboard (bound to loopback `127.0.0.1:5001`):
```bash
./run_dashboard.sh
```
- **URL**: `http://127.0.0.1:5001`
- **Default Credentials**: Set your password via `python scripts/set_admin_password.py`

### 5. Execute Batch Session via CLI

Process an entire directory of lecture photos:
```bash
./run_batch.sh data/classroom_2026-09-10
```

### 6. Privacy Retention & Drift Monitoring

```bash
# Preview automated retention purge (raw photos older than 7 days, resolved reviews older than 30 days)
python eval/retention.py --dry-run

# Run active retention purge
python eval/retention.py

# Monitor gallery drift and inter-student separation
python eval/drift_monitor.py
```

---

## Documentation Links

- **[Model Card](docs/model_card.md)**: Model architecture, empirical latency, noise floor, and operational thresholds.
- **[Threat Model](docs/threat_model.md)**: Asset inventory, attack surfaces, STRIDE vectors, and mitigations.
- **[DPDP Compliance Guide](docs/dpdp_compliance.md)**: Statutory compliance with India's Digital Personal Data Protection Act, 2023.
- **[Viva Q&A Deep Dive](viva_qa.md)**: Comprehensive viva defense questions and technical explanations.
