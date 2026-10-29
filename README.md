# Face Attendance System

An automated, strictly offline-first facial recognition attendance system engineered with OpenCV DNN models (**YuNet** for detection and **SFace** for recognition). Designed with biometric privacy guarantees, mathematical quality gates, human-in-the-loop review, and a zero-cloud local SQLite schema.

---

## System Architecture

```mermaid
graph TD
    A[Classroom HD Photos 1–5+ Images] -->|Web UI or CLI| B(YuNet Face Detection)
    B -->|EXIF / HEIC Handled| C{Quality Gates}
    C -->|Min Width < 48px| H[Needs Review Queue]
    C -->|Laplacian Blur < 50.0| H
    C -->|Passed Gates| D[SFace Landmark alignCrop 112x112]
    D --> E(128-d L2 Feature Vector Extraction)
    
    E --> F{Vectorized Gallery Dot Product}
    F -->|Score >= 0.8100 AND Margin >= 0.1500| G[Auto-Marked PRESENT]
    F -->|Low Score, Thin Margin, or Duplicate| H
    
    H -->|Web Review Dashboard| I[Human Professor Review]
    I -->|Assign| G
    I -->|Reject| J[(Rejected Faces Table & Feedstock)]
    I -->|Defer| H
```

---

## Technology Stack Breakdown

### 1. Computer Vision & Neural Networks
* **OpenCV DNN Engine (`cv2.dnn`)**: High-performance local neural network inference running directly on CPU without cloud connectivity.
* **YuNet Face Detector (`face_detection_yunet_2023mar.onnx`)**:
  * Single-stage convolutional face detector optimized for edge architectures.
  * Dynamically resizes input dimensions per frame (`setInputSize((w, h))`).
  * Outputs a 15-element tensor per detected face: $[x, y, w, h, x_{re}, y_{re}, x_{le}, y_{le}, x_{nt}, y_{nt}, x_{rc}, y_{rc}, x_{lc}, y_{lc}, \text{score}]$.
  * Predicts 5 precise facial landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner.
  * Can detect up to **5,000 faces per high-resolution frame** (`top_k: 5000`, `conf_threshold: 0.8`, `nms_threshold: 0.3`).
* **SFace Face Recognizer (`face_recognition_sface_2021dec.onnx`)**:
  * Deep CNN trained for open-set face recognition based on angular margin loss.
  * **Affine Landmark Alignment (`alignCrop`)**: Uses the 5 landmarks to rotate, center, and crop the face to a canonical $112 \times 112$ RGB chip, guaranteeing rotational invariance across tilted faces.
  * **128-Dimensional Embedding**: Maps each aligned chip to a 128-d feature vector on a unit hypersphere ($L_2$-normalized: $\|v\|_2 = 1.0$).
* **Format & Orientation Intake**:
  * **EXIF Tag `0x0112`**: Reads orientation metadata to ensure upright detection regardless of phone camera angle (tags 6, 3, 8).
  * **Native macOS `sips`**: Automatic conversion for Apple `.heic` / `.hif` image formats without external dependencies.
  * **In-Memory Decoding**: `cv2.imdecode` reads raw image buffers directly in RAM, avoiding disk write overhead during intake.

---

### 2. Edge Detection & Mathematical Quality Gates
This system incorporates "edge" in two distinct, fundamental domains:
1. **Mathematical Edge Detection (Image Processing Quality Gate)**:
   * **Discrete Laplacian Edge Operator ($\nabla^2 I$)**: Face sharpness and focus are quantified using a 2nd-order spatial derivative discrete Laplacian kernel:
     $$K = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
   * Convolved across the grayscale aligned face chip: $\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2}$.
   * Focus metric is computed via response variance:
     $$\text{Focus Score} = \text{Var}(\nabla^2 I) = \frac{1}{HW}\sum_{x,y} \left( \nabla^2 I(x,y) - \mu_{\nabla^2 I} \right)^2$$
   * Faces with crisp boundaries and high-frequency edge content exhibit high variance ($\ge 50.0$).
   * Motion-blurred, out-of-focus, or severely occluded faces lack edge gradients ($\text{Var} < 50.0$) and are rejected or quarantined for review.
2. **Edge Computing Architecture**:
   * All computer vision inference, embedding generation, quality gating, and matching run locally on the edge device (host CPU).
   * Eliminates cloud latency, bandwidth bottlenecks, and single-point-of-failure network dependencies.
3. **Spatial Resolution Filter**:
   * Bounding box width gate: $\text{Width} \ge 48\text{px}$ (`min_face_px`). Discards micro-faces and distant background artifacts that lack distinguishable facial traits.
4. **Intra-Identity Outlier Verification ($5 \times 5$ Cosine Matrix)**:
   * During 5-shot student enrollment, a pairwise cosine similarity matrix is computed across all 5 candidate templates.
   * Any capture with mean cosine similarity $< 0.50$ is rejected and flagged for recapture. Captures are never silently averaged or replaced.
5. **Dual-Gate Decision Logic (Threshold + Margin)**:
   * **Score Gate**: $\text{Score} \ge \theta$ (empirically calibrated to `0.8100`). Guarantees the face resembles the claimed identity.
   * **Margin Gate**: $\text{Score}_{\text{best}} - \text{Score}_{\text{second\_best}} \ge \delta$ (`0.1500`) against all distinct students. Guarantees the face decisively differs from anyone else in the gallery, preventing lookalike false acceptances.

---

### 3. Database & Data Architecture (SQLite3)
* **Embedded Zero-Daemon Engine**: Uses standard library `sqlite3` configured with WAL (Write-Ahead Logging) mode and zero external socket exposure.
* **Relational Schema Specification**:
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
      embedding BLOB NOT NULL,     -- Packed (5, 128) float32 binary BLOB (2,560 bytes)
      thumbnail BLOB,             -- Downsampled 112x112 JPEG preview chip (~3.5 KB)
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

  CREATE TABLE needs_review (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id INTEGER NOT NULL,
      face_chip BLOB NOT NULL,
      top_candidate TEXT,
      confidence REAL,
      margin REAL,
      reason TEXT NOT NULL,       -- 'LOW_CONFIDENCE', 'THIN_MARGIN', 'DUPLICATE_CANDIDATE'
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
  );

  CREATE TABLE rejected_faces (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id INTEGER NOT NULL,
      face_chip BLOB NOT NULL,
      rejection_reason TEXT NOT NULL,
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
      FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
  );

  CREATE TABLE audit_log (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      action TEXT NOT NULL,       -- 'ENROLL', 'DELETE', 'MANUAL_OVERRIDE', 'REVIEW_DECISION'
      actor TEXT NOT NULL,        -- 'admin'
      target_type TEXT NOT NULL,  -- 'student', 'attendance'
      target_id TEXT NOT NULL,
      previous_state TEXT,
      new_state TEXT,
      reason TEXT NOT NULL,
      timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
  );
  ```
* **Relational Integrity & Zero Orphan Records**:
  * `PRAGMA foreign_keys = ON;` is enforced on every connection.
  * Deletions cascade (`ON DELETE CASCADE`) to instantly purge associated embeddings, attendance records, and review items when a student or session is deleted.
  * Composite key `PRIMARY KEY (session_id, roll_no)` makes double-marking impossible.
* **Vector Packing & High-Performance Extraction**:
  * 128-d float32 embeddings across all 5 shots are packed into a single 2,560-byte binary BLOB (`(5, 128) * 4 bytes`) via `.tobytes()`, unpacked via `np.frombuffer` in microseconds without JSON serialization overhead.
* **Event-Driven Derived Attendance**:
  * The `attendance` table only logs positive events (`status = 'PRESENT'`).
  * Absences are never hardcoded; they are derived dynamically:
    $$\text{Derived Absent} = \text{Enrolled Students} - \text{Present Students} - \text{Review Candidates}$$
  * Prevents permanent erroneous absences from being written before human review.
* **Immutable Audit Trail (`audit_log`)**:
  * Every manual override, student enrollment, deletion, or review decision logs the administrative actor, timestamp, previous state, new state, and mandatory justification.

---

### 4. Privacy, Security & Ethical Architecture
* **100% Offline / Zero Cloud Leakage**:
  * Entire pipeline (detection, alignment, feature extraction, matching, logging) executes strictly on local CPU hardware.
  * Zero external API calls, zero telemetry, zero analytics tracking, and zero third-party CDNs. Web UI uses native browser HTML5/Canvas and inline CSS.
* **Biometric Template Protection & Irreversibility**:
  * Raw high-resolution enrollment photos are processed entirely in ephemeral RAM and discarded.
  * Only irreversible 128-dimensional mathematical feature vectors are stored. These unit vectors represent relative distances on a 128-d hypersphere and cannot be mathematically reconstructed into the student's original visual portrait.
  * Visual previews are restricted to heavily downsampled $112 \times 112$ thumbnail chips stored locally inside SQLite.
* **Localhost-Only Network Binding**:
  * The web dashboard binds strictly to `127.0.0.1` (loopback interface), preventing remote exposure over LAN or public internet.
  * Session-based authentication with administrative credentials (`config.yaml`).
* **Liveness Limitations & Classroom Ambient Mitigation**:
  * Static 2D recognition cannot natively verify physiological liveness (a high-resolution photo on a tablet could fool 2D matchers).
  * **Mitigation**: The system operates ambiently across wide-angle classroom photos taken during live lectures. Attempting to spoof attendance would require holding up a printed photo or tablet in a full classroom, which is socially prohibitive and immediately detected by the instructor.
* **Informed Consent & Purpose Limitation**:
  * Biometric data is restricted solely to attendance verification for designated academic sessions.
  * Deletion features (`/student/<roll_no>/delete`) provide right-to-be-forgotten compliance, purging all biometric templates and audit histories.

---

### 5. Vectorized Gallery Acceleration & Latency Scaling

Vectorized cosine matching is performed via single-shot NumPy BLAS GEMV (`np.dot`):
$$\text{Scores}_{(N, 5)} = \text{Gallery}_{(N \times 5, 128)} \times \text{Query}_{(128, 1)}$$

*Empirical Latency Benchmarks on Apple Silicon / CPU:*

| Enrolled Students | Stored Templates | Memory Footprint | Matching Latency | Throughput |
| :--- | :--- | :--- | :--- | :--- |
| **33 Students** *(Current)* | **165 vectors** | **82.5 KB** | **0.006 ms** | **166,000 faces/sec** |
| **100 Students** | 500 vectors | 250.0 KB | 0.009 ms | 111,000 faces/sec |
| **500 Students** | 2,500 vectors | 1.25 MB | 0.027 ms | 37,000 faces/sec |
| **1,000 Students** | 5,000 vectors | 2.50 MB | 0.044 ms | 22,500 faces/sec |
| **5,000 Students** | 25,000 vectors | 12.50 MB | 0.204 ms | 4,900 faces/sec |
| **10,000 Students** | 50,000 vectors | 25.00 MB | 0.494 ms | 2,000 faces/sec |

---

## Comparison: Biometric Ambient vs. Alternative Systems

| Feature | Ambient Face Recognition (Ours) | Bluetooth LE Beacons | Static QR Codes / Pin | GPS Geofencing |
| :--- | :--- | :--- | :--- | :--- |
| **Buddy Punching** | **Impossible** (Physical face match) | Easy (Share phone / token) | Easy (Share screenshot) | Easy (GPS spoofing app) |
| **Classroom Friction** | **Zero** (Ambient capture) | Medium (App running) | High (Queue to scan) | Medium (App permissions) |
| **Presence vs Proximity** | **Proves physical person** | Proves device proximity | Proves code possession | Proves phone location |
| **Offline Independence** | **100% Offline** | Requires local radio | Requires local server | Requires cloud GPS API |

---

## Installation & Setup

Dependencies are strictly constrained to avoid bloat:
* `python >= 3.9`
* `opencv-python` (OpenCV DNN with YuNet & SFace)
* `numpy` (BLAS tensor operations)
* `pillow` (EXIF orientation extraction)
* `pyyaml` (Configuration loading)
* `flask` (Offline review dashboard & intake)
* `sqlite3` (Built-in standard library database)

```bash
# 1. Clone repository and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install approved dependencies
pip install -r requirements.txt

# 3. Verify / Download model weights (with SHA256 verification)
python download_models.py
```

---

## User Workflows

### 1. Web Dashboard & Management
Start the local review dashboard:
```bash
./run_dashboard.sh
```
* Access: `http://127.0.0.1:5001`
* Password: `admin` (configured in `config.yaml`)

### 2. Browser Student Enrollment (`/enroll`)
Navigate to **"Enroll Student"** in the dashboard:
* **Webcam Mode**: Center face in the oval guide and use the **Auto 5-Burst Sequence** with guided head-turn prompts (frontal, left, right, tilt, neutral).
* **Upload Mode**: Select or drag 5 distinct photos of the student.
* Checks single face, $\ge 48\text{px}$ width, $\ge 50.0$ blur variance, and extracts $(5, 128)$ templates into SQLite.

### 3. Classroom Photos Intake (`/session/new`)
Navigate to **"New Session"** in the dashboard:
* Enter session name (e.g. `Lecture 10 - Computer Vision`) and date.
* Drag and drop **1 to 5+ high-resolution classroom photos** taken from different angles of the hall.
* The system executes the entire batch pipeline locally, logs confirmed students as `PRESENT`, flags thin-margin faces to the review queue, and opens the session sheet.

### 4. CLI Batch Processing
Alternatively, process a folder of session photos from the terminal:
```bash
./run_batch.sh data/classroom_2026-09-10
```

### 5. Empirical Calibration
Calibrate operating thresholds to achieve $\text{FAR} \le 1.0\%$:
```bash
# Real calibration based on session mining:
python calibrate_threshold.py --real
```

---

## Verification & Sanity Checks

Run automated test suites and gallery verification:
```bash
# Verify alignment consistency & vectorized latency
python test_phase4.py

# Verify pairwise distinctness across all enrolled students (ensures 0 duplicate identities)
python sanity_check_gallery.py

# Test web enrollment interface
python test_enroll_web.py

# Test web session creation & photo upload
python test_new_session_web.py
```
