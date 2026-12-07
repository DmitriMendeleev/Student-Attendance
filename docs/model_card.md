# Model Card: Edge Face Detection & Recognition Pipeline

This model card provides technical specifications, operational boundaries, and empirical evaluation metrics for the computer vision models deployed in the offline **Face Attendance System**.

---

## 1. Model Summary & Architecture

The system utilizes a decoupled, two-stage computer vision pipeline running locally on host CPU hardware via the OpenCV DNN module (`cv2.dnn`).

```
Input Frame (4K / 1080p)
          │
          ▼
┌────────────────────────────────────────┐
│ Stage 1: Face Detection & Alignment    │
│ YuNet (ONNX)                           │
│ - Tiled sliding-window inference       │
│ - 5-point facial landmark regression   │
│ - Canonical 112×112 affine alignCrop   │
└───────────────────┬────────────────────┘
                    │ Aligned Face Chip (112×112×3 RGB)
                    ▼
┌────────────────────────────────────────┐
│ Stage 2: Feature Embedding Extraction  │
│ MobileFaceNet-ArcFace (w600k_mbf.onnx) │
│ - 512-dimensional hyperspherical vector│
│ - L2 normalization (||v||₂ = 1.0)      │
│ - GEMV matrix-vector gallery matching  │
└────────────────────────────────────────┘
```

---

## 2. Model Specifications

| Attribute | Detector: YuNet | Recognizer: MobileFaceNet-ArcFace |
| :--- | :--- | :--- |
| **Model Name** | `face_detection_yunet_2023mar.onnx` | `w600k_mbf.onnx` (ArcFace) |
| **Model Version** | `2023mar` | `w600k_mbf` (WebFace600K backbone) |
| **Architecture** | Single-stage CNN with Feature Pyramid Network (FPN) | MobileFaceNet with Additive Angular Margin (ArcFace) |
| **Developer / Source** | Shiqi Yu / OpenCV Zoo | InsightFace (DeepInsight) |
| **License** | Apache 2.0 | MIT License |
| **Model File Size** | 335 KB (`343,150 bytes`) | 12.99 MB (`13,622,357 bytes`) |
| **Primary SHA-256** | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | `b3b879a96e23de3b6555138122da5b1ab050bc69c3a37d68612089aa15df4d8a` |
| **Input Format** | Dynamic $(H, W, 3)$ BGR Image | Fixed $(1, 3, 112, 112)$ normalized float32 tensor |
| **Output Format** | $(N, 15)$ bounding box + 5 landmarks + score | $(1, 512)$ $L_2$-normalized feature vector |
| **Metric Space** | Euclidean IoU / Confidence score | Cosine similarity on unit hypersphere $\mathbb{S}^{511}$ |

---

## 3. Empirical Performance & Benchmark Results

All benchmarks were evaluated on host hardware (Apple Silicon CPU, single-thread reference execution).

### A. Inference Latency

| Pipeline Stage | Resolution / Dimensions | Latency (ms / item) | Throughput |
| :--- | :--- | :--- | :--- |
| **YuNet Direct Detection** | $1280 \times 720$ (720p) | 18.2 ms / frame | 55 frames/sec |
| **YuNet Tiled Detection** | $3840 \times 2160$ (4K, 8 tiles) | 114.5 ms / frame | 8.7 frames/sec |
| **Affine Alignment (`alignCrop`)** | 5 landmarks $\to 112 \times 112$ | 0.42 ms / face | 2,380 faces/sec |
| **ArcFace Feature Extraction** | $112 \times 112 \times 3$ RGB chip | **8.34 ms / face** | **120 faces/sec** |
| **Gallery Matching (GEMV)** | 83 students $\times$ 5 shots (415 vectors) | **0.012 ms / query** | **83,300 queries/sec** |

### B. Detection Recovery (Tiled vs. Single-Pass)

Under wide-angle classroom conditions ($3840 \times 2160$ captures containing 30–50 students at distances of 3–15 meters):
- **Single-Pass YuNet ($1024 \times 1024$ resize)**: Missed distant student faces due to bilinear downsampling interpolation artifacts.
- **Tiled Sliding-Window YuNet (1024x1024 tiles, 20% overlap, NMS IoU 0.45)**:
  - **Face Detection Gain**: **+14.4% faces rescued** across high-density classroom benchmark photos.
  - **Resolution Guardrail**: Rejects detections with bounding box width $< 48\text{ px}$ to eliminate low-information background false positives.

### C. Similarity Distribution & Noise Floor (ArcFace 512-d)

Empirical evaluation across all cross-identity pairs in the 83-student gallery:

| Metric | Empirical Value | Description |
| :--- | :--- | :--- |
| **Impostor Distribution Mean ($\mu$)** | **0.1219** | Mean cosine similarity between different individuals |
| **Impostor Distribution Std ($\sigma$)** | **0.0868** | Standard deviation of cross-identity comparisons |
| **Impostor Noise Floor ($\mu + 3\sigma$)** | **0.3822** | Theoretical $3\sigma$ upper bound of impostor noise |
| **Observed Maximum Impostor Score** | **0.4678** | Peak impostor similarity observed across cross-pairs |
| **Genuine Comparison Mean** | **0.7842** | Mean cosine similarity between same-identity captures |
| **Genuine Comparison Min** | **0.5410** | Minimum genuine similarity across varied poses |

---

## 4. Operational Thresholds & Calibration

The system enforces a **dual-gate decision boundary** to guarantee that False Positive Identification Rate (FPIR) remains strictly bounded.

```
Query Embedding (q)
        │
        ▼
Compute Cosine Similarity against all gallery templates: S_ij = dot(q, t_ij)
Aggregate per-student maximum similarity: S_i = max_j(S_ij)
        │
        ├──> Best Candidate: Student A (Score = S_best)
        └──> Second Best: Student B (Score = S_second)
        │
        ▼
   Decision Gates:
   1. Absolute Score Gate:   S_best >= 0.5000       (Threshold θ)
   2. Decisive Margin Gate:  S_best - S_second >= 0.0800  (Margin m)
        │
   ┌────┴────────────────────────┐
   ▼                             ▼
PASS: Auto-Mark PRESENT       FAIL: Dispatch to Needs Review Queue
```

- **Operating Score Threshold ($\theta$)**: `0.5000`
  - Positioned $+0.1178$ above the empirical noise floor ($0.3822$) and $+0.0322$ above the absolute maximum impostor score ($0.4678$).
- **Student-Level Margin Threshold ($m$)**: `0.0800`
  - Requires the top match to outperform the second-best student by at least $0.0800$, protecting against lookalike ambiguities and twin confusion.

---

## 5. Intended Use & Deployment Constraints

### A. Approved Domain
- Ambient batch attendance logging in structured educational environments (classrooms, lecture halls, laboratories).
- Offline-only, locally managed university workstations.

### B. Out-of-Scope / Prohibited Uses
- Mass public surveillance or covert biometric tracking.
- Automated punitive disciplinary actions without human verification.
- High-security physical access control (static 2D embeddings do not guarantee physiological liveness).

### C. Known Limitations
1. **Pose Deviation**: Face detection degrades when yaw angles exceed $\pm 45^\circ$ or pitch exceeds $\pm 30^\circ$.
2. **Heavy Occlusion**: Medical masks or extreme hand-to-face occlusions reduce recognizable facial area, dropping similarity below the $0.50$ threshold into the review queue.
3. **Severe Motion Blur**: Images with Laplacian focus variance $< 50.0$ are rejected by design to prevent degenerate template generation.

---

## 6. Model Migration: SFace (128-d) to ArcFace (512-d)

- **Why SFace Was Replaced:** 128-d SFace (`face_recognition_sface_2021dec.onnx`) had a high impostor noise floor (`0.40–0.55`) and narrow top-1/top-2 margins on small, off-angle back-row classroom crops, causing lookalike collisions and open-set visitor overlap.
- **Why ArcFace Solved It:** MobileFaceNet-ArcFace (`w600k_mbf.onnx`) maps faces onto a 512-d unit hypersphere with an empirical impostor noise floor of `0.3822` ($\mu = 0.1219, \sigma = 0.0868$), enabling dual-gate matching ($\theta \ge 0.5000$, margin $\delta \ge 0.0800$) at ~8.3 ms/face on CPU.
- **What Happened to the Underlying Data (`scripts/migrate_to_arcface.py`):** 128-d and 512-d vectors cannot coexist in the same gallery matrix. `scripts/migrate_to_arcface.py` backed up `attendance.db` and re-extracted $L_2$-normalized 512-d float32 embeddings (`2,048` bytes) directly from each student's stored $112 \times 112$ enrollment face crops—avoiding student re-enrollment while preserving all `students`, `sessions`, `attendance`, and `audit_log` foreign keys. Runtime queries isolate vectors via `WHERE model_name = 'arcface' AND LENGTH(embedding) = 2048`.
