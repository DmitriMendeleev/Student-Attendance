# Threat Model: Edge Biometric Attendance System

This document outlines the security architecture, threat vectors, attack surfaces, and defensive mitigations for the offline **Face Attendance System** in accordance with STRIDE and defense-in-depth principles.

---

## 1. System Asset Inventory

| Asset Classification | Description | Sensitivity | Security Objective |
| :--- | :--- | :--- | :--- |
| **Biometric Vectors (`face_embeddings`)** | 512-dimensional $L_2$-normalized float32 vectors. | High (Biometric) | Confidentiality, Integrity |
| **Preview Chips (`thumbnail`, `face_chip`)** | $112 \times 112$ canonical aligned facial crops. | High (PII) | Confidentiality, Timely Purge |
| **Student Roster (`students`, `courses`)** | Roll numbers, names, course enrollments. | Moderate (PII) | Confidentiality, Integrity |
| **Attendance Records (`attendance`, `audit_log`)** | Presence logs, timestamps, review justifications. | Moderate | Integrity, Non-repudiation |
| **Session Secrets & Credentials** | Flask session key, PBKDF2 admin password hash. | Critical | Confidentiality, Integrity |

---

## 2. Threat Actors & Capabilities

1. **Unenrolled Outsider / Proxy Student**:
   - *Goal*: Falsify attendance for an absent friend ("buddy punching") or disrupt class records.
   - *Capability*: Can introduce 2D digital images via smartphones, tablets, or printed photos into the classroom environment.
2. **Campus Network Snooper / Malicious Colleague**:
   - *Goal*: Intercept biometric data or spoof administrative commands over local network or Wi-Fi.
   - *Capability*: Passive network monitoring, ARP spoofing, cross-origin request injection.
3. **Physical Device Thief / Untrusted Hardware Access**:
   - *Goal*: Steal the database file (`attendance.db`) directly from host filesystem or backup media.
   - *Capability*: Physical access to host storage media while system is powered off or locked.

---

## 3. Attack Surfaces & Engineering Mitigations

```
                              ATTACK SURFACES & DEFENSES
                              
 [ Physical Classroom ]                 [ Host Machine (127.0.0.1) ]           [ Storage Subsystem ]
  Phone / Print Spoof                    HTTP Request (LAN/Browser)             Physical Theft
           │                                         │                                │
           ▼                                         ▼                                ▼
┌─────────────────────────┐               ┌──────────────────────┐             ┌─────────────────────┐
│ 2D Presentation Attack  │               │ Network / Web Vector │             │  Database Theft     │
│ - Quality Gates (Blur)  │               │ - Loopback Binding   │             │ - OS FDE Encryption │
│ - Min Resolution >=48px │               │ - CSRF Tokens        │             │ - POSIX 0600 Modes  │
│ - 1:1 Intra-Photo Match │               │ - Rate Limiting      │             │ - 0 Cloud Telemetry │
│ - Ambient Instructor Eye│               │ - HttpOnly Cookies   │             │ - Anonymized Purge  │
└─────────────────────────┘               └──────────────────────┘             └─────────────────────┘
```

### Threat 1: 2D Presentation Attacks (Phone Screens, Tablets, Printed Photos)
* **Risk & Mechanism**:
  A student holds up a high-resolution smartphone display or printed photograph of an absent peer during classroom photo capture. Because standard 2D feature extractors evaluate geometric and textural facial patterns without depth sensing, static 2D matchers are vulnerable to presentation attacks.
* **Documented Limitation**:
  The system does not include active 3D depth sensors, infrared illumination, or challenge-response physiological liveness detection.
* **Engineering & Operational Mitigations**:
  1. **Image Quality Gates**:
     - *Discrete Laplacian Blur Variance*: Images must exceed $\text{Var}(\nabla^2 I) \ge 50.0$. Screen glare, moiré interference, and defocus from secondary screen capture produce characteristic edge artifacts that fail focus gating.
     - *Spatial Resolution Gate*: Rejects faces smaller than $48 \times 48\text{ px}$, preventing distant, low-resolution screen projections.
  2. **1:1 Intra-Photo Constraint**:
     - Within a single classroom frame, a student identity can be matched at most once. If a student is physically present and also displayed on a phone screen, the duplicate candidate arbitration triggers and flags the incident to the `needs_review` queue.
  3. **Multi-Angle Cross-Photo Validation**:
     - Attendance sessions intake 1–5+ wide-angle photos taken from distinct vantage points of the lecture hall. A spoofed 2D flat display exhibits extreme planar skew, perspective distortion, and illumination changes when captured across varying angles.
  4. **Ambient Social Deterrence & Human Oversight**:
     - Photographs are captured openly by instructors in a lit lecture room. Conspicuously displaying a phone screen or printed mask to a camera in a full hall is socially prohibitive and immediately visible to the human proctor.

---

### Threat 2: Database Theft & Biometric Template Inversion
* **Risk & Mechanism**:
  An adversary gains unauthorized access to `attendance.db` or backup snapshots. If biometric embeddings were treated as irreversible cryptographic hashes, template theft might be deemed harmless; however, **512-dimensional embeddings are sensitive biometric templates**, not one-way hashes. Advanced reconstruction algorithms (feature-to-image reconstruction) can synthesize approximate facial representations from raw embeddings.
* **Engineering Mitigations**:
  1. **Zero Cloud Architecture & Local Sovereignty**:
     - Zero telemetry, zero cloud synchronization, zero third-party visual APIs. Data never traverses the Internet.
  2. **Operating System Full-Disk Encryption (FDE)**:
     - Biometric data at rest is protected via hardware-accelerated OS volume encryption (macOS FileVault with Apple T2/Secure Enclave; Linux LUKS with AES-XTS-256). Physical theft of powered-off laptops or extracted NVMe drives yields unreadable ciphertext.
  3. **POSIX 0600 Filesystem Permissions**:
     - Database files, backups, and configuration files are restricted strictly to user read/write (`chmod 0600`), blocking unauthorized local UNIX processes or non-root users from reading SQLite tables.
  4. **Ephemeral RAM Processing & Automated Retention**:
     - High-resolution raw classroom photos are retained for a maximum of 7 days before automated deletion by the retention worker. Only downsampled $112 \times 112$ thumbnail previews are stored for human review verification.

---

### Threat 3: Web Dashboard Exploitation (CSRF, Session Hijacking, Brute Force)
* **Risk & Mechanism**:
  A student on the same campus Wi-Fi network attempts to brute-force the professor's dashboard login, hijack session cookies, or trigger unauthorized state changes via Cross-Site Request Forgery (CSRF).
* **Engineering Mitigations**:
  1. **Strict Loopback Binding**:
     - The Flask web dashboard binds strictly to `127.0.0.1` (loopback interface) by default, blocking inbound connections originating from external LAN devices or campus Wi-Fi.
  2. **Cryptographic CSRF Tokens**:
     - All state-altering POST/DELETE endpoints (`/session/new`, `/review/resolve`, `/enroll`, `/student/<roll>/delete`) enforce per-session cryptographic CSRF tokens, rejecting forged cross-site requests.
  3. **Hardened Cookie Policy**:
     - Session cookies are provisioned with `HttpOnly = True` (blocking JavaScript access via XSS) and `SameSite = 'Lax'` (restricting cross-site cookie transmission).
  4. **In-Memory IP Sliding-Window Rate Limiting**:
     - Authentication endpoints enforce sliding-window rate limiting (maximum 5 failed attempts per minute per IP), preventing automated brute-force password guessing. Passwords are saved with PBKDF2-SHA256 password hashing ($1,000,000$ iterations).

---

### Threat 4: False Positive Identification Drift & Template Poisoning
* **Risk & Mechanism**:
  During human-in-the-loop review, a professor accidentally approves a false match, adding an impostor template to a student's gallery. Over time, the corrupted gallery accepts unrelated faces.
* **Engineering Mitigations**:
  1. **Learned Template Hard Cap & Primary Immutability**:
     - Each student gallery holds at most 10 templates. The primary enrollment template (`is_primary = 1`) is immutable and can never be evicted.
  2. **Centroid Distance Gate for Learned Embeddings**:
     - Human-assigned templates are only ingested into the gallery if their cosine distance to the student's existing centroid is $< 0.35$ (similarity $\ge 0.65$), rejecting rogue outliers.
  3. **Negative Evidence Suppression (`rejected_faces`)**:
     - Rejected review crops are permanently recorded with their 512-d embeddings. Candidates matching known rejected faces are actively suppressed from auto-acceptance.
  4. **Gallery Drift Monitor (`eval/drift_monitor.py`)**:
     - Tracks pairwise distance drift, minimum inter-student margins, and flags gallery degradation before operational compromise.

---

## 4. Defense-in-Depth Summary

| Layer | Defense Mechanism | Vulnerability Addressed |
| :--- | :--- | :--- |
| **Physical** | Ambient classroom capture, proctored photography | 2D phone/photo presentation attacks |
| **Input / Vision** | Laplacian focus filter, min-pixel guardrails | Blurry crops, low-resolution artifacts |
| **Algorithm** | Dual-gate (score $\ge 0.50$ + margin $\ge 0.08$), GEMV | Twin/lookalike ambiguity, false accepts |
| **Network** | Loopback binding (`127.0.0.1`), rate limiting | Remote campus network attacks |
| **Application** | CSRF tokens, HttpOnly/SameSite cookies, PBKDF2 | Session hijacking, cross-site forgery |
| **Data Storage** | OS Full-Disk Encryption, POSIX 0600, automated retention | Hardware theft, excessive data retention |
| **Human Layer** | Review queue for thin margins, full audit log | Algorithmic edge cases, accountability |
