# India DPDP Act Compliance Guide

This guide details the technical and operational alignment of the **Face Attendance System** with India's **Digital Personal Data Protection (DPDP) Act, 2023** (Act No. 22 of 2023).

---

## 1. Regulatory Context & Fiduciary Roles

Under the DPDP Act 2023:
- **Data Fiduciary**: The educational institution (University / College / Department) determining the purpose and means of processing digital personal data.
- **Data Principal**: The student whose facial biometric data and attendance records are processed.
- **Data Processor**: The local, offline Face Attendance System software executing processing on behalf of the Data Fiduciary.

Because this system operates strictly **offline on local university infrastructure** with zero cloud transmission or third-party vendor access, data sovereignty remains entirely within the institutional perimeter.

---

## 2. Core Compliance Matrix

| DPDP Principle | Statutory Provision | Technical Implementation in System | Verification / Audit Artifact |
| :--- | :--- | :--- | :--- |
| **Notice & Informed Consent** | Section 6(1) & 6(3) | Explicit student consent tracking in `student_consents` table with version tracking (`v1.0`). Enrollment blocked without affirmative consent. | Table: `student_consents`<br>Field: `consent_version`, `status = 'GRANTED'` |
| **Purpose Limitation** | Section 7(a) & 8(2) | Biometric templates restricted exclusively to course attendance verification. Secondary sharing or profiling is prohibited by architectural design. | Table: `sessions`, `courses`<br>Scope: Course-specific cohort filtering |
| **Storage Limitation** | Section 8(7) & 8(8) | Automated retention worker (`eval/retention.py`) auto-purges raw classroom photos after 7 days and resolved reviews after 30 days. | Module: `eval/retention.py`<br>Config: `retention.raw_photo_days: 7` |
| **Data Minimization** | Section 6(1) | Raw enrollment photographs discarded from RAM after feature extraction. Only downsampled $112 \times 112$ thumbnail previews stored. | Storage: 512-d float vectors + $112 \times 112$ chips |
| **Right to Erasure ("To Be Forgotten")** | Section 12(1)(b) | Hard deletion cascade via `delete_student_data(roll_no)` purging student record, embeddings, attendance logs, and consents. | API: `POST /student/<roll_no>/delete`<br>Table: `audit_log` (Tombstone only) |
| **Right to Correction** | Section 12(1)(a) | Human-in-the-loop review dashboard allows professors to rectify erroneous marks, unassign false matches, or manually override sessions. | Dashboard: `/review`<br>Action: `OVERRIDE_PRESENT`, `REASSIGN` |
| **Reasonable Security Safeguards** | Section 8(5) | OS Full-Disk Encryption (FileVault / LUKS), POSIX 0600 file modes, CSRF tokens, PBKDF2 hashing, rate limiting. | Threat Model: `docs/threat_model.md` |

---

## 3. Technical Implementation Details

### A. Informed Consent Logging (Section 6)
Every student enrolled in the system must execute an affirmative consent agreement prior to biometric template extraction.

```sql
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
```

1. **Explicit Versioning**: Consents are stamped with the active institutional policy version (e.g., `v1.0`). If university biometric policies change, consent status can be invalidated system-wide to prompt re-authorization.
2. **Revocation Mechanism**: Students can withdraw consent at any time. When consent is revoked (`status = 'REVOKED'`), the student is immediately omitted from automated recognition galleries, preventing automated camera matching.

---

### B. Storage Limitation & Automated Retention (Section 8)
Under Section 8(7) of the DPDP Act, personal data must be erased as soon as the purpose for which it was collected has been served.

The system incorporates an automated retention lifecycle worker (`eval/retention.py`):
```yaml
# config.yaml
retention:
  raw_photo_days: 7        # Classroom multi-student images purged after 7 days
  review_days: 30          # Resolved review queue items purged after 30 days
  low_confidence_days: 14  # Unassigned low-confidence face chips purged after 14 days
```

- **Raw Classroom Capture Cleanup**: Wide-angle classroom photos in `data/intake/` are permanently deleted after 7 calendar days. Attendance marks derived from those photos persist in `attendance`.
- **Review Queue Chip Cleanup**: Once a review item is approved or rejected by the professor, the stored facial chip is kept for 30 days to facilitate grievance arbitration, after which the binary image data is shredded.

---

### C. Right to Erasure & Data Rectification (Section 12)
Data Principals have statutory rights to review their digital records and demand correction or complete erasure.

1. **Cascading Erasure (`db.delete_student_data`)**:
   ```sql
   PRAGMA foreign_keys = ON;
   DELETE FROM students WHERE roll_no = ?;
   ```
   Enforcing SQLite foreign key cascading guarantees that deleting a student's roll number permanently and synchronously erases:
   - All 512-d feature vectors from `face_embeddings`.
   - All enrolled thumbnail previews.
   - All session presence entries in `attendance`.
   - All pending and resolved items in `needs_review`.
   - All consent tracking entries in `student_consents`.
2. **Audit Logging & Accountability**:
   An immutable administrative audit log records that the deletion occurred, logging the actor, action (`STUDENT_DELETED`), and timestamp, without retaining any biometric data or facial imagery:
   ```json
   {
     "action": "STUDENT_DELETED",
     "actor": "admin",
     "target_type": "student",
     "target_id": "CS101",
     "reason": "Data Principal Erasure Request under DPDP Sec 12"
   }
   ```

---

## 4. Operational Checklist for Educational Institutions

Before deploying the system in an academic semester, administrators must:
- [x] Publish the **Biometric Notice & Consent Agreement** to enrolled students during course registration.
- [x] Configure `retention.raw_photo_days` according to university record retention guidelines (recommended $\le 7$ days).
- [x] Verify OS Full-Disk Encryption (macOS FileVault or Linux LUKS) is active on the host machine.
- [x] Restrict database file permissions: `chmod 0600 attendance.db config.yaml`.
- [x] Change the default administrative dashboard password from `admin` to a strong institutional credential via `scripts/set_admin_password.py`.
- [x] Establish a documented grievance redressal workflow allowing students to dispute attendance marks within 14 calendar days of lecture execution.
