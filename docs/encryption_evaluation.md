# Biometric Storage Encryption & Security Evaluation

## 1. Architectural Context & Constraints
The Face Attendance System is designed as an **offline-first, zero-telemetry, edge-deployed application**. It processes biometric facial crops, 128-dimensional floating-point embeddings, and student attendance logs.

Under the project's strict architectural constraints:
1. **Privacy**: Biometric data (images, crops, thumbnails, embeddings) must never leave the local environment unencrypted.
2. **Approved Dependency Stack**: Strictly constrained to Python $\ge 3.9$, `opencv-python`, `numpy`, `pyyaml`, `pillow`, and Python's standard-library `sqlite3`. No native external dependencies (such as C-compiled extensions or custom OpenSSL bindings) may be added without explicit approval.

---

## 2. Comparative Evaluation: SQLCipher vs. OS-Level Disk Encryption

| Criteria | SQLCipher (In-Database Encryption) | OS-Level Disk Encryption (FileVault / LUKS) | Recommendation |
| :--- | :--- | :--- | :--- |
| **Dependency Footprint** | **Heavy**. Requires replacing standard Python `sqlite3` with `pysqlcipher3` or `sqlcipher3`. Requires compilation against OpenSSL and libsqlcipher C-libraries. | **Zero**. Built into operating system kernels (Apple APFS FileVault on macOS, dm-crypt / LUKS on Linux). | **OS-Level** (Zero Python dependency bloat; eliminates cross-platform ABI breakage). |
| **Scope of Protection** | **Incomplete**. Only encrypts the `.db` file. Completely leaves unencrypted: raw photos in `data/`, 5-shot crops in `enrollments/`, thumbnails, session reports in `reports/`, and audit logs. | **Comprehensive**. Encrypts the entire volume at rest. All photos, biometric crops, database files, WAL journals, and temporary files are fully encrypted. | **OS-Level** (Comprehensive data-at-rest coverage). |
| **Performance Overhead** | ~5–15% CPU overhead on every database page read/write. | **0% perceptible overhead**. Accelerated by dedicated CPU hardware instructions (AES-NI / Apple Silicon Crypto Engine). | **OS-Level** (High-throughput batch ingestion without CPU penalty). |
| **Recovery & Disaster Readiness** | High risk of permanent database corruption if key derivation salt or compilation parameters mismatch across interpreter updates. | Well-standardized recovery keys and native enterprise management (MDM / escrow). | **OS-Level** (Reliable and recoverable). |
| **Portability across OS** | High friction between macOS ARM64 (Apple Silicon) and Linux x86_64 servers due to wheel compilation hurdles. | Standardized per host OS: FileVault on macOS, LUKS on Linux. | **OS-Level** (Native per host). |

---

## 3. Recommended Security Architecture

### Primary Layer: OS-Level Volume Encryption
- **macOS Deployment**: Enable **FileVault** (XTS-AES 128/256-bit encryption).
- **Linux Deployment**: Provision storage on **LUKS / dm-crypt** encrypted partitions.

### Secondary Layer: POSIX Least-Privilege Access Controls
Enforce strict filesystem permissions ensuring that only the application execution user account can read or write sensitive biometric data:
```bash
# Secure database and secrets
chmod 0600 attendance.db
chmod 0600 config.yaml

# Secure biometric directory trees
chmod 0700 enrollments/
chmod 0700 data/
chmod 0700 reports/
```

### Tertiary Layer: Offline Encrypted Backups
For offsite archival or disaster recovery, backups of `attendance.db` and `config.yaml` are encrypted using **AES-256-CBC with PBKDF2** via [`scripts/backup_encrypted.py`](file:///Users/harshdeep/Desktop/attendence/scripts/backup_encrypted.py), ensuring zero-dependency, standard OpenSSL compatibility.
