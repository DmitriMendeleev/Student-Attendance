"""
db.py
SQLite database layer for the facial recognition attendance system.
Adapted to the Phase 3 schema:
  - students (
      student_ref_id INTEGER PRIMARY KEY AUTOINCREMENT,
      roll_no TEXT UNIQUE NOT NULL,
      name TEXT NOT NULL,
      embeddings BLOB NOT NULL,   -- Packed (5, 128) float32 array (2,560 bytes)
      thumbnail BLOB NOT NULL,    -- JPEG-encoded 112x112 face chip (~2-3 KB)
      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
  - sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, session_name, session_date, created_at)
  - attendance (session_id, roll_no, timestamp, confidence, status, PRIMARY KEY (session_id, roll_no))
"""

import os
import shutil
import glob
import sqlite3
import numpy as np
import yaml

DEFAULT_DB_PATH = "attendance.db"


def get_db_path_from_config(config_path: str = "config.yaml") -> str:
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
                if cfg and "database" in cfg and "path" in cfg["database"]:
                    return cfg["database"]["path"]
        except Exception:
            pass
    return DEFAULT_DB_PATH


def get_connection(db_path: str = None) -> sqlite3.Connection:
    """Obtain a SQLite database connection with row factory and foreign keys enabled."""
    if db_path is None:
        db_path = get_db_path_from_config()

    parent_dir = os.path.dirname(os.path.abspath(db_path))
    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = None):
    """
    Initializes all relational tables per Phase 5 Data model.
    Applies integrity patches:
      - PRAGMA foreign_keys = ON;
      - UNIQUE constraint on students(roll_no)
      - Natural composite PRIMARY KEY (session_id, student_ref_id) on attendance with UNIQUE(session_id, roll_no)
      - Sticky manual tracking: attendance.manual BOOLEAN DEFAULT 0
      - ON DELETE CASCADE from students and sessions to attendance and needs_review
      - Binary BLOB storage for packed (5, 128) float32 embeddings
      - JPEG-encoded thumbnail BLOB storage
      - needs_review queue for quality gates, thin-margin/low-conf candidates, and duplicates
    """
    conn = get_connection(db_path)
    with conn:
        # Run migrations runner to ensure schema is at latest version
        try:
            from migrations.runner import run_migrations
            run_migrations(db_path or get_db_path_from_config())
        except Exception as e:
            pass
        # 1. Students (Phase 3 schema)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_ref_id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                embeddings BLOB NOT NULL,
                thumbnail BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # 2. Attendance Sessions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT NOT NULL,
                session_date DATE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        # Check if attendance table exists and needs migration to Phase 5 schema
        table_info = conn.execute("PRAGMA table_info(attendance);").fetchall()
        col_names = [col[1] for col in table_info]
        if table_info and "student_ref_id" not in col_names:
            # Migrate attendance table
            conn.execute("""
                CREATE TABLE attendance_migrated (
                    session_id INTEGER NOT NULL,
                    roll_no TEXT NOT NULL,
                    student_ref_id INTEGER NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PRESENT',
                    manual BOOLEAN NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, student_ref_id),
                    UNIQUE (session_id, roll_no),
                    FOREIGN KEY (roll_no) REFERENCES students(roll_no) ON DELETE CASCADE,
                    FOREIGN KEY (student_ref_id) REFERENCES students(student_ref_id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
            """)
            conn.execute("""
                INSERT OR IGNORE INTO attendance_migrated (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                SELECT a.session_id, a.roll_no, s.student_ref_id, a.timestamp, a.confidence, a.status, 0
                FROM attendance a
                JOIN students s ON a.roll_no = s.roll_no;
            """)
            conn.execute("DROP TABLE attendance;")
            conn.execute("ALTER TABLE attendance_migrated RENAME TO attendance;")
        else:
            # 3. Attendance Records (Phase 5 schema with student_ref_id and manual flag)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    session_id INTEGER NOT NULL,
                    roll_no TEXT NOT NULL,
                    student_ref_id INTEGER NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PRESENT',
                    manual BOOLEAN NOT NULL DEFAULT 0,
                    PRIMARY KEY (session_id, student_ref_id),
                    UNIQUE (session_id, roll_no),
                    FOREIGN KEY (roll_no) REFERENCES students(roll_no) ON DELETE CASCADE,
                    FOREIGN KEY (student_ref_id) REFERENCES students(student_ref_id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
            """)

        # 4. Needs Review Table (Phase 5)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS needs_review (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                source_photo_path TEXT NOT NULL,
                face_x INTEGER NOT NULL,
                face_y INTEGER NOT NULL,
                face_w INTEGER NOT NULL,
                face_h INTEGER NOT NULL,
                candidate_roll_no TEXT,
                candidate_student_ref_id INTEGER,
                confidence REAL,
                margin REAL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'UNRESOLVED',
                resolved_roll_no TEXT,
                resolved_at TIMESTAMP,
                face_chip BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                FOREIGN KEY (candidate_roll_no) REFERENCES students(roll_no) ON DELETE SET NULL,
                FOREIGN KEY (candidate_student_ref_id) REFERENCES students(student_ref_id) ON DELETE SET NULL
            );
        """)

        # Ensure face_chip column exists on older tables
        try:
            nr_cols = [c[1] for c in conn.execute("PRAGMA table_info(needs_review);").fetchall()]
            if "face_chip" not in nr_cols:
                conn.execute("ALTER TABLE needs_review ADD COLUMN face_chip BLOB;")
        except Exception:
            pass

        # 5. Audit Log Table (Phase 6)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT,
                previous_value TEXT,
                new_value TEXT,
                reason TEXT NOT NULL,
                performed_by TEXT DEFAULT 'admin',
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
        """)

        # 6. Rejected Faces Table (Phase 6 - Feedstock for Phase 7 Impostors)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rejected_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                source_photo_path TEXT NOT NULL,
                face_x INTEGER NOT NULL,
                face_y INTEGER NOT NULL,
                face_w INTEGER NOT NULL,
                face_h INTEGER NOT NULL,
                embedding BLOB,
                rejection_reason TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );
        """)

        # Indices for efficient querying
        conn.execute("CREATE INDEX IF NOT EXISTS idx_students_roll_no ON students(roll_no);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student_session ON attendance(student_ref_id, session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_roll_no ON attendance(roll_no);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_session ON attendance(session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_needs_review_session ON needs_review(session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_needs_review_lookup ON needs_review(session_id, source_photo_path, status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_log_session ON audit_log(session_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rejected_faces_session ON rejected_faces(session_id);")
    conn.close()


def enroll_student(
    roll_no: str,
    name: str,
    embeddings: np.ndarray,
    thumbnail: bytes,
    db_path: str = None,
    model_name: str = None,
    model_version: str = None,
) -> int:
    """
    Store student record with packed float32 embeddings and JPEG thumbnail.
    Automatically assigns model_name ('arcface' for 512-d, 'sface' for 128-d) when unspecified.
    """
    if embeddings is None:
        raise ValueError("Embeddings matrix cannot be None.")

    emb_arr = np.asarray(embeddings, dtype=np.float32)
    if emb_arr.ndim == 1:
        emb_arr = emb_arr.reshape(1, -1)
    if emb_arr.shape[1] not in (128, 512):
        raise ValueError(f"Expected embedding dimension 128 or 512, got {emb_arr.shape}")

    if model_name is None:
        model_name = "arcface" if emb_arr.shape[1] == 512 else "sface"
    if model_version is None:
        model_version = "w600k_mbf" if model_name == "arcface" else "2021dec"

    if not isinstance(thumbnail, (bytes, bytearray)) or len(thumbnail) == 0:
        raise ValueError("Thumbnail must be a non-empty bytes object.")

    blob_embeddings = emb_arr.tobytes()
    blob_thumbnail = bytes(thumbnail)

    conn = get_connection(db_path)
    try:
        with conn:
            # 1. Insert student record
            cursor = conn.execute(
                """
                INSERT INTO students (roll_no, name, embeddings, thumbnail)
                VALUES (?, ?, ?, ?);
                """,
                (roll_no.strip(), name.strip(), blob_embeddings, blob_thumbnail)
            )
            student_ref_id = cursor.lastrowid

            # 2. Insert into normalized face_embeddings table
            conn.execute(
                """
                INSERT INTO face_embeddings (student_id, embedding, thumbnail, model_name, model_version, is_primary, source)
                VALUES (?, ?, ?, ?, ?, 1, 'enrollment');
                """,
                (student_ref_id, blob_embeddings, blob_thumbnail, model_name, model_version)
            )
            return student_ref_id
    finally:
        conn.close()


def get_student(roll_no: str, db_path: str = None, model_name: str = None, model_version: str = None) -> dict:
    """
    Retrieve single student record by roll_no.
    Unpacks embeddings matrix from face_embeddings (with fallback to students table).
    Dynamically infers dimension (128 or 512) and selects active primary model when unspecified.
    """
    conn = get_connection(db_path)
    try:
        # Check if face_embeddings table exists
        has_fe = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_embeddings';").fetchone()
        row = None
        if has_fe:
            if model_name is None:
                row = conn.execute(
                    """
                    SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding as embeddings, fe.thumbnail, s.created_at, fe.model_name, fe.model_version
                    FROM students s
                    JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                    WHERE s.roll_no = ? AND fe.is_primary = 1;
                    """,
                    (roll_no.strip(),)
                ).fetchone()
            else:
                if model_version is not None:
                    row = conn.execute(
                        """
                        SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding as embeddings, fe.thumbnail, s.created_at, fe.model_name, fe.model_version
                        FROM students s
                        JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                        WHERE s.roll_no = ? AND fe.model_name = ? AND fe.model_version = ? AND fe.is_primary = 1;
                        """,
                        (roll_no.strip(), model_name, model_version)
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding as embeddings, fe.thumbnail, s.created_at, fe.model_name, fe.model_version
                        FROM students s
                        JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                        WHERE s.roll_no = ? AND fe.model_name = ? AND fe.is_primary = 1;
                        """,
                        (roll_no.strip(), model_name)
                    ).fetchone()

        if row is None:
            row = conn.execute(
                """
                SELECT student_ref_id, roll_no, name, embeddings, thumbnail, created_at
                FROM students
                WHERE roll_no = ?;
                """,
                (roll_no.strip(),)
            ).fetchone()

        if row is None:
            return None

        raw_emb = np.frombuffer(row["embeddings"], dtype=np.float32)
        row_model = row["model_name"] if "model_name" in row.keys() else (model_name or "sface")
        dim = 512 if (len(raw_emb) % 512 == 0 and (row_model == "arcface" or len(raw_emb) % 128 != 0)) else 128
        emb_matrix = raw_emb.reshape(-1, dim)
        return {
            "student_ref_id": row["student_ref_id"],
            "roll_no": row["roll_no"],
            "name": row["name"],
            "embeddings": emb_matrix,
            "thumbnail": row["thumbnail"],
            "model_name": row_model,
            "model_version": row["model_version"] if "model_version" in row.keys() else model_version,
            "created_at": row["created_at"],
        }
    finally:
        conn.close()


def get_all_students(db_path: str = None, model_name: str = None, model_version: str = None, include_learned: bool = True) -> list:
    """
    Retrieve all enrolled students with unpacked embeddings and thumbnail metadata.
    Queries normalized face_embeddings table with fallback to students table.
    Supports variable template counts per student and dynamic embedding dimensionality.
    """
    conn = get_connection(db_path)
    try:
        has_fe = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_embeddings';").fetchone()
        if has_fe:
            if model_name is None:
                active_row = conn.execute("SELECT model_name, model_version FROM face_embeddings WHERE is_primary = 1 ORDER BY id DESC LIMIT 1;").fetchone()
                if active_row:
                    model_name = active_row["model_name"]
                    model_version = active_row["model_version"]
                else:
                    model_name = "arcface"
                    model_version = "w600k_mbf"

            if include_learned:
                rows = conn.execute(
                    """
                    SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding, fe.thumbnail, s.created_at, fe.model_name, fe.model_version, fe.is_primary, fe.id as template_id
                    FROM students s
                    JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                    WHERE fe.model_name = ? AND (fe.is_primary = 1 OR fe.source = 'review_confirmed')
                    ORDER BY s.student_ref_id ASC, fe.is_primary DESC, fe.id ASC;
                    """,
                    (model_name,)
                ).fetchall()

                grouped = {}
                for r in rows:
                    sid = r["student_ref_id"]
                    if sid not in grouped:
                        grouped[sid] = {
                            "student_ref_id": sid,
                            "roll_no": r["roll_no"],
                            "name": r["name"],
                            "thumbnail": r["thumbnail"],
                            "thumbnail_size": len(r["thumbnail"]) if r["thumbnail"] else 0,
                            "model_name": r["model_name"],
                            "model_version": r["model_version"],
                            "created_at": r["created_at"],
                            "templates": []
                        }
                    raw_emb = np.frombuffer(r["embedding"], dtype=np.float32)
                    dim = 512 if (len(raw_emb) % 512 == 0 and (model_name == "arcface" or len(raw_emb) % 128 != 0)) else 128
                    t_matrix = raw_emb.reshape(-1, dim)
                    for row_idx in range(t_matrix.shape[0]):
                        grouped[sid]["templates"].append(t_matrix[row_idx])

                results = []
                for sid in sorted(grouped.keys()):
                    g = grouped[sid]
                    all_t = np.stack(g["templates"], axis=0) if len(g["templates"]) > 0 else np.empty((0, 512 if model_name == "arcface" else 128), dtype=np.float32)
                    results.append({
                        "student_ref_id": g["student_ref_id"],
                        "roll_no": g["roll_no"],
                        "name": g["name"],
                        "embeddings": all_t,
                        "thumbnail": g["thumbnail"],
                        "thumbnail_size": g["thumbnail_size"],
                        "model_name": g["model_name"],
                        "model_version": g["model_version"],
                        "created_at": g["created_at"],
                    })
                return results
            else:
                rows = conn.execute(
                    """
                    SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding as embeddings, fe.thumbnail, s.created_at, fe.model_name, fe.model_version
                    FROM students s
                    JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                    WHERE fe.model_name = ? AND fe.is_primary = 1
                    ORDER BY s.student_ref_id ASC;
                    """,
                    (model_name,)
                ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT student_ref_id, roll_no, name, embeddings, thumbnail, created_at
                FROM students
                ORDER BY student_ref_id ASC;
                """
            ).fetchall()

        results = []
        for r in rows:
            raw_emb = np.frombuffer(r["embeddings"], dtype=np.float32)
            row_model = r["model_name"] if "model_name" in r.keys() else (model_name or "sface")
            dim = 512 if (len(raw_emb) % 512 == 0 and (row_model == "arcface" or len(raw_emb) % 128 != 0)) else 128
            emb_matrix = raw_emb.reshape(-1, dim)
            results.append({
                "student_ref_id": r["student_ref_id"],
                "roll_no": r["roll_no"],
                "name": r["name"],
                "embeddings": emb_matrix,
                "thumbnail": r["thumbnail"],
                "thumbnail_size": len(r["thumbnail"]) if r["thumbnail"] else 0,
                "model_name": row_model,
                "model_version": r["model_version"] if "model_version" in r.keys() else model_version,
                "created_at": r["created_at"],
            })
        return results
    finally:
        conn.close()


def record_student_consent(
    student_id: str,
    consent_version: str = "v1.0",
    status: str = "GIVEN",
    db_path: str = None,
) -> int:
    """Records an informed consent decision (GIVEN, WITHDRAWN, REFUSED) for a student."""
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO student_consents (student_id, consent_version, status, timestamp)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP);
                """,
                (student_id.strip(), consent_version.strip(), status.strip())
            )
            return cursor.lastrowid
    finally:
        conn.close()


def get_student_consent(student_id: str, db_path: str = None) -> list:
    """Retrieves all consent records for a student."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, student_id, consent_version, status, timestamp FROM student_consents WHERE student_id = ? ORDER BY id DESC;",
            (student_id.strip(),)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_student_data(
    roll_no: str,
    db_path: str = None,
    enrollments_dir: str = "enrollments",
) -> dict:
    """
    Executes comprehensive end-to-end Right to Erasure (GDPR) purge for a student:
    1. Removes database student record (cascading face_embeddings, student_consents, and attendance).
    2. Purges pending and historical review items in needs_review.
    3. Removes student enrollment directory and raw images from enrollments/.
    4. Logs GDPR erasure event to audit_log.
    """
    clean_roll = roll_no.strip()
    conn = get_connection(db_path)
    removed_files = []
    student_found = False

    try:
        with conn:
            st = conn.execute("SELECT student_ref_id, roll_no, name FROM students WHERE roll_no = ?;", (clean_roll,)).fetchone()
            if st:
                student_found = True
                ref_id = st["student_ref_id"]
                name = st["name"]

                # 1. Purge needs_review items for this student
                conn.execute("DELETE FROM needs_review WHERE candidate_roll_no = ? OR resolved_roll_no = ?;", (clean_roll, clean_roll))

                # 2. Purge student_consents for this student
                conn.execute("DELETE FROM student_consents WHERE student_id = ?;", (clean_roll,))

                # 3. Delete student record (cascades face_embeddings)
                conn.execute("DELETE FROM students WHERE roll_no = ?;", (clean_roll,))

                # 3. Log GDPR purge to audit_log
                conn.execute(
                    """
                    INSERT INTO audit_log (
                        session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                    ) VALUES (
                        NULL, 'DELETE_STUDENT', 'STUDENT', ?, ?, 'PURGED',
                        'GDPR Right to Erasure end-to-end purge requested', 'privacy_worker'
                    );
                    """,
                    (clean_roll, f"Student {name} (ref_id={ref_id})")
                )

        # 4. Remove physical files from enrollments/ directory
        if os.path.exists(enrollments_dir):
            patterns = [
                os.path.join(enrollments_dir, f"{clean_roll}_*"),
                os.path.join(enrollments_dir, clean_roll),
            ]
            for pat in patterns:
                for match in glob.glob(pat):
                    if os.path.isdir(match):
                        shutil.rmtree(match, ignore_errors=True)
                        removed_files.append(match)
                    elif os.path.isfile(match):
                        os.remove(match)
                        removed_files.append(match)

        return {
            "success": student_found,
            "roll_no": clean_roll,
            "files_removed": removed_files,
            "purged": student_found,
        }
    finally:
        conn.close()


def delete_student(roll_no: str, db_path: str = None) -> bool:
    """Backward-compatible wrapper around delete_student_data."""
    res = delete_student_data(roll_no, db_path=db_path)
    return res["success"]


def create_session(session_name: str, session_date: str = None, db_path: str = None) -> int:
    """
    Create a new attendance session.
    """
    import datetime
    if session_date is None:
        session_date = datetime.date.today().isoformat()

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                "INSERT INTO sessions (session_name, session_date) VALUES (?, ?);",
                (session_name.strip(), session_date)
            )
            return cursor.lastrowid
    finally:
        conn.close()


def find_session(session_name: str, session_date: str = None, db_path: str = None) -> dict:
    """Finds existing session by name (and date if provided)."""
    conn = get_connection(db_path)
    try:
        if session_date is not None:
            row = conn.execute(
                "SELECT id, session_name, session_date, created_at FROM sessions WHERE session_name = ? AND session_date = ?;",
                (session_name.strip(), session_date.strip())
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, session_name, session_date, created_at FROM sessions WHERE session_name = ? ORDER BY id DESC LIMIT 1;",
                (session_name.strip(),)
            ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_or_create_session(session_name: str, session_date: str, db_path: str = None) -> tuple:
    """
    Finds or creates session.
    Returns (session_id: int, created: bool).
    """
    existing = find_session(session_name, session_date, db_path)
    if existing:
        return existing["id"], False
    session_id = create_session(session_name, session_date, db_path)
    return session_id, True


def get_session(session_id: int, db_path: str = None) -> dict:
    """Retrieve session details by ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT id, session_name, session_date, created_at FROM sessions WHERE id = ?;",
            (session_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def record_attendance_sticky(
    session_id: int,
    roll_no: str,
    student_ref_id: int,
    confidence: float,
    status: str = "PRESENT",
    timestamp: str = None,
    db_path: str = None,
) -> bool:
    """
    Record attendance with sticky manual protection and max-pooled confidence upsert.
    Uses ON CONFLICT(session_id, student_ref_id) DO UPDATE SET:
      - confidence = MAX(attendance.confidence, excluded.confidence)
      - timestamp = CASE WHEN excluded.confidence > attendance.confidence THEN excluded.timestamp ELSE attendance.timestamp END
    Guarantees that attendance is recorded once with MAX(confidence) and timestamp of the strongest frame.
    Automatically suppresses unresolved review items for this student in the same session.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                VALUES (?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP), ?, ?, 0)
                ON CONFLICT(session_id, student_ref_id) DO UPDATE SET
                    timestamp = CASE WHEN excluded.confidence > attendance.confidence THEN excluded.timestamp ELSE attendance.timestamp END,
                    confidence = MAX(attendance.confidence, excluded.confidence)
                WHERE attendance.manual = 0;
                """,
                (session_id, roll_no.strip(), int(student_ref_id), timestamp, float(confidence), status)
            )
            inserted_or_updated = cursor.rowcount > 0

            # Suppress any existing needs_review entries for this roll_no in this session
            conn.execute(
                """
                UPDATE needs_review
                SET status = 'RESOLVED',
                    resolved_roll_no = ?,
                    resolved_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                  AND candidate_roll_no = ?
                  AND status = 'UNRESOLVED';
                """,
                (roll_no.strip(), session_id, roll_no.strip())
            )
            return inserted_or_updated
    finally:
        conn.close()


def mark_attendance(
    session_id: int,
    roll_no: str,
    confidence: float,
    status: str = "PRESENT",
    student_ref_id: int = None,
    db_path: str = None,
) -> bool:
    """
    Backward-compatible wrapper around record_attendance_sticky.
    Resolves student_ref_id from roll_no if omitted.
    """
    if student_ref_id is None:
        st = get_student(roll_no, db_path=db_path)
        if st is not None:
            student_ref_id = st["student_ref_id"]
        else:
            raise ValueError(f"Student with roll_no '{roll_no}' not found.")
    return record_attendance_sticky(
        session_id=session_id,
        roll_no=roll_no,
        student_ref_id=student_ref_id,
        confidence=confidence,
        status=status,
        db_path=db_path,
    )


def check_needs_review_exists(
    session_id: int,
    source_photo_path: str,
    face_box: tuple,
    db_path: str = None,
) -> tuple:
    """
    Checks if an unresolved needs_review row already exists for this exact face in this photo and session.
    face_box: (x, y, w, h)
    Returns:
        (exists: bool, row_id: int or None)
    """
    x, y, w, h = [int(v) for v in face_box[:4]]
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT id FROM needs_review
            WHERE session_id = ?
              AND source_photo_path = ?
              AND face_x = ? AND face_y = ? AND face_w = ? AND face_h = ?;
            """,
            (session_id, source_photo_path, x, y, w, h)
        ).fetchone()
        if row is not None:
            return True, row["id"]
        return False, None
    finally:
        conn.close()


def insert_needs_review(
    session_id: int,
    source_photo_path: str,
    face_box: tuple,
    candidate_roll_no: str = None,
    candidate_student_ref_id: int = None,
    confidence: float = 0.0,
    margin: float = 0.0,
    reason: str = "unspecified",
    face_chip: bytes = None,
    db_path: str = None,
) -> tuple:
    """
    Inserts a row into needs_review if not already present as UNRESOLVED.
    Returns:
        (row_id: int, inserted: bool)
    """
    exists, existing_id = check_needs_review_exists(session_id, source_photo_path, face_box, db_path)
    if exists:
        return existing_id, False

    conn = get_connection(db_path)
    try:
        with conn:
            # Inter-photo suppression: suppress review entries for rolls already confirmed present in this session
            if candidate_roll_no:
                present_row = conn.execute(
                    "SELECT 1 FROM attendance WHERE session_id = ? AND roll_no = ? AND status = 'PRESENT';",
                    (session_id, candidate_roll_no.strip())
                ).fetchone()
                if present_row:
                    return None, False

            x, y, w, h = [int(v) for v in face_box[:4]]
            cols = [c[1] for c in conn.execute("PRAGMA table_info(needs_review);").fetchall()]
            if "face_chip" in cols:
                cursor = conn.execute(
                    """
                    INSERT INTO needs_review (
                        session_id, source_photo_path, face_x, face_y, face_w, face_h,
                        candidate_roll_no, candidate_student_ref_id, confidence, margin,
                        reason, status, face_chip
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNRESOLVED', ?);
                    """,
                    (
                        session_id,
                        source_photo_path,
                        x, y, w, h,
                        candidate_roll_no,
                        candidate_student_ref_id,
                        float(confidence) if confidence is not None else 0.0,
                        float(margin) if margin is not None else 0.0,
                        reason,
                        face_chip,
                    )
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO needs_review (
                        session_id, source_photo_path, face_x, face_y, face_w, face_h,
                        candidate_roll_no, candidate_student_ref_id, confidence, margin,
                        reason, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'UNRESOLVED');
                    """,
                    (
                        session_id,
                        source_photo_path,
                        x, y, w, h,
                        candidate_roll_no,
                        candidate_student_ref_id,
                        float(confidence) if confidence is not None else 0.0,
                        float(margin) if margin is not None else 0.0,
                        reason,
                    )
                )
            return cursor.lastrowid, True
    finally:
        conn.close()


def get_needs_review_records(session_id: int = None, status: str = None, db_path: str = None) -> list:
    """Retrieve needs_review records, optionally filtered by session or status."""
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM needs_review WHERE 1=1"
        params = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY id ASC;"
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_session_coverage(session_id: int, db_path: str = None) -> dict:
    """
    Computes session coverage per Requirement 9:
      - Enrolled: all students in database
      - Present: matched students in attendance for this session
      - Review-assigned: students appearing as candidates in UNRESOLVED needs_review
      - Derived Absent: Enrolled - Present - Review-assigned
      - Zero-candidate: enrolled students never appearing as a candidate for ANY face in the session
    """
    all_students = get_all_students(db_path)
    enrolled_by_roll = {s["roll_no"]: s for s in all_students}

    conn = get_connection(db_path)
    try:
        # Present students
        present_rows = conn.execute(
            """
            SELECT a.roll_no, a.student_ref_id, s.name, a.confidence, a.manual, a.timestamp
            FROM attendance a
            JOIN students s ON a.roll_no = s.roll_no
            WHERE a.session_id = ? AND a.status = 'PRESENT'
            ORDER BY a.roll_no ASC;
            """,
            (session_id,)
        ).fetchall()
        # Separate auto-marked PRESENT vs manual/review-assigned PRESENT
        auto_present_rows = [r for r in present_rows if not r["manual"]]
        manual_rows = [r for r in present_rows if r["manual"]]

        auto_present_rolls = set(r["roll_no"] for r in auto_present_rows)
        manual_rolls = set(r["roll_no"] for r in manual_rows)
        present_rolls = auto_present_rolls | manual_rolls

        # Review candidate students (UNRESOLVED)
        review_rows = conn.execute(
            """
            SELECT DISTINCT candidate_roll_no
            FROM needs_review
            WHERE session_id = ? AND candidate_roll_no IS NOT NULL AND status = 'UNRESOLVED';
            """,
            (session_id,)
        ).fetchall()
        review_rolls = set(r["candidate_roll_no"] for r in review_rows)

        # All candidate appearances (even resolved or in review) across session to determine zero-candidate students
        all_candidate_rows = conn.execute(
            """
            SELECT DISTINCT candidate_roll_no
            FROM needs_review
            WHERE session_id = ? AND candidate_roll_no IS NOT NULL;
            """,
            (session_id,)
        ).fetchall()
        all_session_candidate_rolls = present_rolls | set(r["candidate_roll_no"] for r in all_candidate_rows)

        # Derived absent: enrolled - present - review
        absent_rolls = sorted(list(set(enrolled_by_roll.keys()) - present_rolls - review_rolls))
        zero_candidate_rolls = sorted(list(set(enrolled_by_roll.keys()) - all_session_candidate_rolls))

        return {
            "enrolled_count": len(enrolled_by_roll),
            "present_count": len(present_rolls),
            "auto_present_count": len(auto_present_rolls),
            "manual_count": len(manual_rolls),
            "needs_review_count": len(review_rolls),
            "derived_absent_count": len(absent_rolls),
            "present_students": [dict(r) for r in present_rows],
            "auto_present_students": [dict(r) for r in auto_present_rows],
            "manual_students": [dict(r) for r in manual_rows],
            "review_roll_nos": sorted(list(review_rolls)),
            "derived_absent_students": [
                {"roll_no": r, "name": enrolled_by_roll[r]["name"], "student_ref_id": enrolled_by_roll[r]["student_ref_id"]}
                for r in absent_rolls
            ],
            "zero_candidate_students": [
                {"roll_no": r, "name": enrolled_by_roll[r]["name"], "student_ref_id": enrolled_by_roll[r]["student_ref_id"]}
                for r in zero_candidate_rolls
            ],
        }
    finally:
        conn.close()


def get_attendance_records(session_id: int = None, db_path: str = None) -> list:
    """
    Retrieve attendance records, optionally filtered by session.
    """
    conn = get_connection(db_path)
    try:
        if session_id is not None:
            query = """
                SELECT a.session_id, a.roll_no, a.student_ref_id, s.name, a.confidence, a.status, a.manual, a.timestamp, sess.session_name
                FROM attendance a
                JOIN students s ON a.roll_no = s.roll_no
                LEFT JOIN sessions sess ON a.session_id = sess.id
                WHERE a.session_id = ?
                ORDER BY a.timestamp DESC;
            """
            rows = conn.execute(query, (session_id,)).fetchall()
        else:
            query = """
                SELECT a.session_id, a.roll_no, a.student_ref_id, s.name, a.confidence, a.status, a.manual, a.timestamp, sess.session_name
                FROM attendance a
                JOIN students s ON a.roll_no = s.roll_no
                LEFT JOIN sessions sess ON a.session_id = sess.id
                ORDER BY a.timestamp DESC;
            """
            rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# -----------------------------------------------------------------------------
# Phase 6: Dashboard, Review Actions, Audit Logging & Feedstock Helpers
# -----------------------------------------------------------------------------

def log_audit(
    session_id: int,
    action: str,
    target_type: str,
    target_id: str,
    previous_value: str,
    new_value: str,
    reason: str,
    performed_by: str = "admin",
    db_path: str = None,
) -> int:
    """Insert an audit log entry."""
    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    action,
                    target_type,
                    str(target_id) if target_id is not None else None,
                    str(previous_value) if previous_value is not None else None,
                    str(new_value) if new_value is not None else None,
                    reason,
                    performed_by,
                )
            )
            return cur.lastrowid
    finally:
        conn.close()


def record_rejected_face(
    session_id: int,
    source_photo_path: str,
    face_box: tuple,
    rejection_reason: str,
    embedding: np.ndarray = None,
    db_path: str = None,
) -> int:
    """Store rejected face crop as impostor feedstock for Phase 7."""
    x, y, w, h = [int(v) for v in face_box[:4]]
    emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO rejected_faces (
                    session_id, source_photo_path, face_x, face_y, face_w, face_h, embedding, rejection_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (session_id, source_photo_path, x, y, w, h, emb_blob, rejection_reason)
            )
            return cur.lastrowid
    finally:
        conn.close()


def get_unresolved_needs_review(session_id: int, db_path: str = None) -> list:
    """Retrieve all UNRESOLVED needs_review items for a session."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT nr.*, s.name as candidate_name
            FROM needs_review nr
            LEFT JOIN students s ON nr.candidate_roll_no = s.roll_no
            WHERE nr.session_id = ? AND nr.status = 'UNRESOLVED'
            ORDER BY nr.id ASC;
            """,
            (session_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_needs_review_item(review_id: int, db_path: str = None) -> dict:
    """Retrieve a single needs_review item by ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT nr.*, s.name as candidate_name
            FROM needs_review nr
            LEFT JOIN students s ON nr.candidate_roll_no = s.roll_no
            WHERE nr.id = ?;
            """,
            (review_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def resolve_needs_review_assigned(
    review_id: int,
    session_id: int,
    roll_no: str,
    reason: str,
    performed_by: str = "admin",
    embedding: np.ndarray = None,
    face_chip: np.ndarray = None,
    db_path: str = None,
) -> bool:
    """
    Human assignment action:
    1. Looks up student_ref_id.
    2. Writes/updates attendance row with status='PRESENT', manual=1.
    3. Marks needs_review row as RESOLVED.
    4. Records entry in audit_log.
    5. Gallery Learning: Extracts and inserts the face crop's embedding into face_embeddings (is_primary=0, source='review_confirmed').
    """
    conn = get_connection(db_path)
    try:
        with conn:
            st = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
            if not st:
                raise ValueError(f"Student '{roll_no}' does not exist.")
            student_ref_id = st["student_ref_id"]

            rev = conn.execute("SELECT * FROM needs_review WHERE id = ?;", (review_id,)).fetchone()
            if not rev:
                raise ValueError(f"needs_review item #{review_id} not found.")

            prev_att = conn.execute(
                "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                (session_id, student_ref_id)
            ).fetchone()
            prev_status = prev_att["status"] if prev_att else "UNRECORDED"

            # Upsert attendance row with manual=1
            conn.execute(
                """
                INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?, 'PRESENT', 1)
                ON CONFLICT(session_id, student_ref_id) DO UPDATE SET
                    status = 'PRESENT',
                    manual = 1,
                    timestamp = CURRENT_TIMESTAMP;
                """,
                (session_id, roll_no, student_ref_id, float(rev["confidence"]) if rev["confidence"] else 1.0)
            )

            # Update review status
            conn.execute(
                """
                UPDATE needs_review
                SET status = 'RESOLVED', resolved_roll_no = ?, resolved_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (roll_no, review_id)
            )

            # Audit log
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'ASSIGN_ROLL_NO', 'NEEDS_REVIEW', ?, ?, ?, ?, ?);
                """,
                (session_id, str(review_id), f"status={prev_status}", f"roll_no={roll_no},status=PRESENT,manual=1", reason, performed_by)
            )

            # Gallery Learning: Extract crop embedding if available
            learned_emb = embedding
            thumb_bytes = None
            if learned_emb is None and face_chip is not None:
                try:
                    import cv2
                    from models import get_models
                    models = get_models()
                    learned_emb = models.recognizer.extract_embedding(face_chip)
                    _, enc = cv2.imencode(".jpg", face_chip)
                    thumb_bytes = enc.tobytes()
                except Exception:
                    pass
            elif learned_emb is None and rev["source_photo_path"] and os.path.exists(rev["source_photo_path"]):
                try:
                    import cv2
                    from models import get_models
                    models = get_models()
                    src_img = cv2.imread(rev["source_photo_path"])
                    if src_img is not None:
                        fx = max(0, rev["face_x"])
                        fy = max(0, rev["face_y"])
                        fw = rev["face_w"]
                        fh = rev["face_h"]
                        crop = src_img[fy:fy+fh, fx:fx+fw]
                        if crop.size > 0:
                            chip = cv2.resize(crop, (112, 112))
                            learned_emb = models.recognizer.extract_embedding(chip)
                            _, enc = cv2.imencode(".jpg", chip)
                            thumb_bytes = enc.tobytes()
                except Exception:
                    pass

            if learned_emb is not None:
                try:
                    # Enforce student template expansion via sub-transaction/helper
                    count_row = conn.execute(
                        "SELECT COUNT(*) as c FROM face_embeddings WHERE student_id = ? AND model_name = 'arcface';",
                        (student_id,) if "student_id" in locals() else (student_ref_id,)
                    ).fetchone()
                    current_count = count_row["c"] if count_row else 0
                    evicted_id = None
                    if current_count >= 10:
                        oldest_non_primary = conn.execute(
                            """
                            SELECT id FROM face_embeddings
                            WHERE student_id = ? AND is_primary = 0
                            ORDER BY id ASC LIMIT 1;
                            """,
                            (student_ref_id,)
                        ).fetchone()
                        if oldest_non_primary:
                            evicted_id = oldest_non_primary["id"]
                            conn.execute("DELETE FROM face_embeddings WHERE id = ?;", (evicted_id,))

                    cur = conn.execute(
                        """
                        INSERT INTO face_embeddings (
                            student_id, embedding, thumbnail, model_name, model_version, is_primary, source
                        ) VALUES (?, ?, ?, 'arcface', 'w600k_mbf', 0, 'review_confirmed');
                        """,
                        (student_ref_id, learned_emb.astype(np.float32).tobytes(), thumb_bytes)
                    )
                    new_id = cur.lastrowid
                    conn.execute(
                        """
                        INSERT INTO audit_log (
                            session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                        ) VALUES (?, 'ADD_LEARNED_TEMPLATE', 'STUDENT', ?, ?, ?, ?, ?);
                        """,
                        (
                            session_id,
                            str(student_ref_id),
                            f"template_count={current_count},evicted={evicted_id}",
                            f"template_id={new_id},model=arcface/w600k_mbf,is_primary=0",
                            reason,
                            performed_by,
                        )
                    )
                except Exception as e:
                    print(f"[!] Warning: Failed to add learned template: {e}")

            return True
    finally:
        conn.close()


def resolve_needs_review_rejected(
    review_id: int,
    session_id: int,
    reason: str,
    embedding: np.ndarray = None,
    performed_by: str = "admin",
    db_path: str = None,
) -> bool:
    """
    Human rejection action:
    1. Records face in rejected_faces.
    2. Marks needs_review row as REJECTED.
    3. Records entry in audit_log.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            rev = conn.execute("SELECT * FROM needs_review WHERE id = ?;", (review_id,)).fetchone()
            if not rev:
                raise ValueError(f"needs_review item #{review_id} not found.")

            emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None

            # Insert into rejected_faces
            conn.execute(
                """
                INSERT INTO rejected_faces (
                    session_id, source_photo_path, face_x, face_y, face_w, face_h, embedding, rejection_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (session_id, rev["source_photo_path"], rev["face_x"], rev["face_y"], rev["face_w"], rev["face_h"], emb_blob, reason)
            )

            # Insert into rejected_embeddings for negative candidate evidence tracking
            if emb_blob is not None:
                conn.execute(
                    """
                    INSERT INTO rejected_embeddings (
                        review_id, session_id, embedding, source_photo_path, reason
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (review_id, session_id, emb_blob, rev["source_photo_path"], reason)
                )

            # Mark review as REJECTED
            conn.execute(
                """
                UPDATE needs_review
                SET status = 'REJECTED', resolved_at = CURRENT_TIMESTAMP
                WHERE id = ?;
                """,
                (review_id,)
            )

            # Audit log
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'REJECT_FACE', 'NEEDS_REVIEW', ?, 'UNRESOLVED', 'REJECTED', ?, ?);
                """,
                (session_id, str(review_id), reason, performed_by)
            )
            return True
    finally:
        conn.close()


def update_attendance_manual(
    session_id: int,
    roll_no: str,
    new_status: str,
    reason: str,
    performed_by: str = "admin",
    db_path: str = None,
) -> bool:
    """
    Manual override of attendance status with mandatory reason.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            st = conn.execute("SELECT student_ref_id FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
            if not st:
                raise ValueError(f"Student with roll_no '{roll_no}' does not exist.")
            student_ref_id = st["student_ref_id"]

            row = conn.execute(
                "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                (session_id, student_ref_id)
            ).fetchone()

            prev_status = row["status"] if row else "UNRECORDED"

            conn.execute(
                """
                INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, 1.0, ?, 1)
                ON CONFLICT(session_id, student_ref_id) DO UPDATE SET
                    status = ?,
                    manual = 1,
                    timestamp = CURRENT_TIMESTAMP;
                """,
                (session_id, roll_no, student_ref_id, new_status, new_status)
            )

            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'MANUAL_EDIT', 'ATTENDANCE', ?, ?, ?, ?, ?);
                """,
                (session_id, roll_no, f"status={prev_status}", f"status={new_status},manual=1", reason, performed_by)
            )
            return True
    finally:
        conn.close()


def stream_attendance_csv(session_id: int, db_path: str = None):
    """
    Streams CSV rows via generator using cursor.fetchmany(100) (never fetchall).
    Columns: session_id, session_name, session_date, roll_no, name, timestamp, confidence, status, manual.
    """
    import io
    import csv

    conn = get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT 
                s.id AS session_id,
                s.session_name,
                s.session_date,
                st.roll_no,
                st.name,
                COALESCE(a.timestamp, '') AS timestamp,
                COALESCE(a.confidence, 0.0) AS confidence,
                COALESCE(a.status, 'ABSENT') AS status,
                COALESCE(a.manual, 0) AS manual
            FROM students st
            CROSS JOIN sessions s ON s.id = ?
            LEFT JOIN attendance a ON a.session_id = s.id AND (a.student_ref_id = st.student_ref_id OR a.roll_no = st.roll_no)
            ORDER BY st.roll_no ASC;
            """,
            (session_id,)
        )

        headers = ["session_id", "session_name", "session_date", "roll_no", "name", "timestamp", "confidence", "status", "manual"]
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(headers)
        yield output.getvalue()
        output.seek(0)
        output.truncate(0)

        while True:
            rows = cur.fetchmany(100)
            if not rows:
                break
            for r in rows:
                writer.writerow([
                    r["session_id"],
                    r["session_name"],
                    r["session_date"],
                    r["roll_no"],
                    r["name"],
                    r["timestamp"],
                    f"{r['confidence']:.4f}",
                    r["status"],
                    r["manual"],
                ])
            yield output.getvalue()
            output.seek(0)
            output.truncate(0)
    finally:
        conn.close()


def get_all_rejected_embeddings(db_path: str = None) -> list:
    """Retrieve all rejected face embeddings as a list of dicts with 128-d float32 arrays."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, session_id, embedding, reason FROM rejected_embeddings WHERE embedding IS NOT NULL;"
        ).fetchall()
        results = []
        for r in rows:
            emb_blob = r["embedding"]
            if emb_blob:
                emb = np.frombuffer(emb_blob, dtype=np.float32).copy()
                norm = np.linalg.norm(emb)
                if norm > 1e-6:
                    emb = emb / norm
                results.append({
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "embedding": emb,
                    "reason": r["reason"],
                })
        return results
    finally:
        conn.close()


# =========================================================================
# Phase 6: Cohort Management & Gallery Learning
# =========================================================================

def create_course(code: str, name: str, db_path: str = None) -> int:
    """Create a new course cohort."""
    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO courses (code, name) VALUES (?, ?);",
                (code.strip().upper(), name.strip())
            )
            return cur.lastrowid
    finally:
        conn.close()


def enroll_student_in_course(course_id: int, student_id: int, db_path: str = None) -> bool:
    """Enroll a student into a specific course cohort."""
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO course_enrollments (course_id, student_id)
                VALUES (?, ?);
                """,
                (course_id, student_id)
            )
            return True
    finally:
        conn.close()


def get_courses(db_path: str = None) -> list:
    """List all available course cohorts."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT id, code, name, created_at FROM courses ORDER BY code ASC;").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_course(course_id: int, db_path: str = None) -> dict:
    """Retrieve a single course cohort by ID."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT id, code, name, created_at FROM courses WHERE id = ?;", (course_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_session_course_id(session_id: int, db_path: str = None) -> int:
    """Retrieve the optional course_id associated with a session."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT course_id FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if row and row["course_id"] is not None:
            return int(row["course_id"])
        return None
    finally:
        conn.close()


def set_session_course_id(session_id: int, course_id: int, db_path: str = None) -> bool:
    """Assign or update a course_id for a session."""
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("UPDATE sessions SET course_id = ? WHERE id = ?;", (course_id, session_id))
            return True
    finally:
        conn.close()


def get_students_for_course(
    course_id: int,
    db_path: str = None,
    model_name: str = None,
    include_learned: bool = True,
) -> list:
    """
    Cohort Filtering: Retrieve students enrolled in course_id with their gallery embeddings and thumbnails.
    """
    conn = get_connection(db_path)
    try:
        has_fe = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_embeddings';").fetchone()
        if model_name is None and has_fe:
            active_row = conn.execute("SELECT model_name, model_version FROM face_embeddings WHERE is_primary = 1 ORDER BY id DESC LIMIT 1;").fetchone()
            model_name = active_row["model_name"] if active_row else "arcface"

        if has_fe and include_learned:
            rows = conn.execute(
                """
                SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding, fe.thumbnail, s.created_at, fe.model_name, fe.model_version, fe.is_primary, fe.id as template_id
                FROM course_enrollments ce
                JOIN students s ON ce.student_id = s.student_ref_id
                JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                WHERE ce.course_id = ? AND fe.model_name = ? AND (fe.is_primary = 1 OR fe.source = 'review_confirmed')
                ORDER BY s.student_ref_id ASC, fe.is_primary DESC, fe.id ASC;
                """,
                (course_id, model_name)
            ).fetchall()

            grouped = {}
            for r in rows:
                sid = r["student_ref_id"]
                if sid not in grouped:
                    grouped[sid] = {
                        "student_ref_id": sid,
                        "roll_no": r["roll_no"],
                        "name": r["name"],
                        "thumbnail": r["thumbnail"],
                        "thumbnail_size": len(r["thumbnail"]) if r["thumbnail"] else 0,
                        "model_name": r["model_name"],
                        "model_version": r["model_version"],
                        "created_at": r["created_at"],
                        "templates": []
                    }
                raw_emb = np.frombuffer(r["embedding"], dtype=np.float32)
                dim = 512 if (len(raw_emb) % 512 == 0 and (model_name == "arcface" or len(raw_emb) % 128 != 0)) else 128
                t_matrix = raw_emb.reshape(-1, dim)
                for row_idx in range(t_matrix.shape[0]):
                    grouped[sid]["templates"].append(t_matrix[row_idx])

            results = []
            for sid in sorted(grouped.keys()):
                g = grouped[sid]
                all_t = np.stack(g["templates"], axis=0) if len(g["templates"]) > 0 else np.empty((0, 512 if model_name == "arcface" else 128), dtype=np.float32)
                results.append({
                    "student_ref_id": g["student_ref_id"],
                    "roll_no": g["roll_no"],
                    "name": g["name"],
                    "embeddings": all_t,
                    "thumbnail": g["thumbnail"],
                    "thumbnail_size": g["thumbnail_size"],
                    "model_name": g["model_name"],
                    "model_version": g["model_version"],
                    "created_at": g["created_at"],
                })
            return results
        else:
            rows = conn.execute(
                """
                SELECT s.student_ref_id, s.roll_no, s.name, fe.embedding as embeddings, fe.thumbnail, s.created_at, fe.model_name, fe.model_version
                FROM course_enrollments ce
                JOIN students s ON ce.student_id = s.student_ref_id
                JOIN face_embeddings fe ON s.student_ref_id = fe.student_id
                WHERE ce.course_id = ? AND fe.model_name = ? AND fe.is_primary = 1
                ORDER BY s.student_ref_id ASC;
                """,
                (course_id, model_name)
            ).fetchall()
            results = []
            for r in rows:
                raw_emb = np.frombuffer(r["embeddings"], dtype=np.float32)
                dim = 512 if (len(raw_emb) % 512 == 0 and (model_name == "arcface" or len(raw_emb) % 128 != 0)) else 128
                emb_matrix = raw_emb.reshape(-1, dim)
                results.append({
                    "student_ref_id": r["student_ref_id"],
                    "roll_no": r["roll_no"],
                    "name": r["name"],
                    "embeddings": emb_matrix,
                    "thumbnail": r["thumbnail"],
                    "thumbnail_size": len(r["thumbnail"]) if r["thumbnail"] else 0,
                    "model_name": r["model_name"],
                    "model_version": r["model_version"],
                    "created_at": r["created_at"],
                })
            return results
    finally:
        conn.close()


def add_learned_template(
    student_id: int,
    embedding: np.ndarray,
    thumbnail: bytes = None,
    db_path: str = None,
    model_name: str = None,
    model_version: str = None,
    session_id: int = None,
    performed_by: str = "admin",
    reason: str = "Human-verified review template expansion",
) -> dict:
    """
    Gallery Learning: Inserts a confirmed human-reviewed face embedding into face_embeddings.
    - Sets is_primary = 0, source = 'review_confirmed'.
    - Hard cap at 10 templates per student: if count >= 10, evicts oldest non-primary template.
    - Logs ADD_LEARNED_TEMPLATE in audit_log.
    """
    if embedding is None:
        raise ValueError("Embedding cannot be None.")
    emb_arr = np.asarray(embedding, dtype=np.float32).flatten()
    if emb_arr.shape[0] not in (128, 512):
        raise ValueError(f"Expected embedding dim 128 or 512, got {emb_arr.shape[0]}")

    if model_name is None:
        model_name = "arcface" if emb_arr.shape[0] == 512 else "sface"
    if model_version is None:
        model_version = "w600k_mbf" if model_name == "arcface" else "2021dec"

    conn = get_connection(db_path)
    try:
        with conn:
            # Check existing count of templates for this student & model
            count_row = conn.execute(
                "SELECT COUNT(*) as c FROM face_embeddings WHERE student_id = ? AND model_name = ?;",
                (student_id, model_name)
            ).fetchone()
            current_count = count_row["c"] if count_row else 0

            evicted_id = None
            # If current_count >= 10, evict the oldest non-primary template
            if current_count >= 10:
                oldest_non_primary = conn.execute(
                    """
                    SELECT id FROM face_embeddings
                    WHERE student_id = ? AND model_name = ? AND is_primary = 0
                    ORDER BY id ASC LIMIT 1;
                    """,
                    (student_id, model_name)
                ).fetchone()
                if oldest_non_primary:
                    evicted_id = oldest_non_primary["id"]
                    conn.execute("DELETE FROM face_embeddings WHERE id = ?;", (evicted_id,))

            # Insert new learned template
            cur = conn.execute(
                """
                INSERT INTO face_embeddings (
                    student_id, embedding, thumbnail, model_name, model_version, is_primary, source
                ) VALUES (?, ?, ?, ?, ?, 0, 'review_confirmed');
                """,
                (student_id, emb_arr.tobytes(), thumbnail, model_name, model_version)
            )
            new_id = cur.lastrowid

            # Audit log
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'ADD_LEARNED_TEMPLATE', 'STUDENT', ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    str(student_id),
                    f"template_count={current_count},evicted={evicted_id}",
                    f"template_id={new_id},model={model_name}/{model_version},is_primary=0",
                    reason,
                    performed_by,
                )
            )
            return {
                "template_id": new_id,
                "evicted_template_id": evicted_id,
                "student_id": student_id,
                "model_name": model_name,
            }
    finally:
        conn.close()


def rollback_learned_template(
    template_id: int,
    db_path: str = None,
    performed_by: str = "admin",
) -> bool:
    """
    Rollback a learned template:
    Deletes the learned template row (fails if is_primary == 1) and records ROLLBACK_LEARNED_TEMPLATE in audit_log.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            tmpl = conn.execute("SELECT * FROM face_embeddings WHERE id = ?;", (template_id,)).fetchone()
            if not tmpl:
                raise ValueError(f"Template #{template_id} not found in face_embeddings.")
            if tmpl["is_primary"] == 1:
                raise ValueError(f"Template #{template_id} is a primary template and cannot be rolled back.")

            student_id = tmpl["student_id"]
            model_name = tmpl["model_name"]

            conn.execute("DELETE FROM face_embeddings WHERE id = ?;", (template_id,))

            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (NULL, 'ROLLBACK_LEARNED_TEMPLATE', 'TEMPLATE', ?, ?, 'DELETED', 'Rollback learned template', ?);
                """,
                (str(template_id), f"student_id={student_id},model={model_name}", performed_by)
            )
            return True
    finally:
        conn.close()


def unassign_review_item(review_id: int, performed_by: str = "admin", db_path: str = None) -> dict:
    """
    Rolls back / undoes a manual face assignment:
    1. Looks up the review item from needs_review.
    2. Deletes the corresponding attendance record from attendance for this session.
    3. Resets needs_review.status = 'PENDING', resolved_roll_no = NULL, resolved_at = NULL.
    4. Deletes any embedding with source IN ('review_approval', 'review_confirmed') and is_primary = 0.
    5. Records 'MANUAL_UNASSIGN' in audit_log.
    6. Returns dict with updated session metrics (present, review, absent).
    """
    conn = get_connection(db_path)
    try:
        with conn:
            rev = conn.execute("SELECT * FROM needs_review WHERE id = ?;", (review_id,)).fetchone()
            if not rev:
                raise ValueError(f"Review item #{review_id} not found.")

            session_id = rev["session_id"]
            resolved_roll = rev["resolved_roll_no"] or rev["candidate_roll_no"]
            student_ref_id = rev["candidate_student_ref_id"]

            if resolved_roll:
                st = conn.execute("SELECT student_ref_id, roll_no FROM students WHERE roll_no = ?;", (resolved_roll,)).fetchone()
                if st:
                    student_ref_id = st["student_ref_id"]

            prev_att = None
            if student_ref_id:
                prev_att = conn.execute(
                    "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                    (session_id, student_ref_id)
                ).fetchone()
                conn.execute(
                    "DELETE FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                    (session_id, student_ref_id)
                )
            elif resolved_roll:
                prev_att = conn.execute(
                    "SELECT status, manual FROM attendance WHERE session_id = ? AND roll_no = ?;",
                    (session_id, resolved_roll)
                ).fetchone()
                conn.execute(
                    "DELETE FROM attendance WHERE session_id = ? AND roll_no = ?;",
                    (session_id, resolved_roll)
                )

            prev_status = prev_att["status"] if prev_att else "PRESENT"

            # Reset review status to PENDING
            conn.execute(
                """
                UPDATE needs_review
                SET status = 'PENDING', resolved_roll_no = NULL, resolved_at = NULL
                WHERE id = ?;
                """,
                (review_id,)
            )

            # Delete any learned embedding with source = 'review_approval' or 'review_confirmed' (is_primary = 0)
            if student_ref_id:
                conn.execute(
                    """
                    DELETE FROM face_embeddings
                    WHERE student_id = ? AND is_primary = 0 AND source IN ('review_approval', 'review_confirmed');
                    """,
                    (student_ref_id,)
                )

            # Audit log
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'MANUAL_UNASSIGN', 'NEEDS_REVIEW', ?, ?, 'status=PENDING', 'Misclick undo / rollback', ?);
                """,
                (session_id, str(review_id), f"roll_no={resolved_roll},status={prev_status}", performed_by)
            )

            # Compute updated counts
            confirmed_present = conn.execute(
                "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
                (session_id,)
            ).fetchone()["cnt"]
            to_be_verified = conn.execute(
                "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
                (session_id,)
            ).fetchone()["cnt"]
            total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
            derived_absent = max(0, total_enrolled - (confirmed_present + to_be_verified))

            return {
                "session_id": session_id,
                "review_id": review_id,
                "confirmed_present": confirmed_present,
                "to_be_verified": to_be_verified,
                "derived_absent": derived_absent,
                "present": confirmed_present,
                "review": to_be_verified,
                "absent": derived_absent,
            }
    finally:
        conn.close()


def unmark_student_present(session_id: int, roll_no: str, performed_by: str = "admin", db_path: str = None) -> dict:
    """
    Rolls back manual attendance override for a student in a session:
    1. Looks up student_ref_id.
    2. Deletes the attendance row for this session.
    3. Records 'MANUAL_UNMARK_PRESENT' in audit_log.
    4. Returns updated session counts.
    """
    conn = get_connection(db_path)
    try:
        with conn:
            st = conn.execute("SELECT student_ref_id, roll_no, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
            if not st:
                raise ValueError(f"Student '{roll_no}' not found.")

            student_ref_id = st["student_ref_id"]

            prev_att = conn.execute(
                "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                (session_id, student_ref_id)
            ).fetchone()
            prev_status = prev_att["status"] if prev_att else "PRESENT"

            conn.execute(
                "DELETE FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
                (session_id, student_ref_id)
            )

            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'MANUAL_UNMARK_PRESENT', 'STUDENT', ?, ?, 'status=UNRECORDED', 'Misclick undo / rollback', ?);
                """,
                (session_id, roll_no, f"status={prev_status}", performed_by)
            )

            confirmed_present = conn.execute(
                "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
                (session_id,)
            ).fetchone()["cnt"]
            to_be_verified = conn.execute(
                "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
                (session_id,)
            ).fetchone()["cnt"]
            total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
            derived_absent = max(0, total_enrolled - (confirmed_present + to_be_verified))

            return {
                "session_id": session_id,
                "roll_no": roll_no,
                "name": st["name"],
                "confirmed_present": confirmed_present,
                "to_be_verified": to_be_verified,
                "derived_absent": derived_absent,
                "present": confirmed_present,
                "review": to_be_verified,
                "absent": derived_absent,
            }
    finally:
        conn.close()


def stream_session_export_csv(session_id: int, db_path: str = None):
    """
    Generates CSV rows for session attendance export:
    Columns: Roll Number,Student Name,Attendance Status,Verification Method,Confidence Score,Logged Timestamp
    Sorted by Roll Number ascending.
    """
    import io
    import csv

    conn = get_connection(db_path)
    try:
        sess = conn.execute("SELECT course_id FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        course_id = sess["course_id"] if sess and "course_id" in sess.keys() else None

        if course_id is not None:
            st_query = """
                SELECT s.student_ref_id, s.roll_no, s.name
                FROM students s
                JOIN course_enrollments ce ON s.student_ref_id = ce.student_id
                WHERE ce.course_id = ?
                ORDER BY s.roll_no ASC;
            """
            students = conn.execute(st_query, (course_id,)).fetchall()
            if not students:
                students = conn.execute("SELECT student_ref_id, roll_no, name FROM students ORDER BY roll_no ASC;").fetchall()
        else:
            students = conn.execute("SELECT student_ref_id, roll_no, name FROM students ORDER BY roll_no ASC;").fetchall()

        att_rows = conn.execute(
            "SELECT student_ref_id, roll_no, status, confidence, manual, timestamp FROM attendance WHERE session_id = ?;",
            (session_id,)
        ).fetchall()
        att_map = {}
        for a in att_rows:
            key = a["student_ref_id"] if a["student_ref_id"] is not None else a["roll_no"]
            att_map[key] = a
            if a["roll_no"]:
                att_map[a["roll_no"]] = a

        resolved_reviews = set()
        rev_rows = conn.execute(
            "SELECT resolved_roll_no FROM needs_review WHERE session_id = ? AND status = 'RESOLVED' AND resolved_roll_no IS NOT NULL;",
            (session_id,)
        ).fetchall()
        for rr in rev_rows:
            if rr["resolved_roll_no"]:
                resolved_reviews.add(rr["resolved_roll_no"].strip())

        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Roll Number", "Student Name", "Attendance Status", "Verification Method", "Confidence Score", "Logged Timestamp"])
        yield output.getvalue()
        output.seek(0)
        output.truncate(0)

        for s in students:
            s_ref = s["student_ref_id"]
            s_roll = s["roll_no"].strip() if s["roll_no"] else ""
            s_name = s["name"]

            att = att_map.get(s_ref) or att_map.get(s_roll)
            if att and att["status"] == "PRESENT":
                status = "PRESENT"
                conf = f"{att['confidence']:.4f}" if att["confidence"] is not None else "1.0000"
                timestamp = str(att["timestamp"] or "")
                if att["manual"]:
                    if s_roll in resolved_reviews:
                        method = "MANUAL_REVIEW"
                    else:
                        method = "MANUAL_OVERRIDE"
                else:
                    method = "AUTO"
            else:
                status = "ABSENT"
                method = "ABSENT"
                conf = ""
                timestamp = ""

            writer.writerow([s_roll, s_name, status, method, conf, timestamp])
            yield output.getvalue()
            output.seek(0)
            output.truncate(0)
    finally:
        conn.close()


