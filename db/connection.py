"""
db/connection.py
Database connection, pragmas, schema initialization, and audit logging.
"""
import os
import json
import sqlite3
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


