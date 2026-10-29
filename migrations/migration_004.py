"""
migrations/migration_004.py
Migration 004: Add courses and course_enrollments tables, and add course_id to sessions.
"""
import sqlite3

VERSION = 4
DESCRIPTION = "Add courses, course_enrollments tables, and course_id column to sessions"


def up(conn: sqlite3.Connection) -> None:
    # 1. Courses table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS courses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # 2. Course enrollments table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS course_enrollments (
            course_id INTEGER NOT NULL,
            student_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (course_id, student_id),
            FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(student_ref_id) ON DELETE CASCADE
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_course_enrollments_student ON course_enrollments(student_id);")

    # 3. Add course_id to sessions (if not exists)
    table_info = conn.execute("PRAGMA table_info(sessions);").fetchall()
    col_names = [col[1] for col in table_info]
    if "course_id" not in col_names:
        conn.execute("ALTER TABLE sessions ADD COLUMN course_id INTEGER REFERENCES courses(id) ON DELETE SET NULL;")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_course_id ON sessions(course_id);")


def down(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("ALTER TABLE sessions DROP COLUMN course_id;")
    except Exception:
        pass
    conn.execute("DROP TABLE IF EXISTS course_enrollments;")
    conn.execute("DROP TABLE IF EXISTS courses;")
