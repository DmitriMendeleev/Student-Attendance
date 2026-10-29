"""
migrations/migration_003.py
Migration 003: Add student_consents table for informed consent and right-to-erasure audit.
"""
import sqlite3

VERSION = 3
DESCRIPTION = "Add student_consents table for informed consent and right-to-erasure tracking"


def up(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS student_consents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            consent_version TEXT NOT NULL DEFAULT 'v1.0',
            status TEXT NOT NULL DEFAULT 'GIVEN',
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (student_id) REFERENCES students(roll_no) ON DELETE CASCADE
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_student_consents_student_id ON student_consents(student_id);")

    # Seed initial consent records for existing enrolled students
    try:
        conn.execute("""
            INSERT OR IGNORE INTO student_consents (student_id, consent_version, status, timestamp)
            SELECT roll_no, 'v1.0', 'GIVEN', created_at
            FROM students;
        """)
    except sqlite3.OperationalError:
        pass


def down(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS student_consents;")
