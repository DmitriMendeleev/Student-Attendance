"""
migrations/migration_002.py
Migration 002: Create rejected_embeddings table for negative evidence tracking.
"""
import sqlite3

VERSION = 2
DESCRIPTION = "Create rejected_embeddings table for negative evidence tracking"


def up(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS rejected_embeddings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id INTEGER,
            session_id INTEGER,
            embedding BLOB NOT NULL,
            source_photo_path TEXT,
            reason TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
        );
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_rejected_embeddings_session ON rejected_embeddings(session_id);")

    # Migrate any existing embeddings from rejected_faces
    try:
        conn.execute("""
            INSERT INTO rejected_embeddings (session_id, embedding, source_photo_path, reason, created_at)
            SELECT session_id, embedding, source_photo_path, rejection_reason, created_at
            FROM rejected_faces
            WHERE embedding IS NOT NULL;
        """)
    except sqlite3.OperationalError:
        pass


def down(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS rejected_embeddings;")
