"""
migrations/migration_001.py
Migration 001: Normalized face_embeddings table with model metadata.
"""

import sqlite3

VERSION = 1
DESCRIPTION = "Normalized face_embeddings table with model_name and model_version metadata"


def up(conn: sqlite3.Connection):
    """Apply migration forward."""
    with conn:
        # 1. Create face_embeddings table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                thumbnail BLOB,
                model_name TEXT NOT NULL DEFAULT 'sface',
                model_version TEXT NOT NULL DEFAULT '2021dec',
                is_primary INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT 'enrollment',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(student_ref_id) ON DELETE CASCADE
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_face_embeddings_student_id ON face_embeddings(student_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_face_embeddings_model ON face_embeddings(model_name, model_version);")

        # 2. Check if students table has embeddings column to migrate
        cols = [c[1] for c in conn.execute("PRAGMA table_info(students);").fetchall()]
        if "embeddings" in cols:
            # Migrate existing students' embeddings into face_embeddings
            students_rows = conn.execute("""
                SELECT student_ref_id, embeddings, thumbnail, created_at
                FROM students
                WHERE embeddings IS NOT NULL;
            """).fetchall()

            for s in students_rows:
                s_id = s[0] if isinstance(s, tuple) else s["student_ref_id"]
                emb = s[1] if isinstance(s, tuple) else s["embeddings"]
                thumb = s[2] if isinstance(s, tuple) else s["thumbnail"]
                created = s[3] if isinstance(s, tuple) else s["created_at"]

                # Check if already migrated
                exists = conn.execute(
                    "SELECT 1 FROM face_embeddings WHERE student_id = ? AND model_name = 'sface' AND model_version = '2021dec';",
                    (s_id,)
                ).fetchone()

                if not exists and emb is not None:
                    conn.execute("""
                        INSERT INTO face_embeddings (student_id, embedding, thumbnail, model_name, model_version, is_primary, source, created_at)
                        VALUES (?, ?, ?, 'sface', '2021dec', 1, 'enrollment', ?);
                    """, (s_id, emb, thumb, created))


def down(conn: sqlite3.Connection):
    """Revert migration."""
    with conn:
        # Check if students table has embeddings column; if not, restore from face_embeddings before drop
        cols = [c[1] for c in conn.execute("PRAGMA table_info(students);").fetchall()]
        if "embeddings" not in cols:
            conn.execute("ALTER TABLE students ADD COLUMN embeddings BLOB;")
            conn.execute("ALTER TABLE students ADD COLUMN thumbnail BLOB;")

            rows = conn.execute("""
                SELECT student_id, embedding, thumbnail
                FROM face_embeddings
                WHERE is_primary = 1;
            """).fetchall()

            for r in rows:
                conn.execute(
                    "UPDATE students SET embeddings = ?, thumbnail = ? WHERE student_ref_id = ?;",
                    (r["embedding"], r["thumbnail"], r["student_id"])
                )

        conn.execute("DROP TABLE IF EXISTS face_embeddings;")
