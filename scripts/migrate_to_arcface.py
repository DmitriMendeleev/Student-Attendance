"""
scripts/migrate_to_arcface.py
Database Migration Script: Promote ArcFace as Primary Recognizer.

1. Creates pre-migration backup snapshot of attendance.db.
2. Demotes existing SFace rows in face_embeddings (is_primary = 0).
3. Re-embeds all enrolled students from stored 112x112 thumbnail chips into 512-d ArcFace vectors.
4. Marks new ArcFace embeddings as is_primary = 1 (model_name='arcface', model_version='w600k_mbf').
5. Fully reversible: Reverting to SFace can be achieved by setting is_primary = 1 on SFace rows.
"""

import os
import sys
import shutil
import sqlite3
import datetime
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from recognizers.arcface import ArcFaceRecognizer


def migrate_to_arcface(
    db_path: str = "attendance.db",
    model_path: str = "models/w600k_mbf.onnx",
    backup: bool = True
) -> dict:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database file not found: {db_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ArcFace model file not found: {model_path}")

    # 1. Create pre-migration backup
    backup_path = None
    if backup:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{db_path}.pre_arcface_{timestamp}.bak"
        shutil.copyfile(db_path, backup_path)
        print(f"[*] Pre-migration backup created: {backup_path}")

    # 2. Initialize ArcFace recognizer
    arcface = ArcFaceRecognizer(model_path=model_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    migrated_count = 0
    try:
        with conn:
            # Demote existing primary rows
            conn.execute("UPDATE face_embeddings SET is_primary = 0 WHERE is_primary = 1;")

            # Fetch all students with stored thumbnail chips
            students = conn.execute(
                "SELECT student_ref_id, roll_no, name, thumbnail FROM students WHERE thumbnail IS NOT NULL;"
            ).fetchall()

            for s in students:
                thumb_blob = s["thumbnail"]
                chip = cv2.imdecode(np.frombuffer(thumb_blob, np.uint8), cv2.IMREAD_COLOR)
                if chip is None or chip.size == 0:
                    continue

                # Extract 512-d ArcFace vector
                vec_512 = arcface.extract_embedding(chip)
                vec_blob = vec_512.tobytes()

                # Insert as new primary ArcFace embedding
                conn.execute(
                    """
                    INSERT INTO face_embeddings (
                        student_id, embedding, thumbnail, model_name, model_version, is_primary, source
                    ) VALUES (
                        ?, ?, ?, 'arcface', 'w600k_mbf', 1, 'arcface_migration'
                    );
                    """,
                    (s["student_ref_id"], vec_blob, thumb_blob)
                )
                migrated_count += 1

            # Log migration in audit_log
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (
                    NULL, 'PROMOTE_MODEL', 'SYSTEM', 'RECOGNIZER',
                    'sface/2021dec (128-d)', 'arcface/w600k_mbf (512-d)',
                    ?, 'migration_script'
                );
                """,
                (f"Re-embedded {migrated_count} students into 512-d ArcFace vectors",)
            )

        print(f"[✓] Successfully re-embedded {migrated_count} students into 512-d ArcFace embeddings (is_primary = 1).")
        return {
            "success": True,
            "backup_path": backup_path,
            "migrated_count": migrated_count,
            "model_name": arcface.model_name,
            "model_version": arcface.model_version,
            "embedding_dim": arcface.embedding_dim,
        }
    finally:
        conn.close()


def main():
    db_file = sys.argv[1] if len(sys.argv) > 1 else "attendance.db"
    migrate_to_arcface(db_path=db_file)


if __name__ == "__main__":
    main()
