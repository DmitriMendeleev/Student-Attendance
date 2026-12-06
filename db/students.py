"""
db/students.py
Student records, biometric embeddings, consent management, and learned templates.
"""
import os
import glob
import shutil
import json
import sqlite3
import numpy as np
from .connection import get_connection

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


def enroll_opt_out_student(
    roll_no: str,
    name: str,
    *args,
    db_path: str = None,
    reason: str = "Student opted out of facial recognition (DPDP Act)",
    guardian_name: str = None,
    notes: str = None,
    **kwargs,
) -> int:
    """
    Enrolls a student without biometric face embeddings (Opt-Out / Non-Biometric).
    Satisfies DPDP Act informed consent principles:
    - Inserts student record with empty BLOB embeddings and thumbnail.
    - Records REFUSED in student_consents.
    - Excludes student from camera recognition gallery (zero rows in face_embeddings).
    - Logs audit_log entry.
    """
    clean_roll = roll_no.strip().upper()
    clean_name = name.strip()

    if args:
        first = args[0]
        if isinstance(first, str) and (first.endswith(".db") or "/" in first or "\\" in first or first == ":memory:"):
            db_path = first
        else:
            reason = str(first)
        if len(args) > 1 and db_path is None:
            db_path = args[1]

    if notes and reason == "Student opted out of facial recognition (DPDP Act)":
        reason = notes
    if guardian_name:
        reason = f"{reason} (Guardian: {guardian_name})"

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO students (roll_no, name, embeddings, thumbnail)
                VALUES (?, ?, X'', X'');
                """,
                (clean_roll, clean_name)
            )
            student_ref_id = cursor.lastrowid

            # Record refusal / opt-out in student_consents if table exists
            has_consents = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='student_consents';").fetchone()
            if has_consents:
                conn.execute(
                    """
                    INSERT INTO student_consents (student_id, consent_version, status, timestamp)
                    VALUES (?, 'v1.0', 'REFUSED', CURRENT_TIMESTAMP);
                    """,
                    (clean_roll,)
                )

            # Audit log
            has_audit = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_log';").fetchone()
            if has_audit:
                conn.execute(
                    """
                    INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                    VALUES (NULL, 'ENROLL_OPT_OUT_STUDENT', 'STUDENT', ?, NULL, ?, ?, 'admin');
                    """,
                    (clean_roll, f"Enrolled non-biometric student {clean_roll} - {clean_name} (ID #{student_ref_id})", reason)
                )
            return student_ref_id
    finally:
        conn.close()


def withdraw_student_consent(
    roll_no: str,
    *args,
    reason: str = "Student withdrew consent for facial recognition",
    db_path: str = None,
    **kwargs,
) -> bool:
    """
    Withdraws biometric consent for an enrolled student:
    - Records WITHDRAWN in student_consents.
    - Sets is_primary = 0 on all face_embeddings for this student (omitting them from camera galleries).
    - Preserves academic attendance history and student record for manual roll call.
    - Logs audit event.
    """
    clean_roll = roll_no.strip()
    if args:
        first = args[0]
        if isinstance(first, str) and (first.endswith(".db") or "/" in first or "\\" in first or first == ":memory:"):
            db_path = first
        else:
            reason = str(first)
        if len(args) > 1 and db_path is None:
            db_path = args[1]

    conn = get_connection(db_path)
    try:
        with conn:
            st = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (clean_roll,)).fetchone()
            if not st:
                return False
            sid = st["student_ref_id"]

            has_consents = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='student_consents';").fetchone()
            if has_consents:
                conn.execute(
                    """
                    INSERT INTO student_consents (student_id, consent_version, status, timestamp)
                    VALUES (?, 'v1.0', 'WITHDRAWN', CURRENT_TIMESTAMP);
                    """,
                    (clean_roll,)
                )

            # Demote embeddings so camera galleries will NOT match them
            has_fe = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_embeddings';").fetchone()
            if has_fe:
                conn.execute(
                    "UPDATE face_embeddings SET is_primary = 0 WHERE student_id = ?;",
                    (sid,)
                )

            has_audit = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_log';").fetchone()
            if has_audit:
                conn.execute(
                    """
                    INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                    VALUES (NULL, 'WITHDRAW_CONSENT', 'STUDENT', ?, 'GIVEN', 'WITHDRAWN', ?, 'admin');
                    """,
                    (clean_roll, reason)
                )
            return True
    finally:
        conn.close()


def grant_student_consent(
    roll_no: str,
    *args,
    purpose: str = "Classroom attendance via face recognition",
    reason: str = None,
    db_path: str = None,
    **kwargs,
) -> bool:
    """
    Grants / re-instates biometric consent for an enrolled student:
    - Records GIVEN in student_consents.
    - Restores is_primary = 1 on latest face_embeddings if embeddings exist.
    """
    clean_roll = roll_no.strip()
    if args:
        first = args[0]
        if isinstance(first, str) and (first.endswith(".db") or "/" in first or "\\" in first or first == ":memory:"):
            db_path = first
        else:
            purpose = str(first)
        if len(args) > 1 and db_path is None:
            db_path = args[1]

    if reason and not purpose:
        purpose = reason

    conn = get_connection(db_path)
    try:
        with conn:
            st = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (clean_roll,)).fetchone()
            if not st:
                return False
            sid = st["student_ref_id"]

            has_consents = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='student_consents';").fetchone()
            if has_consents:
                conn.execute(
                    """
                    INSERT INTO student_consents (student_id, consent_version, status, timestamp)
                    VALUES (?, 'v1.0', 'GIVEN', CURRENT_TIMESTAMP);
                    """,
                    (clean_roll,)
                )

            has_fe = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_embeddings';").fetchone()
            if has_fe:
                latest_fe = conn.execute(
                    "SELECT id FROM face_embeddings WHERE student_id = ? ORDER BY id DESC LIMIT 1;",
                    (sid,)
                ).fetchone()
                if latest_fe:
                    conn.execute(
                        "UPDATE face_embeddings SET is_primary = 1 WHERE id = ?;",
                        (latest_fe["id"],)
                    )

            has_audit = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_log';").fetchone()
            if has_audit:
                audit_reason = reason or purpose or "Biometric consent granted"
                conn.execute(
                    """
                    INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                    VALUES (NULL, 'GRANT_CONSENT', 'STUDENT', ?, 'WITHDRAWN', 'GIVEN', ?, 'admin');
                    """,
                    (clean_roll, audit_reason)
                )
            return True
    finally:
        conn.close()


def get_student_consent_map(db_path: str = None) -> dict:
    """
    Returns a dict mapping roll_no -> latest consent status ('GIVEN', 'WITHDRAWN', 'REFUSED', or None).
    """
    conn = get_connection(db_path)
    try:
        has_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='student_consents';").fetchone()
        if not has_table:
            return {}
        rows = conn.execute(
            """
            SELECT student_id, status
            FROM student_consents
            WHERE id IN (
                SELECT MAX(id) FROM student_consents GROUP BY student_id
            );
            """
        ).fetchall()
        return {r["student_id"]: r["status"] for r in rows}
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


