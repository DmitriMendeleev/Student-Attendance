"""
db/review_queue.py
Low-confidence / margin-review queue operations and negative evidence tracking.
"""
import os
import json
import datetime
import sqlite3
import numpy as np
from .connection import get_connection
from .students import add_learned_template, rollback_learned_template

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


