"""
db/sessions.py
Attendance session metadata, coverage, and course cohort management.
"""
import sqlite3
import datetime
import numpy as np
from .connection import get_connection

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


