"""
db/attendance.py
Attendance logs, sticky deduplication, manual overrides, and CSV streaming.
"""
import io
import csv
import sqlite3
from .connection import get_connection
from .students import get_student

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


