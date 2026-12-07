"""
dashboard/pages/sessions.py
Session list, session attendance sheet, manual attendance overrides, CSV export, and new session creation.
"""
import os
import re
import datetime
from flask import request, redirect, url_for, render_template, jsonify, flash, abort, Response, stream_with_context
from werkzeug.utils import secure_filename
import db
import process_batch
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, DEFAULT_CALIBRATION_PATH, PARENT_DIR, get_db, get_active_calibration
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS

def register_session_routes(app):
    @app.route("/")
    @login_required
    def index():
        return redirect(url_for("sessions_list"))


    @app.route("/sessions")
    @login_required
    def sessions_list():
        conn = get_db()
        rows = conn.execute(
            """
            SELECT s.id, s.session_name, s.session_date,
                   COUNT(DISTINCT CASE WHEN a.status = 'PRESENT' THEN a.student_ref_id END) as present_count,
                   COUNT(DISTINCT CASE WHEN nr.status = 'UNRESOLVED' THEN nr.id END) as review_count
            FROM sessions s
            LEFT JOIN attendance a ON s.id = a.session_id
            LEFT JOIN needs_review nr ON s.id = nr.session_id
            GROUP BY s.id
            ORDER BY s.id DESC;
            """
        ).fetchall()
        return render_template("sessions.html", sessions=rows)


    # -----------------------------------------------------------------------------
    # Route: Session Sheet (/session/<id>)
    # -----------------------------------------------------------------------------

    @app.route("/session/<int:session_id>")
    @login_required
    def session_sheet(session_id: int):
        conn = get_db()
        sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if not sess_row:
            abort(404, description=f"Session #{session_id} not found.")

        # All enrolled students
        enrolled_students = conn.execute(
            "SELECT roll_no, name, student_ref_id, length(embeddings) as emb_bytes FROM students ORDER BY roll_no ASC;"
        ).fetchall()
        enrolled_count = len(enrolled_students)

        # Attendance records
        att_rows = conn.execute(
            """
            SELECT a.roll_no, s.name, a.status, a.manual, a.confidence, a.timestamp
            FROM attendance a
            JOIN students s ON a.student_ref_id = s.student_ref_id
            WHERE a.session_id = ?
            ORDER BY a.roll_no ASC;
            """,
            (session_id,)
        ).fetchall()

        # Confirmed Present count
        confirmed_present = conn.execute(
            "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
            (session_id,)
        ).fetchone()["cnt"]

        # To Be Verified count (needs_review with PENDING or UNRESOLVED status)
        to_be_verified = conn.execute(
            "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
            (session_id,)
        ).fetchone()["cnt"]

        # Derived Absent: Total Enrolled Cohort - (Present + To Be Verified)
        derived_absent = max(0, enrolled_count - (confirmed_present + to_be_verified))

        # Candidates seen in needs_review or attendance
        seen_candidates = set(r["roll_no"] for r in att_rows)
        review_candidates = conn.execute(
            "SELECT candidate_roll_no FROM needs_review WHERE session_id = ? AND candidate_roll_no IS NOT NULL;",
            (session_id,)
        ).fetchall()
        for rc in review_candidates:
            if rc["candidate_roll_no"]:
                seen_candidates.add(rc["candidate_roll_no"])

        zero_candidates = [s for s in enrolled_students if s["roll_no"] not in seen_candidates]

        # Absent students list for quick manual attendance
        present_rolls = set(r["roll_no"] for r in att_rows if r["status"] == "PRESENT")
        absent_students = [s for s in enrolled_students if s["roll_no"] not in present_rolls]
        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])

        # Query resolved/approved needs_review faces
        approved_reviews = conn.execute(
            """
            SELECT nr.id, nr.resolved_roll_no, nr.resolved_at, nr.reason, nr.confidence, s.name as resolved_name
            FROM needs_review nr
            LEFT JOIN students s ON nr.resolved_roll_no = s.roll_no
            WHERE nr.session_id = ? AND nr.status = 'RESOLVED'
            ORDER BY nr.resolved_at DESC, nr.id DESC;
            """,
            (session_id,)
        ).fetchall()

        kpi = {
            "enrolled": enrolled_count,
            "present": confirmed_present,
            "confirmed_present": confirmed_present,
            "review": to_be_verified,
            "to_be_verified": to_be_verified,
            "absent": derived_absent,
            "derived_absent": derived_absent,
        }

        calib = get_active_calibration()

        return render_template(
            "session_detail.html",
            session=sess_row,
            kpi=kpi,
            attendance=att_rows,
            unresolved_count=to_be_verified,
            zero_candidates=zero_candidates,
            approved_reviews=approved_reviews,
            calib=calib,
            absent_students=absent_students,
            consent_map=consent_map,
        )


    # -----------------------------------------------------------------------------
    # Route: Contact Sheet (/session/<id>/review)
    # -----------------------------------------------------------------------------

    @app.route("/session/<int:session_id>/student/<roll_no>/mark_present", methods=["POST"])
    @login_required
    def mark_student_present(session_id: int, roll_no: str):
        """
        Directly marks a student (e.g. from zero-candidate cards) as PRESENT (manual=1).
        Does not require a reason parameter; automatically populates
        'Manual override (zero-candidate)' to maintain audit log integrity.
        """
        conn = get_db()
        st = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
        if not st:
            abort(404, description=f"Student '{roll_no}' not found.")

        student_ref_id = st["student_ref_id"]
        req_json = request.get_json(silent=True) or {}
        reason = request.form.get("reason") or req_json.get("reason", "")
        reason = reason.strip() if (reason and reason.strip()) else "Manual override (zero-candidate)"

        prev_att = conn.execute(
            "SELECT status, manual FROM attendance WHERE session_id = ? AND student_ref_id = ?;",
            (session_id, student_ref_id)
        ).fetchone()
        prev_status = prev_att["status"] if prev_att else "UNRECORDED"

        with conn:
            conn.execute(
                """
                INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, 1.0, 'PRESENT', 1)
                ON CONFLICT(session_id, student_ref_id) DO UPDATE SET
                    status = 'PRESENT',
                    manual = 1,
                    timestamp = CURRENT_TIMESTAMP;
                """,
                (session_id, roll_no, student_ref_id)
            )
            conn.execute(
                """
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (?, 'MANUAL_ATTENDANCE_OVERRIDE', 'STUDENT', ?, ?, 'status=PRESENT,manual=1', ?, 'admin');
                """,
                (session_id, roll_no, f"status={prev_status}", reason)
            )

        # Re-calculate counts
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

        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or not request.form.get("redirect"):
            return jsonify({
                "status": "success",
                "success": True,
                "roll_no": roll_no,
                "session_id": session_id,
                "name": st["name"],
                "confirmed_present": confirmed_present,
                "to_be_verified": to_be_verified,
                "derived_absent": derived_absent,
                "message": f"{roll_no} ({st['name']}) marked PRESENT.",
            }), 200

        flash(f"Student {roll_no} ({st['name']}) marked PRESENT.", "success")
        return redirect(url_for("session_sheet", session_id=session_id))


    @app.route("/session/<int:session_id>/student/<roll_no>/unmark_present", methods=["POST"])
    @login_required
    def unmark_student_present_route(session_id: int, roll_no: str):
        """
        Rolls back attendance marking for a student in a session:
        - Deletes the student's attendance row for this session.
        - Records 'MANUAL_UNMARK_PRESENT' in audit_log.
        - Returns JSON with updated session metrics.
        """
        try:
            res = db.unmark_student_present(session_id=session_id, roll_no=roll_no, performed_by="admin", db_path=APP_CONFIG["db_path"])
            return jsonify({
                "success": True,
                "status": "success",
                "present": res["present"],
                "review": res["review"],
                "absent": res["absent"],
                "confirmed_present": res["confirmed_present"],
                "to_be_verified": res["to_be_verified"],
                "derived_absent": res["derived_absent"],
                "session_id": session_id,
                "roll_no": roll_no,
            }), 200
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 400


    # -----------------------------------------------------------------------------
    # Route: Manual Attendance Edit (POST /session/<id>/attendance/edit)
    # -----------------------------------------------------------------------------

    @app.route("/session/<int:session_id>/attendance/edit", methods=["POST"])
    @login_required
    def edit_attendance(session_id: int):
        roll_no = request.form.get("roll_no", "").strip()
        new_status = request.form.get("new_status", "PRESENT").strip()
        reason = request.form.get("reason", "").strip()

        if not roll_no:
            flash("Roll number is required.", "error")
            return redirect(url_for("session_sheet", session_id=session_id))
        if not reason:
            reason = "Manual override by instructor"

        try:
            db.update_attendance_manual(
                session_id=session_id,
                roll_no=roll_no,
                new_status=new_status,
                reason=reason,
                performed_by="admin",
                db_path=APP_CONFIG["db_path"],
            )
            flash(f"Attendance for {roll_no} updated to {new_status} (marked manual=1).", "success")
        except Exception as e:
            flash(f"Failed to update attendance: {e}", "error")

        return redirect(url_for("session_sheet", session_id=session_id))


    # -----------------------------------------------------------------------------
    # Route: Streamed CSV Export (GET /session/<id>/export and /session/<id>/export-csv)
    # -----------------------------------------------------------------------------

    @app.route("/session/<int:session_id>/export")
    @app.route("/session/<int:session_id>/export-csv")
    @login_required
    def export_csv(session_id: int):
        conn = get_db()
        sess = conn.execute("SELECT session_name, session_date FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if not sess:
            abort(404, description="Session not found.")

        date_str = str(sess["session_date"] or datetime.date.today().isoformat())
        filename = f"attendance_session_{session_id}_{date_str}.csv"
        headers = {
            "Content-Disposition": f"attachment; filename={filename}",
            "Content-Type": "text/csv; charset=utf-8",
        }
        return Response(db.stream_session_export_csv(session_id, APP_CONFIG["db_path"]), headers=headers)


    # -----------------------------------------------------------------------------
    # Route: Dynamic Crop & Photo Serving
    # -----------------------------------------------------------------------------

    @app.route("/session/new", methods=["GET", "POST"])
    @login_required
    def new_session():
        if request.method == "POST":
            session_id_input = request.form.get("session_id") or request.form.get("session")
            session_name = request.form.get("session_name", "").strip()
            session_date = request.form.get("session_date", "").strip()

            if not session_name:
                session_name = f"Session_{datetime.date.today().strftime('%Y%m%d_%H%M%S')}"

            if not session_date:
                session_date = datetime.date.today().isoformat()

            files = request.files.getlist("class_photos")
            valid_files = [f for f in files if f and f.filename]

            if len(valid_files) == 0:
                flash("Please upload at least 1 classroom photo (3 to 5 HD photos recommended for full coverage).", "error")
                return redirect(url_for("new_session"))

            # Create session directory under data/sessions/
            safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", session_name)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"session_{timestamp}_{safe_name}"
            folder_path = os.path.join(PARENT_DIR, "data", "sessions", folder_name)
            os.makedirs(folder_path, exist_ok=True)

            saved_paths = []
            for idx, f in enumerate(valid_files):
                fname = f"class_photo_{idx+1}_{os.path.basename(f.filename)}"
                dest = os.path.join(folder_path, fname)
                f.save(dest)
                saved_paths.append(dest)

            try:
                res = process_batch.process_batch(
                    folder_path=folder_path,
                    session_name=session_name,
                    session_date=session_date,
                    db_path=APP_CONFIG["db_path"],
                    config_path=DEFAULT_CONFIG_PATH,
                    calibration_path=DEFAULT_CALIBRATION_PATH,
                    min_face_px=APP_CONFIG["min_face_px"],
                    blur_threshold=APP_CONFIG["blur_threshold"],
                )

                # Safely resolve session_id without throwing KeyError
                sess_id = None
                if isinstance(res, dict):
                    sess_id = res.get("session_id")
                    if sess_id is None and isinstance(res.get("session"), dict):
                        sess_id = res.get("session", {}).get("id")
                if sess_id is None and session_id_input:
                    try:
                        sess_id = int(session_id_input)
                    except ValueError:
                        sess_id = session_id_input

                if sess_id is None:
                    raise KeyError("Could not determine session_id from batch processing result or request form.")

                sess_id = int(sess_id)

                conn = get_db()
                confirmed_present = conn.execute(
                    "SELECT COUNT(DISTINCT roll_no) as cnt FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
                    (sess_id,)
                ).fetchone()["cnt"]

                to_be_verified = conn.execute(
                    "SELECT COUNT(id) as cnt FROM needs_review WHERE session_id = ? AND (status = 'PENDING' OR status = 'UNRESOLVED');",
                    (sess_id,)
                ).fetchone()["cnt"]

                total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
                derived_absent = max(0, total_enrolled - (confirmed_present + to_be_verified))

                # Audit log
                try:
                    with conn:
                        conn.execute(
                            """
                            INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                            VALUES (?, 'PROCESS_BATCH_SESSION', 'SESSION', ?, NULL, ?, 'Web session upload & batch execution', 'admin');
                            """,
                            (sess_id, str(sess_id), f"Processed {len(saved_paths)} photos: {confirmed_present} confirmed present, {to_be_verified} to be verified, {derived_absent} derived absent")
                        )
                except Exception:
                    pass

                flash(
                    f"✅ Session #{sess_id} ('{session_name}') processed successfully! "
                    f"Live Attendance: {confirmed_present} Confirmed Present &bull; {to_be_verified} To Be Verified &bull; {derived_absent} Derived Absent "
                    f"(Total Enrolled Cohort: {total_enrolled}).",
                    "success"
                )
                return redirect(url_for("session_sheet", session_id=sess_id))

            except Exception as e:
                flash(f"Error processing session photos: {e}", "error")
                return redirect(url_for("new_session"))

        # GET request
        conn = get_db()
        total_enrolled = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()["cnt"]
        calib = get_active_calibration()
        today_date = datetime.date.today().isoformat()

        return render_template(
            "new_session.html",
            today_date=today_date,
            total_enrolled=total_enrolled,
            calib=calib,
        )
