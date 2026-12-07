"""
dashboard/pages/review.py
Contact sheet review queue, face crop/photo serving, and assign/defer/reject/unassign actions.
"""
import os
import cv2
import numpy as np
from flask import request, redirect, url_for, render_template, jsonify, flash, abort, Response
import db
from models import get_models
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, get_db, get_active_calibration
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS

def register_review_routes(app):
    @app.route("/session/<int:session_id>/review")
    @login_required
    def review_contact_sheet(session_id: int):
        conn = get_db()
        sess_row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
        if not sess_row:
            abort(404, description=f"Session #{session_id} not found.")

        items = db.get_unresolved_needs_review(session_id, APP_CONFIG["db_path"])
        for item in items:
            item["source_photo_name"] = os.path.basename(item["source_photo_path"])

        students = conn.execute("SELECT roll_no, name FROM students ORDER BY roll_no ASC;").fetchall()

        # Pre-populate manually approved faces
        approved_items = conn.execute(
            """
            SELECT nr.*, s.name as resolved_name
            FROM needs_review nr
            LEFT JOIN students s ON nr.resolved_roll_no = s.roll_no
            WHERE nr.session_id = ? AND nr.status = 'RESOLVED'
            ORDER BY nr.resolved_at DESC, nr.id DESC;
            """,
            (session_id,)
        ).fetchall()

        return render_template(
            "review.html",
            session=sess_row,
            items=items,
            students=students,
            approved_items=approved_items,
        )


    # -----------------------------------------------------------------------------
    # Review Actions: Assign, Defer, Reject, and Resolve
    # -----------------------------------------------------------------------------

    @app.route("/review/<int:review_id>/resolve", methods=["POST"])
    @login_required
    def action_resolve_review(review_id: int):
        """
        Unified endpoint to resolve a flagged face review item.
        Always returns JSON response (never redirect or rendered HTML).
        Verification remarks are optional; defaults to 'Manual assignment by instructor' or 'Manual reject by instructor'.
        Commits action, previous state, new state, and reason to audit_log.
        """
        try:
            req_json = request.get_json(silent=True) or {}
            action = (request.form.get("action") or req_json.get("action") or "").strip().lower()
            reason = (request.form.get("reason") or req_json.get("reason") or "").strip()
            roll_no = (request.form.get("roll_no") or req_json.get("roll_no") or "").strip()
            session_id_val = request.form.get("session_id") or req_json.get("session_id")

            conn = get_db()
            item = conn.execute("SELECT * FROM needs_review WHERE id = ?;", (review_id,)).fetchone()
            if not item:
                return jsonify({"success": False, "error": f"Review item #{review_id} not found."}), 404

            session_id = session_id_val or item["session_id"]
            if not action:
                action = "assign" if roll_no else "reject"

            if action == "assign":
                if not roll_no:
                    return jsonify({"success": False, "error": "Roll number is required for assignment."}), 400

                if not reason:
                    reason = "Manual assignment by instructor"

                st_row = conn.execute("SELECT name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
                student_name = st_row["name"] if st_row else roll_no

                db.resolve_needs_review_assigned(
                    review_id=review_id,
                    session_id=session_id,
                    roll_no=roll_no,
                    reason=reason,
                    performed_by="admin",
                    db_path=APP_CONFIG["db_path"],
                )
                flash(f"Face #{review_id} successfully assigned to {roll_no} (Attendance marked PRESENT, manual=1).", "success")
                return jsonify({
                    "success": True,
                    "status": "success",
                    "action": "assign",
                    "review_id": review_id,
                    "roll_no": roll_no,
                    "student_name": student_name,
                    "reason": reason,
                    "chip_url": f"/review/{review_id}/chip",
                }), 200

            elif action == "reject":
                if not reason:
                    reason = "Manual reject by instructor"

                emb = None
                if item["source_photo_path"] and os.path.exists(item["source_photo_path"]):
                    try:
                        from models import get_models
                        models = get_models()
                        img = cv2.imread(item["source_photo_path"])
                        if img is not None:
                            fb = (item["face_x"], item["face_y"], item["face_w"], item["face_h"])
                            chip = models.align_face(img, fb)
                            feat = models.recognizer.extract_embedding(chip).flatten().astype(np.float32)
                            norm = np.linalg.norm(feat)
                            if norm > 1e-6:
                                emb = feat / norm
                    except Exception:
                        pass

                db.resolve_needs_review_rejected(
                    review_id=review_id,
                    session_id=session_id,
                    reason=reason,
                    embedding=emb,
                    performed_by="admin",
                    db_path=APP_CONFIG["db_path"],
                )
                flash(f"Face #{review_id} rejected as visitor/impostor (stored into rejected_faces & audit_log).", "success")
                return jsonify({
                    "success": True,
                    "status": "success",
                    "action": "reject",
                    "review_id": review_id,
                    "reason": reason,
                }), 200

            elif action == "defer":
                flash(f"Review #{review_id} deferred.", "success")
                return jsonify({
                    "success": True,
                    "status": "success",
                    "action": "defer",
                    "review_id": review_id,
                }), 200

            else:
                return jsonify({
                    "success": False,
                    "error": f"Invalid action '{action}'. Must be 'assign', 'reject', or 'defer'."
                }), 400

        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500


    @app.route("/session/<int:session_id>/review/<int:review_id>/assign", methods=["POST"])
    @login_required
    def action_assign(session_id: int, review_id: int):
        try:
            req_json = request.get_json(silent=True) or {}
            roll_no = (request.form.get("roll_no") or req_json.get("roll_no") or "").strip()
            reason = (request.form.get("reason") or req_json.get("reason") or "").strip()
            if not roll_no:
                if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                    return jsonify({"success": False, "error": "Roll number is required."}), 400
                flash("Roll number is required.", "error")
                return redirect(url_for("review_contact_sheet", session_id=session_id))

            if not reason:
                reason = "Manual assignment by instructor"

            st_row = get_db().execute("SELECT name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
            student_name = st_row["name"] if st_row else roll_no

            db.resolve_needs_review_assigned(
                review_id=review_id,
                session_id=session_id,
                roll_no=roll_no,
                reason=reason,
                performed_by="admin",
                db_path=APP_CONFIG["db_path"],
            )
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({
                    "success": True,
                    "status": "success",
                    "action": "assign",
                    "review_id": review_id,
                    "roll_no": roll_no,
                    "student_name": student_name,
                    "reason": reason,
                    "chip_url": f"/review/{review_id}/chip"
                }), 200
            flash(f"Face #{review_id} successfully assigned to {roll_no} (Attendance marked PRESENT, manual=1).", "success")
            return redirect(url_for("review_contact_sheet", session_id=session_id))
        except Exception as e:
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"success": False, "error": str(e)}), 500
            flash(f"Error assigning face #{review_id}: {e}", "error")
            return redirect(url_for("review_contact_sheet", session_id=session_id))


    @app.route("/session/<int:session_id>/review/<int:review_id>/defer", methods=["POST"])
    @login_required
    def action_defer(session_id: int, review_id: int):
        # Defer makes NO database write — stays UNRESOLVED per spec
        flash(f"Review item #{review_id} was deferred (remains UNRESOLVED in review queue).", "success")
        return redirect(url_for("review_contact_sheet", session_id=session_id))


    @app.route("/session/<int:session_id>/review/<int:review_id>/reject", methods=["POST"])
    @login_required
    def action_reject(session_id: int, review_id: int):
        reason = request.form.get("reason", "").strip()
        if not reason:
            reason = "Manual reject by instructor"

        try:
            # Extract face embedding if possible for feedstock
            item = db.get_needs_review_item(review_id, APP_CONFIG["db_path"])
            emb = None
            if item and os.path.exists(item["source_photo_path"]):
                try:
                    from models import get_models
                    models = get_models()
                    img = cv2.imread(item["source_photo_path"])
                    if img is not None:
                        fb = (item["face_x"], item["face_y"], item["face_w"], item["face_h"])
                        chip = models.align_face(img, fb)
                        feat = models.recognizer.extract_embedding(chip).flatten().astype(np.float32)
                        norm = np.linalg.norm(feat)
                        if norm > 1e-6:
                            emb = feat / norm
                except Exception:
                    pass

            db.resolve_needs_review_rejected(
                review_id=review_id,
                session_id=session_id,
                reason=reason,
                embedding=emb,
                performed_by="admin",
                db_path=APP_CONFIG["db_path"],
            )
            flash(f"Face #{review_id} rejected as visitor/impostor (stored into rejected_faces & audit_log).", "success")
        except Exception as e:
            flash(f"Error rejecting face #{review_id}: {e}", "error")

        return redirect(url_for("review_contact_sheet", session_id=session_id))


    @app.route("/review/<int:review_id>/unassign", methods=["POST"])
    @login_required
    def unassign_review(review_id: int):
        """
        Rolls back an approved review item:
        - Deletes corresponding attendance record from attendance for this session.
        - Resets needs_review.status = 'PENDING'.
        - Deletes any embedding with source IN ('review_approval', 'review_confirmed') tied to this review item.
        - Records 'MANUAL_UNASSIGN' in audit_log.
        - Returns JSON with success: True and updated session metrics (present, review, absent).
        """
        try:
            res = db.unassign_review_item(review_id=review_id, performed_by="admin", db_path=APP_CONFIG["db_path"])
            return jsonify({
                "success": True,
                "status": "success",
                "present": res["present"],
                "review": res["review"],
                "absent": res["absent"],
                "confirmed_present": res["confirmed_present"],
                "to_be_verified": res["to_be_verified"],
                "derived_absent": res["derived_absent"],
                "review_id": review_id,
                "session_id": res["session_id"],
            }), 200
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 400


    @app.route("/review/<int:review_id>/chip")
    @app.route("/crop/<int:review_id>")
    @login_required
    def serve_review_chip(review_id: int):
        """
        Serves the detected face crop BLOB from needs_review.face_chip as image/jpeg.
        If face_chip is not yet stored, dynamically extracts it from source_photo_path,
        caches it into needs_review.face_chip, and streams the JPEG bytes.
        """
        conn = get_db()
        cols = [c[1] for c in conn.execute("PRAGMA table_info(needs_review);").fetchall()]
        has_chip_col = "face_chip" in cols

        row = conn.execute(
            f"SELECT id, session_id, source_photo_path, face_x, face_y, face_w, face_h {', face_chip' if has_chip_col else ''} FROM needs_review WHERE id = ?;",
            (review_id,)
        ).fetchone()

        if not row:
            abort(404, description=f"Review item #{review_id} not found.")

        if has_chip_col and row["face_chip"]:
            return Response(row["face_chip"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

        src_path = row["source_photo_path"]
        chip_bytes = None

        if src_path and os.path.exists(src_path):
            ext = os.path.splitext(src_path)[1].lower()
            read_path = src_path
            temp_file = None
            if ext in [".heic", ".hif"]:
                tfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                temp_file = tfile.name
                tfile.close()
                cmd = ["/usr/bin/sips", "-s", "format", "jpeg", src_path, "--out", temp_file]
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                read_path = temp_file

            try:
                img = cv2.imread(read_path)
                if img is not None:
                    fx, fy, fw, fh = row["face_x"], row["face_y"], row["face_w"], row["face_h"]
                    h, w = img.shape[:2]
                    pad_x = int(fw * 0.15)
                    pad_y = int(fh * 0.15)
                    x1 = max(0, fx - pad_x)
                    y1 = max(0, fy - pad_y)
                    x2 = min(w, fx + fw + pad_x)
                    y2 = min(h, fy + fh + pad_y)
                    crop = img[y1:y2, x1:x2]
                    if crop.size > 0:
                        success, buffer = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        if success:
                            chip_bytes = buffer.tobytes()
            except Exception:
                pass
            finally:
                if temp_file and os.path.exists(temp_file):
                    os.remove(temp_file)

        if chip_bytes is None:
            placeholder = np.zeros((112, 112, 3), dtype=np.uint8)
            placeholder[:] = (35, 30, 25)
            cv2.circle(placeholder, (56, 45), 20, (140, 130, 120), -1)
            cv2.ellipse(placeholder, (56, 95), (32, 22), 0, 0, 360, (140, 130, 120), -1)
            _, enc = cv2.imencode(".jpg", placeholder, [cv2.IMWRITE_JPEG_QUALITY, 85])
            chip_bytes = enc.tobytes()

        if has_chip_col and chip_bytes:
            try:
                with conn:
                    conn.execute("UPDATE needs_review SET face_chip = ? WHERE id = ?;", (chip_bytes, review_id))
            except Exception:
                pass

        return Response(chip_bytes, mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


    @app.route("/photo/<int:review_id>")
    @login_required
    def view_photo(review_id: int):
        """Serves the full source photo for a review item."""
        item = db.get_needs_review_item(review_id, APP_CONFIG["db_path"])
        if not item:
            abort(404)
        src_path = item["source_photo_path"]
        if not os.path.exists(src_path):
            abort(404)

        ext = os.path.splitext(src_path)[1].lower()
        read_path = src_path
        temp_file = None
        if ext in [".heic", ".hif"]:
            tfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temp_file = tfile.name
            tfile.close()
            cmd = ["/usr/bin/sips", "-s", "format", "jpeg", src_path, "--out", temp_file]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            read_path = temp_file

        try:
            img = cv2.imread(read_path)
            if img is None:
                abort(500)

            # Draw bounding box on full photo for immediate context
            fx, fy, fw, fh = item["face_x"], item["face_y"], item["face_w"], item["face_h"]
            display_img = img.copy()
            cv2.rectangle(display_img, (fx, fy), (fx + fw, fy + fh), (0, 165, 255), 4)

            success, buffer = cv2.imencode(".jpg", display_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not success:
                abort(500)
            return Response(buffer.tobytes(), mimetype="image/jpeg")
        finally:
            if temp_file and os.path.exists(temp_file):
                os.remove(temp_file)


    # -----------------------------------------------------------------------------
    # Route: Student Enrollment Template
    # -----------------------------------------------------------------------------

