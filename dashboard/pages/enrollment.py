"""
dashboard/pages/enrollment.py
Student biometric & opt-out enrollment, consent toggling, thumbnail serving, and deletion.
"""
import os
import io
import base64
import sqlite3
import tempfile
import subprocess
import numpy as np
import cv2
from PIL import Image
from flask import request, redirect, url_for, render_template, jsonify, flash, Response
import db
import enroll
from models import get_models
from dashboard.state import APP_CONFIG, DEFAULT_CONFIG_PATH, get_db
from dashboard.auth import login_required
from dashboard.components.styles import BASE_CSS, DEFAULT_AVATAR_SVG

# -----------------------------------------------------------------------------
# In-Memory Image Decoding & Quality Validation Helpers
# -----------------------------------------------------------------------------

def decode_image_in_memory(raw_bytes: bytes, filename: str = "") -> np.ndarray:
    """
    Decodes an image from in-memory byte buffer without saving to disk.
    Supports JPEG, PNG, WebP, and handles HEIC via macOS sips when needed.
    Corrects EXIF orientation tag 6/3/8 to guarantee upright face detection.
    """
    if not raw_bytes or len(raw_bytes) == 0:
        raise ValueError("Image buffer is empty.")

    ext = os.path.splitext(filename)[1].lower() if filename else ""
    is_heic = ext in [".heic", ".hif"] or (len(raw_bytes) > 12 and (b"ftyp" in raw_bytes[:16] or b"heic" in raw_bytes[:32] or b"mif1" in raw_bytes[:32]))

    if is_heic:
        temp_heic = tempfile.NamedTemporaryFile(suffix=".heic", delete=False)
        temp_jpg = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp_heic_path = temp_heic.name
        temp_jpg_path = temp_jpg.name
        temp_heic.write(raw_bytes)
        temp_heic.close()
        temp_jpg.close()
        try:
            cmd = ["/usr/bin/sips", "-s", "format", "jpeg", temp_heic_path, "--out", temp_jpg_path]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode != 0 or not os.path.exists(temp_jpg_path):
                raise RuntimeError("macOS sips failed to convert HEIC image buffer.")
            img_bgr = cv2.imread(temp_jpg_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError("Failed to read converted HEIC JPEG buffer.")
            return img_bgr
        finally:
            if os.path.exists(temp_heic_path):
                os.remove(temp_heic_path)
            if os.path.exists(temp_jpg_path):
                os.remove(temp_jpg_path)

    # Standard in-memory decode
    nparr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("cv2 failed to decode image buffer. Supported formats: JPEG, PNG, WebP.")

    # Check EXIF orientation
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            exif = pil_img.getexif()
            if exif:
                orientation = exif.get(0x0112, 1)
                if orientation == 6:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
                elif orientation == 3:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
                elif orientation == 8:
                    img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    except Exception:
        pass

    return img_bgr


# -----------------------------------------------------------------------------
# Routes: Student Enrollment & Management
# -----------------------------------------------------------------------------



def register_enrollment_routes(app):
    @app.route("/student/<roll_no>/thumbnail", endpoint="serve_student_thumbnail")
    @app.route("/student/id/<int:student_id>/thumbnail", endpoint="serve_student_thumbnail_by_id")
    @login_required
    def serve_student_thumbnail(roll_no: str = None, student_id: int = None):
        """
        Streams the downsampled JPEG thumbnail BLOB from face_embeddings (where is_primary = 1)
        with an inline SVG fallback if missing.
        Prioritizes matching by roll_no. Only falls back to student_ref_id if roll_no yields no student.
        """
        conn = get_db()

        # 1. If explicit integer student_id route used
        if student_id is not None:
            row = conn.execute(
                """
                SELECT fe.thumbnail
                FROM face_embeddings fe
                WHERE fe.student_id = ? AND fe.thumbnail IS NOT NULL
                ORDER BY fe.is_primary DESC, fe.id DESC
                LIMIT 1;
                """,
                (student_id,)
            ).fetchone()
            if not row or not row["thumbnail"]:
                row = conn.execute("SELECT thumbnail FROM students WHERE student_ref_id = ?;", (student_id,)).fetchone()
            if row and row["thumbnail"]:
                return Response(row["thumbnail"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
            return Response(DEFAULT_AVATAR_SVG, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

        lookup = str(roll_no).strip()

        # 2. Match strictly by roll_no first (primary student identifier)
        row = conn.execute(
            """
            SELECT fe.thumbnail
            FROM face_embeddings fe
            JOIN students s ON fe.student_id = s.student_ref_id
            WHERE s.roll_no = ?
              AND fe.is_primary = 1
              AND fe.thumbnail IS NOT NULL
            LIMIT 1;
            """,
            (lookup,)
        ).fetchone()

        # Fallback 2a: any thumbnail for this roll_no in face_embeddings
        if not row or not row["thumbnail"]:
            row = conn.execute(
                """
                SELECT fe.thumbnail
                FROM face_embeddings fe
                JOIN students s ON fe.student_id = s.student_ref_id
                WHERE s.roll_no = ?
                  AND fe.thumbnail IS NOT NULL
                ORDER BY fe.is_primary DESC, fe.id DESC
                LIMIT 1;
                """,
                (lookup,)
            ).fetchone()

        # Fallback 2b: students table thumbnail for this roll_no
        if not row or not row["thumbnail"]:
            row = conn.execute(
                "SELECT thumbnail FROM students WHERE roll_no = ?;",
                (lookup,)
            ).fetchone()

        # 3. Only if no student has this roll_no AND lookup is numeric, try student_ref_id
        if not row or not row["thumbnail"]:
            if lookup.isdigit():
                row = conn.execute(
                    """
                    SELECT fe.thumbnail
                    FROM face_embeddings fe
                    WHERE fe.student_id = ?
                      AND fe.thumbnail IS NOT NULL
                    ORDER BY fe.is_primary DESC, fe.id DESC
                    LIMIT 1;
                    """,
                    (int(lookup),)
                ).fetchone()

                if not row or not row["thumbnail"]:
                    row = conn.execute(
                        "SELECT thumbnail FROM students WHERE student_ref_id = ?;",
                        (int(lookup),)
                    ).fetchone()

        if row and row["thumbnail"]:
            return Response(row["thumbnail"], mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

        return Response(DEFAULT_AVATAR_SVG, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


    @app.route("/student/<roll_no>/delete", methods=["POST"])
    @login_required
    def delete_student_route(roll_no: str):
        """Deletes student from database; cascades to embeddings and attendance."""
        roll_no = roll_no.strip()
        conn = get_db()
        student = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
        if not student:
            flash(f"Student with roll number '{roll_no}' not found.", "error")
            return redirect(url_for("enroll_page"))

        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                    VALUES (NULL, 'DELETE_STUDENT', 'STUDENT', ?, ?, NULL, 'Student deleted via web dashboard', 'admin');
                    """,
                    (roll_no, f"Deleted student {roll_no} - {student['name']}")
                )
        except Exception:
            pass

        db.delete_student(roll_no, APP_CONFIG["db_path"])
        flash(f"Successfully deleted student {student['name']} ({roll_no}). All embeddings and records cascaded.", "success")
        return redirect(url_for("enroll_page"))


    @app.route("/student/<roll_no>/toggle_consent", methods=["POST"])
    @login_required
    def toggle_student_consent(roll_no: str):
        """Toggle DPDP consent status between GRANTED and WITHDRAWN for an enrolled student."""
        roll_no = roll_no.strip()
        conn = get_db()
        student = conn.execute("SELECT student_ref_id, name FROM students WHERE roll_no = ?;", (roll_no,)).fetchone()
        if not student:
            flash(f"Student '{roll_no}' not found.", "error")
            return redirect(url_for("enroll_page"))

        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])
        current_status = consent_map.get(roll_no, "UNKNOWN")

        is_ajax = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or request.is_json
            or "application/json" in request.headers.get("Accept", "")
        )

        if current_status in ["WITHDRAWN", "REFUSED", "REVOKED"]:
            db.grant_student_consent(roll_no, APP_CONFIG["db_path"], purpose="Biometric consent re-granted via web dashboard")
            new_status = "GRANTED"
            msg = f"Consent granted for {student['name']} ({roll_no}). Biometric templates restored for recognition."
        else:
            db.withdraw_student_consent(roll_no, APP_CONFIG["db_path"], reason="Biometric consent withdrawn via web dashboard")
            new_status = "WITHDRAWN"
            msg = f"Consent withdrawn for {student['name']} ({roll_no}). Excluded from facial recognition."

        if is_ajax:
            return jsonify({"success": True, "status": new_status, "message": msg})
        flash(msg, "success")
        return redirect(url_for("enroll_page"))


    @app.route("/enroll/opt_out", methods=["POST"])
    @login_required
    def enroll_opt_out_route():
        """Enroll a student without biometrics (DPDP Act opt-out / non-biometric student)."""
        is_ajax = (
            request.headers.get("X-Requested-With") == "XMLHttpRequest"
            or request.is_json
            or "application/json" in request.headers.get("Accept", "")
        )
        roll_no = request.form.get("roll_no", "").strip().upper()
        name = request.form.get("name", "").strip()
        guardian_name = request.form.get("guardian_name", "").strip()
        reason = request.form.get("reason", "").strip() or "Student opted out under DPDP Act 2023"

        if not roll_no:
            err = "Roll Number is required."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        if not name:
            err = "Student Name is required."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 400
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        try:
            ref_id = db.enroll_opt_out_student(
                roll_no=roll_no,
                name=name,
                db_path=APP_CONFIG["db_path"],
                guardian_name=guardian_name,
                notes=reason,
            )
        except sqlite3.IntegrityError:
            err = f"Roll Number '{roll_no}' already exists in database."
            if is_ajax:
                return jsonify({"success": False, "error": err}), 409
            flash(err, "error")
            return redirect(url_for("enroll_page"))
        except Exception as e:
            err = f"Failed to register opt-out student: {e}"
            if is_ajax:
                return jsonify({"success": False, "error": err}), 500
            flash(err, "error")
            return redirect(url_for("enroll_page"))

        msg = f"Successfully registered {name} ({roll_no}) as Non-Biometric / Opt-Out student under DPDP Act."
        if is_ajax:
            return jsonify({"success": True, "message": msg, "roll_no": roll_no, "name": name, "student_ref_id": ref_id})
        flash(msg, "success")
        return redirect(url_for("enroll_page"))


    @app.route("/enroll", methods=["GET", "POST"])
    @login_required
    def enroll_page():
        if request.method == "POST":
            is_ajax = (
                request.headers.get("X-Requested-With") == "XMLHttpRequest"
                or request.is_json
                or "application/json" in request.headers.get("Accept", "")
            )

            roll_no = request.form.get("roll_no", "").strip().upper()
            name = request.form.get("name", "").strip()

            if not roll_no:
                err = "Student Roll Number is required (e.g., CS11)."
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 400
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            if not name:
                err = "Student Full Name is required."
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 400
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            # Extract 5 images from files or base64 inputs
            raw_images = []
            uploaded_files = request.files.getlist("photos")
            for f in uploaded_files:
                if f and f.filename:
                    b = f.read()
                    if len(b) > 0:
                        raw_images.append((b, f.filename))

            # Check individual file inputs if list was not used
            if len(raw_images) < 5:
                for i in range(5):
                    f = request.files.get(f"photo_{i}")
                    if f and f.filename:
                        b = f.read()
                        if len(b) > 0:
                            raw_images.append((b, f.filename))

            # Check base64 inputs
            captures_b64 = request.form.getlist("captures_b64")
            for c_b64 in captures_b64:
                if c_b64 and len(c_b64.strip()) > 0:
                    s = c_b64.strip()
                    if "," in s:
                        s = s.split(",", 1)[1]
                    try:
                        b = base64.b64decode(s)
                        raw_images.append((b, "capture.jpg"))
                    except Exception:
                        pass

            for i in range(5):
                c_b64 = request.form.get(f"capture_b64_{i}")
                if c_b64 and len(c_b64.strip()) > 0:
                    s = c_b64.strip()
                    if "," in s:
                        s = s.split(",", 1)[1]
                    try:
                        b = base64.b64decode(s)
                        raw_images.append((b, f"capture_{i+1}.jpg"))
                    except Exception:
                        pass

            if len(raw_images) != 5:
                err = f"Enrollment requires exactly 5 face captures (received {len(raw_images)}). Please capture or upload all 5 photos."
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 400
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            # Decode directly in memory
            decoded_images = []
            for idx, (raw_b, fname) in enumerate(raw_images):
                try:
                    img_bgr = decode_image_in_memory(raw_b, fname)
                    decoded_images.append(img_bgr)
                except Exception as e:
                    err = f"Capture #{idx + 1} decoding error: {e}"
                    if is_ajax:
                        return jsonify({"success": False, "error": err}), 400
                    flash(err, "error")
                    return redirect(url_for("enroll_page"))

            # Run enrollment pipeline with quality gates and outlier check
            try:
                models = get_models(DEFAULT_CONFIG_PATH)
                res = enroll.enroll_student_from_captures(
                    roll_no=roll_no,
                    name=name,
                    images=decoded_images,
                    models=models,
                    db_path=APP_CONFIG["db_path"],
                    verbose=False,
                    min_face_px=APP_CONFIG["min_face_px"],
                    blur_threshold=APP_CONFIG["blur_threshold"],
                )
            except Exception as e:
                err = f"Enrollment processing error: {e}"
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 500
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            status = res.get("status")
            if status == "ENROLLED":
                student_ref_id = res["student_ref_id"]
                try:
                    conn = get_db()
                    with conn:
                        conn.execute(
                            """
                            INSERT INTO audit_log (session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by)
                            VALUES (NULL, 'ENROLL_STUDENT', 'STUDENT', ?, NULL, ?, 'Web enrollment via dashboard', 'admin');
                            """,
                            (roll_no, f"Enrolled student {roll_no} - {name} (ID #{student_ref_id})")
                        )
                except Exception:
                    pass

                msg = f"Successfully enrolled student {name} ({roll_no})! Generated 5x{APP_CONFIG['embedding_dim']}-d {APP_CONFIG['recognizer_name']} templates and 112x112 thumbnail."
                if is_ajax:
                    return jsonify({
                        "success": True,
                        "message": msg,
                        "student_ref_id": student_ref_id,
                        "roll_no": roll_no,
                        "name": name,
                        "thumbnail_url": url_for("serve_student_thumbnail", roll_no=roll_no),
                    })
                flash(msg, "success")
                return redirect(url_for("enroll_page"))

            elif status == "FAILED_DUPLICATE":
                err = f"Roll Number '{roll_no}' already exists in database. Please delete the existing student first or use a distinct roll number."
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 409
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            elif status == "FAILED_DUPLICATE_FACE":
                err = res.get("reason", f"Face matches an existing enrolled student above the noise floor (0.5096).")
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 409
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            elif status == "FAILED_OUTLIER":
                dropped = res.get("dropped_captures", [])
                err = (
                    f"Biometric Outlier Alert: Capture(s) {dropped} failed intra-identity consistency check "
                    f"(mean cosine similarity < 0.50). Policy: Outliers are NEVER silently accepted. "
                    f"Please ensure all 5 captures are of the same individual."
                )
                if is_ajax:
                    return jsonify({"success": False, "error": err, "outliers": res.get("outliers", [])}), 422
                flash(err, "error")
                return redirect(url_for("enroll_page"))

            else:
                err = res.get("reason", "Enrollment failed quality checks.")
                if is_ajax:
                    return jsonify({"success": False, "error": err}), 422
                flash(f"Enrollment Rejected: {err}", "error")
                return redirect(url_for("enroll_page"))

        # GET request: render enrolled gallery
        conn = get_db()
        students = conn.execute(
            """
            SELECT student_ref_id, roll_no, name,
                   length(embeddings) as emb_bytes,
                   length(thumbnail) as thumb_bytes,
                   created_at
            FROM students
            ORDER BY student_ref_id DESC;
            """
        ).fetchall()
        consent_map = db.get_student_consent_map(APP_CONFIG["db_path"])
        bio_students = sum(1 for s in students if s["emb_bytes"] and s["emb_bytes"] > 0)

        return render_template(
            "enrollment.html",
            students=students,
            total_students=len(students),
            bio_students=bio_students,
            consent_map=consent_map,
            min_face_px=APP_CONFIG["min_face_px"],
            blur_threshold=APP_CONFIG["blur_threshold"],
        )


    # -----------------------------------------------------------------------------
    # Route: New Attendance Session (Classroom HD Photos Upload)
    # -----------------------------------------------------------------------------

