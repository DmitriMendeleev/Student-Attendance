#!/usr/bin/env python3
"""
test_phase7_ui_workflow.py
Verification test suite for:
  1. KeyError: 'session' resolution and 3 KPI metric cards + live attendance banner in session view.
  2. Mandatory verification remarks (min 4 chars) enforcement in review resolve, assign, and reject with 400 errors.
  3. Zero-candidate students card grid and /student/<roll_no>/thumbnail with primary thumbnail + SVG fallback.
"""

import os
import io
import sys
import shutil
import tempfile
import unittest

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CURRENT_DIR, "dashboard"))
sys.path.insert(0, CURRENT_DIR)

import db
from dashboard.app import app, APP_CONFIG


class TestUIWorkflow(unittest.TestCase):
    admin_password = "admin"

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = os.path.join(cls.temp_dir, "test_ui_workflow.db")
        if os.path.exists("attendance.db"):
            shutil.copy("attendance.db", cls.test_db_path)
        else:
            db.init_db(cls.test_db_path)

        cls.orig_db_path = APP_CONFIG["db_path"]
        APP_CONFIG["db_path"] = cls.test_db_path

        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        APP_CONFIG["db_path"] = cls.orig_db_path
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def test_01_thumbnail_endpoint_and_svg_fallback(self):
        """GET /student/<roll_no>/thumbnail serves JPEG for enrolled student, and SVG fallback when missing."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            # Check an enrolled student
            conn = db.get_connection(self.test_db_path)
            student = conn.execute("SELECT roll_no FROM students LIMIT 1;").fetchone()
            conn.close()

            if student:
                roll_no = student["roll_no"]
                resp = client.get(f"/student/{roll_no}/thumbnail")
                self.assertEqual(resp.status_code, 200)
                base_type = resp.content_type.split(";")[0].strip()
                self.assertIn(base_type, ["image/jpeg", "image/svg+xml"])

            # Test non-existent student receives SVG fallback
            resp_missing = client.get("/student/NON_EXISTENT_ROLL_9999/thumbnail")
            self.assertEqual(resp_missing.status_code, 200)
            self.assertTrue(resp_missing.content_type.startswith("image/svg+xml"))
            self.assertIn("<svg", resp_missing.get_data(as_text=True))

    def test_02_session_sheet_live_kpi_and_zero_candidates(self):
        """GET /session/<id> renders live banner, 3 KPI metric cards, and zero-candidate card grid."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            sess = conn.execute("SELECT id FROM sessions ORDER BY id DESC LIMIT 1;").fetchone()
            conn.close()

            if not sess:
                session_id = db.create_session("Test UI Session", "2026-10-30", db_path=self.test_db_path)
            else:
                session_id = sess["id"]

            resp = client.get(f"/session/{session_id}")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)

            # 1. KPI Metric Cards & Segbar
            self.assertIn('id="metric-present"', html)
            self.assertIn('class="segbar"', html)

            # 2. Three KPI Metric Cards
            self.assertIn('id="kpi-present"', html)
            self.assertIn('id="kpi-review"', html)
            self.assertIn('id="kpi-absent"', html)
            self.assertIn("Confirmed Present", html)
            self.assertIn("To Be Verified", html)
            self.assertIn("Derived Absent", html)

            # 3. Zero-Candidate card grid with biometric thumbnails
            self.assertIn("Zero-Candidate Enrolled Students", html)
            self.assertIn('class="face-grid"', html)
            self.assertIn("/student/", html)
            self.assertIn("/thumbnail", html)

    def test_03_review_resolve_optional_reason(self):
        """POST /review/<id>/resolve passes with HTTP 200 even when reason is empty, applying fallback."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            student = conn.execute("SELECT roll_no, student_ref_id FROM students LIMIT 1;").fetchone()
            conn.close()
            valid_roll = student["roll_no"] if student else None
            valid_ref = student["student_ref_id"] if student else None

            # Create test session and needs_review record
            session_id = db.create_session("Test Review Resolve", "2026-10-30", db_path=self.test_db_path)
            rev_id, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="test_photo.jpg",
                face_box=(10, 10, 80, 80),
                candidate_roll_no=valid_roll,
                candidate_student_ref_id=valid_ref,
                confidence=0.65,
                margin=0.03,
                reason="low_confidence",
                db_path=self.test_db_path,
            )

            # 1. Test missing reason -> passes with HTTP 200
            resp_empty = client.post(f"/review/{rev_id}/resolve", data={"action": "reject", "reason": ""})
            self.assertEqual(resp_empty.status_code, 200)

            # Verify audit log recorded default fallback
            conn = db.get_connection(self.test_db_path)
            audit = conn.execute(
                "SELECT * FROM audit_log WHERE target_id = ? AND action = 'REJECT_FACE';",
                (str(rev_id),)
            ).fetchone()
            self.assertIsNotNone(audit)
            self.assertEqual(audit["reason"], "Manual reject by instructor")

            # Verify review marked REJECTED
            rev_row = conn.execute("SELECT status FROM needs_review WHERE id = ?;", (rev_id,)).fetchone()
            self.assertEqual(rev_row["status"], "REJECTED")
            conn.close()

            # 2. Test assign with whitespace-only reason -> passes with HTTP 200 and assigns default
            rev_id2, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="test_photo_assign.jpg",
                face_box=(15, 15, 85, 85),
                candidate_roll_no=valid_roll,
                candidate_student_ref_id=valid_ref,
                confidence=0.68,
                margin=0.04,
                reason="low_confidence",
                db_path=self.test_db_path,
            )
            resp_assign = client.post(
                f"/review/{rev_id2}/resolve",
                data={"action": "assign", "roll_no": valid_roll, "reason": "   "}
            )
            self.assertEqual(resp_assign.status_code, 200)

            conn = db.get_connection(self.test_db_path)
            audit_assign = conn.execute(
                "SELECT * FROM audit_log WHERE target_id = ? AND action = 'ASSIGN_ROLL_NO';",
                (str(rev_id2),)
            ).fetchone()
            self.assertIsNotNone(audit_assign)
            self.assertEqual(audit_assign["reason"], "Manual assignment by instructor")
            conn.close()

    def test_04_action_assign_and_reject_optional_reason(self):
        """POST /session/<session_id>/review/<id>/assign and /reject succeed without remark."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            student = conn.execute("SELECT roll_no FROM students LIMIT 1;").fetchone()
            conn.close()
            roll_no = student["roll_no"] if student else "CS01"

            session_id = db.create_session("Test Action Assign", "2026-10-30", db_path=self.test_db_path)
            rev_id1, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="test_photo2.jpg",
                face_box=(20, 20, 90, 90),
                candidate_roll_no=roll_no,
                confidence=0.72,
                margin=0.04,
                reason="thin_margin",
                db_path=self.test_db_path,
            )
            rev_id2, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="test_photo3.jpg",
                face_box=(20, 20, 90, 90),
                candidate_roll_no=roll_no,
                confidence=0.72,
                margin=0.04,
                reason="thin_margin",
                db_path=self.test_db_path,
            )

            # Assign with empty reason -> succeeds with redirect (or 200 when followed)
            resp_assign = client.post(
                f"/session/{session_id}/review/{rev_id1}/assign",
                data={"roll_no": roll_no, "reason": ""},
                follow_redirects=True,
            )
            self.assertEqual(resp_assign.status_code, 200)

            # Reject with empty reason -> succeeds with redirect (or 200 when followed)
            resp_reject = client.post(
                f"/session/{session_id}/review/{rev_id2}/reject",
                data={"reason": "   "},
                follow_redirects=True,
            )
            self.assertEqual(resp_reject.status_code, 200)

    def test_05_review_chip_endpoint(self):
        """GET /review/<review_id>/chip serves image/jpeg for flagged face review crop."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            session_id = db.create_session("Test Review Chip", "2026-10-30", db_path=self.test_db_path)
            rev_id, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="non_existent_source.jpg",
                face_box=(10, 10, 80, 80),
                confidence=0.55,
                margin=0.02,
                reason="low_confidence",
                db_path=self.test_db_path,
            )

            resp = client.get(f"/review/{rev_id}/chip")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content_type.split(";")[0].strip(), "image/jpeg")
            self.assertGreater(len(resp.data), 100)

            # Test alias /crop/<id>
            resp_crop = client.get(f"/crop/{rev_id}")
            self.assertEqual(resp_crop.status_code, 200)
            self.assertEqual(resp_crop.content_type.split(";")[0].strip(), "image/jpeg")

    def test_06_mark_zero_candidate_present_and_approved_visibility(self):
        """POST /session/<id>/student/<roll>/mark_present marks student present via AJAX with zero prompts."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            student = conn.execute("SELECT roll_no, name FROM students LIMIT 1;").fetchone()
            conn.close()
            self.assertIsNotNone(student)
            roll_no = student["roll_no"]

            session_id = db.create_session("Test Zero Cand Present", "2026-10-30", db_path=self.test_db_path)

            # Mark present via AJAX endpoint without reason
            resp = client.post(
                f"/session/{session_id}/student/{roll_no}/mark_present",
                json={},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["status"], "success")
            self.assertEqual(data["roll_no"], roll_no)
            self.assertGreaterEqual(data["confirmed_present"], 1)

            # Verify audit log default reason
            conn = db.get_connection(self.test_db_path)
            audit = conn.execute(
                "SELECT * FROM audit_log WHERE target_id = ? AND action = 'MANUAL_ATTENDANCE_OVERRIDE';",
                (roll_no,)
            ).fetchone()
            self.assertIsNotNone(audit)
            self.assertEqual(audit["reason"], "Manual override (zero-candidate)")

            # Check attendance table
            att = conn.execute(
                "SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;",
                (session_id, roll_no)
            ).fetchone()
            self.assertIsNotNone(att)
            self.assertEqual(att["status"], "PRESENT")
            self.assertEqual(att["manual"], 1)

            # Create and resolve a review item to check "Manually Approved Faces" section
            rev_id, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="approved_test.jpg",
                face_box=(12, 12, 70, 70),
                candidate_roll_no=None,
                confidence=0.67,
                margin=0.03,
                reason="low_confidence",
                db_path=self.test_db_path,
            )
            self.assertIsNotNone(rev_id)
            # Resolve review via AJAX assign
            resp_resolve = client.post(
                f"/review/{rev_id}/resolve",
                json={"action": "assign", "roll_no": roll_no, "session_id": session_id},
            )
            self.assertEqual(resp_resolve.status_code, 200)
            res_data = resp_resolve.get_json()
            self.assertEqual(res_data["status"], "success")
            self.assertEqual(res_data["action"], "assign")
            self.assertIn("chip_url", res_data)

            # Check session sheet HTML has Manually Approved Faces section
            resp_sheet = client.get(f"/session/{session_id}")
            self.assertEqual(resp_sheet.status_code, 200)
            sheet_html = resp_sheet.get_data(as_text=True)
            self.assertIn("Manually Approved Faces", sheet_html)
            self.assertIn("Approved", sheet_html)
            self.assertIn(f"/review/{rev_id}/chip", sheet_html)

            # Check review contact sheet HTML has Manually Approved Faces section
            resp_rev_sheet = client.get(f"/session/{session_id}/review")
            self.assertEqual(resp_rev_sheet.status_code, 200)
            rev_html = resp_rev_sheet.get_data(as_text=True)
            self.assertIn("Manually Approved Faces", rev_html)
            self.assertIn("submitReviewAction", rev_html)
            self.assertIn(f"/review/{rev_id}/chip", rev_html)
            conn.close()

    def test_08_assign_json_csrf_and_error_handling(self):
        """Verify POST /review/<id>/resolve JSON responses, error wrapping, and CSRF protection."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            student = conn.execute("SELECT roll_no, student_ref_id FROM students LIMIT 1;").fetchone()
            conn.close()
            valid_roll = student["roll_no"] if student else "TEST001"
            valid_ref = student["student_ref_id"] if student else "test_ref"

            session_id = db.create_session("Test JSON Review Resolve", "2026-10-30", db_path=self.test_db_path)
            rev_id, _ = db.insert_needs_review(
                session_id=session_id,
                source_photo_path="test_photo_json.jpg",
                face_box=(10, 10, 80, 80),
                candidate_roll_no=valid_roll,
                candidate_student_ref_id=valid_ref,
                confidence=0.65,
                margin=0.03,
                reason="low_confidence",
                db_path=self.test_db_path,
            )

            # 1. Missing roll_no returns 400 JSON (never HTML or redirect)
            res_bad = client.post(
                f"/review/{rev_id}/resolve",
                json={"action": "assign", "roll_no": "", "session_id": session_id},
            )
            self.assertEqual(res_bad.status_code, 400)
            self.assertIn("application/json", res_bad.content_type)
            bad_data = res_bad.get_json()
            self.assertFalse(bad_data.get("success", True))
            self.assertIn("error", bad_data)

            # 2. Valid assign returns 200 JSON with success=True, status=success, chip_url
            res_ok = client.post(
                f"/review/{rev_id}/resolve",
                json={"action": "assign", "roll_no": valid_roll, "session_id": session_id},
            )
            self.assertEqual(res_ok.status_code, 200)
            self.assertIn("application/json", res_ok.content_type)
            ok_data = res_ok.get_json()
            self.assertTrue(ok_data.get("success"))
            self.assertEqual(ok_data.get("status"), "success")
            self.assertEqual(ok_data.get("action"), "assign")
            self.assertEqual(ok_data.get("roll_no"), valid_roll)
            self.assertEqual(ok_data.get("chip_url"), f"/review/{rev_id}/chip")

            # 3. Test CSRF enforcement with JSON request
            session_id_csrf = db.create_session("Test JSON CSRF Session", "2026-10-30", db_path=self.test_db_path)
            rev_id_csrf, _ = db.insert_needs_review(
                session_id=session_id_csrf,
                source_photo_path="test_photo_csrf.jpg",
                face_box=(10, 10, 80, 80),
                candidate_roll_no=valid_roll,
                candidate_student_ref_id=valid_ref,
                confidence=0.65,
                margin=0.03,
                reason="low_confidence",
                db_path=self.test_db_path,
            )
            self.assertIsNotNone(rev_id_csrf)

            app.config["ENFORCE_CSRF"] = True
            try:
                # With invalid token -> 403 JSON (never HTML)
                res_csrf_fail = client.post(
                    f"/review/{rev_id_csrf}/resolve",
                    json={"action": "assign", "roll_no": valid_roll, "csrf_token": "bad-token"},
                    headers={"X-Requested-With": "XMLHttpRequest"}
                )
                self.assertEqual(res_csrf_fail.status_code, 403)
                self.assertIn("application/json", res_csrf_fail.content_type)
                fail_data = res_csrf_fail.get_json()
                self.assertFalse(fail_data.get("success", True))
                self.assertIn("CSRF validation failed", fail_data.get("error", ""))

                # With valid token in headers -> 200 OK
                with client.session_transaction() as sess:
                    sess["csrf_token"] = "valid_test_csrf_token_987654321"
                res_csrf_ok = client.post(
                    f"/review/{rev_id_csrf}/resolve",
                    json={"action": "assign", "roll_no": valid_roll},
                    headers={"X-CSRFToken": "valid_test_csrf_token_987654321"}
                )
                self.assertEqual(res_csrf_ok.status_code, 200)
                self.assertIn("application/json", res_csrf_ok.content_type)
                self.assertTrue(res_csrf_ok.get_json().get("success"))

                # With valid token in JSON body -> 200 OK
                session_id_csrf2 = db.create_session("Test JSON CSRF Session 2", "2026-10-30", db_path=self.test_db_path)
                rev_id_csrf2, _ = db.insert_needs_review(
                    session_id=session_id_csrf2,
                    source_photo_path="test_photo_csrf2.jpg",
                    face_box=(10, 10, 80, 80),
                    candidate_roll_no=valid_roll,
                    candidate_student_ref_id=valid_ref,
                    confidence=0.65,
                    margin=0.03,
                    reason="low_confidence",
                    db_path=self.test_db_path,
                )
                self.assertIsNotNone(rev_id_csrf2)
                res_csrf_body = client.post(
                    f"/review/{rev_id_csrf2}/resolve",
                    json={"action": "assign", "roll_no": valid_roll, "csrf_token": "valid_test_csrf_token_987654321"},
                )
                self.assertEqual(res_csrf_body.status_code, 200)
                self.assertIn("application/json", res_csrf_body.content_type)
                self.assertTrue(res_csrf_body.get_json().get("success"))
            finally:
                app.config["ENFORCE_CSRF"] = False

    def test_09_unassign_and_unmark_present(self):
        """Test POST /review/<id>/unassign and POST /session/<id>/student/<roll>/unmark_present endpoints."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            conn = db.get_connection(self.test_db_path)
            st = conn.execute("SELECT roll_no, student_ref_id FROM students ORDER BY roll_no ASC LIMIT 1;").fetchone()
            conn.close()
            self.assertIsNotNone(st)
            roll_no = st["roll_no"]
            ref_id = st["student_ref_id"]

            sess_id = db.create_session("Test Unassign Session", "2026-10-30", db_path=self.test_db_path)

            # Insert needs_review and resolve as assigned
            rev_id, _ = db.insert_needs_review(
                session_id=sess_id,
                source_photo_path="test_unassign.jpg",
                face_box=(10, 10, 80, 80),
                candidate_roll_no=roll_no,
                candidate_student_ref_id=ref_id,
                confidence=0.75,
                margin=0.05,
                reason="test",
                db_path=self.test_db_path,
            )

            res_assign = client.post(
                f"/review/{rev_id}/resolve",
                json={"action": "assign", "roll_no": roll_no, "session_id": sess_id},
            )
            self.assertEqual(res_assign.status_code, 200)

            # Verify attendance marked PRESENT
            conn = db.get_connection(self.test_db_path)
            att = conn.execute("SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;", (sess_id, roll_no)).fetchone()
            self.assertIsNotNone(att)
            self.assertEqual(att["status"], "PRESENT")
            conn.close()

            # Now test unassign
            res_unassign = client.post(f"/review/{rev_id}/unassign")
            self.assertEqual(res_unassign.status_code, 200)
            data_unassign = res_unassign.get_json()
            self.assertTrue(data_unassign["success"])
            self.assertIn("present", data_unassign)
            self.assertIn("review", data_unassign)
            self.assertIn("absent", data_unassign)

            # Check DB state
            conn = db.get_connection(self.test_db_path)
            att_after = conn.execute("SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;", (sess_id, roll_no)).fetchone()
            self.assertIsNone(att_after)
            nr_after = conn.execute("SELECT status FROM needs_review WHERE id = ?;", (rev_id,)).fetchone()
            self.assertEqual(nr_after["status"], "PENDING")
            audit_entry = conn.execute("SELECT * FROM audit_log WHERE session_id = ? AND action = 'MANUAL_UNASSIGN';", (sess_id,)).fetchone()
            self.assertIsNotNone(audit_entry)
            conn.close()

            # Test unmark_present endpoint
            # First mark student present
            res_mark = client.post(f"/session/{sess_id}/student/{roll_no}/mark_present")
            self.assertEqual(res_mark.status_code, 200)

            # Verify attendance marked
            conn = db.get_connection(self.test_db_path)
            att_marked = conn.execute("SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;", (sess_id, roll_no)).fetchone()
            self.assertIsNotNone(att_marked)
            conn.close()

            # Now unmark present
            res_unmark = client.post(f"/session/{sess_id}/student/{roll_no}/unmark_present")
            self.assertEqual(res_unmark.status_code, 200)
            data_unmark = res_unmark.get_json()
            self.assertTrue(data_unmark["success"])
            self.assertIn("present", data_unmark)

            # Check attendance removed and audit log populated
            conn = db.get_connection(self.test_db_path)
            att_unmarked = conn.execute("SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;", (sess_id, roll_no)).fetchone()
            self.assertIsNone(att_unmarked)
            audit_unmark = conn.execute("SELECT * FROM audit_log WHERE session_id = ? AND action = 'MANUAL_UNMARK_PRESENT';", (sess_id,)).fetchone()
            self.assertIsNotNone(audit_unmark)
            conn.close()

    def test_10_attendance_roster_csv_export(self):
        """Test GET /session/<id>/export generates valid CSV with correct headers and mapping."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

            sess_id = db.create_session("Test CSV Export Session", "2026-10-30", db_path=self.test_db_path)

            conn = db.get_connection(self.test_db_path)
            st = conn.execute("SELECT roll_no, student_ref_id FROM students ORDER BY roll_no ASC LIMIT 1;").fetchone()
            roll_no = st["roll_no"]
            ref_id = st["student_ref_id"]

            # Add an AUTO attendance record
            conn.execute(
                """
                INSERT INTO attendance (session_id, roll_no, student_ref_id, timestamp, confidence, status, manual)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, 0.88, 'PRESENT', 0);
                """,
                (sess_id, roll_no, ref_id)
            )
            conn.commit()
            conn.close()

            resp = client.get(f"/session/{sess_id}/export")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/csv", resp.content_type)
            cd = resp.headers.get("Content-Disposition", "")
            self.assertIn(f"attendance_session_{sess_id}_2026-10-30.csv", cd)

            csv_text = resp.get_data(as_text=True)
            lines = [l.strip() for l in csv_text.splitlines() if l.strip()]
            self.assertGreater(len(lines), 1)

            # Verify header
            expected_header = "Roll Number,Student Name,Attendance Status,Verification Method,Confidence Score,Logged Timestamp"
            self.assertEqual(lines[0], expected_header)

            # Check auto student record
            found_auto = False
            for line in lines[1:]:
                parts = line.split(",")
                if parts[0] == roll_no:
                    found_auto = True
                    self.assertEqual(parts[2], "PRESENT")
                    self.assertEqual(parts[3], "AUTO")
                    self.assertEqual(parts[4], "0.8800")
            self.assertTrue(found_auto)

    def test_11_unidentified_visitor_review_card_rendering(self):
        """Faces with confidence < 0.50 render UNIDENTIFIED_VISITOR badge and unselected placeholder option."""
        with app.test_client() as client:
            with client.session_transaction() as sess:
                sess["logged_in"] = True
            sess_id = db.create_session("Visitor Test Session", "2026-12-07", db_path=self.test_db_path)

            conn = db.get_connection(self.test_db_path)
            st = conn.execute("SELECT roll_no, name, student_ref_id FROM students ORDER BY roll_no ASC LIMIT 1;").fetchone()
            conn.close()

            rev_id, _ = db.insert_needs_review(
                session_id=sess_id,
                source_photo_path="dummy_visitor_photo.jpg",
                face_box=(10, 20, 60, 60),
                candidate_roll_no=st["roll_no"],
                candidate_student_ref_id=st["student_ref_id"],
                confidence=0.3210,
                margin=0.0500,
                reason="UNIDENTIFIED_VISITOR",
                db_path=self.test_db_path,
            )

            resp = client.get(f"/session/{sess_id}/review")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)

            self.assertIn("UNIDENTIFIED_VISITOR", html)
            self.assertIn("Unidentified Face (Probable Visitor)", html)
            self.assertIn("Nearest Enrolled Resemblance:", html)
            self.assertIn("-- Select Student if Enrolled --", html)
            self.assertIn("Reject as Visitor", html)
            self.assertIn(f'id="btn-assign-{rev_id}"', html)


if __name__ == "__main__":
    unittest.main(verbosity=2)

