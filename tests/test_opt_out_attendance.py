#!/usr/bin/env python3
"""
test_opt_out_attendance.py
Unit and integration tests for DPDP Act non-biometric student enrollment,
camera recognition gallery exclusion, consent toggling, and manual roll-call attendance.
"""

import os
import sys
import shutil
import sqlite3
import tempfile
import unittest
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CURRENT_DIR, "dashboard"))
sys.path.insert(0, CURRENT_DIR)

import db
import recognize
from dashboard.app import app, APP_CONFIG


class TestOptOutAttendance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = os.path.join(cls.temp_dir, "test_opt_out.db")
        if os.path.exists("attendance.db"):
            shutil.copy("attendance.db", cls.test_db_path)
        else:
            db.init_db(cls.test_db_path)

        cls.orig_db_path = APP_CONFIG["db_path"]
        APP_CONFIG["db_path"] = cls.test_db_path
        cls.admin_password = APP_CONFIG.get("password") or "admin"

    @classmethod
    def tearDownClass(cls):
        APP_CONFIG["db_path"] = cls.orig_db_path
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        self.client = app.test_client()
        with self.client.session_transaction() as sess:
            sess["logged_in"] = True
            sess["csrf_token"] = "test_csrf_token_abc123"

    def test_01_enroll_opt_out_student_db(self):
        """Test direct DB enrollment of non-biometric student."""
        roll_no = "OPT_TEST_01"
        name = "Kavita Sharma"
        ref_id = db.enroll_opt_out_student(
            roll_no=roll_no,
            name=name,
            db_path=self.test_db_path,
            guardian_name="Mr. Sharma",
            notes="DPDP Opt-out requested"
        )
        self.assertIsInstance(ref_id, int)

        conn = db.get_connection(self.test_db_path)
        with conn:
            student = conn.execute(
                "SELECT roll_no, name, embeddings, length(embeddings) as emb_len FROM students WHERE roll_no = ?;",
                (roll_no,)
            ).fetchone()
            self.assertIsNotNone(student)
            self.assertEqual(student["roll_no"], roll_no)
            self.assertEqual(student["name"], name)
            self.assertEqual(student["emb_len"], 0)

            # Check zero embeddings in face_embeddings
            fe_count = conn.execute(
                "SELECT COUNT(*) as cnt FROM face_embeddings WHERE student_id = ?;",
                (ref_id,)
            ).fetchone()["cnt"]
            self.assertEqual(fe_count, 0)

            # Check consent status is REFUSED
            consent_map = db.get_student_consent_map(self.test_db_path)
            self.assertEqual(consent_map.get(roll_no), "REFUSED")

            # Duplicate roll number must raise IntegrityError
            with self.assertRaises(sqlite3.IntegrityError):
                db.enroll_opt_out_student(
                    roll_no=roll_no,
                    name="Duplicate Name",
                    db_path=self.test_db_path
                )

    def test_02_recognition_gallery_excludes_opt_out_student(self):
        """Ensure RecognitionEngine gallery completely excludes students without valid consent."""
        roll_no = "OPT_TEST_02"
        db.enroll_opt_out_student(
            roll_no=roll_no,
            name="Rahul NonBiometric",
            db_path=self.test_db_path
        )

        engine = recognize.RecognitionEngine(db_path=self.test_db_path)
        engine.reload_gallery()

        # Non-biometric student must NOT be present in camera recognition gallery
        self.assertNotIn(roll_no, engine.roll_numbers)

    def test_03_consent_withdrawal_and_regrant(self):
        """Test withdrawing consent deactivates biometric templates, and regranting restores them."""
        bio_roll = "BIO_TEST_03"
        bio_name = "Priya Biometric"

        # Mock an enrolled student with primary embedding
        conn = db.get_connection(self.test_db_path)
        fake_emb = np.random.randn(512).astype(np.float32)
        fake_emb = fake_emb / np.linalg.norm(fake_emb)
        with conn:
            cur = conn.execute(
                "INSERT OR REPLACE INTO students (roll_no, name, embeddings, thumbnail) VALUES (?, ?, ?, ?);",
                (bio_roll, bio_name, fake_emb.tobytes(), b"fake_thumb")
            )
            student_id = cur.lastrowid
            conn.execute(
                """
                INSERT OR REPLACE INTO face_embeddings
                (student_id, embedding, thumbnail, model_name, model_version, is_primary)
                VALUES (?, ?, ?, 'arcface', '1.0', 1);
                """,
                (student_id, fake_emb.tobytes(), b"fake_thumb")
            )

        db.grant_student_consent(bio_roll, self.test_db_path, purpose="Initial consent")
        consent_map = db.get_student_consent_map(self.test_db_path)
        self.assertEqual(consent_map.get(bio_roll), "GIVEN")

        engine = recognize.RecognitionEngine(db_path=self.test_db_path)
        engine.reload_gallery()
        self.assertIn(bio_roll, engine.roll_numbers)

        # Withdraw consent
        db.withdraw_student_consent(bio_roll, self.test_db_path, reason="Withdrawn by student")
        consent_map = db.get_student_consent_map(self.test_db_path)
        self.assertEqual(consent_map.get(bio_roll), "WITHDRAWN")

        # Gallery must exclude student now
        engine.reload_gallery()
        self.assertNotIn(bio_roll, engine.roll_numbers)

        # Re-grant consent
        db.grant_student_consent(bio_roll, self.test_db_path, purpose="Re-granted")
        consent_map = db.get_student_consent_map(self.test_db_path)
        self.assertEqual(consent_map.get(bio_roll), "GIVEN")

        engine.reload_gallery()
        self.assertIn(bio_roll, engine.roll_numbers)

    def test_04_web_enroll_opt_out_endpoint(self):
        """Test web endpoint POST /enroll/opt_out."""
        roll_no = "OPT_WEB_04"
        name = "Aman Gupta"
        resp = self.client.post(
            "/enroll/opt_out",
            data={
                "roll_no": roll_no,
                "name": name,
                "guardian_name": "R. Gupta",
                "reason": "DPDP Opt-out form",
                "csrf_token": "test_csrf_token_abc123",
            },
            headers={"X-Requested-With": "XMLHttpRequest"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["roll_no"], roll_no)

        # Verify gallery page renders student with OPT-OUT badge
        get_resp = self.client.get("/enroll")
        self.assertEqual(get_resp.status_code, 200)
        html = get_resp.get_data(as_text=True)
        self.assertIn(roll_no, html)
        self.assertIn("🛡️ OPT-OUT", html)

    def test_05_web_toggle_consent_endpoint(self):
        """Test web endpoint POST /student/<roll_no>/toggle_consent."""
        roll_no = "TOGGLE_05"
        name = "Siddharth Sen"
        db.enroll_opt_out_student(roll_no, name, db_path=self.test_db_path)

        # Toggle from REFUSED -> GRANTED
        resp = self.client.post(
            f"/student/{roll_no}/toggle_consent",
            data={"csrf_token": "test_csrf_token_abc123"},
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "X-CSRFToken": "test_csrf_token_abc123",
            }
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["status"], "GRANTED")

        # Toggle from GRANTED -> WITHDRAWN
        resp2 = self.client.post(
            f"/student/{roll_no}/toggle_consent",
            data={"csrf_token": "test_csrf_token_abc123"},
            headers={
                "X-Requested-With": "XMLHttpRequest",
                "X-CSRFToken": "test_csrf_token_abc123",
            }
        )
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.get_json()
        self.assertTrue(data2["success"])
        self.assertEqual(data2["status"], "WITHDRAWN")

    def test_06_manual_attendance_marking_in_session(self):
        """Test marking manual attendance for opt-out student in a session."""
        roll_no = "OPT_SESS_06"
        name = "Meera Kapoor"
        db.enroll_opt_out_student(roll_no, name, db_path=self.test_db_path)

        # Create session
        session_id = db.create_session("Opt-Out Test Session", "2026-11-01", db_path=self.test_db_path)

        # Check session sheet page has student in absent list
        sheet_resp = self.client.get(f"/session/{session_id}")
        self.assertEqual(sheet_resp.status_code, 200)
        html = sheet_resp.get_data(as_text=True)
        self.assertIn(roll_no, html)
        self.assertIn("Manual Attendance & Opt-Out Roll Call", html)

        # Mark present manually via existing endpoint
        mark_resp = self.client.post(
            f"/session/{session_id}/student/{roll_no}/mark_present",
            json={
                "reason": "Manual Roll Call for Non-Biometric Student",
                "csrf_token": "test_csrf_token_abc123"
            },
            headers={"X-Requested-With": "XMLHttpRequest"}
        )
        self.assertEqual(mark_resp.status_code, 200)
        mark_data = mark_resp.get_json()
        self.assertTrue(mark_data["success"])

        # Verify attendance record in DB
        conn = db.get_connection(self.test_db_path)
        with conn:
            att = conn.execute(
                "SELECT * FROM attendance WHERE session_id = ? AND roll_no = ?;",
                (session_id, roll_no)
            ).fetchone()
            self.assertIsNotNone(att)
            self.assertEqual(att["status"], "PRESENT")
            self.assertEqual(att["manual"], 1)
            self.assertEqual(att["confidence"], 1.0)

            # Verify audit log
            audit = conn.execute(
                "SELECT * FROM audit_log WHERE session_id = ? AND action IN ('MANUAL_ATTENDANCE_OVERRIDE', 'MANUAL_MARK_PRESENT') AND target_id = ?;",
                (session_id, roll_no)
            ).fetchone()
            self.assertIsNotNone(audit)
            self.assertIn("Non-Biometric", audit["reason"])


if __name__ == "__main__":
    unittest.main()
