#!/usr/bin/env python3
"""
test_new_session_web.py
Verifies the new session creation and class photo upload interface (/session/new) in dashboard/app.py.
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


class TestNewSessionWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = os.path.join(cls.temp_dir, "test_attendance.db")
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

    def test_01_get_new_session(self):
        """GET /session/new renders form with session fields and file input."""
        admin_pwd = APP_CONFIG.get("password") or "admin"
        with app.test_client() as client:
            client.post("/login", data={"password": admin_pwd})
            resp = client.get("/session/new")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("New Attendance Session", html)
            self.assertIn("name=\"session_name\"", html)
            self.assertIn("name=\"session_date\"", html)
            self.assertIn("name=\"class_photos\"", html)
            self.assertIn("Enrolled Students", html)

    @unittest.skipUnless(
        os.path.exists("data/session_2026-04-28/IMG_20260428_165139188.jpg"),
        "Requires gitignored local classroom photo fixture",
    )
    def test_02_post_new_session_with_photos(self):
        """POST /session/new uploads class photos and runs local batch attendance."""
        admin_pwd = APP_CONFIG.get("password") or "admin"
        sample_path = "data/session_2026-04-28/IMG_20260428_165139188.jpg"
        if not os.path.exists(sample_path):
            for root, _, files in os.walk("data"):
                for file in files:
                    if file.lower().endswith((".jpg", ".jpeg")):
                        sample_path = os.path.join(root, file)
                        break

        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                raw_bytes = f.read()
        else:
            import numpy as np
            import cv2
            blank = np.full((480, 640, 3), 180, dtype=np.uint8)
            _, enc = cv2.imencode(".jpg", blank)
            raw_bytes = enc.tobytes()

        data = {
            "session_name": "Test Web Lecture",
            "session_date": "2026-10-29",
            "class_photos": [
                (io.BytesIO(raw_bytes), "class_angle_1.jpg"),
            ],
        }
        with app.test_client() as client:
            client.post("/login", data={"password": admin_pwd})
            resp = client.post(
                "/session/new",
                data=data,
                content_type="multipart/form-data",
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 302)
            location = resp.headers["Location"]
            self.assertIn("/session/", location)

            # Verify session was created in test database
            conn = db.get_connection(self.test_db_path)
            sess = conn.execute("SELECT * FROM sessions WHERE session_name = 'Test Web Lecture';").fetchone()
            self.assertIsNotNone(sess)
            sess_id = sess["id"]

            # Verify attendance or needs_review entries were created
            att_count = conn.execute("SELECT COUNT(*) as cnt FROM attendance WHERE session_id = ?;", (sess_id,)).fetchone()["cnt"]
            rev_count = conn.execute("SELECT COUNT(*) as cnt FROM needs_review WHERE session_id = ?;", (sess_id,)).fetchone()["cnt"]
            self.assertGreater(att_count + rev_count, 0)
            conn.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
