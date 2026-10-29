#!/usr/bin/env python3
"""
test_enroll_web.py
Comprehensive test suite for the Web Enrollment interface (/enroll) in dashboard/app.py.
Tests:
  1. GET /enroll authentication check (redirect to login if unauthenticated).
  2. GET /enroll authenticated rendering with form, camera widget, quality gates, and student gallery.
  3. POST /enroll input validation (missing roll_no, missing name, count != 5).
  4. POST /enroll quality gate: no face detected.
  5. POST /enroll quality gate: blurry face rejection.
  6. POST /enroll duplicate roll number rejection (409 Conflict).
  7. POST /enroll successful enrollment with in-memory decoding, (5, 128) embeddings, thumbnail.
  8. GET /student/<student_ref_id>/thumbnail serves valid JPEG.
  9. POST /student/<roll_no>/delete cascades and removes student.
"""

import os
import io
import sys
import shutil
import tempfile
import unittest
import numpy as np
import cv2

# Ensure dashboard is importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(CURRENT_DIR, "dashboard"))
sys.path.insert(0, CURRENT_DIR)

import db
from dashboard.app import app, APP_CONFIG


class TestWebEnrollment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a temporary copy of attendance.db for isolated test execution
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = os.path.join(cls.temp_dir, "test_attendance.db")
        if os.path.exists("attendance.db"):
            shutil.copy("attendance.db", cls.test_db_path)
        else:
            db.init_db(cls.test_db_path)

        cls.orig_db_path = APP_CONFIG["db_path"]
        APP_CONFIG["db_path"] = cls.test_db_path

        # Load 5 test images from CS01 synthetic folder
        cls.sample_photos = []
        for i in range(1, 6):
            p = f"enrollments/CS01_Aarav_Sharma/synthetic_shot_{i}.jpg"
            with open(p, "rb") as f:
                cls.sample_photos.append((f.read(), f"synthetic_shot_{i}.jpg"))

        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        APP_CONFIG["db_path"] = cls.orig_db_path
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def _login(self):
        return self.client.post("/login", data={"password": APP_CONFIG["password"]}, follow_redirects=True)

    def test_01_get_enroll_unauthenticated(self):
        """Unauthenticated GET /enroll must redirect to /login."""
        with app.test_client() as client:
            resp = client.get("/enroll")
            self.assertEqual(resp.status_code, 302)
            self.assertIn("/login", resp.headers["Location"])

    def test_02_get_enroll_authenticated(self):
        """Authenticated GET /enroll must render enrollment page with camera widget and gallery."""
        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})
            resp = client.get("/enroll")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Student Biometric Enrollment", html)
            self.assertIn("name=\"roll_no\"", html)
            self.assertIn("name=\"name\"", html)
            self.assertIn("id=\"photo-input\"", html)
            self.assertIn("id=\"webcam-video\"", html)
            self.assertIn("Auto 5-Burst Sequence", html)
            self.assertIn("Automated Quality Gates Enforced", html)
            self.assertIn("Student Gallery", html)

    def test_03_post_enroll_missing_inputs(self):
        """Validation fails if roll_no or name or photos are missing."""
        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})

            # Missing roll_no
            resp = client.post(
                "/enroll",
                data={"roll_no": "", "name": "Test Person"},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 400)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("Roll Number is required", data["error"])

            # Missing name
            resp = client.post(
                "/enroll",
                data={"roll_no": "TEST01", "name": ""},
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 400)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("Full Name is required", data["error"])

            # Only 3 photos instead of 5
            data_dict = {
                "roll_no": "TEST01",
                "name": "Test Person",
                "photos": [
                    (io.BytesIO(self.sample_photos[0][0]), "p1.jpg"),
                    (io.BytesIO(self.sample_photos[1][0]), "p2.jpg"),
                    (io.BytesIO(self.sample_photos[2][0]), "p3.jpg"),
                ],
            }
            resp = client.post(
                "/enroll",
                data=data_dict,
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 400)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("exactly 5 face captures", data["error"])

    def test_04_quality_gate_no_face(self):
        """Quality gate rejects capture with 0 faces detected."""
        black_img = np.zeros((300, 300, 3), dtype=np.uint8)
        _, black_jpg = cv2.imencode(".jpg", black_img)
        black_bytes = black_jpg.tobytes()

        # 4 good photos and 1 black image
        photos = [
            (io.BytesIO(self.sample_photos[0][0]), "p1.jpg"),
            (io.BytesIO(self.sample_photos[1][0]), "p2.jpg"),
            (io.BytesIO(self.sample_photos[2][0]), "p3.jpg"),
            (io.BytesIO(self.sample_photos[3][0]), "p4.jpg"),
            (io.BytesIO(black_bytes), "black.jpg"),
        ]

        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})
            resp = client.post(
                "/enroll",
                data={"roll_no": "TEST_NOFACE", "name": "No Face Test", "photos": photos},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 422)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("0 faces detected", data["error"])

    def test_05_quality_gate_blur_rejection(self):
        """Quality gate rejects capture that fails Laplacian blur threshold."""
        # Heavily blur a sample image
        sample_img = cv2.imdecode(np.frombuffer(self.sample_photos[0][0], np.uint8), cv2.IMREAD_COLOR)
        blurred_img = cv2.GaussianBlur(sample_img, (51, 51), 0)
        _, blurred_jpg = cv2.imencode(".jpg", blurred_img)
        blurred_bytes = blurred_jpg.tobytes()

        photos = [
            (io.BytesIO(self.sample_photos[0][0]), "p1.jpg"),
            (io.BytesIO(self.sample_photos[1][0]), "p2.jpg"),
            (io.BytesIO(self.sample_photos[2][0]), "p3.jpg"),
            (io.BytesIO(self.sample_photos[3][0]), "p4.jpg"),
            (io.BytesIO(blurred_bytes), "blurred.jpg"),
        ]

        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})
            resp = client.post(
                "/enroll",
                data={"roll_no": "TEST_BLUR", "name": "Blur Test", "photos": photos},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 422)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("too blurry", data["error"])

    def test_06_duplicate_rejection(self):
        """Duplicate roll_no (e.g. CS01) returns 409 Conflict."""
        photos = [(io.BytesIO(b), name) for b, name in self.sample_photos]
        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})
            resp = client.post(
                "/enroll",
                data={"roll_no": "CS01", "name": "Aarav Sharma Duplicate", "photos": photos},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 409)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("already exists", data["error"])

    def test_07_successful_enrollment_and_thumbnail(self):
        """Successfully enrolls a new student with 5 in-memory decoded captures, embeds, and serves thumbnail."""
        test_roll = "CS99"
        test_name = "Kavita Ramaswamy"
        photos = [(io.BytesIO(b), name) for b, name in self.sample_photos]

        with app.test_client() as client:
            client.post("/login", data={"password": APP_CONFIG["password"]})
            resp = client.post(
                "/enroll",
                data={"roll_no": test_roll, "name": test_name, "photos": photos},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertTrue(data["success"])
            student_ref_id = data["student_ref_id"]
            self.assertIsNotNone(student_ref_id)
            self.assertEqual(data["roll_no"], test_roll)

            # Verify in SQLite database
            student = db.get_student(test_roll, self.test_db_path)
            self.assertIsNotNone(student)
            self.assertEqual(student["name"], test_name)
            self.assertEqual(student["embeddings"].shape, (5, 128))
            self.assertTrue(len(student["thumbnail"]) > 0)
            self.assertEqual(student["thumbnail"][:2], b"\xff\xd8")  # JPEG header

            # Verify thumbnail serving endpoint
            thumb_resp = client.get(f"/student/{student_ref_id}/thumbnail")
            self.assertEqual(thumb_resp.status_code, 200)
            self.assertEqual(thumb_resp.content_type, "image/jpeg")
            self.assertEqual(thumb_resp.data[:2], b"\xff\xd8")

            # Verify audit log recorded
            conn = db.get_connection(self.test_db_path)
            log = conn.execute(
                "SELECT * FROM audit_log WHERE target_id = ? AND action = 'ENROLL_STUDENT';",
                (test_roll,)
            ).fetchone()
            self.assertIsNotNone(log)
            conn.close()

            # Test student deletion
            del_resp = client.post(f"/student/{test_roll}/delete", follow_redirects=True)
            self.assertEqual(del_resp.status_code, 200)
            self.assertIsNone(db.get_student(test_roll, self.test_db_path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
