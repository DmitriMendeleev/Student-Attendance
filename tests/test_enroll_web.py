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
from models import get_models
from dashboard.app import app, APP_CONFIG


@unittest.skipUnless(
    os.path.exists("data/session_2026-04-28/IMG_20260428_165139188.jpg"),
    "Requires gitignored local classroom photo fixture",
)
class TestWebEnrollment(unittest.TestCase):
    admin_password = "admin"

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
        cls.admin_password = APP_CONFIG.get("password") or "admin"

        # Generate 5 realistic synthetic face shots dynamically
        models = get_models()
        sample_src = "data/session_2026-04-28/IMG_20260428_165139188.jpg"
        if not os.path.exists(sample_src):
            for root, _, files in os.walk("data"):
                for file in files:
                    if file.lower().endswith((".jpg", ".jpeg")):
                        sample_src = os.path.join(root, file)
                        break
        src_img = cv2.imread(sample_src)
        faces = models.detect_faces(src_img)
        f = faces[0]
        x, y, w, h = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        margin = int(w * 0.45)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(src_img.shape[1], x + w + margin)
        y2 = min(src_img.shape[0], y + h + margin)
        base = cv2.resize(src_img[y1:y2, x1:x2], (200, 250))

        shots = [
            base,
            cv2.convertScaleAbs(base, alpha=1.05, beta=5),
            cv2.convertScaleAbs(base, alpha=0.95, beta=-5),
            cv2.warpAffine(base, cv2.getRotationMatrix2D((100, 125), -2, 1.0), (200, 250)),
            cv2.warpAffine(base, cv2.getRotationMatrix2D((100, 125), 2, 1.0), (200, 250)),
        ]

        cls.sample_photos = []
        for idx, s in enumerate(shots):
            _, buf = cv2.imencode(".jpg", s)
            cls.sample_photos.append((buf.tobytes(), f"synthetic_shot_{idx+1}.jpg"))

        app.config["TESTING"] = True
        cls.client = app.test_client()

    @classmethod
    def tearDownClass(cls):
        APP_CONFIG["db_path"] = cls.orig_db_path
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def _login(self):
        return self.client.post("/login", data={"password": self.admin_password}, follow_redirects=True)

    def test_01_get_enroll_unauthenticated(self):
        """Unauthenticated GET /enroll must redirect to /login."""
        with app.test_client() as client:
            resp = client.get("/enroll")
            self.assertEqual(resp.status_code, 302)
            self.assertIn("/login", resp.headers["Location"])

    def test_02_get_enroll_authenticated(self):
        """Authenticated GET /enroll must render enrollment page with camera widget and gallery."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})
            resp = client.get("/enroll")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn("Student Biometric Enrollment", html)
            self.assertIn("name=\"roll_no\"", html)
            self.assertIn("name=\"name\"", html)
            self.assertIn("id=\"photo-input\"", html)
            self.assertIn("id=\"webcam-video\"", html)
            self.assertIn("Live Webcam Capture", html)
            self.assertIn("Automated Quality Gates", html)
            self.assertIn("Student Gallery", html)

    def test_03_post_enroll_missing_inputs(self):
        """Validation fails if roll_no or name or photos are missing."""
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})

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
            client.post("/login", data={"password": self.admin_password})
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
            client.post("/login", data={"password": self.admin_password})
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
        """Duplicate roll_no returns 409 Conflict."""
        photos1 = [(io.BytesIO(b), name) for b, name in self.sample_photos]
        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})
            # First enrollment
            r1 = client.post(
                "/enroll",
                data={"roll_no": "TEST_DUP", "name": "Duplicate Test", "photos": photos1},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(r1.status_code, 200)

            # Duplicate enrollment attempt with identical roll_no
            photos2 = [(io.BytesIO(b), name) for b, name in self.sample_photos]
            resp = client.post(
                "/enroll",
                data={"roll_no": "TEST_DUP", "name": "Duplicate Test Again", "photos": photos2},
                content_type="multipart/form-data",
                headers={"X-Requested-With": "XMLHttpRequest"},
            )
            self.assertEqual(resp.status_code, 409)
            data = resp.get_json()
            self.assertFalse(data["success"])
            self.assertIn("already exists", data["error"])

            # Clean up TEST_DUP so subsequent tests do not encounter cross-roll duplicate face blocking
            db.delete_student("TEST_DUP", db_path=self.test_db_path)

    def test_07_successful_enrollment_and_thumbnail(self):
        """Successfully enrolls a new student with 5 in-memory decoded captures, embeds, and serves thumbnail."""
        test_roll = "CS99"
        test_name = "Kavita Ramaswamy"
        photos = [(io.BytesIO(b), name) for b, name in self.sample_photos]

        with app.test_client() as client:
            client.post("/login", data={"password": self.admin_password})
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
            self.assertIn(student["embeddings"].shape, [(5, 128), (5, 512)])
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

    def test_08_csrf_protection(self):
        """CSRF token validation blocks POST requests when token is missing or invalid."""
        app.config["ENFORCE_CSRF"] = True
        try:
            with app.test_client() as client:
                # 1. POST without token is rejected with 403
                client.post("/login", data={"password": self.admin_password})
                resp = client.post("/session/1/review/1/defer", data={})
                self.assertEqual(resp.status_code, 403)

                # 2. POST with valid token obtained from session succeeds
                with client.session_transaction() as sess:
                    sess["csrf_token"] = "valid_test_csrf_token"
                    sess["logged_in"] = True

                resp_valid = client.post(
                    "/session/1/review/1/defer",
                    data={"csrf_token": "valid_test_csrf_token"},
                    headers={"X-CSRFToken": "valid_test_csrf_token"}
                )
                # Should not be 403 (could be 302 redirect or 404/200 depending on item existence)
                self.assertNotEqual(resp_valid.status_code, 403)
        finally:
            app.config["ENFORCE_CSRF"] = False

    def test_09_login_rate_limiting(self):
        """Exceeding max failed login attempts triggers 429 lockout."""
        from dashboard.app import LOGIN_ATTEMPTS
        LOGIN_ATTEMPTS.clear()

        with app.test_client() as client:
            # 5 consecutive incorrect passwords
            for _ in range(5):
                resp = client.post("/login", data={"password": "wrong_password"})
                self.assertEqual(resp.status_code, 401)

            # 6th attempt triggers 429 Too Many Requests
            lockout_resp = client.post("/login", data={"password": "wrong_password"})
            self.assertEqual(lockout_resp.status_code, 429)
            self.assertIn("locked out", lockout_resp.get_data(as_text=True).lower())

        LOGIN_ATTEMPTS.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
