"""
Phase 3 Tests: Privacy, Consent, Retention, Right-to-Erasure, and Encrypted Backups
"""

import os
import shutil
import tempfile
import unittest
import sqlite3
import numpy as np
import cv2

import db
from migrations.runner import run_migrations
from scripts.cleanup_retention import run_retention_cleanup
from scripts.backup_encrypted import backup_encrypted, restore_encrypted


class TestPhase3Privacy(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_privacy.db")
        self.enrollments_dir = os.path.join(self.test_dir, "enrollments")
        self.data_dir = os.path.join(self.test_dir, "data")
        os.makedirs(self.enrollments_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

        # Initialize base schema and run migrations 1, 2, 3
        db.init_db(self.db_path)
        run_migrations(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _make_dummy_templates(self):
        feat = np.random.randn(128).astype(np.float32)
        feat /= np.linalg.norm(feat)
        return np.stack([feat] * 5, axis=0)

    def test_consent_logging(self):
        """Test recording, fetching, and withdrawing student consent."""
        # Insert a student
        templates = self._make_dummy_templates()
        db.enroll_student("PRIV01", "Alice Consent", templates, b"thumb", db_path=self.db_path)

        # Initially no consent
        consents = db.get_student_consent("PRIV01", db_path=self.db_path)
        self.assertEqual(len(consents), 0)

        # Record consent given
        cid = db.record_student_consent(
            student_id="PRIV01",
            status="GIVEN",
            consent_version="v1.0",
            db_path=self.db_path
        )
        self.assertIsNotNone(cid)

        consents = db.get_student_consent("PRIV01", db_path=self.db_path)
        self.assertEqual(len(consents), 1)
        self.assertEqual(consents[0]["status"], "GIVEN")
        self.assertEqual(consents[0]["consent_version"], "v1.0")

        # Record consent withdrawal
        db.record_student_consent(
            student_id="PRIV01",
            status="WITHDRAWN",
            consent_version="v1.0",
            db_path=self.db_path
        )
        updated_consents = db.get_student_consent("PRIV01", db_path=self.db_path)
        self.assertEqual(len(updated_consents), 2)
        self.assertEqual(updated_consents[0]["status"], "WITHDRAWN")

    def test_right_to_erasure_cascade(self):
        """Test delete_student_data cascades across DB, enrollments disk, and needs_review."""
        # 1. Setup student with DB records and disk files
        roll = "PRIV02"
        name = "Bob Erasure"
        templates = self._make_dummy_templates()
        ref_id = db.enroll_student(roll, name, templates, b"thumb", db_path=self.db_path)

        # Add consent
        db.record_student_consent(roll, status="GIVEN", db_path=self.db_path)

        # Add attendance session
        sess_id = db.create_session("Test Erasure Session", "2026-10-29", db_path=self.db_path)

        # Add needs_review item for this candidate
        db.insert_needs_review(
            session_id=sess_id,
            source_photo_path="data/fake.jpg",
            face_box=(10, 10, 50, 50),
            candidate_roll_no=roll,
            candidate_student_ref_id=ref_id,
            confidence=0.72,
            margin=0.03,
            reason="thin_margin",
            db_path=self.db_path
        )

        # Add attendance record (after needs_review insertion to avoid auto-suppression during insert)
        conn = db.get_connection(self.db_path)
        conn.execute(
            "INSERT INTO attendance (session_id, roll_no, student_ref_id, confidence, status) VALUES (?, ?, ?, ?, 'PRESENT');",
            (sess_id, roll, ref_id, 0.88)
        )
        conn.commit()
        conn.close()

        # Create enrollment folder and files on disk
        student_folder = os.path.join(self.enrollments_dir, f"{roll}_{name.replace(' ', '_')}")
        os.makedirs(student_folder, exist_ok=True)
        sample_img_path = os.path.join(student_folder, "01.jpg")
        cv2.imwrite(sample_img_path, np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertTrue(os.path.exists(sample_img_path))

        # 2. Execute full erasure
        result = db.delete_student_data(
            roll_no=roll,
            db_path=self.db_path,
            enrollments_dir=self.enrollments_dir
        )
        self.assertTrue(result["success"])
        self.assertTrue(len(result["files_removed"]) > 0)
        self.assertFalse(os.path.exists(student_folder))

        # 3. Verify database state
        conn = db.get_connection(self.db_path)
        # Student table
        s = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll,)).fetchone()
        self.assertIsNone(s)

        # Embeddings table
        e = conn.execute("SELECT * FROM face_embeddings fe JOIN students s ON fe.student_id = s.student_ref_id WHERE s.roll_no = ?", (roll,)).fetchall()
        self.assertEqual(len(e), 0)

        # Consents table
        c = conn.execute("SELECT * FROM student_consents sc JOIN students s ON sc.student_id = s.student_ref_id WHERE s.roll_no = ?", (roll,)).fetchall()
        self.assertEqual(len(c), 0)

        # Attendance table
        a = conn.execute("SELECT * FROM attendance WHERE roll_no = ?", (roll,)).fetchall()
        self.assertEqual(len(a), 0)

        # Needs review table
        nr = conn.execute("SELECT * FROM needs_review WHERE candidate_roll_no = ?", (roll,)).fetchall()
        self.assertEqual(len(nr), 0)

        # Verify audit log entry
        audit = conn.execute(
            "SELECT * FROM audit_log WHERE action = 'DELETE_STUDENT' AND target_id = ?",
            (roll,)
        ).fetchone()
        self.assertIsNotNone(audit)
        conn.close()

    def test_retention_worker_purges_resolved_reviews(self):
        """Test retention worker purges resolved review items older than review_days."""
        sess_id = db.create_session("Old Session", "2026-08-01", db_path=self.db_path)
        db.enroll_student("PRIV03", "Charlie Old", self._make_dummy_templates(), b"thumb", db_path=self.db_path)

        conn = db.get_connection(self.db_path)
        # Insert an old resolved review item (older than 30 days)
        conn.execute("""
            INSERT INTO needs_review (session_id, source_photo_path, face_x, face_y, face_w, face_h, candidate_roll_no, confidence, reason, status, created_at, resolved_at)
            VALUES (?, 'data/dummy.jpg', 0, 0, 50, 50, 'PRIV03', 0.75, 'thin_margin', 'RESOLVED', datetime('now', '-45 days'), datetime('now', '-45 days'))
        """, (sess_id,))
        # Insert a recent resolved review item (within 30 days)
        conn.execute("""
            INSERT INTO needs_review (session_id, source_photo_path, face_x, face_y, face_w, face_h, candidate_roll_no, confidence, reason, status, created_at, resolved_at)
            VALUES (?, 'data/dummy2.jpg', 0, 0, 50, 50, 'PRIV03', 0.75, 'thin_margin', 'RESOLVED', datetime('now', '-5 days'), datetime('now', '-5 days'))
        """, (sess_id,))
        # Insert an unresolved item (should not be purged by review_days)
        conn.execute("""
            INSERT INTO needs_review (session_id, source_photo_path, face_x, face_y, face_w, face_h, candidate_roll_no, confidence, reason, status, created_at)
            VALUES (?, 'data/dummy3.jpg', 0, 0, 50, 50, 'PRIV03', 0.75, 'thin_margin', 'UNRESOLVED', datetime('now', '-45 days'))
        """, (sess_id,))
        conn.commit()
        conn.close()

        # Run retention cleanup with review_days=30, low_conf_days=60
        report = run_retention_cleanup(
            db_path=self.db_path,
            data_dir=self.data_dir,
            dry_run=False,
            override_review_days=30,
            override_raw_photo_days=7,
            override_low_conf_days=60
        )

        self.assertEqual(report["reviews_purged"], 1)

        # Verify only the 45-day-old resolved item was purged
        conn = db.get_connection(self.db_path)
        rows = conn.execute("SELECT status, created_at FROM needs_review").fetchall()
        self.assertEqual(len(rows), 2)
        statuses = [r["status"] for r in rows]
        self.assertIn("RESOLVED", statuses)
        self.assertIn("UNRESOLVED", statuses)
        conn.close()

    def test_retention_raw_photo_crop_preservation(self):
        """Test retention worker preserves crops before deleting raw photo older than 7 days."""
        sess_id = db.create_session("Photo Retention Session", "2026-08-01", db_path=self.db_path)
        db.enroll_student("PRIV04", "Daisy Photo", self._make_dummy_templates(), b"thumb", db_path=self.db_path)

        # Create a raw photo on disk older than 10 days
        raw_photo_path = os.path.join(self.data_dir, "old_classroom.jpg")
        img = np.zeros((400, 600, 3), dtype=np.uint8)
        # Put some distinct color patch inside bbox [100, 100, 80, 80]
        img[100:180, 100:180] = [0, 255, 0]
        cv2.imwrite(raw_photo_path, img)

        # Set file modification time to 10 days ago
        old_mtime = os.path.getmtime(raw_photo_path) - (10 * 86400)
        os.utime(raw_photo_path, (old_mtime, old_mtime))

        # Add needs_review pointing to this raw photo
        conn = db.get_connection(self.db_path)
        conn.execute("""
            INSERT INTO needs_review (session_id, source_photo_path, face_x, face_y, face_w, face_h, candidate_roll_no, confidence, reason, status, created_at)
            VALUES (?, ?, 100, 100, 80, 80, 'PRIV04', 0.65, 'thin_margin', 'UNRESOLVED', datetime('now', '-10 days'))
        """, (sess_id, raw_photo_path))
        conn.commit()
        conn.close()

        # Run retention worker with raw_photo_days=7
        report = run_retention_cleanup(
            db_path=self.db_path,
            data_dir=self.data_dir,
            dry_run=False,
            override_review_days=30,
            override_raw_photo_days=7,
            override_low_conf_days=60
        )

        # Raw photo should have been purged
        self.assertFalse(os.path.exists(raw_photo_path))
        self.assertEqual(report["raw_photos_purged"], 1)
        self.assertEqual(report["crops_preserved"], 1)

        # Crop should have been generated in review_crops/ and DB updated
        conn = db.get_connection(self.db_path)
        row = conn.execute("SELECT source_photo_path, face_x, face_y FROM needs_review WHERE candidate_roll_no = 'PRIV04'").fetchone()
        self.assertTrue(os.path.exists(row["source_photo_path"]))
        self.assertIn("review_crops", row["source_photo_path"])
        # Coordinates reset to 0
        self.assertEqual(row["face_x"], 0)
        self.assertEqual(row["face_y"], 0)

        # Verify crop size includes padding (80 + 20 = 100 or bounded by image)
        crop_img = cv2.imread(row["source_photo_path"])
        self.assertGreaterEqual(crop_img.shape[0], 80)
        self.assertGreaterEqual(crop_img.shape[1], 80)
        conn.close()

    def test_encrypted_backup_and_restore(self):
        """Test AES-256 encrypted backup creation and restoration round-trip."""
        db.enroll_student("PRIV05", "Evan Encrypt", self._make_dummy_templates(), b"thumb", db_path=self.db_path)
        config_file = os.path.join(self.test_dir, "test_config.yaml")
        with open(config_file, "w") as f:
            f.write("retention:\n  review_days: 42\n")

        backup_dir = os.path.join(self.test_dir, "backups")
        passphrase = "SuperSecretPhase3Passphrase123!"

        # Create encrypted backup
        enc_path = backup_encrypted(
            dest_dir=backup_dir,
            password=passphrase,
            db_path=self.db_path,
            config_path=config_file
        )

        self.assertTrue(os.path.exists(enc_path))
        # Verify file permissions are 0600
        mode = oct(os.stat(enc_path).st_mode & 0o777)
        self.assertEqual(mode, "0o600")

        # Restore to target directory
        restore_dir = os.path.join(self.test_dir, "restored")
        extracted_files = restore_encrypted(
            encrypted_file=enc_path,
            dest_dir=restore_dir,
            password=passphrase
        )

        restored_db = os.path.join(restore_dir, "attendance.db")
        restored_config = os.path.join(restore_dir, "config.yaml")
        self.assertTrue(os.path.exists(restored_db))
        self.assertTrue(os.path.exists(restored_config))

        # Check DB content in restored DB
        conn = db.get_connection(restored_db)
        student = conn.execute("SELECT * FROM students WHERE roll_no = 'PRIV05'").fetchone()
        self.assertIsNotNone(student)
        self.assertEqual(student["name"], "Evan Encrypt")
        conn.close()

        # Check config content
        with open(restored_config) as f:
            content = f.read()
            self.assertIn("review_days: 42", content)


if __name__ == "__main__":
    unittest.main()
