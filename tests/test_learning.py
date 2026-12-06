"""
test_phase6_learning.py
Comprehensive unit and integration tests for Phase 6:
  1. Migration 004 schema verification (courses, course_enrollments, sessions.course_id).
  2. Cohort filtering (session cohort restriction vs global gallery fallback).
  3. Gallery learning (template addition, hard cap of 10 with oldest non-primary eviction).
  4. Template rollback (rollback_learned_template, protecting primary templates).
  5. Review queue clustering (Cosine DBSCAN grouping similar face embeddings).
  6. Drift monitor (per-session confidence tracking and consecutive low-confidence detection).
"""

import os
import sys
import unittest
import sqlite3
import shutil
import tempfile
import numpy as np

import db
from models import get_models
from recognize import RecognitionEngine
from eval.clustering import dbscan_cosine
from eval.drift_monitor import get_session_confidence_metrics, detect_student_drift, generate_drift_report
from migrations.runner import run_migrations


class TestPhase6Learning(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "test_phase6.db")

        # Initialize schema and apply migrations up to version 4
        db.init_db(self.db_path)
        run_migrations(self.db_path)

        # Seed 3 dummy students
        # S1: CS01, S2: CS02, S3: CS03
        self.emb_dim = 512
        np.random.seed(42)

        # Generate orthogonal/distinct 512-d embeddings
        self.emb_s1 = np.random.randn(1, self.emb_dim).astype(np.float32)
        self.emb_s1 /= np.linalg.norm(self.emb_s1)

        self.emb_s2 = np.random.randn(1, self.emb_dim).astype(np.float32)
        self.emb_s2 /= np.linalg.norm(self.emb_s2)

        self.emb_s3 = np.random.randn(1, self.emb_dim).astype(np.float32)
        self.emb_s3 /= np.linalg.norm(self.emb_s3)

        dummy_thumb = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 50

        self.s1_id = db.enroll_student("CS01", "Student One", self.emb_s1, dummy_thumb, self.db_path)
        self.s2_id = db.enroll_student("CS02", "Student Two", self.emb_s2, dummy_thumb, self.db_path)
        self.s3_id = db.enroll_student("CS03", "Student Three", self.emb_s3, dummy_thumb, self.db_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_01_migration_004_schema(self):
        """Verify courses, course_enrollments, and sessions.course_id exist."""
        conn = db.get_connection(self.db_path)
        try:
            # Check tables
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]
            self.assertIn("courses", tables)
            self.assertIn("course_enrollments", tables)

            # Check sessions column
            cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions);").fetchall()]
            self.assertIn("course_id", cols)
        finally:
            conn.close()

    def test_02_cohort_filtering(self):
        """Verify cohort filtering restricts gallery to enrolled students and falls back globally."""
        # 1. Create two courses
        c1_id = db.create_course("CS101", "Introduction to Computer Science", self.db_path)
        c2_id = db.create_course("MATH201", "Calculus II", self.db_path)
        self.assertGreater(c1_id, 0)
        self.assertGreater(c2_id, 0)

        # 2. Enroll S1 in CS101, S2 in MATH201, S3 in neither
        db.enroll_student_in_course(c1_id, self.s1_id, self.db_path)
        db.enroll_student_in_course(c2_id, self.s2_id, self.db_path)

        # Verify db query
        cs101_students = db.get_students_for_course(c1_id, self.db_path)
        self.assertEqual(len(cs101_students), 1)
        self.assertEqual(cs101_students[0]["roll_no"], "CS01")

        math201_students = db.get_students_for_course(c2_id, self.db_path)
        self.assertEqual(len(math201_students), 1)
        self.assertEqual(math201_students[0]["roll_no"], "CS02")

        # 3. Test RecognitionEngine gallery loading
        engine = RecognitionEngine(db_path=self.db_path)

        # Restrict to CS101: only S1 is in the gallery
        engine.reload_gallery(course_id=c1_id)
        self.assertEqual(engine.num_students, 1)
        self.assertEqual(engine.roll_numbers, ["CS01"])

        # Matching S1 against CS101 gallery matches S1
        match_s1 = engine.match_vectorized(self.emb_s1)
        self.assertEqual(match_s1["roll_no"], "CS01")
        self.assertGreater(match_s1["confidence"], 0.99)

        # Matching S2 against CS101 gallery does NOT match S2 (S2 is not in cohort!)
        match_s2 = engine.match_vectorized(self.emb_s2)
        self.assertNotEqual(match_s2["roll_no"], "CS02")

        # Fallback to global gallery: all 3 students present
        engine.reload_gallery(course_id=None)
        self.assertEqual(engine.num_students, 3)
        match_s2_global = engine.match_vectorized(self.emb_s2)
        self.assertEqual(match_s2_global["roll_no"], "CS02")

    def test_03_gallery_learning_template_expansion_and_eviction(self):
        """Verify template addition, expansion, and hard cap eviction at 10 templates."""
        # Check initial template count for S1 (1 primary template)
        conn = db.get_connection(self.db_path)
        try:
            count = conn.execute("SELECT COUNT(*) as c FROM face_embeddings WHERE student_id = ?;", (self.s1_id,)).fetchone()["c"]
            self.assertEqual(count, 1)
        finally:
            conn.close()

        # Add 9 learned templates -> reaches cap of 10
        learned_ids = []
        for i in range(9):
            var_emb = self.emb_s1 + np.random.randn(1, self.emb_dim).astype(np.float32) * 0.05
            var_emb /= np.linalg.norm(var_emb)
            res = db.add_learned_template(
                student_id=self.s1_id,
                embedding=var_emb,
                thumbnail=b"dummy_thumb",
                db_path=self.db_path,
                model_name="arcface",
                reason=f"Learning shot #{i+1}"
            )
            learned_ids.append(res["template_id"])
            self.assertIsNone(res["evicted_template_id"])

        conn = db.get_connection(self.db_path)
        try:
            count = conn.execute("SELECT COUNT(*) as c FROM face_embeddings WHERE student_id = ?;", (self.s1_id,)).fetchone()["c"]
            self.assertEqual(count, 10)
        finally:
            conn.close()

        # Adding 11th template must evict the oldest non-primary template (learned_ids[0])
        var_emb_11 = self.emb_s1 + np.random.randn(1, self.emb_dim).astype(np.float32) * 0.05
        var_emb_11 /= np.linalg.norm(var_emb_11)
        res_11 = db.add_learned_template(
            student_id=self.s1_id,
            embedding=var_emb_11,
            thumbnail=b"dummy_thumb",
            db_path=self.db_path,
            model_name="arcface",
            reason="11th template (triggers eviction)"
        )

        # Evicted ID must match the first learned template
        self.assertEqual(res_11["evicted_template_id"], learned_ids[0])

        conn = db.get_connection(self.db_path)
        try:
            # Total count remains strictly 10
            count = conn.execute("SELECT COUNT(*) as c FROM face_embeddings WHERE student_id = ?;", (self.s1_id,)).fetchone()["c"]
            self.assertEqual(count, 10)

            # Primary template is still intact
            primary = conn.execute("SELECT * FROM face_embeddings WHERE student_id = ? AND is_primary = 1;", (self.s1_id,)).fetchone()
            self.assertIsNotNone(primary)

            # Evicted template no longer exists
            evicted = conn.execute("SELECT * FROM face_embeddings WHERE id = ?;", (learned_ids[0],)).fetchone()
            self.assertIsNone(evicted)
        finally:
            conn.close()

    def test_04_rollback_learned_template(self):
        """Verify rollback_learned_template deletes learned row and protects primary row."""
        # Add a learned template
        res = db.add_learned_template(
            student_id=self.s2_id,
            embedding=self.emb_s2,
            db_path=self.db_path,
            model_name="arcface",
            reason="Template to be rolled back"
        )
        t_id = res["template_id"]

        # Rollback the learned template
        success = db.rollback_learned_template(t_id, db_path=self.db_path)
        self.assertTrue(success)

        conn = db.get_connection(self.db_path)
        try:
            # Learned template is gone
            row = conn.execute("SELECT * FROM face_embeddings WHERE id = ?;", (t_id,)).fetchone()
            self.assertIsNone(row)

            # Audit log records the rollback
            audit = conn.execute("SELECT * FROM audit_log WHERE action = 'ROLLBACK_LEARNED_TEMPLATE' AND target_id = ?;", (str(t_id),)).fetchone()
            self.assertIsNotNone(audit)

            # Attempting to rollback primary template raises ValueError
            primary_id = conn.execute("SELECT id FROM face_embeddings WHERE student_id = ? AND is_primary = 1;", (self.s2_id,)).fetchone()["id"]
            with self.assertRaises(ValueError):
                db.rollback_learned_template(primary_id, db_path=self.db_path)
        finally:
            conn.close()

    def test_05_review_queue_clustering_dbscan(self):
        """Verify pure NumPy Cosine Distance DBSCAN accurately clusters embeddings."""
        # Create 2 synthetic clusters + 1 outlier
        # Base vector A
        vec_a = np.random.randn(self.emb_dim).astype(np.float32)
        vec_a /= np.linalg.norm(vec_a)

        # Base vector B (far from A)
        vec_b = -vec_a + np.random.randn(self.emb_dim).astype(np.float32) * 0.1
        vec_b /= np.linalg.norm(vec_b)

        # Outlier C
        vec_c = np.random.randn(self.emb_dim).astype(np.float32)
        vec_c /= np.linalg.norm(vec_c)

        # Cluster A: 3 close vectors (distance < 0.05)
        a1 = vec_a
        a2 = vec_a + np.random.randn(self.emb_dim).astype(np.float32) * 0.01
        a2 /= np.linalg.norm(a2)
        a3 = vec_a + np.random.randn(self.emb_dim).astype(np.float32) * 0.01
        a3 /= np.linalg.norm(a3)

        # Cluster B: 2 close vectors
        b1 = vec_b
        b2 = vec_b + np.random.randn(self.emb_dim).astype(np.float32) * 0.01
        b2 /= np.linalg.norm(b2)

        test_matrix = np.stack([a1, a2, a3, b1, b2, vec_c], axis=0)

        # Run DBSCAN with eps=0.25 (dist <= 0.25), min_samples=2
        labels = dbscan_cosine(test_matrix, eps=0.25, min_samples=2)

        # [0, 1, 2] should belong to cluster 0
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[1], labels[2])
        self.assertGreaterEqual(labels[0], 0)

        # [3, 4] should belong to cluster 1
        self.assertEqual(labels[3], labels[4])
        self.assertGreaterEqual(labels[3], 0)
        self.assertNotEqual(labels[0], labels[3])

        # Outlier [5] should be noise (-1)
        self.assertEqual(labels[5], -1)

    def test_06_drift_monitor(self):
        """Verify drift monitor flags students with 3 consecutive sessions below confidence 0.45."""
        conn = db.get_connection(self.db_path)
        try:
            # Create 4 consecutive sessions
            for i in range(1, 5):
                conn.execute(
                    "INSERT INTO sessions (id, session_name, session_date) VALUES (?, ?, ?);",
                    (i, f"Session {i}", f"2026-10-{10+i:02d}")
                )

            # S1 has high confidence: 0.85, 0.82, 0.88, 0.84 -> Not flagged
            for i in range(1, 5):
                conn.execute(
                    "INSERT INTO attendance (session_id, roll_no, student_ref_id, confidence, status) VALUES (?, 'CS01', ?, 0.85, 'PRESENT');",
                    (i, self.s1_id)
                )

            # S2 has low confidence across 3 consecutive sessions: 0.42, 0.41, 0.43, 0.40 -> Flagged
            for i in range(1, 5):
                conn.execute(
                    "INSERT INTO attendance (session_id, roll_no, student_ref_id, confidence, status) VALUES (?, 'CS02', ?, 0.42, 'PRESENT');",
                    (i, self.s2_id)
                )
            conn.commit()
        finally:
            conn.close()

        # Run drift detector
        metrics = get_session_confidence_metrics(self.db_path)
        self.assertEqual(len(metrics), 4)

        flagged = detect_student_drift(self.db_path, window_size=3, threshold=0.45)
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["roll_no"], "CS02")
        self.assertAlmostEqual(flagged[0]["window_mean_confidence"], 0.42, places=2)

        # Generate full report
        rep = generate_drift_report(self.db_path)
        self.assertEqual(rep["total_sessions"], 4)
        self.assertEqual(rep["flagged_drift_students_count"], 1)


if __name__ == "__main__":
    unittest.main()
