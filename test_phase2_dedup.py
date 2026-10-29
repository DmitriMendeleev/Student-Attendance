"""
test_phase2_dedup.py
Comprehensive Phase 2 Test Suite:
1. Intra-photo strict 1-to-1 matching & duplicate conflict arbitration.
2. Inter-photo confidence max-pooling and review suppression.
3. Negative candidate evidence tracking from rejected_embeddings.
4. Enrollment integrity: cross-roll duplicate face check and median outlier rejection gate.
"""
import unittest
import os
import io
import shutil
import tempfile
import sqlite3
import numpy as np
import cv2

import db
import enroll
from recognize import RecognitionEngine
from models import get_models


class TestPhase2DeduplicationAndEnrollment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = get_models("config.yaml")
        cls.dim = 128

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_phase2.db")
        db.init_db(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def _make_unit_vector(self):
        v = np.random.randn(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def _make_vector_with_cosine(self, base_vec, target_cos):
        target_cos = np.clip(target_cos, -1.0, 1.0)
        rand_v = np.random.randn(self.dim).astype(np.float32)
        ortho = rand_v - np.dot(rand_v, base_vec) * base_vec
        ortho = ortho / np.linalg.norm(ortho)
        sin_part = np.sqrt(1.0 - target_cos**2)
        return (target_cos * base_vec + sin_part * ortho).astype(np.float32)

    # -------------------------------------------------------------------------
    # Scenario 1: Intra-Photo 1-to-1 Constraint & Duplicate Arbitration
    # -------------------------------------------------------------------------
    def test_intra_photo_duplicate_arbitration(self):
        """
        In a single photo, if two faces best-match the same student:
        - The higher similarity face wins candidate evaluation.
        - The conflicting candidate is routed to needs_review with reason='duplicate'.
        - Conflicting face is never auto-accepted.
        """
        # Enroll test student
        target_feat = self._make_unit_vector()
        templates = np.stack([target_feat] * 5, axis=0)
        ref_id = db.enroll_student("CS_INTRA", "Intra Test", templates, b"thumb", db_path=self.db_path)
        sess_id, _ = db.get_or_create_session("Intra Photo Session", "2026-10-29", db_path=self.db_path)

        rec = RecognitionEngine(db_path=self.db_path)

        # Face 1: similarity 0.88
        q1 = self._make_vector_with_cosine(target_feat, 0.88)
        res1 = rec.match_vectorized(q1)

        # Face 2: similarity 0.82
        q2 = self._make_vector_with_cosine(target_feat, 0.82)
        res2 = rec.match_vectorized(q2)

        candidates = [
            {"candidate_roll_no": res1["candidate_roll_no"], "student_ref_id": res1["student_ref_id"],
             "confidence": res1["confidence"], "margin": res1["margin"], "face_box": [10, 10, 50, 50], "face_idx": 0},
            {"candidate_roll_no": res2["candidate_roll_no"], "student_ref_id": res2["student_ref_id"],
             "confidence": res2["confidence"], "margin": res2["margin"], "face_box": [100, 100, 50, 50], "face_idx": 1},
        ]

        # Simulate intra-photo arbitration
        by_roll = {}
        for c in candidates:
            by_roll.setdefault(c["candidate_roll_no"], []).append(c)

        self.assertEqual(len(by_roll["CS_INTRA"]), 2)
        c_list = sorted(by_roll["CS_INTRA"], key=lambda x: x["confidence"], reverse=True)
        winner = c_list[0]
        loser = c_list[1]

        self.assertEqual(winner["confidence"], res1["confidence"])
        self.assertEqual(loser["confidence"], res2["confidence"])

        # Record loser as duplicate in needs_review
        rev_id, inserted = db.insert_needs_review(
            session_id=sess_id,
            source_photo_path="test_photo.jpg",
            face_box=loser["face_box"],
            candidate_roll_no=loser["candidate_roll_no"],
            candidate_student_ref_id=loser["student_ref_id"],
            confidence=loser["confidence"],
            margin=loser["margin"],
            reason="duplicate",
            db_path=self.db_path,
        )
        self.assertTrue(inserted)

        reviews = db.get_needs_review_records(session_id=sess_id, status="UNRESOLVED", db_path=self.db_path)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["reason"], "duplicate")
        self.assertEqual(reviews[0]["candidate_roll_no"], "CS_INTRA")

    # -------------------------------------------------------------------------
    # Scenario 2: Inter-Photo Aggregation, Max-Pooling & Suppression
    # -------------------------------------------------------------------------
    def test_inter_photo_max_pooling_and_suppression(self):
        """
        Across multiple photos in a session:
        - Photo 1 marks student PRESENT with conf=0.82.
        - Photo 2 detects same student with conf=0.91 -> upserts attendance with 0.91.
        - Photo 2 detects another face with low conf for same student -> review is suppressed.
        - Pre-existing review entries for this student are automatically suppressed/resolved.
        """
        target_feat = self._make_unit_vector()
        templates = np.stack([target_feat] * 5, axis=0)
        ref_id = db.enroll_student("CS_INTER", "Inter Test", templates, b"thumb", db_path=self.db_path)
        sess_id, _ = db.get_or_create_session("Inter Photo Session", "2026-10-29", db_path=self.db_path)

        # Pre-seed an ambiguous low-confidence review entry in Photo 1
        db.insert_needs_review(
            session_id=sess_id,
            source_photo_path="photo_1.jpg",
            face_box=(20, 20, 60, 60),
            candidate_roll_no="CS_INTER",
            candidate_student_ref_id=ref_id,
            confidence=0.72,
            margin=0.08,
            reason="low_confidence",
            db_path=self.db_path,
        )
        unres = db.get_needs_review_records(session_id=sess_id, status="UNRESOLVED", db_path=self.db_path)
        self.assertEqual(len(unres), 1)

        # Photo 1 then confirms student PRESENT with 0.84
        db.record_attendance_sticky(
            session_id=sess_id,
            roll_no="CS_INTER",
            student_ref_id=ref_id,
            confidence=0.84,
            status="PRESENT",
            db_path=self.db_path,
        )

        # Verify prior review was automatically resolved/suppressed
        unres_after = db.get_needs_review_records(session_id=sess_id, status="UNRESOLVED", db_path=self.db_path)
        self.assertEqual(len(unres_after), 0)

        # Photo 2: same student detected with higher confidence 0.92
        db.record_attendance_sticky(
            session_id=sess_id,
            roll_no="CS_INTER",
            student_ref_id=ref_id,
            confidence=0.92,
            status="PRESENT",
            db_path=self.db_path,
        )

        # Check attendance table has MAX confidence = 0.92
        conn = db.get_connection(self.db_path)
        att = conn.execute("SELECT confidence FROM attendance WHERE session_id=? AND roll_no=?;", (sess_id, "CS_INTER")).fetchone()
        conn.close()
        self.assertAlmostEqual(att["confidence"], 0.92, places=3)

        # Photo 2: attempt to insert a new review for CS_INTER should be suppressed
        rev_id, inserted = db.insert_needs_review(
            session_id=sess_id,
            source_photo_path="photo_2.jpg",
            face_box=(50, 50, 60, 60),
            candidate_roll_no="CS_INTER",
            candidate_student_ref_id=ref_id,
            confidence=0.70,
            margin=0.05,
            reason="low_confidence",
            db_path=self.db_path,
        )
        self.assertFalse(inserted)
        self.assertIsNone(rev_id)

    # -------------------------------------------------------------------------
    # Scenario 3: Negative Candidate Evidence (rejected_embeddings)
    # -------------------------------------------------------------------------
    def test_negative_candidate_evidence_tracking(self):
        """
        When a face is rejected by a reviewer:
        - Its embedding is stored in rejected_embeddings.
        - Future queries matching the rejected face trigger negative_match.
        - Auto-accept is blocked and query is flagged for review.
        """
        sess_id, _ = db.get_or_create_session("Neg Evidence Session", "2026-10-29", db_path=self.db_path)
        impostor_feat = self._make_unit_vector()

        # Seed review entry and resolve it as REJECT_FACE
        rev_id, _ = db.insert_needs_review(
            session_id=sess_id,
            source_photo_path="visitor.jpg",
            face_box=(10, 10, 80, 80),
            candidate_roll_no=None,
            confidence=0.0,
            margin=0.0,
            reason="unknown",
            db_path=self.db_path,
        )

        db.resolve_needs_review_rejected(
            review_id=rev_id,
            session_id=sess_id,
            reason="Visitor not in cohort",
            performed_by="admin",
            embedding=impostor_feat,
            db_path=self.db_path,
        )

        # Verify entry in rejected_embeddings
        rejs = db.get_all_rejected_embeddings(self.db_path)
        self.assertEqual(len(rejs), 1)
        self.assertAlmostEqual(float(np.dot(rejs[0]["embedding"], impostor_feat)), 1.0, places=4)

        # Enroll a student
        student_feat = self._make_unit_vector()
        templates = np.stack([student_feat] * 5, axis=0)
        db.enroll_student("CS_LEGIT", "Legit Student", templates, b"thumb", db_path=self.db_path)

        rec = RecognitionEngine(db_path=self.db_path)
        rec.reload_gallery()

        # Query that is identical/very close to the rejected face
        query_near_impostor = self._make_vector_with_cosine(impostor_feat, 0.95)
        res = rec.match_vectorized(query_near_impostor)

        self.assertTrue(res["negative_match"])
        self.assertFalse(res["match"])
        self.assertGreater(res["max_rejected_score"], 0.90)

    # -------------------------------------------------------------------------
    # Scenario 4: Cross-Roll Duplicate Face Rejection & Median Outlier Gate
    # -------------------------------------------------------------------------
    def test_cross_roll_duplicate_face_blocking(self):
        """
        Enrolling Student B with face templates that match Student A (above 0.5096)
        is blocked with status FAILED_DUPLICATE_FACE.
        """
        person_feat = self._make_unit_vector()
        templates_a = np.stack([person_feat] * 5, axis=0)
        db.enroll_student("CS_ORIGINAL", "Original Person", templates_a, b"thumb", db_path=self.db_path)

        # Try to enroll CS_IMPOSTOR with the same face
        # Create 5 synthetic dummy image chips to pass image count check
        dummy_chip = np.zeros((112, 112, 3), dtype=np.uint8)
        dummy_images = [dummy_chip] * 5

        # Mock process_capture_image to return person_feat
        orig_process = enroll.process_capture_image
        enroll.process_capture_image = lambda img, m, idx, **kw: {
            "score": 0.99,
            "aligned_chip": img,
            "embedding": person_feat,
        }

        try:
            res = enroll.enroll_student_from_captures(
                roll_no="CS_IMPOSTOR",
                name="Duplicate Enrollee",
                images=dummy_images,
                models=self.models,
                db_path=self.db_path,
                verbose=False,
            )
            self.assertEqual(res["status"], "FAILED_DUPLICATE_FACE")
            self.assertIn("Cross-roll duplicate", res["reason"])
            self.assertEqual(res["duplicate_with_roll_no"], "CS_ORIGINAL")
        finally:
            enroll.process_capture_image = orig_process

    def test_median_based_outlier_rejection_gate(self):
        """
        Captures where median pairwise similarity < noise floor (0.5096) are rejected as outliers.
        """
        base_feat = self._make_unit_vector()
        # 4 consistent captures (cos ~ 0.85)
        c1 = self._make_vector_with_cosine(base_feat, 0.88)
        c2 = self._make_vector_with_cosine(base_feat, 0.86)
        c3 = self._make_vector_with_cosine(base_feat, 0.84)
        c4 = self._make_vector_with_cosine(base_feat, 0.85)
        # 1 outlier capture (cos = 0.30, well below 0.5096 noise floor)
        c5_outlier = self._make_vector_with_cosine(base_feat, 0.30)

        feats = [c1, c2, c3, c4, c5_outlier]
        matrix, med_scores = enroll.compute_pairwise_similarities(feats)

        # c5's median similarity against c1..c4 should be ~0.26 (< 0.5096)
        self.assertLess(med_scores[4], 0.5096)
        # c1..c4 median similarities should be > 0.70
        for i in range(4):
            self.assertGreater(med_scores[i], 0.70)

        dummy_chip = np.zeros((112, 112, 3), dtype=np.uint8)
        dummy_images = [dummy_chip] * 5

        orig_process = enroll.process_capture_image
        feat_iter = iter(feats)
        enroll.process_capture_image = lambda img, m, idx, **kw: {
            "score": 0.99,
            "aligned_chip": img,
            "embedding": next(feat_iter),
        }

        try:
            res = enroll.enroll_student_from_captures(
                roll_no="CS_OUTLIER_TEST",
                name="Outlier Enrollee",
                images=dummy_images,
                models=self.models,
                db_path=self.db_path,
                verbose=False,
            )
            self.assertEqual(res["status"], "FAILED_OUTLIER")
            self.assertEqual(res["dropped_captures"], [5])
        finally:
            enroll.process_capture_image = orig_process


if __name__ == "__main__":
    unittest.main()
