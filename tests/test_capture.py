"""
test_phase4_capture.py
Phase 4 Automated Verification Suite: Capture Quality & Tiled Detection.

Evidence Contract:
  1. Tiled coordinate translation accuracy:
     - Tile coordinate offsets map precisely back to global frame coordinates
       for bounding box (x, y) and all 5 facial landmark pairs. Width, height,
       and detection score remain uncorrupted.
  2. NMS boundary deduplication:
     - Non-Maximum Suppression merges overlapping tile detections across tile
       boundaries, retaining the detection with the highest confidence score.
  3. Multi-frame temporal session pooling:
     - Attendance across multiple session frames is recorded once with MAX(confidence)
       and the timestamp of the strongest frame.
  4. Single-pass fallback on small images:
     - Image resolutions smaller than tile dimensions bypass sliding-window
       generation and invoke single-pass YuNet directly.
"""

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock
import numpy as np

import db
from models import get_models
from detect import (
    translate_face_coordinates,
    apply_nms_detections,
    compute_tile_starts,
    detect_faces_tiled,
    load_capture_config,
)


class TestPhase4Capture(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.test_dir, "test_capture.db")
        db.init_db(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_tiled_coordinate_translation_accuracy(self):
        """
        1. Assert tile coordinate offsets map precisely back to global coordinates.
        Checks bbox (x, y) and all 5 landmark pairs, while verifying that
        bbox w, h, and detection score are unchanged.
        """
        # Synthetic YuNet face format:
        # [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rc, y_rc, x_lc, y_lc, score]
        face_tile = np.array([
            120.0, 80.0, 64.0, 72.0,     # bbox
            138.0, 102.0,                 # right eye
            166.0, 104.0,                 # left eye
            152.0, 122.0,                 # nose tip
            140.0, 140.0,                 # right mouth corner
            164.0, 142.0,                 # left mouth corner
            0.945                         # confidence score
        ], dtype=np.float32)

        x_off, y_off = 1024, 800

        # Test 1D translation
        face_global = translate_face_coordinates(face_tile, x_off, y_off)

        # Bounding box coordinates
        self.assertAlmostEqual(face_global[0], 120.0 + x_off)
        self.assertAlmostEqual(face_global[1], 80.0 + y_off)
        self.assertAlmostEqual(face_global[2], 64.0)   # Width unchanged
        self.assertAlmostEqual(face_global[3], 72.0)   # Height unchanged

        # Facial landmarks (all 5 pairs must be shifted by exact offsets)
        self.assertAlmostEqual(face_global[4], 138.0 + x_off)
        self.assertAlmostEqual(face_global[5], 102.0 + y_off)
        self.assertAlmostEqual(face_global[6], 166.0 + x_off)
        self.assertAlmostEqual(face_global[7], 104.0 + y_off)
        self.assertAlmostEqual(face_global[8], 152.0 + x_off)
        self.assertAlmostEqual(face_global[9], 122.0 + y_off)
        self.assertAlmostEqual(face_global[10], 140.0 + x_off)
        self.assertAlmostEqual(face_global[11], 140.0 + y_off)
        self.assertAlmostEqual(face_global[12], 164.0 + x_off)
        self.assertAlmostEqual(face_global[13], 142.0 + y_off)

        # Confidence score unchanged
        self.assertAlmostEqual(face_global[14], 0.945)

        # Test 2D batch array translation
        batch_tile = np.stack([face_tile, face_tile], axis=0)
        batch_global = translate_face_coordinates(batch_tile, x_off, y_off)
        self.assertEqual(batch_global.shape, (2, 15))
        self.assertAlmostEqual(batch_global[1, 0], 120.0 + x_off)
        self.assertAlmostEqual(batch_global[1, 1], 80.0 + y_off)
        self.assertAlmostEqual(batch_global[1, 2], 64.0)
        self.assertAlmostEqual(batch_global[1, 14], 0.945)

    def test_nms_boundary_deduplication(self):
        """
        2. Assert overlapping tile detections merge into one detection via NMS,
        preserving the highest confidence score.
        """
        # Detection 1 from Tile A: bbox [800, 600, 100, 100], score 0.88
        det1 = np.zeros(15, dtype=np.float32)
        det1[:4] = [800.0, 600.0, 100.0, 100.0]
        det1[14] = 0.88

        # Detection 2 from Tile B (same face detected with slight offset): bbox [804, 602, 98, 99], score 0.95
        det2 = np.zeros(15, dtype=np.float32)
        det2[:4] = [804.0, 602.0, 98.0, 99.0]
        det2[14] = 0.95

        # Detection 3 from Tile B (distinct person elsewhere): bbox [1500, 600, 90, 90], score 0.91
        det3 = np.zeros(15, dtype=np.float32)
        det3[:4] = [1500.0, 600.0, 90.0, 90.0]
        det3[14] = 0.91

        raw_detections = np.array([det1, det2, det3], dtype=np.float32)

        # Apply NMS with IoU threshold 0.45
        merged = apply_nms_detections(raw_detections, iou_threshold=0.45)

        # Detections 1 and 2 overlap heavily (IoU > 0.85) and must be deduplicated into 1
        # Detection 3 does not overlap and must be kept
        self.assertEqual(len(merged), 2)

        # The winning detection from the overlapping pair must have score ~0.95
        scores = [float(f[14]) for f in merged]
        self.assertTrue(any(abs(s - 0.95) < 1e-4 for s in scores))
        self.assertTrue(any(abs(s - 0.91) < 1e-4 for s in scores))
        self.assertFalse(any(abs(s - 0.88) < 1e-4 for s in scores))

    def test_multi_frame_session_pooling(self):
        """
        3. Assert multi-frame temporal session pooling records attendance once
        with MAX(confidence) and the timestamp of the strongest frame.
        """
        sess_id = db.create_session("Multi-Frame Pooling Session", "2026-10-29", db_path=self.db_path)
        feat = np.random.randn(128).astype(np.float32)
        feat /= np.linalg.norm(feat)
        templates = np.stack([feat] * 5, axis=0)
        ref_id = db.enroll_student("CS_POOL", "Temporal Test", templates, b"thumb", db_path=self.db_path)

        t1 = "2026-10-29 09:00:00"
        t2 = "2026-10-29 09:05:00"
        t3 = "2026-10-29 09:10:00"

        # Frame 1: confidence 0.82 at t1
        db.record_attendance_sticky(
            session_id=sess_id,
            roll_no="CS_POOL",
            student_ref_id=ref_id,
            confidence=0.82,
            status="PRESENT",
            timestamp=t1,
            db_path=self.db_path
        )

        conn = db.get_connection(self.db_path)
        att = conn.execute("SELECT confidence, timestamp FROM attendance WHERE session_id = ? AND student_ref_id = ?", (sess_id, ref_id)).fetchone()
        self.assertAlmostEqual(att["confidence"], 0.82)
        self.assertEqual(att["timestamp"], t1)
        conn.close()

        # Frame 2: stronger detection with confidence 0.94 at t2
        db.record_attendance_sticky(
            session_id=sess_id,
            roll_no="CS_POOL",
            student_ref_id=ref_id,
            confidence=0.94,
            status="PRESENT",
            timestamp=t2,
            db_path=self.db_path
        )

        conn = db.get_connection(self.db_path)
        att = conn.execute("SELECT confidence, timestamp FROM attendance WHERE session_id = ? AND student_ref_id = ?", (sess_id, ref_id)).fetchone()
        # Confidence must be max-pooled to 0.94, and timestamp updated to t2
        self.assertAlmostEqual(att["confidence"], 0.94)
        self.assertEqual(att["timestamp"], t2)
        conn.close()

        # Frame 3: weaker detection with confidence 0.77 at t3
        db.record_attendance_sticky(
            session_id=sess_id,
            roll_no="CS_POOL",
            student_ref_id=ref_id,
            confidence=0.77,
            status="PRESENT",
            timestamp=t3,
            db_path=self.db_path
        )

        conn = db.get_connection(self.db_path)
        rows = conn.execute("SELECT confidence, timestamp FROM attendance WHERE session_id = ? AND student_ref_id = ?", (sess_id, ref_id)).fetchall()
        # Exactly one attendance record must exist for this student in this session
        self.assertEqual(len(rows), 1)
        # Confidence must remain 0.94 and timestamp must remain t2 (the strongest frame)
        self.assertAlmostEqual(rows[0]["confidence"], 0.94)
        self.assertEqual(rows[0]["timestamp"], t2)
        conn.close()

    def test_single_pass_fallback_on_small_images(self):
        """
        4. Assert single-pass fallback: When image dimensions <= tile dimensions,
        tiled sliding-window is bypassed and single-pass YuNet is invoked directly.
        """
        mock_models = MagicMock()
        dummy_face = np.zeros((1, 15), dtype=np.float32)
        mock_models.detect_faces_single.return_value = dummy_face

        # Small image 640x480 < tile_size (1024x1024)
        small_image = np.zeros((480, 640, 3), dtype=np.uint8)

        faces = detect_faces_tiled(
            image=small_image,
            models=mock_models,
            tile_width=1024,
            tile_height=1024,
            tiling_enabled=True
        )

        # Assert single-pass detector was called exactly once on the whole image
        mock_models.detect_faces_single.assert_called_once_with(small_image)
        self.assertEqual(len(faces), 1)

        # Test fallback when tiling_enabled is explicitly False
        mock_models.reset_mock()
        large_image = np.zeros((2000, 3000, 3), dtype=np.uint8)
        faces_disabled = detect_faces_tiled(
            image=large_image,
            models=mock_models,
            tile_width=1024,
            tile_height=1024,
            tiling_enabled=False
        )
        mock_models.detect_faces_single.assert_called_once_with(large_image)


if __name__ == "__main__":
    unittest.main()
