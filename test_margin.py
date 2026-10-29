"""
test_margin.py
Dedicated test suite verifying that margin calculation evaluates strictly per STUDENT
(highest similarity for Student A minus highest similarity for Student B),
rather than per individual template.
"""
import unittest
import numpy as np
from eval.margin import compute_student_margin
from recognize import RecognitionEngine


class TestStudentMargin(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        # Create synthetic unit feature dimension 128
        self.dim = 128

    def _make_unit_vector(self):
        v = np.random.randn(self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def _make_vector_with_cosine(self, base_vec, target_cos):
        """Constructs a unit vector with exact target cosine similarity to base_vec."""
        # Find orthogonal component
        rand_v = np.random.randn(self.dim).astype(np.float32)
        ortho = rand_v - np.dot(rand_v, base_vec) * base_vec
        ortho = ortho / np.linalg.norm(ortho)
        
        # Linear combination: target_cos * base + sqrt(1 - target_cos^2) * ortho
        target_cos = np.clip(target_cos, -1.0, 1.0)
        sin_part = np.sqrt(1.0 - target_cos**2)
        v = target_cos * base_vec + sin_part * ortho
        return v.astype(np.float32)

    def test_multi_template_per_student_margin(self):
        """
        Verify that if Student A has templates with similarities 0.90 and 0.85,
        and Student B has template with similarity 0.70,
        the margin is 0.90 - 0.70 = 0.20 (NOT 0.90 - 0.85 = 0.05).
        """
        query = self._make_unit_vector()

        # Student A: Template 1 has cos=0.90, Template 2 has cos=0.85
        tA1 = self._make_vector_with_cosine(query, 0.90)
        tA2 = self._make_vector_with_cosine(query, 0.85)

        # Student B: Template 1 has cos=0.70, Template 2 has cos=0.60
        tB1 = self._make_vector_with_cosine(query, 0.70)
        tB2 = self._make_vector_with_cosine(query, 0.60)

        # Student C: Template 1 has cos=0.40
        tC1 = self._make_vector_with_cosine(query, 0.40)

        gallery = {
            "Student_A": np.stack([tA1, tA2], axis=0),
            "Student_B": np.stack([tB1, tB2], axis=0),
            "Student_C": np.stack([tC1], axis=0),
        }

        result = compute_student_margin(query, gallery)

        self.assertEqual(result["best_student"], "Student_A")
        self.assertAlmostEqual(result["best_score"], 0.90, places=4)
        self.assertEqual(result["runner_up_student"], "Student_B")
        self.assertAlmostEqual(result["runner_up_score"], 0.70, places=4)

        # CRITICAL ASSERTION: Margin must be 0.90 - 0.70 = 0.20, NOT 0.90 - 0.85 = 0.05
        expected_margin = 0.90 - 0.70
        self.assertAlmostEqual(result["margin"], expected_margin, places=4)
        self.assertNotAlmostEqual(result["margin"], 0.90 - 0.85, places=2)

    def test_recognize_py_conformance_with_student_margin(self):
        """
        Verify that recognize.Recognizer.match_query produces the exact same student-level
        margin behavior under identical gallery structures.
        """
        query = self._make_unit_vector()

        # Build gallery: Student 1 has templates at 0.88 and 0.82
        s1_t1 = self._make_vector_with_cosine(query, 0.88)
        s1_t2 = self._make_vector_with_cosine(query, 0.82)
        # Pad with 3 dummy templates
        dummy = np.zeros(self.dim, dtype=np.float32)
        s1_templates = np.stack([s1_t1, s1_t2, dummy, dummy, dummy], axis=0)

        # Student 2 has template at 0.65
        s2_t1 = self._make_vector_with_cosine(query, 0.65)
        s2_templates = np.stack([s2_t1, dummy, dummy, dummy, dummy], axis=0)

        import tempfile
        import os
        import db

        temp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        temp_db_path = temp_db.name
        temp_db.close()
        db.init_db(temp_db_path)

        try:
            rec = RecognitionEngine(db_path=temp_db_path)
            rec.threshold = 0.80
            rec.margin_threshold = 0.10
            rec.gallery_tensor = np.stack([s1_templates, s2_templates], axis=0)
            rec.num_students = 2
            rec.roll_numbers = ["ROLL_1", "ROLL_2"]
            rec.names = ["Alice", "Bob"]
            rec.student_ref_ids = [1, 2]

            match_res = rec.match_vectorized(query)

            self.assertTrue(match_res["match"])
            self.assertEqual(match_res["roll_no"], "ROLL_1")
            self.assertAlmostEqual(match_res["confidence"], 0.88, places=4)
            self.assertEqual(match_res["second_best_roll_no"], "ROLL_2")
            self.assertAlmostEqual(match_res["second_best_score"], 0.65, places=4)

            # Expected student margin: 0.88 - 0.65 = 0.23 (NOT 0.88 - 0.82 = 0.06)
            self.assertAlmostEqual(match_res["margin"], 0.88 - 0.65, places=4)
            self.assertGreater(match_res["margin"], 0.20)
        finally:
            if os.path.exists(temp_db_path):
                os.remove(temp_db_path)

    def test_single_student_gallery(self):
        """Single student gallery returns the student's score as the margin without error."""
        query = self._make_unit_vector()
        t1 = self._make_vector_with_cosine(query, 0.85)
        gallery = {"Solo_Student": np.stack([t1], axis=0)}

        result = compute_student_margin(query, gallery)
        self.assertEqual(result["best_student"], "Solo_Student")
        self.assertAlmostEqual(result["best_score"], 0.85, places=4)
        self.assertIsNone(result["runner_up_student"])
        self.assertAlmostEqual(result["margin"], 0.85, places=4)


if __name__ == "__main__":
    unittest.main()
