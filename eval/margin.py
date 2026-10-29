"""
eval/margin.py
Student-level margin computation and validation.

Per specification:
Margin evaluates strictly per STUDENT:
  highest similarity for Student A minus highest similarity for Student B
rather than per individual template.
"""
from typing import Dict, List, Tuple, Optional
import numpy as np


def compute_student_margin(
    query_feat: np.ndarray,
    gallery_by_student: Dict[str, np.ndarray],
) -> Dict[str, any]:
    """
    Computes best matching student and student-level margin.

    Args:
        query_feat: 1D normalized float32 array (D,)
        gallery_by_student: Dict mapping student identifier (roll_no / ID)
                            to a 2D float32 array of shape (M, D), where M >= 1
                            is the number of enrollment templates for that student.

    Returns:
        Dict containing:
            best_student: student identifier of top match (or None if gallery empty)
            best_score: max similarity to best student
            winning_template_idx: template index within best student's gallery
            runner_up_student: student identifier of second best student
            runner_up_score: max similarity to second best student
            margin: best_score - runner_up_score (or best_score if only 1 student)
            student_scores: dict mapping student -> max similarity
    """
    if not gallery_by_student:
        return {
            "best_student": None,
            "best_score": 0.0,
            "winning_template_idx": -1,
            "runner_up_student": None,
            "runner_up_score": 0.0,
            "margin": 0.0,
            "student_scores": {},
        }

    q = np.asarray(query_feat, dtype=np.float32).flatten()
    q_norm = np.linalg.norm(q)
    if q_norm > 1e-6:
        q = q / q_norm

    student_scores = {}
    winning_templates = {}

    for student_id, templates in gallery_by_student.items():
        tmps = np.asarray(templates, dtype=np.float32)
        if tmps.ndim == 1:
            tmps = tmps.reshape(1, -1)
        # Normalize templates row-wise if not already unit vectors
        norms = np.linalg.norm(tmps, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1.0
        tmps_norm = tmps / norms

        sims = tmps_norm @ q  # shape (M,)
        best_t_idx = int(np.argmax(sims))
        best_t_score = float(sims[best_t_idx])

        student_scores[student_id] = best_t_score
        winning_templates[student_id] = best_t_idx

    # Sort students descending by their max score
    sorted_students = sorted(student_scores.items(), key=lambda x: x[1], reverse=True)

    best_student, best_score = sorted_students[0]
    best_t_idx = winning_templates[best_student]

    if len(sorted_students) >= 2:
        runner_up_student, runner_up_score = sorted_students[1]
        margin = float(best_score - runner_up_score)
    else:
        runner_up_student = None
        runner_up_score = 0.0
        margin = float(best_score)

    return {
        "best_student": best_student,
        "best_score": best_score,
        "winning_template_idx": best_t_idx,
        "runner_up_student": runner_up_student,
        "runner_up_score": runner_up_score,
        "margin": margin,
        "student_scores": student_scores,
    }
