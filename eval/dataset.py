"""
eval/dataset.py
Evaluation Dataset Loader with Session-Strict Splits.

Enforces:
1. Strict session-level train/test splits (sessions are never mixed across splits).
2. Ground truth discipline (Constraint 5): ONLY human-verified labels from
   audit_log (ASSIGN_ROLL_NO as genuine, REJECT_FACE as impostor) are used.
   Auto-accepted results are NEVER used for training, calibration, or evaluation.
3. Single-person crop alignment and 128-d normalized SFace feature extraction.
"""
import os
import sqlite3
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import cv2

from models import get_models
from intake import load_and_preprocess_image


class EvaluationQuery:
    def __init__(
        self,
        query_id: int,
        session_id: int,
        label_type: str,  # 'GENUINE' or 'IMPOSTOR'
        ground_truth_roll_no: Optional[str],
        embedding: np.ndarray,
        source_photo_path: str,
        face_box: Tuple[int, int, int, int],
        confidence: float,
        margin: float,
    ):
        self.query_id = query_id
        self.session_id = session_id
        self.label_type = label_type
        self.ground_truth_roll_no = ground_truth_roll_no
        self.embedding = embedding
        self.source_photo_path = source_photo_path
        self.face_box = face_box
        self.confidence = confidence
        self.margin = margin

    @property
    def is_genuine(self) -> bool:
        return self.label_type == "GENUINE"


def load_human_verified_queries(
    db_path: str = "attendance.db",
    config_path: str = "config.yaml",
) -> List[EvaluationQuery]:
    """
    Extracts all human-verified evaluation queries from attendance.db and audit_log.
    """
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database {db_path} does not exist.")

    models = get_models(config_path)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Query audit_log joined with needs_review
    cur.execute("""
        SELECT 
            al.id as audit_id,
            al.session_id,
            al.action,
            al.target_id,
            al.new_value,
            nr.id as review_id,
            nr.source_photo_path,
            nr.face_x,
            nr.face_y,
            nr.face_w,
            nr.face_h,
            nr.confidence,
            nr.margin,
            nr.resolved_roll_no
        FROM audit_log al
        JOIN needs_review nr ON (
            al.target_type = 'NEEDS_REVIEW' AND 
            (al.target_id = CAST(nr.id AS TEXT) OR al.target_id = printf("'%d'", nr.id))
        )
        WHERE al.action IN ('ASSIGN_ROLL_NO', 'REJECT_FACE')
        ORDER BY al.id;
    """)
    rows = cur.fetchall()
    conn.close()

    queries = []

    for r in rows:
        action = r["action"]
        photo_path = r["source_photo_path"]
        x, y, w, h = r["face_x"], r["face_y"], r["face_w"], r["face_h"]

        # If path is relative and not found, try searching in data/
        if not os.path.exists(photo_path):
            alt_path = os.path.join(os.path.dirname(os.path.abspath(db_path)), photo_path)
            if os.path.exists(alt_path):
                photo_path = alt_path
            else:
                # Missing image on disk, cannot extract crop
                continue

        # Load image and align crop
        try:
            im, _, temp_cleanup, _ = load_and_preprocess_image(photo_path)
        except Exception:
            im, temp_cleanup = None, None

        if im is None:
            if temp_cleanup and os.path.exists(temp_cleanup):
                os.remove(temp_cleanup)
            continue

        # Create face bbox array [x, y, w, h]
        face_box = np.array([x, y, w, h], dtype=np.int32)

        # Detect face landmarks in the vicinity of this box or align with box
        try:
            # Detect faces in the crop region to get high-accuracy landmarks
            pad = 20
            H, W = im.shape[:2]
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
            sub_crop = im[y1:y2, x1:x2]

            sub_faces = models.detect_faces(sub_crop)
            if len(sub_faces) > 0:
                # Offset landmark coordinates back to full image
                best_sub = max(sub_faces, key=lambda f: f[2] * f[3])
                full_face = best_sub.copy()
                full_face[0] += x1
                full_face[1] += y1
                for k in range(4, 14, 2):
                    full_face[k] += x1
                    full_face[k + 1] += y1
                chip = models.align_face(im, full_face)
            else:
                # Fallback to direct resize of crop
                crop_raw = im[y:y + h, x:x + w]
                if crop_raw.size == 0:
                    chip = None
                else:
                    chip = cv2.resize(crop_raw, (112, 112))
        except Exception:
            chip = None

        if temp_cleanup and os.path.exists(temp_cleanup):
            os.remove(temp_cleanup)

        if chip is None:
            continue

        feat = models.recognizer.feature(chip).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 1e-6:
            feat = feat / norm
        else:
            continue

        if action == "ASSIGN_ROLL_NO":
            label_type = "GENUINE"
            gt_roll = r["resolved_roll_no"]
        else:
            label_type = "IMPOSTOR"
            gt_roll = None

        queries.append(
            EvaluationQuery(
                query_id=r["review_id"],
                session_id=r["session_id"],
                label_type=label_type,
                ground_truth_roll_no=gt_roll,
                embedding=feat,
                source_photo_path=photo_path,
                face_box=(x, y, w, h),
                confidence=float(r["confidence"] or 0.0),
                margin=float(r["margin"] or 0.0),
            )
        )

    return queries


def split_queries_by_session(
    queries: List[EvaluationQuery],
    train_ratio: float = 0.5,
) -> Tuple[List[EvaluationQuery], List[EvaluationQuery]]:
    """
    Splits queries strictly by session ID.
    Queries from the same session never appear in both train and test.
    """
    sessions = sorted(list(set(q.session_id for q in queries)))
    if len(sessions) < 2:
        # Cannot split across sessions if < 2 sessions
        return queries, []

    n_train = max(1, int(round(len(sessions) * train_ratio)))
    train_sessions = set(sessions[:n_train])
    test_sessions = set(sessions[n_train:])

    train_queries = [q for q in queries if q.session_id in train_sessions]
    test_queries = [q for q in queries if q.session_id in test_sessions]

    return train_queries, test_queries
