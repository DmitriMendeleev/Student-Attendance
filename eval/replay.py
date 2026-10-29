"""
eval/replay.py
Session Replay and Backtesting Tool.

Replays historical sessions stored in attendance.db under:
1. Baseline configuration (e.g. threshold=0.81, margin=0.15)
2. New/candidate configuration (e.g. threshold=0.80, margin=0.10)

Reports side-by-side metrics:
- Auto-Accept count
- Needs-Review count
- Review workload reduction
- Verification against human decisions (False Accepts vs Safe Deferrals)
"""
import os
import sys
import argparse
import sqlite3
from typing import Dict, List, Any, Tuple
import numpy as np
import cv2

import db
from models import get_models
from intake import load_and_preprocess_image
from eval.margin import compute_student_margin
from eval.calibrate import build_enrolled_gallery


def replay_session(
    session_id: int,
    gallery: Dict[str, np.ndarray],
    models,
    db_path: str = "attendance.db",
    threshold_old: float = 0.81,
    margin_old: float = 0.15,
    threshold_new: float = 0.80,
    margin_new: float = 0.10,
) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT id, session_name, session_date FROM sessions WHERE id = ?;", (session_id,))
    sess_row = cur.fetchone()
    if not sess_row:
        conn.close()
        return None

    # Load all recorded face bounding boxes from needs_review
    cur.execute("""
        SELECT id, source_photo_path, face_x, face_y, face_w, face_h,
               candidate_roll_no, status, resolved_roll_no
        FROM needs_review
        WHERE session_id = ?
        ORDER BY id;
    """, (session_id,))
    review_rows = cur.fetchall()

    # Load human decisions from audit_log
    cur.execute("""
        SELECT target_id, action, new_value
        FROM audit_log
        WHERE session_id = ? AND action IN ('ASSIGN_ROLL_NO', 'REJECT_FACE');
    """, (session_id,))
    audit_rows = cur.fetchall()
    conn.close()

    human_decisions = {}
    for ar in audit_rows:
        tid = ar["target_id"].replace("'", "").strip()
        human_decisions[tid] = ar["action"]

    # Cache preprocessed images to avoid repeated disk reads
    image_cache = {}

    old_auto = 0
    old_review = 0
    new_auto = 0
    new_review = 0

    false_accept_old = 0
    false_accept_new = 0
    true_accept_old = 0
    true_accept_new = 0

    faces_evaluated = 0

    for r in review_rows:
        rid = str(r["id"])
        photo_path = r["source_photo_path"]
        x, y, w, h = r["face_x"], r["face_y"], r["face_w"], r["face_h"]

        if not os.path.exists(photo_path):
            alt = os.path.join(os.path.dirname(os.path.abspath(db_path)), photo_path)
            if os.path.exists(alt):
                photo_path = alt
            else:
                continue

        if photo_path not in image_cache:
            try:
                im, _, temp_cleanup, _ = load_and_preprocess_image(photo_path)
                if temp_cleanup and os.path.exists(temp_cleanup):
                    os.remove(temp_cleanup)
                image_cache[photo_path] = im
            except Exception:
                image_cache[photo_path] = None

        im = image_cache[photo_path]
        if im is None:
            continue

        # Extract face chip
        pad = 20
        H, W = im.shape[:2]
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(W, x + w + pad), min(H, y + h + pad)
        sub_crop = im[y1:y2, x1:x2]

        try:
            sub_faces = models.detect_faces(sub_crop)
            if len(sub_faces) > 0:
                best_sub = max(sub_faces, key=lambda f: f[2] * f[3])
                full_face = best_sub.copy()
                full_face[0] += x1
                full_face[1] += y1
                for k in range(4, 14, 2):
                    full_face[k] += x1
                    full_face[k + 1] += y1
                chip = models.align_face(im, full_face)
            else:
                crop_raw = im[y:y + h, x:x + w]
                chip = cv2.resize(crop_raw, (112, 112)) if crop_raw.size > 0 else None
        except Exception:
            chip = None

        if chip is None:
            continue

        feat = models.recognizer.feature(chip).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 1e-6:
            feat = feat / norm
        else:
            continue

        faces_evaluated += 1

        # Match with student margin
        res = compute_student_margin(feat, gallery)
        best_student = res["best_student"]
        score = res["best_score"]
        margin = res["margin"]

        match_old = (score >= threshold_old) and (margin >= margin_old)
        match_new = (score >= threshold_new) and (margin >= margin_new)

        if match_old:
            old_auto += 1
        else:
            old_review += 1

        if match_new:
            new_auto += 1
        else:
            new_review += 1

        # Check safety against human ground truth
        h_action = human_decisions.get(rid)
        if h_action == "REJECT_FACE":
            # Impostor: MUST NOT be auto-accepted
            if match_old:
                false_accept_old += 1
            if match_new:
                false_accept_new += 1
        elif h_action == "ASSIGN_ROLL_NO":
            gt_roll = r["resolved_roll_no"]
            if match_old and best_student == gt_roll:
                true_accept_old += 1
            if match_new and best_student == gt_roll:
                true_accept_new += 1

    return {
        "session_id": session_id,
        "session_name": sess_row["session_name"],
        "session_date": sess_row["session_date"],
        "faces_evaluated": faces_evaluated,
        "old_config": {
            "threshold": threshold_old,
            "margin": margin_old,
            "auto_accepted": old_auto,
            "needs_review": old_review,
            "false_accepts": false_accept_old,
            "true_accepts": true_accept_old,
        },
        "new_config": {
            "threshold": threshold_new,
            "margin": margin_new,
            "auto_accepted": new_auto,
            "needs_review": new_review,
            "false_accepts": false_accept_new,
            "true_accepts": true_accept_new,
        },
        "review_reduction": old_review - new_review,
    }


def replay_all_sessions(
    db_path: str = "attendance.db",
    config_path: str = "config.yaml",
    threshold_old: float = 0.81,
    margin_old: float = 0.15,
    threshold_new: float = 0.80,
    margin_new: float = 0.10,
):
    print("=" * 80)
    print("  HISTORICAL SESSION REPLAY & BACKTEST HARNESS")
    print("=" * 80)
    print(f"[*] Comparing Old Config (θ={threshold_old:.2f}, m={margin_old:.2f}) vs New Config (θ={threshold_new:.2f}, m={margin_new:.2f})")
    
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT id FROM sessions ORDER BY id;")
    session_ids = [r[0] for r in cur.fetchall()]
    conn.close()

    gallery = build_enrolled_gallery(db_path)
    models = get_models(config_path)

    results = []
    total_eval = 0
    total_old_auto = 0
    total_new_auto = 0
    total_old_rev = 0
    total_new_rev = 0
    total_fa_old = 0
    total_fa_new = 0

    print("-" * 80)
    print(f"{'Sess ID':<8} {'Session Name':<22} {'Faces':<6} {'Old Auto':<9} {'New Auto':<9} {'Old Rev':<8} {'New Rev':<8} {'Rev Diff':<8}")
    print("-" * 80)

    for sid in session_ids:
        rep = replay_session(
            sid,
            gallery,
            models,
            db_path,
            threshold_old,
            margin_old,
            threshold_new,
            margin_new,
        )
        if rep and rep["faces_evaluated"] > 0:
            results.append(rep)
            n_eval = rep["faces_evaluated"]
            o_a = rep["old_config"]["auto_accepted"]
            n_a = rep["new_config"]["auto_accepted"]
            o_r = rep["old_config"]["needs_review"]
            n_r = rep["new_config"]["needs_review"]
            diff = rep["review_reduction"]

            total_eval += n_eval
            total_old_auto += o_a
            total_new_auto += n_a
            total_old_rev += o_r
            total_new_rev += n_r
            total_fa_old += rep["old_config"]["false_accepts"]
            total_fa_new += rep["new_config"]["false_accepts"]

            diff_str = f"-{diff}" if diff > 0 else f"+{-diff}" if diff < 0 else "0"
            print(f"{sid:<8} {rep['session_name'][:21]:<22} {n_eval:<6} {o_a:<9} {n_a:<9} {o_r:<8} {n_r:<8} {diff_str:<8}")

    print("=" * 80)
    print("BACKTEST SUMMARY:")
    print(f"[*] Total Faces Replayed Across All Sessions: {total_eval}")
    print(f"[*] Old Config Auto-Accepted: {total_old_auto:3d}  | Needs Review: {total_old_rev:3d}")
    print(f"[*] New Config Auto-Accepted: {total_new_auto:3d}  | Needs Review: {total_new_rev:3d}")
    net_review_diff = total_old_rev - total_new_rev
    pct = (net_review_diff / total_old_rev * 100.0) if total_old_rev > 0 else 0.0
    print(f"[*] Review Queue Reduction:   {net_review_diff} ({pct:.1f}%)")
    print(f"[*] False Accepts on Impostors: Old = {total_fa_old}, New = {total_fa_new}")
    print("=" * 80)

    return results


if __name__ == "__main__":
    replay_all_sessions()
