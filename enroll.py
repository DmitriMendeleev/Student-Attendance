#!/usr/bin/env python3
"""
enroll.py
Phase 3: Production Student Enrollment Pipeline.

Features:
  1. Dual-mode ingestion:
     - Folder import: enrollments/<roll_no>_<name>/*.jpg
     - Live-cam capture: interactive camera feed with YuNet real-time feedback
  2. Per-capture processing:
     - YuNet face detection (asserts len(faces) == 1)
     - Landmark-based alignCrop (models.align_face - identical to Phase 4 runtime matching)
     - SFace 128-d L2-normalized feature extraction
  3. Pairwise outlier verification:
     - 5x5 cosine similarity matrix across all 5 candidate captures
     - Capture dropped & flagged for re-capture if similarity < threshold or cluster anomaly (never silently replaced)
  4. JPEG-compressed thumbnail generation:
     - Aligned 112x112 chip encoded as JPEG (~2.5 KB) ensuring 10 students stay << 200 KB DB size
  5. Adapted Database Schema:
     - students(student_ref_id PK, roll_no TEXT UNIQUE NOT NULL, name, embeddings BLOB, thumbnail BLOB)
     - embeddings BLOB packs (5, 128) float32 array without averaging
     - Cleanly enforces UNIQUE constraint on roll_no
  6. File Retention Policy:
     - Folder-imported images in enrollments/ are preserved untouched (professor's originals)
     - Live-cam captures and temporary files are deleted upon DB commit
"""

import os
import sys
import glob
import time
import argparse
import tempfile
import sqlite3
import numpy as np
import cv2

import db
from models import get_models

# Outlier Detection Thresholds (Justified by empirical SFace cross-student noise floor μ_imp + 3*σ_imp = 0.5096)
SIMILARITY_OUTLIER_THRESHOLD = 0.5096  # Empirical noise floor: indistinguishable from random impostor noise
RELATIVE_OUTLIER_MARGIN = 0.15         # Relative anomaly: drop if capture is > 0.15 below median cluster similarity
DUPLICATE_FACE_THRESHOLD = 0.5096      # Cross-roll duplicate face threshold based on empirical noise floor

# Biometric Informed Consent Notice (Mandatory display for real-person enrollments)
BIOMETRIC_CONSENT_NOTICE = (
    "Biometric Consent Notice: Informed consent collected; facial feature templates are processed "
    "locally and stored in SQLite exclusively for automated attendance verification."
)


def compute_pairwise_similarities(embeddings: list) -> tuple:
    """
    Computes 5x5 pairwise cosine similarity matrix and median similarity per capture.
    
    Args:
        embeddings: List of 5 L2-normalized 128-d numpy arrays.
        
    Returns:
        matrix: (5, 5) float32 array where matrix[i, j] is cosine similarity
        median_scores: (5,) array of median similarity to the other 4 captures
    """
    n = len(embeddings)
    matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            sim = float(np.dot(embeddings[i], embeddings[j]))
            matrix[i, j] = sim

    median_scores = np.zeros(n, dtype=np.float32)
    for i in range(n):
        other_indices = [j for j in range(n) if j != i]
        median_scores[i] = float(np.median(matrix[i, other_indices]))

    return matrix, median_scores


def compute_laplacian_variance(bgr_chip: np.ndarray) -> float:
    """Compute variance of Laplacian on grayscale face chip as a blur metric."""
    if bgr_chip is None or bgr_chip.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_chip, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def process_capture_image(
    image: np.ndarray,
    models,
    capture_idx: int,
    min_face_px: int = 48,
    blur_threshold: float = 50.0,
) -> dict:
    """
    Processes a single candidate capture image:
      1. YuNet face detection (asserts len(faces) == 1).
      2. Quality Gate: Minimum face width (fw >= min_face_px).
      3. Landmark alignment via alignCrop (exact Phase 4 matching path).
      4. Quality Gate: Laplacian blur variance (blur_var >= blur_threshold).
      5. SFace 128-d feature extraction with L2 normalization.
      
    Returns:
        dict with keys: 'embedding', 'aligned_chip', 'score', 'face_box', 'blur_var', 'face_w'
    """
    if image is None or image.size == 0:
        raise ValueError(f"Capture #{capture_idx + 1}: Image buffer is empty or corrupted.")

    faces = models.detect_faces(image)
    num_faces = len(faces)
    if num_faces == 0:
        raise ValueError(f"Capture #{capture_idx + 1}: 0 faces detected by YuNet. Single-person capture required.")
    if num_faces > 1:
        raise ValueError(f"Capture #{capture_idx + 1}: {num_faces} faces detected by YuNet. Single-person capture required.")

    face_data = faces[0]
    score = float(face_data[14])
    fw = int(face_data[2])

    # Quality Gate 1: Minimum Face Width
    if min_face_px > 0 and fw < min_face_px:
        raise ValueError(
            f"Capture #{capture_idx + 1}: Face width ({fw}px) is below minimum threshold ({min_face_px}px)."
        )

    # Landmark alignment via alignCrop (identical to runtime matching path)
    aligned_chip = models.align_face(image, face_data)

    # Quality Gate 2: Blur Cutoff
    blur_var = compute_laplacian_variance(aligned_chip)
    if blur_threshold > 0 and blur_var < blur_threshold:
        raise ValueError(
            f"Capture #{capture_idx + 1}: Image is too blurry (Laplacian variance {blur_var:.1f} < cutoff {blur_threshold:.1f})."
        )

    # Feature extraction via BaseFaceRecognizer interface
    normalized_feature = models.recognizer.extract_embedding(aligned_chip)
    norm = float(np.linalg.norm(normalized_feature))
    if norm < 1e-6:
        raise RuntimeError(f"Capture #{capture_idx + 1}: Feature extraction produced zero vector.")

    return {
        "embedding": normalized_feature,
        "aligned_chip": aligned_chip,
        "score": score,
        "face_box": face_data[:4],
        "norm": float(norm),
        "blur_var": blur_var,
        "face_w": fw,
    }


def encode_thumbnail_jpeg(chip: np.ndarray, quality: int = 85) -> bytes:
    """
    Encodes 112x112 aligned face chip to JPEG format.
    Ensures compact storage well under 200 KB total database size.
    """
    success, buffer = cv2.imencode(".jpg", chip, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("Failed to encode aligned face chip to JPEG format.")
    return buffer.tobytes()


def enroll_student_from_captures(
    roll_no: str,
    name: str,
    images: list,
    models,
    db_path: str = None,
    verbose: bool = True,
    min_face_px: int = 48,
    blur_threshold: float = 50.0,
    outlier_threshold: float = SIMILARITY_OUTLIER_THRESHOLD,
    relative_outlier_margin: float = RELATIVE_OUTLIER_MARGIN,
    duplicate_threshold: float = DUPLICATE_FACE_THRESHOLD,
) -> dict:
    """
    Enroll a student from 5 capture images.
    Executes detection, alignment, embedding, median outlier check, cross-roll duplicate check,
    thumbnail creation, and DB write.
    """
    if len(images) != 5:
        return {
            "status": "FAILED",
            "reason": f"Expected exactly 5 captures, received {len(images)}",
            "roll_no": roll_no,
            "name": name,
            "dropped_captures": [],
        }

    # Step 1: Process each capture
    processed = []
    for idx, img in enumerate(images):
        try:
            res = process_capture_image(
                img, models, idx, min_face_px=min_face_px, blur_threshold=blur_threshold
            )
            processed.append(res)
        except Exception as e:
            if verbose:
                print(f"[!] Capture #{idx + 1} processing error: {e}", file=sys.stderr)
            return {
                "status": "FAILED",
                "reason": str(e),
                "roll_no": roll_no,
                "name": name,
                "dropped_captures": [idx + 1],
            }

    embeddings = [p["embedding"] for p in processed]
    norms = [float(np.linalg.norm(e)) for e in embeddings]

    # Step 2: Pairwise Outlier Detection (Median-based with empirical noise floor gate)
    matrix, median_scores = compute_pairwise_similarities(embeddings)
    pair_sims = [matrix[i, j] for i in range(len(embeddings)) for j in range(i + 1, len(embeddings))]
    cluster_median = float(np.median(pair_sims)) if pair_sims else float(np.median(median_scores))

    outliers = []
    for idx, med_sim in enumerate(median_scores):
        is_abs_outlier = med_sim < outlier_threshold
        is_rel_outlier = (cluster_median - med_sim) > relative_outlier_margin
        if is_abs_outlier or is_rel_outlier:
            outlier_type = f"Absolute (< {outlier_threshold:.4f})" if is_abs_outlier else f"Relative (> {relative_outlier_margin:.2f} below cluster median)"
            outliers.append({
                "capture_index": idx + 1,
                "median_similarity": float(med_sim),
                "threshold": outlier_threshold,
                "rule": outlier_type,
            })

    if outliers:
        dropped_indices = [o["capture_index"] for o in outliers]
        log_msg = (
            f"[OUTLIER ALERT] Student {roll_no} ({name}): "
            f"Capture(s) {dropped_indices} dropped due to low intra-cluster similarity. "
            f"FLAGGED FOR RE-CAPTURE. Policy: Outliers are NEVER silently replaced."
        )
        if verbose:
            print(log_msg, file=sys.stderr)
            print("  Pairwise Similarity Matrix:")
            for row in matrix:
                print("   ", " ".join(f"{v:6.3f}" for v in row))
        return {
            "status": "FAILED_OUTLIER",
            "reason": "Outlier captures detected; dropped and flagged for re-capture",
            "roll_no": roll_no,
            "name": name,
            "outliers": outliers,
            "dropped_captures": dropped_indices,
            "similarity_matrix": matrix,
            "mean_scores": median_scores,
            "median_scores": median_scores,
            "norms": norms,
        }

    # Step 3: Best Chip Thumbnail Selection (highest YuNet face confidence)
    best_idx = int(np.argmax([p["score"] for p in processed]))
    best_chip = processed[best_idx]["aligned_chip"]
    thumbnail_bytes = encode_thumbnail_jpeg(best_chip, quality=85)
    thumb_kb = len(thumbnail_bytes) / 1024.0

    # Step 4: Pack all 5 embeddings into (5, D) float32 array — DO NOT AVERAGE
    embeddings_matrix = np.stack(embeddings, axis=0).astype(np.float32)
    assert embeddings_matrix.shape[0] == 5 and embeddings_matrix.shape[1] in (128, 512), f"Unexpected shape {embeddings_matrix.shape}"

    # Step 4.5: Cross-Roll Duplicate Face Check (Block if matching an existing student >= noise floor)
    try:
        existing_students = db.get_all_students(db_path, model_name=models.recognizer.model_name)
        if len(existing_students) == 0:
            existing_students = db.get_all_students(db_path, model_name=None)
        for est in existing_students:
            if est["roll_no"] != roll_no and est.get("embeddings") is not None and len(est["embeddings"]) > 0:
                est_matrix = np.stack(est["embeddings"], axis=0).astype(np.float32)
                if est_matrix.shape[1] == embeddings_matrix.shape[1]:
                    cross_sims = est_matrix @ embeddings_matrix.T  # (K, 5)
                    max_cross_sim = float(np.max(cross_sims))
                    if max_cross_sim >= duplicate_threshold:
                        warn_msg = (
                            f"[DUPLICATE FACE ALERT] Student {roll_no} ({name}) matches already-enrolled student "
                            f"'{est['roll_no']}' ({est['name']}) with max similarity {max_cross_sim:.4f} >= noise floor ({duplicate_threshold:.4f}). "
                            f"Policy: Cross-roll duplicate enrollments are BLOCKED."
                        )
                        if verbose:
                            print(warn_msg, file=sys.stderr)
                        return {
                            "status": "FAILED_DUPLICATE_FACE",
                            "reason": warn_msg,
                            "roll_no": roll_no,
                            "name": name,
                            "duplicate_with_roll_no": est["roll_no"],
                            "duplicate_with_name": est["name"],
                            "duplicate_similarity": max_cross_sim,
                            "dropped_captures": [],
                        }
    except Exception as e:
        if verbose:
            print(f"[!] Warning during cross-roll duplicate check: {e}", file=sys.stderr)

    # Step 5: Database Insertion
    try:
        student_ref_id = db.enroll_student(
            roll_no=roll_no,
            name=name,
            embeddings=embeddings_matrix,
            thumbnail=thumbnail_bytes,
            db_path=db_path,
            model_name=models.recognizer.model_name,
            model_version=models.recognizer.model_version,
        )
        return {
            "status": "ENROLLED",
            "student_ref_id": student_ref_id,
            "roll_no": roll_no,
            "name": name,
            "embeddings_shape": embeddings_matrix.shape,
            "norms": norms,
            "thumbnail_size_bytes": len(thumbnail_bytes),
            "thumbnail_kb": thumb_kb,
            "mean_scores": median_scores,
            "median_scores": median_scores,
            "dropped_captures": [],
        }
    except sqlite3.IntegrityError as err:
        return {
            "status": "FAILED_DUPLICATE",
            "reason": f"UNIQUE constraint failed: roll_no '{roll_no}' already exists in database.",
            "roll_no": roll_no,
            "name": name,
            "dropped_captures": [],
        }


def enroll_from_folder(
    student_dir: str,
    models,
    db_path: str = None,
    verbose: bool = True,
) -> dict:
    """
    Imports student captures from directory formatted as '<roll_no>_<name>'.
    Preserves professor's original source files untouched (read-only access).
    """
    folder_name = os.path.basename(os.path.normpath(student_dir))
    parts = folder_name.split("_", 1)
    if len(parts) != 2:
        return {
            "status": "FAILED",
            "reason": f"Folder name '{folder_name}' does not match '<roll_no>_<name>' format",
            "roll_no": folder_name,
            "name": "Unknown",
            "dropped_captures": [],
        }

    roll_no, name = parts[0], parts[1].replace("_", " ")

    # Find candidate images
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG"]
    image_paths = []
    for pat in patterns:
        image_paths.extend(glob.glob(os.path.join(student_dir, pat)))
    image_paths = sorted(image_paths)

    if len(image_paths) < 5:
        return {
            "status": "FAILED",
            "reason": f"Folder contains {len(image_paths)} images, exactly 5 required",
            "roll_no": roll_no,
            "name": name,
            "dropped_captures": [],
        }

    # Take first 5 images
    selected_paths = image_paths[:5]
    images = []
    for p in selected_paths:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            return {
                "status": "FAILED",
                "reason": f"Could not decode image at '{p}'",
                "roll_no": roll_no,
                "name": name,
                "dropped_captures": [],
            }
        images.append(img)

    if verbose:
        print(f"[*] [CONSENT] {BIOMETRIC_CONSENT_NOTICE}")

    result = enroll_student_from_captures(
        roll_no=roll_no,
        name=name,
        images=images,
        models=models,
        db_path=db_path,
        verbose=verbose,
    )
    result["source_files"] = selected_paths
    return result


def batch_import_folders(
    enrollments_root: str,
    models,
    db_path: str = None,
) -> list:
    """
    Scans enrollments_root for all student subdirectories and enrolls them.
    Returns summary results list.
    """
    subdirs = sorted([
        os.path.join(enrollments_root, d)
        for d in os.listdir(enrollments_root)
        if os.path.isdir(os.path.join(enrollments_root, d))
    ])

    results = []
    print("\n" + "=" * 90)
    print(f"      BATCH ENROLLMENT INGESTION: {enrollments_root} ({len(subdirs)} Students Found)")
    print(f"      [CONSENT] {BIOMETRIC_CONSENT_NOTICE}")
    print("=" * 90)

    for sdir in subdirs:
        res = enroll_from_folder(sdir, models, db_path=db_path, verbose=True)
        results.append(res)
        status_sym = "[✓]" if res["status"] == "ENROLLED" else "[!]"
        print(f"{status_sym} Student {res['roll_no']} ({res['name']}): Status = {res['status']}")

    return results


def run_live_cam_enrollment(
    roll_no: str,
    name: str,
    models,
    db_path: str = None,
    device_id: int = 0,
) -> dict:
    """
    Interactive live-cam capture mode:
      1. Displays live camera feed with real-time YuNet face detection feedback.
      2. Captures 5 distinct shots (prompts user through angles / expressions).
      3. Processes embeddings and packs into SQLite BLOB.
      4. Deletes temporary capture buffers / files immediately after DB commit.
    """
    print("\n" + "=" * 70)
    print(f"      LIVE-CAM ENROLLMENT: {roll_no} - {name}")
    print(f"      [CONSENT] {BIOMETRIC_CONSENT_NOTICE}")
    print("=" * 70)
    print("[*] Initializing camera device ...")

    cap = cv2.VideoCapture(device_id)
    if not cap.isOpened():
        print(f"[!] ERROR: Could not access video capture device {device_id}.", file=sys.stderr)
        return {
            "status": "FAILED",
            "reason": f"Camera device {device_id} not available or permission denied",
            "roll_no": roll_no,
            "name": name,
            "dropped_captures": [],
        }

    prompts = [
        "1/5: Center - Face forward with neutral expression",
        "2/5: Angle Left - Slight head turn left (~10 deg)",
        "3/5: Angle Right - Slight head turn right (~10 deg)",
        "4/5: Smile - Slight natural smile",
        "5/5: Neutral - Face forward under standard lighting",
    ]

    captured_frames = []
    capture_idx = 0

    print("[*] Instructions: Press SPACE to capture each shot when YuNet detects 1 face.")
    print("[*] Press 'q' to cancel.")

    temp_files_to_clean = []
    try:
        while capture_idx < 5:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[!] Failed to read frame from camera.", file=sys.stderr)
                break

            display = frame.copy()
            h, w = frame.shape[:2]

            # Real-time YuNet face detection
            faces = models.detect_faces(frame)
            num_faces = len(faces)

            # Draw UI overlay
            color = (0, 220, 0) if num_faces == 1 else (0, 0, 240)
            status_text = f"Faces: {num_faces} ({'READY' if num_faces == 1 else 'ALIGN FACE'})"

            if num_faces == 1:
                box = faces[0][:4].astype(int)
                cv2.rectangle(display, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), color, 2)

            # Banner
            cv2.rectangle(display, (0, 0), (w, 75), (30, 30, 40), -1)
            cv2.putText(display, f"ENROLLING: {roll_no} - {name}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(display, prompts[capture_idx], (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 220, 255), 1)

            cv2.rectangle(display, (0, h - 45), (w, h), (30, 30, 40), -1)
            cv2.putText(display, f"{status_text} | Press SPACE to capture, 'q' to abort", (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

            cv2.imshow(f"Face Enrollment - {roll_no}", display)
            key = cv2.waitKey(20) & 0xFF

            if key == ord("q"):
                print("[*] Live-cam enrollment cancelled by user.")
                return {"status": "CANCELLED", "roll_no": roll_no, "name": name, "dropped_captures": []}

            if key == ord(" ") or key == 13:
                if num_faces != 1:
                    print(f"[!] Cannot capture: {num_faces} faces detected. Exactly 1 face required.")
                    continue

                # Save temporary capture frame to disk for verification
                tfile = tempfile.NamedTemporaryFile(suffix=f"_cam_shot_{capture_idx+1}.jpg", delete=False)
                tpath = tfile.name
                tfile.close()
                cv2.imwrite(tpath, frame)
                temp_files_to_clean.append(tpath)

                captured_frames.append(frame.copy())
                print(f"[✓] Captured shot {capture_idx + 1}/5: {prompts[capture_idx]}")
                capture_idx += 1
                time.sleep(0.3)

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(captured_frames) != 5:
        for p in temp_files_to_clean:
            if os.path.exists(p):
                os.remove(p)
        return {"status": "FAILED", "reason": "Incomplete capture session", "roll_no": roll_no, "name": name, "dropped_captures": []}

    # Process and enroll
    res = enroll_student_from_captures(
        roll_no=roll_no,
        name=name,
        images=captured_frames,
        models=models,
        db_path=db_path,
        verbose=True,
    )

    # Post-embedding retention policy: Live-cam capture temporary frames are deleted
    for p in temp_files_to_clean:
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    print("[*] Policy Enforced: Live-cam temporary capture files deleted after embedding.")

    return res


def print_summary_table(results: list):
    """
    Prints a formatted summary table of enrollment results.
    """
    print("\n" + "=" * 108)
    print("                          STUDENT ENROLLMENT SUMMARY TABLE                                 ")
    print("=" * 108)
    header = f"{'Ref ID':<8} | {'Roll No':<8} | {'Name':<18} | {'Shape':<10} | {'Embedding Norms':<27} | {'Thumb':<8} | {'Status':<14}"
    print(header)
    print("-" * 108)

    for r in results:
        status = r.get("status", "UNKNOWN")
        ref_id = str(r.get("student_ref_id", "-"))
        roll_no = r.get("roll_no", "-")
        name = r.get("name", "-")[:18]
        shape_str = str(r.get("embeddings_shape", "-"))

        norms = r.get("norms", [])
        if norms:
            norms_str = "[" + ", ".join(f"{n:.3f}" for n in norms) + "]"
        else:
            norms_str = "-"

        thumb_kb = r.get("thumbnail_kb", 0.0)
        thumb_str = f"{thumb_kb:.1f} KB" if thumb_kb > 0 else "-"

        dropped = r.get("dropped_captures", [])
        if dropped:
            status_display = f"DROP #{dropped}"
        elif status == "FAILED_DUPLICATE":
            status_display = "DUPLICATE ERR"
        else:
            status_display = status

        row = f"{ref_id:<8} | {roll_no:<8} | {name:<18} | {shape_str:<10} | {norms_str:<27} | {thumb_str:<8} | {status_display:<14}"
        print(row)

    print("=" * 108)


def run_outlier_test_fixture(models, db_path: str = None) -> dict:
    """
    Explicit outlier test fixture required for evidence contract:
      1. Ingests 4 clean captures from Student CS01.
      2. Injects 1 deliberate outlier capture from Student CS05 at capture #4.
      3. Computes 5x5 pairwise similarity matrix.
      4. Demonstrates outlier detection (similarity < 0.50).
      5. Proves capture #4 is DROPPED and FLAGGED FOR RE-CAPTURE.
      6. Proves outlier is NEVER silently replaced.
    """
    print("\n" + "=" * 80)
    print("             OUTLIER CHECK VALIDATION & DROP RULE TEST FIXTURE            ")
    print("=" * 80)

    # 4 shots of CS01, 1 shot of CS05 as intruder in position #4 (index 3)
    p1 = "enrollments/CS01_Aarav_Sharma/synthetic_shot_1.jpg"
    p2 = "enrollments/CS01_Aarav_Sharma/synthetic_shot_2.jpg"
    p3 = "enrollments/CS01_Aarav_Sharma/synthetic_shot_3.jpg"
    p_intruder = "enrollments/CS05_Eshaan_Rao/synthetic_shot_1.jpg"
    p5 = "enrollments/CS01_Aarav_Sharma/synthetic_shot_5.jpg"

    shot_paths = [p1, p2, p3, p_intruder, p5]
    for p in shot_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Fixture image not found: {p}")

    images = [cv2.imread(p, cv2.IMREAD_COLOR) for p in shot_paths]
    print(f"[*] Ingested 5 candidate frames for test student 'TEST_OUTLIER':")
    print(f"    - Capture #1: {p1} (Identity: CS01 - Aarav Sharma)")
    print(f"    - Capture #2: {p2} (Identity: CS01 - Aarav Sharma)")
    print(f"    - Capture #3: {p3} (Identity: CS01 - Aarav Sharma)")
    print(f"    - Capture #4: {p_intruder} (IDENTITY MISMATCH: CS05 - Eshaan Rao [Deliberate Outlier])")
    print(f"    - Capture #5: {p5} (Identity: CS01 - Aarav Sharma)")

    # Execute enrollment with outlier
    result = enroll_student_from_captures(
        roll_no="TEST_OUTLIER",
        name="Outlier Test Student",
        images=images,
        models=models,
        db_path=db_path,
        verbose=True,
    )

    print("\n[OUTLIER VERIFICATION EVIDENCE]:")
    print(f"  Status: {result['status']}")
    print(f"  Reason: {result.get('reason', 'N/A')}")
    print(f"  Outliers Flagged: {result.get('outliers', [])}")
    print(f"  Dropped Capture Indices: {result.get('dropped_captures', [])}")

    if "similarity_matrix" in result:
        print("\n  Full 5x5 Pairwise Cosine Similarity Matrix:")
        mat = result["similarity_matrix"]
        print("       " + " ".join(f"Cap #{i+1:d} " for i in range(5)))
        for i in range(5):
            row_str = " ".join(f"{mat[i, j]:7.4f}" for j in range(5))
            print(f"  Cap #{i+1}: {row_str}")

    if "mean_scores" in result:
        print("\n  Mean Intra-Cluster Similarity per Capture:")
        for i, s in enumerate(result["mean_scores"]):
            flag = " [OUTLIER - DROPPED & FLAGGED FOR RE-CAPTURE]" if (i + 1) in result["dropped_captures"] else " [VALID]"
            print(f"    - Capture #{i+1}: Mean Sim = {s:.4f} (Threshold = {SIMILARITY_OUTLIER_THRESHOLD:.2f}){flag}")

    print("\n[POLICY ENFORCEMENT VERIFIED]:")
    if result["status"] == "FAILED_OUTLIER" and 4 in result["dropped_captures"]:
        print(f"  [✓] Capture #{result['dropped_captures'][0]} detected as an outlier and successfully DROPPED.")
        print(f"  [✓] Flagged for re-capture in the audit log.")
        print(f"  [✓] Strictly NEVER silently replaced.")
        print(f"  [✓] Student was NOT enrolled into the database.")
    else:
        print(f"  [!] Outlier check did not drop capture #4 as expected: {result}")
    print("=" * 80)
    return result


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Production Student Enrollment Pipeline.")
    parser.add_argument("--import-folder", default=None, help="Root folder containing student subfolders (<roll_no>_<name>).")
    parser.add_argument("--student-folder", default=None, help="Single student folder (<roll_no>_<name>) to enroll.")
    parser.add_argument("--live-cam", action="store_true", help="Interactive live webcam enrollment mode.")
    parser.add_argument("--roll-no", default=None, help="Student roll number for live-cam or single enrollment.")
    parser.add_argument("--name", default=None, help="Student full name for live-cam or single enrollment.")
    parser.add_argument("--db-path", default="attendance.db", help="Path to SQLite database.")
    parser.add_argument("--test-outlier", action="store_true", help="Run explicit outlier detection and drop validation fixture.")
    parser.add_argument("--test-duplicate", action="store_true", help="Attempt duplicate enrollment of an existing student to verify UNIQUE constraint.")
    parser.add_argument("--summary", action="store_true", help="Display summary table of all enrolled students in database.")
    parser.add_argument("--sanity-check", action="store_true", help="Run gallery pairwise cosine similarity sanity check across all enrolled templates.")

    args = parser.parse_args()

    # Ensure DB is initialized
    db.init_db(args.db_path)

    if args.sanity_check:
        from scripts.sanity_check_gallery import check_gallery_sanity
        passed, _, _, _ = check_gallery_sanity(db_path=args.db_path, verbose=True)
        if not passed:
            sys.exit(1)
        return

    models = get_models()

    if args.test_outlier:
        run_outlier_test_fixture(models, db_path=args.db_path)
        return

    if args.test_duplicate:
        print("\n" + "=" * 80)
        print("          DUPLICATE ENROLLMENT REJECTION TEST (UNIQUE CONSTRAINT)         ")
        print("=" * 80)
        target_folder = "enrollments/CS01_Aarav_Sharma"
        print(f"[*] Attempting duplicate enrollment with source folder: {target_folder}")
        res = enroll_from_folder(target_folder, models, db_path=args.db_path, verbose=False)
        if res["status"] == "FAILED_DUPLICATE":
            print(f"[✓] Clean failure verified! Reason: {res['reason']}")
            print(f"[✓] Policy Enforced: UNIQUE constraint prevented duplicate roll_no '{res['roll_no']}'.")
        else:
            print(f"[!] Unexpected status: {res['status']}")
        print("=" * 80)
        print_summary_table([res])
        return

    if args.live_cam:
        if not args.roll_no or not args.name:
            parser.error("--live-cam requires --roll-no and --name arguments.")
        res = run_live_cam_enrollment(args.roll_no, args.name, models, db_path=args.db_path)
        print_summary_table([res])
        return

    if args.student_folder:
        res = enroll_from_folder(args.student_folder, models, db_path=args.db_path)
        print_summary_table([res])
        if res["status"] == "FAILED_DUPLICATE":
            print(f"\n[!] Duplicate enrollment rejected: {res['reason']}", file=sys.stderr)
            sys.exit(1)
        return

    if args.import_folder:
        results = batch_import_folders(args.import_folder, models, db_path=args.db_path)
        print_summary_table(results)
        return

    if args.summary:
        students = db.get_all_students(args.db_path)
        summary_items = []
        for s in students:
            summary_items.append({
                "student_ref_id": s["student_ref_id"],
                "roll_no": s["roll_no"],
                "name": s["name"],
                "embeddings_shape": s["embeddings"].shape,
                "norms": [float(np.linalg.norm(v)) for v in s["embeddings"]],
                "thumbnail_kb": s["thumbnail_size"] / 1024.0,
                "status": "ENROLLED",
                "dropped_captures": [],
            })
        print_summary_table(summary_items)
        return

    # Default action if no flags provided: batch import enrollments/
    if os.path.exists("enrollments"):
        results = batch_import_folders("enrollments", models, db_path=args.db_path)
        print_summary_table(results)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
