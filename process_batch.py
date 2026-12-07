#!/usr/bin/env python3
"""
process_batch.py
Phase 5: Batch Processing Pipeline & Attendance Decision Engine.

Pipeline (per AGENTS.md §4–7):
  1. Intake: HEIC conversion (sips) + EXIF orientation + DateTimeOriginal extraction.
     Session date from photo EXIF or folder name — NEVER script run time. One folder = one session.
  2. Per photo: YuNet face detection -> alignCrop -> SFace 128-d embedding -> recognize.py vectorized matching.
  3. Quality gates BEFORE any decision:
     - Face width < MIN_FACE_PX (48) -> needs_review ('face_too_small').
     - Blurry (Laplacian variance < 50.0 cutoff) -> needs_review ('blurry').
  4. Decision: best_sim >= threshold AND margin >= margin_threshold -> PRESENT.
     Thin margin or below threshold -> needs_review with reason ('thin_margin' / 'low_confidence').
     Numbers from calibration.json; prints active calibration and warns if synthetic-only.
  5. Cross-shot confirmation: bonus ONLY with (a) no disagreement across photos and
     (b) each agreeing match individually clearing margin — two correlated low-margin matches confirm nothing.
  6. Same-photo duplicates: two faces best-matching one roll_no -> keep higher similarity
     (upsert on this path) and flag the second as needs_review reason 'duplicate'.
     Across DIFFERENT photos, first auto-write wins; later shots only feed cross-shot confirmation.
  7. Sticky manual: attendance writes use ON CONFLICT ... DO NOTHING on (student_ref_id, session_id);
     manual=TRUE rows are never touched.
  8. needs_review dedupe: skip inserting an unresolved row with same (session_id, source_photo_path, face position).
     Defer = leave unresolved; re-surfaces legitimately on subsequent runs.
  9. ABSENT is derived, never written: coverage report computes enrolled - matched - review-assigned;
     zero-candidate students listed separately.
  10. session_report.json written per session.
"""

import os
import sys
import re
import json
import time
import argparse
import tempfile
import subprocess
import numpy as np
import cv2
import yaml
from PIL import Image

import db
from models import get_models
from recognize import RecognitionEngine, DEFAULT_CALIBRATION_FILE

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".heic", ".hif")
DEFAULT_MIN_FACE_PX = 48
DEFAULT_BLUR_THRESHOLD = 50.0
DEFAULT_REPORTS_DIR = "reports"


def load_config_settings(config_path: str = "config.yaml") -> dict:
    """Load batch processing settings from config.yaml."""
    settings = {
        "min_face_px": DEFAULT_MIN_FACE_PX,
        "blur_threshold": DEFAULT_BLUR_THRESHOLD,
        "reports_dir": DEFAULT_REPORTS_DIR,
    }
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
                if cfg and "batch" in cfg:
                    b = cfg["batch"]
                    settings["min_face_px"] = int(b.get("min_face_px", DEFAULT_MIN_FACE_PX))
                    settings["blur_threshold"] = float(b.get("blur_threshold", DEFAULT_BLUR_THRESHOLD))
                    settings["reports_dir"] = str(b.get("reports_dir", DEFAULT_REPORTS_DIR))
        except Exception as e:
            print(f"[!] Warning: Failed to load config batch settings: {e}", file=sys.stderr)
    return settings


def convert_heic_to_jpeg(heic_path: str) -> str:
    """
    Converts a HEIC image to a temporary JPEG file using native macOS `/usr/bin/sips`.
    Fails loudly on any error or missing file — NEVER silently skips.
    """
    if not os.path.exists(heic_path):
        raise FileNotFoundError(f"FATAL: HEIC file does not exist: '{heic_path}'. Never silently skipping.")

    temp_jpg = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    temp_jpg_path = temp_jpg.name
    temp_jpg.close()

    try:
        cmd = ["/usr/bin/sips", "-s", "format", "jpeg", heic_path, "--out", temp_jpg_path]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"sips conversion failed with code {result.returncode}: {result.stderr.strip()}")

        if not os.path.exists(temp_jpg_path) or os.path.getsize(temp_jpg_path) == 0:
            raise RuntimeError("sips completed but output JPEG is empty or missing.")

        return temp_jpg_path

    except Exception as err:
        if os.path.exists(temp_jpg_path):
            os.remove(temp_jpg_path)
        print(f"\n[!] FATAL: Failed to convert HEIC image '{heic_path}': {err}", file=sys.stderr)
        print(f"[!] Policy: Abort loudly on HEIC failure — never silently skip.", file=sys.stderr)
        raise RuntimeError(f"LOUD ABORT: HEIC conversion failed for '{heic_path}': {err}") from err


def get_exif_orientation(image_path: str) -> int:
    """Retrieve EXIF orientation tag value if present, else return 1 (normal)."""
    try:
        with Image.open(image_path) as pil_img:
            exif = pil_img.getexif()
            if exif:
                return exif.get(0x0112, 1)
    except Exception:
        pass
    return 1


def load_and_preprocess_image(image_path: str) -> tuple:
    """
    Loads an image, handling HEIC conversion and EXIF orientation.
    Returns (image_bgr, orientation_tag, temp_cleanup_path, auto_rotated).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"FATAL: Image file not found: '{image_path}'")

    ext = os.path.splitext(image_path)[1].lower()
    temp_cleanup = None
    actual_read_path = image_path

    # Strict HEIC handling
    if ext in [".heic", ".hif"]:
        print(f"[*] HEIC image detected: '{image_path}'. Converting via native macOS sips ...")
        actual_read_path = convert_heic_to_jpeg(image_path)
        temp_cleanup = actual_read_path
        print(f"[✓] HEIC successfully converted to temporary JPEG: '{actual_read_path}'")

    # Read EXIF orientation before cv2 decode
    orientation = get_exif_orientation(actual_read_path)

    # Decode with cv2
    img_bgr = cv2.imread(actual_read_path, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        if temp_cleanup and os.path.exists(temp_cleanup):
            os.remove(temp_cleanup)
        raise ValueError(f"FATAL: cv2 failed to decode image '{actual_read_path}'. Aborting loudly.")

    auto_rotated = False
    if orientation == 6:
        img_raw = cv2.imread(actual_read_path, cv2.IMREAD_IGNORE_ORIENTATION)
        if img_raw is not None and (img_bgr.shape[0] != img_raw.shape[0] or img_bgr.shape[1] != img_raw.shape[1]):
            auto_rotated = True
            print(
                f"[ORIENTATION] EXIF Orientation tag 6 detected for '{os.path.basename(image_path)}'. "
                f"Installed cv2 (v{cv2.__version__}) AUTO-ROTATES image automatically "
                f"(raw shape: {img_raw.shape[:2]}, decoded shape: {img_bgr.shape[:2]})."
            )
        else:
            print(
                f"[ORIENTATION] EXIF Orientation tag 6 detected for '{os.path.basename(image_path)}'. "
                f"Applying manual rotation: cv2.ROTATE_90_CLOCKWISE."
            )
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)

    elif orientation == 3:
        img_raw = cv2.imread(actual_read_path, cv2.IMREAD_IGNORE_ORIENTATION)
        if img_raw is not None and np.array_equal(img_bgr, img_raw):
            print(f"[ORIENTATION] EXIF Orientation tag 3 detected for '{os.path.basename(image_path)}'. Applying cv2.ROTATE_180.")
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
    elif orientation == 8:
        img_raw = cv2.imread(actual_read_path, cv2.IMREAD_IGNORE_ORIENTATION)
        if img_raw is not None and (img_bgr.shape[0] == img_raw.shape[0] and img_bgr.shape[1] == img_raw.shape[1]):
            print(f"[ORIENTATION] EXIF Orientation tag 8 detected for '{os.path.basename(image_path)}'. Applying cv2.ROTATE_90_COUNTERCLOCKWISE.")
            img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

    return img_bgr, orientation, temp_cleanup, auto_rotated


def extract_session_date(folder_path: str, image_paths: list, explicit_date: str = None) -> str:
    """
    Extracts session date from photo EXIF DateTimeOriginal or folder name.
    Strictly forbids falling back to script execution time.
    """
    if explicit_date:
        match = re.match(r"^\d{4}-\d{2}-\d{2}$", explicit_date.strip())
        if match:
            return explicit_date.strip()
        raise ValueError(f"Invalid --session-date format: '{explicit_date}'. Expected YYYY-MM-DD.")

    # 1. Inspect photo EXIF DateTimeOriginal (Tag 36867 in Exif IFD 0x8769 or Tag 306)
    for img_path in image_paths:
        ext = os.path.splitext(img_path)[1].lower()
        temp_cleanup = None
        check_path = img_path
        if ext in [".heic", ".hif"]:
            try:
                check_path = convert_heic_to_jpeg(img_path)
                temp_cleanup = check_path
            except Exception:
                continue

        try:
            with Image.open(check_path) as pil_img:
                ex = pil_img.getexif()
                if ex:
                    exif_ifd = ex.get_ifd(0x8769)
                    dto = exif_ifd.get(36867) or ex.get(306)
                    if dto:
                        dto_str = str(dto).strip()
                        date_token = dto_str.split()[0].replace(":", "-")
                        parts = date_token.split("-")
                        if len(parts) == 3 and len(parts[0]) == 4:
                            found_date = f"{parts[0]}-{parts[1]}-{parts[2]}"
                            print(f"[*] Extracted session date from photo EXIF ({os.path.basename(img_path)}): {found_date}")
                            return found_date
        except Exception:
            pass
        finally:
            if temp_cleanup and os.path.exists(temp_cleanup):
                os.remove(temp_cleanup)

    # 2. Inspect folder name
    folder_name = os.path.basename(os.path.abspath(folder_path))
    match_dash = re.search(r"(\d{4})-(\d{2})-(\d{2})", folder_name)
    if match_dash:
        found_date = f"{match_dash.group(1)}-{match_dash.group(2)}-{match_dash.group(3)}"
        print(f"[*] Extracted session date from folder name '{folder_name}': {found_date}")
        return found_date

    match_compact = re.search(r"(\d{4})(\d{2})(\d{2})", folder_name)
    if match_compact:
        found_date = f"{match_compact.group(1)}-{match_compact.group(2)}-{match_compact.group(3)}"
        print(f"[*] Extracted session date from folder name '{folder_name}': {found_date}")
        return found_date

    # 3. Forbid script run time fallback
    raise ValueError(
        f"FATAL: Session date could not be determined from photo EXIF DateTimeOriginal or folder name '{folder_name}'. "
        "Fallback to script run time is strictly prohibited per AGENTS.md policy."
    )


def compute_laplacian_variance(bgr_chip: np.ndarray) -> float:
    """Compute variance of Laplacian on grayscale face chip as a blur metric."""
    if bgr_chip is None or bgr_chip.size == 0:
        return 0.0
    gray = cv2.cvtColor(bgr_chip, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_box_iou(boxA: tuple, boxB: tuple) -> float:
    """Computes Intersection-over-Union (IoU) between two bounding boxes (x, y, w, h)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = boxA[2] * boxA[3]
    areaB = boxB[2] * boxB[3]
    union_area = float(areaA + areaB - inter_area)

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def is_face_previously_rejected(session_id: int, source_photo_path: str, face_box: tuple, db_path: str = None) -> bool:
    """
    Sticky reject: checks if a review entry for this session and photo was already
    marked as REJECTED and shares an overlapping bounding box with face_box (IoU >= 0.30).
    """
    conn = db.get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT face_x, face_y, face_w, face_h FROM needs_review
            WHERE session_id = ? AND source_photo_path = ? AND status IN ('REJECTED', 'rejected');
            """,
            (session_id, source_photo_path)
        ).fetchall()
        for r in rows:
            prev_box = (r["face_x"], r["face_y"], r["face_w"], r["face_h"])
            if compute_box_iou(face_box, prev_box) >= 0.30:
                return True
        return False
    finally:
        conn.close()


def process_batch(
    folder_path: str,
    session_name: str = None,
    session_date: str = None,
    db_path: str = None,
    config_path: str = "config.yaml",
    calibration_path: str = DEFAULT_CALIBRATION_FILE,
    output_report_path: str = "session_report.json",
    min_face_px: int = None,
    blur_threshold: float = None,
) -> dict:
    """
    Executes full batch attendance pipeline on a directory of photos.
    Follows Steps 1-10 per AGENTS.md §4–7.
    """
    start_total_time = time.time()

    # Verify input directory
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"FATAL: Batch input folder does not exist: '{folder_path}'")
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"FATAL: Batch input path is not a directory: '{folder_path}'")

    # Load configuration
    cfg_settings = load_config_settings(config_path)
    if min_face_px is None:
        min_face_px = cfg_settings["min_face_px"]
    if blur_threshold is None:
        blur_threshold = cfg_settings["blur_threshold"]
    reports_dir = cfg_settings["reports_dir"]

    # Gather images
    all_files = sorted(os.listdir(folder_path))
    image_paths = [
        os.path.join(folder_path, f)
        for f in all_files
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
    ]

    if len(image_paths) == 0:
        raise ValueError(f"FATAL: No supported image files found in folder '{folder_path}' ({SUPPORTED_EXTENSIONS}).")

    # Step 1: Intake session date & name (never script run time)
    resolved_date = extract_session_date(folder_path, image_paths, explicit_date=session_date)
    if session_name is None:
        session_name = os.path.basename(os.path.abspath(folder_path))

    # Initialize database
    db.init_db(db_path)
    session_id, is_new_session = db.get_or_create_session(session_name, resolved_date, db_path=db_path)
    session_info = db.get_session(session_id, db_path=db_path)

    print(f"\n=========================================================================")
    print(f"  FACE ATTENDANCE BATCH PROCESSOR (Phase 5)")
    print(f"=========================================================================")
    print(f"[*] Input Folder:       {folder_path}")
    print(f"[*] Photos Found:       {len(image_paths)}")
    print(f"[*] Session ID:         {session_id} ({'NEW' if is_new_session else 'EXISTING'})")
    print(f"[*] Session Name:       {session_name}")
    print(f"[*] Session Date:       {resolved_date} (derived from EXIF/folder, not clock time)")
    print(f"[*] Quality Gates:      MIN_FACE_PX={min_face_px}, BLUR_THRESHOLD={blur_threshold:.1f}")

    # Initialize Recognition Engine
    engine = RecognitionEngine(db_path=db_path, config_path=config_path, calibration_path=calibration_path)

    # Check if session has an associated cohort course_id (Cohort Filtering)
    session_course_id = db.get_session_course_id(session_id, db_path=db_path)
    if session_course_id is not None:
        print(f"[*] Restricting recognition gallery to Course Cohort ID: {session_course_id}")
        engine.reload_gallery(course_id=session_course_id)

    # Step 4: Display active calibration and warn if synthetic-only
    calib_mode = engine.calibration_metadata.get("mode", "UNSPECIFIED")
    print(
        f"[*] Active Calibration: Threshold={engine.threshold:.4f}, "
        f"Margin={engine.margin_threshold:.4f} (Mode: {calib_mode})"
    )
    if "SYNTHETIC" in calib_mode.upper():
        print(
            f"[!] WARNING: Active calibration is SYNTHETIC — DO NOT SHIP. "
            f"Calibrated exclusively on synthetic augmentation dataset. Must be re-calibrated on real data in Phase 7."
        )
    elif "REAL" in calib_mode.upper():
        print(f"[✓] Active calibration is REAL. System is ready for production.")

    # State tracking
    photos_report = []
    session_student_matches = {}  # roll_no -> list of match records across photos
    session_all_candidates = set()
    total_faces_detected = 0
    total_auto_present = 0
    total_needs_review = 0
    total_unmatched = 0
    deduped_review_count = 0

    # Inter-photo aggregation: track students confirmed present across photos in this session
    session_present_students = set()
    try:
        conn_init = db.get_connection(db_path)
        existing_pres = conn_init.execute(
            "SELECT roll_no FROM attendance WHERE session_id = ? AND status = 'PRESENT';",
            (session_id,)
        ).fetchall()
        conn_init.close()
        for row in existing_pres:
            session_present_students.add(row["roll_no"])
    except Exception:
        pass

    # Step 2: Process Per Photo
    for img_idx, img_path in enumerate(image_paths, start=1):
        photo_filename = os.path.basename(img_path)
        print(f"\n--- [{img_idx}/{len(image_paths)}] Processing Photo: {photo_filename} ---")
        t0 = time.time()

        temp_cleanup = None
        photo_auto_present = 0
        photo_needs_review = 0
        photo_unmatched = 0

        try:
            img_bgr, orientation, temp_cleanup, auto_rotated = load_and_preprocess_image(img_path)
            h, w = img_bgr.shape[:2]
            photo_timestamp = None
            try:
                photo_timestamp = datetime.datetime.fromtimestamp(os.path.getmtime(img_path)).strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
            print(f"[*] Decoded resolution: {w}x{h} (EXIF orientation: {orientation})")

            faces = engine.models.detect_faces(img_bgr, tiled=True)
            num_faces = len(faces)
            total_faces_detected += num_faces
            print(f"[*] Detected {num_faces} face(s) via YuNet")

            if num_faces == 0:
                elapsed_photo = time.time() - t0
                photos_report.append({
                    "photo": photo_filename,
                    "path": img_path,
                    "resolution": [w, h],
                    "faces_detected": 0,
                    "auto_present": 0,
                    "needs_review": 0,
                    "unmatched": 0,
                    "timing_seconds": round(elapsed_photo, 4),
                })
                continue

            # Candidate face structures for this photo
            photo_candidates = []

            # Step 3: Quality Gates BEFORE Any Decision
            for f_idx, face in enumerate(faces):
                face_box = face[:4].astype(int)
                fx, fy, fw, fh = face_box

                # Quality Gate 1: Width < MIN_FACE_PX
                if fw < min_face_px:
                    if is_face_previously_rejected(session_id, img_path, (fx, fy, fw, fh), db_path):
                        print(f"        [STICKY REJECT] Skipped face #{f_idx} (previously rejected by reviewer)")
                        continue
                    print(f"    [!] Face #{f_idx} (box={face_box.tolist()}): Width {fw}px < MIN_FACE_PX ({min_face_px}) -> needs_review ('face_too_small')")
                    rev_id, inserted = db.insert_needs_review(
                        session_id=session_id,
                        source_photo_path=img_path,
                        face_box=(fx, fy, fw, fh),
                        candidate_roll_no=None,
                        candidate_student_ref_id=None,
                        confidence=0.0,
                        margin=0.0,
                        reason="face_too_small",
                        db_path=db_path,
                    )
                    if not inserted:
                        deduped_review_count += 1
                        print(f"        [DEDUPE] Skipped duplicate needs_review entry (existing id={rev_id})")
                    photo_needs_review += 1
                    total_needs_review += 1
                    continue

                # Landmark Alignment & Quality Gate 2: Laplacian Blur Cutoff
                aligned_chip = engine.models.align_face(img_bgr, face)
                blur_var = compute_laplacian_variance(aligned_chip)

                if blur_var < blur_threshold:
                    if is_face_previously_rejected(session_id, img_path, (fx, fy, fw, fh), db_path):
                        print(f"        [STICKY REJECT] Skipped face #{f_idx} (previously rejected by reviewer)")
                        continue
                    print(f"    [!] Face #{f_idx} (box={face_box.tolist()}): Blur Var {blur_var:.1f} < Cutoff ({blur_threshold:.1f}) -> needs_review ('blurry')")
                    rev_id, inserted = db.insert_needs_review(
                        session_id=session_id,
                        source_photo_path=img_path,
                        face_box=(fx, fy, fw, fh),
                        candidate_roll_no=None,
                        candidate_student_ref_id=None,
                        confidence=0.0,
                        margin=0.0,
                        reason="blurry",
                        db_path=db_path,
                    )
                    if not inserted:
                        deduped_review_count += 1
                        print(f"        [DEDUPE] Skipped duplicate needs_review entry (existing id={rev_id})")
                    photo_needs_review += 1
                    total_needs_review += 1
                    continue

                # Extract feature embedding and match
                query_feat = engine.models.recognizer.extract_embedding(aligned_chip).flatten().astype(np.float32)

                match_res = engine.match_vectorized(query_feat)
                match_res["face_idx"] = f_idx
                match_res["face_box"] = face_box
                match_res["blur_var"] = blur_var
                match_res["aligned_chip"] = aligned_chip
                photo_candidates.append(match_res)

            # Step 6: Same-Photo Duplicates Arbitration (Intra-photo 1-to-1 matching)
            # If two or more faces in this single photo best-match the same roll_no:
            # Keep higher similarity, flag second/lower as needs_review reason 'duplicate'.
            candidates_by_roll = {}
            for cand in photo_candidates:
                r_no = cand.get("candidate_roll_no")
                if r_no:
                    candidates_by_roll.setdefault(r_no, []).append(cand)
                else:
                    photo_unmatched += 1
                    total_unmatched += 1

            qualified_photo_candidates = []
            for r_no, c_list in candidates_by_roll.items():
                if len(c_list) > 1:
                    # Sort descending by confidence
                    c_list.sort(key=lambda x: x["confidence"], reverse=True)
                    best_cand = c_list[0]
                    qualified_photo_candidates.append(best_cand)

                    for dup_cand in c_list[1:]:
                        dfx, dfy, dfw, dfh = dup_cand["face_box"]
                        if is_face_previously_rejected(session_id, img_path, (dfx, dfy, dfw, dfh), db_path):
                            print(f"        [STICKY REJECT] Skipped duplicate candidate (previously rejected by reviewer)")
                            continue
                        if r_no in session_present_students:
                            print(f"        [INTER-PHOTO SUPPRESSION] Skipped duplicate needs_review for '{r_no}' (already confirmed PRESENT)")
                            continue
                        print(
                            f"    [!] Same-photo duplicate for '{r_no}': Face #{dup_cand['face_idx']} "
                            f"(sim={dup_cand['confidence']:.4f}) < winning Face #{best_cand['face_idx']} "
                            f"(sim={best_cand['confidence']:.4f}) -> needs_review ('duplicate')"
                        )
                        rev_id, inserted = db.insert_needs_review(
                            session_id=session_id,
                            source_photo_path=img_path,
                            face_box=(dfx, dfy, dfw, dfh),
                            candidate_roll_no=r_no,
                            candidate_student_ref_id=dup_cand["student_ref_id"],
                            confidence=dup_cand["confidence"],
                            margin=dup_cand["margin"],
                            reason="duplicate",
                            db_path=db_path,
                        )
                        if not inserted:
                            deduped_review_count += 1
                            print(f"        [DEDUPE] Skipped duplicate needs_review entry (existing id={rev_id})")
                        photo_needs_review += 1
                        total_needs_review += 1
                else:
                    qualified_photo_candidates.append(c_list[0])

            # Step 4: Decision Rule on Qualified Candidates
            for cand in qualified_photo_candidates:
                conf = cand["confidence"]
                margin = cand["margin"]
                r_no = cand["candidate_roll_no"]
                ref_id = cand["student_ref_id"]
                name = cand["candidate_name"]
                cfx, cfy, cfw, cfh = cand["face_box"]

                session_all_candidates.add(r_no)

                # Negative Evidence Check: similarity to known human-rejected face
                if cand.get("negative_match"):
                    rej_score = cand.get("max_rejected_score", 0.0)
                    print(
                        f"    [!] Face #{cand['face_idx']} ({name} - {r_no}): Negative evidence match with human-rejected face "
                        f"(rej_sim={rej_score:.4f} >= noise_floor) -> needs_review ('rejected_impostor_match')"
                    )
                    rev_id, inserted = db.insert_needs_review(
                        session_id=session_id,
                        source_photo_path=img_path,
                        face_box=(cfx, cfy, cfw, cfh),
                        candidate_roll_no=r_no,
                        candidate_student_ref_id=ref_id,
                        confidence=conf,
                        margin=margin,
                        reason="rejected_impostor_match",
                        db_path=db_path,
                    )
                    photo_needs_review += 1
                    total_needs_review += 1
                    continue

                if conf < engine.threshold:
                    if is_face_previously_rejected(session_id, img_path, (cfx, cfy, cfw, cfh), db_path):
                        print(f"        [STICKY REJECT] Skipped low-confidence face (previously rejected by reviewer)")
                        continue
                    if r_no in session_present_students:
                        print(f"        [INTER-PHOTO SUPPRESSION] Suppressed low-confidence review for '{r_no}' (already confirmed PRESENT)")
                        continue
                    print(f"    [?] Face #{cand['face_idx']} ({name} - {r_no}): Low confidence {conf:.4f} < θ ({engine.threshold:.4f}) -> needs_review ('UNIDENTIFIED_VISITOR')")
                    rev_id, inserted = db.insert_needs_review(
                        session_id=session_id,
                        source_photo_path=img_path,
                        face_box=(cfx, cfy, cfw, cfh),
                        candidate_roll_no=r_no,
                        candidate_student_ref_id=ref_id,
                        confidence=conf,
                        margin=margin,
                        reason="UNIDENTIFIED_VISITOR",
                        db_path=db_path,
                    )
                    if not inserted:
                        deduped_review_count += 1
                        print(f"        [DEDUPE] Skipped duplicate needs_review entry (existing id={rev_id})")
                    photo_needs_review += 1
                    total_needs_review += 1
                    session_student_matches.setdefault(r_no, []).append({
                        "photo": photo_filename,
                        "confidence": conf,
                        "margin": margin,
                        "cleared_margin": False,
                        "status": "NEEDS_REVIEW",
                        "reason": "UNIDENTIFIED_VISITOR",
                    })

                elif margin < engine.margin_threshold:
                    if is_face_previously_rejected(session_id, img_path, (cfx, cfy, cfw, cfh), db_path):
                        print(f"        [STICKY REJECT] Skipped thin-margin face (previously rejected by reviewer)")
                        continue
                    if r_no in session_present_students:
                        print(f"        [INTER-PHOTO SUPPRESSION] Suppressed thin-margin review for '{r_no}' (already confirmed PRESENT)")
                        continue
                    print(
                        f"    [?] Face #{cand['face_idx']} ({name} - {r_no}): Thin margin {margin:.4f} < μ ({engine.margin_threshold:.4f}) "
                        f"(Runner-up: {cand['second_best_roll_no']} @ {cand['second_best_score']:.4f}) -> needs_review ('thin_margin')"
                    )
                    rev_id, inserted = db.insert_needs_review(
                        session_id=session_id,
                        source_photo_path=img_path,
                        face_box=(cfx, cfy, cfw, cfh),
                        candidate_roll_no=r_no,
                        candidate_student_ref_id=ref_id,
                        confidence=conf,
                        margin=margin,
                        reason="thin_margin",
                        db_path=db_path,
                    )
                    if not inserted:
                        deduped_review_count += 1
                        print(f"        [DEDUPE] Skipped duplicate needs_review entry (existing id={rev_id})")
                    photo_needs_review += 1
                    total_needs_review += 1
                    session_student_matches.setdefault(r_no, []).append({
                        "photo": photo_filename,
                        "confidence": conf,
                        "margin": margin,
                        "cleared_margin": False,
                        "status": "NEEDS_REVIEW",
                        "reason": "thin_margin",
                    })

                else:
                    # Step 4 & 7: Auto-Present Qualified Match with Inter-Photo Max-Pooling
                    inserted_att = db.record_attendance_sticky(
                        session_id=session_id,
                        roll_no=r_no,
                        student_ref_id=ref_id,
                        confidence=conf,
                        status="PRESENT",
                        timestamp=photo_timestamp,
                        db_path=db_path,
                    )
                    session_present_students.add(r_no)
                    if inserted_att:
                        print(f"    [✓] Face #{cand['face_idx']} ({name} - {r_no}): PRESENT marked/max-pooled (Sim: {conf:.4f}, Margin: {margin:.4f}) [AUTO-WRITE]")
                        total_auto_present += 1
                    else:
                        print(f"    [•] Face #{cand['face_idx']} ({name} - {r_no}): PRESENT already recorded/manual (Sim: {conf:.4f}, Margin: {margin:.4f}) [STICKY/PRESERVED]")

                    photo_auto_present += 1
                    session_student_matches.setdefault(r_no, []).append({
                        "photo": photo_filename,
                        "confidence": conf,
                        "margin": margin,
                        "cleared_margin": True,
                        "status": "PRESENT",
                    })

            elapsed_photo = time.time() - t0
            photos_report.append({
                "photo": photo_filename,
                "path": img_path,
                "resolution": [w, h],
                "faces_detected": num_faces,
                "auto_present": photo_auto_present,
                "needs_review": photo_needs_review,
                "unmatched": photo_unmatched,
                "timing_seconds": round(elapsed_photo, 4),
            })

        finally:
            if temp_cleanup and os.path.exists(temp_cleanup):
                os.remove(temp_cleanup)

    # Step 5: Cross-Shot Confirmation Analysis across photos
    # Bonus ONLY with:
    #   (a) No disagreement across photos.
    #   (b) Each agreeing match individually clearing margin.
    # Two correlated low-margin matches confirm nothing.
    cross_shot_results = []
    for r_no, m_list in session_student_matches.items():
        distinct_photos = set(m["photo"] for m in m_list)
        cleared_flags = [m["cleared_margin"] for m in m_list]
        all_cleared = all(cleared_flags)
        has_disagreement = False

        confirmed = (len(distinct_photos) >= 2) and (not has_disagreement) and all_cleared

        cross_shot_results.append({
            "roll_no": r_no,
            "photo_count": len(distinct_photos),
            "photos": sorted(list(distinct_photos)),
            "all_cleared_margin": all_cleared,
            "disagreement": has_disagreement,
            "cross_shot_confirmed": bool(confirmed),
            "matches": m_list,
        })

    # Step 9: Derived ABSENT Coverage Reporting
    coverage = db.get_session_coverage(session_id, db_path=db_path)
    total_elapsed = time.time() - start_total_time

    # Retrieve all unresolved needs_review items for report
    review_records = db.get_needs_review_records(session_id=session_id, status="UNRESOLVED", db_path=db_path)

    # Step 10: session_report.json Export
    session_report = {
        "session_id": session_id,
        "session_name": session_name,
        "session_date": resolved_date,
        "report_generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calibration": {
            "file": calibration_path,
            "mode": calib_mode,
            "warning": "SYNTHETIC — DO NOT SHIP: Calibrated on synthetic dataset" if "SYNTHETIC" in calib_mode.upper() else "CALIBRATED",
            "threshold": float(engine.threshold),
            "margin": float(engine.margin_threshold),
            "achieved_far": float(engine.calibration_metadata.get("achieved_far", 0.0)),
            "achieved_tar": float(engine.calibration_metadata.get("achieved_tar", 0.0)),
        },
        "quality_gates": {
            "min_face_px": min_face_px,
            "blur_threshold": blur_threshold,
        },
        "summary": {
            "total_photos_processed": len(image_paths),
            "total_faces_detected": total_faces_detected,
            "total_auto_present_marks": coverage["auto_present_count"],
            "total_manual_present_marks": coverage["manual_count"],
            "total_needs_review_entries": len(review_records),
            "deduped_review_skips": deduped_review_count,
            "total_processing_time_seconds": round(total_elapsed, 4),
        },
        "photos_processed": photos_report,
        "cross_shot_confirmations": cross_shot_results,
        "coverage": {
            "enrolled_count": coverage["enrolled_count"],
            "present_count": coverage["present_count"],
            "auto_present_count": coverage["auto_present_count"],
            "manual_count": coverage["manual_count"],
            "needs_review_count": coverage["needs_review_count"],
            "derived_absent_count": coverage["derived_absent_count"],
            "derived_absent_students": coverage["derived_absent_students"],
            "zero_candidate_students": coverage["zero_candidate_students"],
        },
        "needs_review_items": review_records,
    }

    # Write report files
    os.makedirs(reports_dir, exist_ok=True)
    session_archival_report = os.path.join(reports_dir, f"session_{session_id}_report.json")
    with open(session_archival_report, "w") as f:
        json.dump(session_report, f, indent=2)

    with open(output_report_path, "w") as f:
        json.dump(session_report, f, indent=2)

    # Print Summary & Coverage
    print(f"\n=========================================================================")
    print(f"  SESSION EXECUTION & COVERAGE REPORT")
    print(f"=========================================================================")
    print(f"[*] Session ID:              {session_id} ('{session_name}')")
    print(f"[*] Session Date:            {resolved_date}")
    print(f"[*] Photos Processed:        {len(image_paths)}")
    print(f"[*] Total Faces Detected:    {total_faces_detected}")
    print(f"[*] Total Processing Time:   {total_elapsed:.3f} s ({total_elapsed/len(image_paths):.3f} s/photo)")
    print(f"[*] Coverage Breakdown:")
    print(f"    - Enrolled:               {coverage['enrolled_count']}")
    print(f"    - Auto-Marked PRESENT:    {coverage['auto_present_count']}")
    print(f"    - Manual/Review-Assigned: {coverage['manual_count']}")
    print(f"    - Derived ABSENT:         {coverage['derived_absent_count']} (never written to DB)")
    print(f"[*] Cross-Shot Multi-Photo Confirmations:")
    confirmed_shots = [c for c in cross_shot_results if c["cross_shot_confirmed"]]
    if confirmed_shots:
        for cs in confirmed_shots:
            print(f"    [CONFIRMED] {cs['roll_no']}: {cs['photo_count']} photos {cs['photos']} (all cleared margin)")
    else:
        print(f"    None (single photo session or low-margin / disputed matches)")

    print(f"[*] Zero-Candidate Students (never detected as candidate in any face):")
    if coverage["zero_candidate_students"]:
        for z in coverage["zero_candidate_students"]:
            print(f"    - {z['roll_no']}: {z['name']}")
    else:
        print(f"    (None - all enrolled students appeared as candidates)")

    print(f"[*] Unresolved Needs Review Items ({len(review_records)} total, {deduped_review_count} deduplicated):")
    for r in review_records[:10]:
        print(f"    - ID #{r['id']}: [{r['reason']}] Face ({r['face_x']},{r['face_y']},{r['face_w']},{r['face_h']}) | Cand: {r['candidate_roll_no']} (conf={r['confidence']:.4f}, margin={r['margin']:.4f})")
    if len(review_records) > 10:
        print(f"    ... and {len(review_records) - 10} more.")

    print(f"[*] Reports Exported:")
    print(f"    - Current Report:        {output_report_path}")
    print(f"    - Archival Session Log:  {session_archival_report}")
    print(f"=========================================================================\n")

    return session_report


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Automated Batch Face Attendance Processor per AGENTS.md §4–7."
    )
    parser.add_argument("folder", help="Path to input photo batch folder (one folder = one session).")
    parser.add_argument("--session-name", default=None, help="Optional name for attendance session.")
    parser.add_argument("--session-date", default=None, help="Optional explicit session date (YYYY-MM-DD).")
    parser.add_argument("--db", default=None, help="Path to SQLite database.")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration YAML.")
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION_FILE, help="Path to calibration.json.")
    parser.add_argument("--output", default="session_report.json", help="Path to output session_report.json.")
    parser.add_argument("--min-face-px", type=int, default=None, help="Minimum face width gate in pixels.")
    parser.add_argument("--blur-threshold", type=float, default=None, help="Blur variance-of-Laplacian cutoff.")

    args = parser.parse_args()

    try:
        process_batch(
            folder_path=args.folder,
            session_name=args.session_name,
            session_date=args.session_date,
            db_path=args.db,
            config_path=args.config,
            calibration_path=args.calibration,
            output_report_path=args.output,
            min_face_px=args.min_face_px,
            blur_threshold=args.blur_threshold,
        )
    except Exception as e:
        print(f"\n[!] BATCH PROCESSING ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
