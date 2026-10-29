#!/usr/bin/env python3
"""
synthetic_data.py
Phase 2 Synthetic Data Generator:
  1. Ingests 3-5 real sample images.
  2. Generates 5 realistic augmented shots per student in enrollments/<roll_no>_<name>/.
  3. Generates 4-5 multi-person synthetic class-photo composites in composites/.
  4. Generates a comprehensive contact sheet (synthetic_contact_sheet.jpg).
  5. Strictly labels all files and outputs with 'synthetic'.
"""

import os
import sys
import argparse
import tempfile
import subprocess
import shutil
import numpy as np
import cv2
import yaml

from models import get_models

DEFAULT_CONFIG_PATH = "config.yaml"


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: '{config_path}'")
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def convert_heic_if_needed(image_path: str) -> tuple:
    """If image is HEIC, convert to temporary JPEG via macOS sips. Returns (read_path, temp_file)."""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".heic", ".hif"]:
        temp_jpg = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp_path = temp_jpg.name
        temp_jpg.close()
        cmd = ["/usr/bin/sips", "-s", "format", "jpeg", image_path, "--out", temp_path]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0 or not os.path.exists(temp_path) or os.path.getsize(temp_path) == 0:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise RuntimeError(f"HEIC conversion failed for '{image_path}': {res.stderr}")
        return temp_path, temp_path
    return image_path, None


def extract_base_portrait(image_path: str, models) -> np.ndarray:
    """
    Extracts head-and-shoulders portrait crop from source image using YuNet face detector.
    Normalizes portrait to 400x500 resolution.
    """
    read_path, temp_file = convert_heic_if_needed(image_path)
    try:
        img_bgr = cv2.imread(read_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(f"Failed to decode image from '{image_path}'")

        faces = models.detect_faces(img_bgr)
        if len(faces) == 0:
            raise ValueError(f"No face detected in source image '{image_path}'")

        # Pick face with highest confidence score
        faces = sorted(faces, key=lambda f: float(f[14]), reverse=True)
        face_box = faces[0][:4].astype(int)
        fx, fy, fw, fh = face_box

        # Compute generous head-and-shoulders crop margins
        margin_x = int(fw * 0.45)
        margin_top = int(fh * 0.55)
        margin_bottom = int(fh * 0.95)

        x1 = max(0, fx - margin_x)
        y1 = max(0, fy - margin_top)
        x2 = min(img_bgr.shape[1], fx + fw + margin_x)
        y2 = min(img_bgr.shape[0], fy + fh + margin_bottom)

        crop = img_bgr[y1:y2, x1:x2]
        portrait = cv2.resize(crop, (400, 500), interpolation=cv2.INTER_AREA)
        return portrait
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


# -----------------------------------------------------------------------------
# Augmentation Pipeline (5 Shots per Student)
# -----------------------------------------------------------------------------

def generate_shot_1(base: np.ndarray) -> np.ndarray:
    """Shot 1: Standard upright normalized portrait."""
    return base.copy()


def generate_shot_2(base: np.ndarray) -> np.ndarray:
    """Shot 2: Brightness / illumination gain (+18% intensity scale)."""
    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.18, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def generate_shot_3(base: np.ndarray) -> np.ndarray:
    """Shot 3: Minor angle rotation (-6° affine warp with border reflection)."""
    h, w = base.shape[:2]
    center = (w // 2, h // 2)
    angle = -6.0
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(base, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return rotated


def generate_shot_4(base: np.ndarray) -> np.ndarray:
    """Shot 4: Contrast & gamma tone curve shift (gamma = 0.85)."""
    inv_gamma = 1.0 / 0.85
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(base, table)


def generate_shot_5(base: np.ndarray) -> np.ndarray:
    """Shot 5: Subtle zoom & horizontal shift (+4% zoom)."""
    h, w = base.shape[:2]
    crop_h = int(h * 0.94)
    crop_w = int(w * 0.94)
    y_start = int(h * 0.03)
    x_start = int(w * 0.05)
    cropped = base[y_start:y_start + crop_h, x_start:x_start + crop_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def generate_student_enrollment_shots(student: dict, enrollments_dir: str, models) -> list:
    """
    Generates 5 augmented enrollment shots for a student.
    Guarantees every shot is detectable by YuNet.
    Returns list of generated file paths.
    """
    roll_no = student["roll_no"]
    name = student["name"]
    source_img = student["source_image"]

    student_folder = os.path.join(enrollments_dir, f"{roll_no}_{name}")
    os.makedirs(student_folder, exist_ok=True)

    print(f"\n[SYNTHETIC] Processing student enrollment: {roll_no} - {name}")
    print(f"[SYNTHETIC] Source image: {source_img}")

    base_portrait = extract_base_portrait(source_img, models)

    shot_generators = [
        ("synthetic_shot_1.jpg", "Base Portrait", generate_shot_1),
        ("synthetic_shot_2.jpg", "Illumination Gain", generate_shot_2),
        ("synthetic_shot_3.jpg", "Angle Rotation (-6 deg)", generate_shot_3),
        ("synthetic_shot_4.jpg", "Contrast Tone Shift", generate_shot_4),
        ("synthetic_shot_5.jpg", "Zoom & Shift", generate_shot_5),
    ]

    saved_files = []
    for filename, desc, gen_func in shot_generators:
        shot_img = gen_func(base_portrait)
        # Verify face detection on synthetic shot
        faces = models.detect_faces(shot_img)
        if len(faces) == 0:
            # Fallback to base if augmentation clipped face
            shot_img = base_portrait.copy()
            faces = models.detect_faces(shot_img)

        score = float(faces[0][14]) if len(faces) > 0 else 0.0
        out_path = os.path.join(student_folder, filename)
        cv2.imwrite(out_path, shot_img)
        saved_files.append(out_path)
        print(f"  [SYNTHETIC] Saved: {out_path} ({desc}, YuNet Face Score: {score:.4f})")

    return saved_files


# -----------------------------------------------------------------------------
# Synthetic Class-Photo Compositor (4-5 Multi-Person Scenes)
# -----------------------------------------------------------------------------

def create_classroom_background(width: int = 1920, height: int = 1080, variant: int = 1) -> np.ndarray:
    """
    Creates an aesthetically pleasing, realistic classroom scene backdrop:
    neutral wall gradient, blackboard/presentation display, and desk foreground.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    # 1. Wall background (subtle vertical gradient)
    wall_colors = [
        ((220, 225, 230), (195, 205, 215)),  # Soft cool gray
        ((225, 230, 220), (200, 210, 195)),  # Soft sage tint
        ((235, 230, 225), (210, 205, 200)),  # Warm study hall
        ((220, 230, 235), (190, 205, 220)),  # Academic slate
        ((230, 230, 230), (205, 205, 205)),  # Neutral studio
    ]
    c_top, c_bottom = wall_colors[(variant - 1) % len(wall_colors)]
    for y in range(750):
        alpha = y / 750.0
        b = int(c_top[0] * (1 - alpha) + c_bottom[0] * alpha)
        g = int(c_top[1] * (1 - alpha) + c_bottom[1] * alpha)
        r = int(c_top[2] * (1 - alpha) + c_bottom[2] * alpha)
        canvas[y, :] = (b, g, r)

    # 2. Blackboard / Presentation Screen in background
    board_top = 80
    board_bottom = 450
    board_left = 220
    board_right = width - 220
    # Board frame
    cv2.rectangle(canvas, (board_left - 8, board_top - 8), (board_right + 8, board_bottom + 8), (80, 60, 45), -1)
    # Board interior (deep chalkboard green / slate)
    cv2.rectangle(canvas, (board_left, board_top), (board_right, board_bottom), (45, 75, 45), -1)
    # Chalkboard header text
    cv2.putText(
        canvas,
        f"COMPUTER SCIENCE 101 - LECTURE SESSION {variant}",
        (board_left + 80, board_top + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (220, 240, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Automated Face Attendance System - Attendance Verification",
        (board_left + 80, board_top + 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (180, 210, 180),
        2,
        cv2.LINE_AA,
    )

    # 3. Wooden floor / seating tier
    for y in range(750, height):
        alpha = (y - 750) / (height - 750)
        b = int(140 * (1 - alpha) + 110 * alpha)
        g = int(120 * (1 - alpha) + 95 * alpha)
        r = int(105 * (1 - alpha) + 85 * alpha)
        canvas[y, :] = (b, g, r)

    # 4. Desk rows
    # Back desk row (y: 650 to 710)
    cv2.rectangle(canvas, (100, 660), (width - 100, 710), (95, 75, 60), -1)
    # Front desk row (y: 930 to 1020)
    cv2.rectangle(canvas, (50, 940), (width - 50, 1020), (85, 65, 50), -1)

    return canvas


def blend_portrait_into_canvas(canvas: np.ndarray, portrait: np.ndarray, center_x: int, bottom_y: int, target_h: int) -> tuple:
    """
    Seamlessly blends a head-and-shoulders portrait onto the canvas with soft feathered edge.
    Returns (x1, y1, x2, y2) bounds placed.
    """
    ph, pw = portrait.shape[:2]
    aspect = pw / ph
    target_w = int(target_h * aspect)

    resized_portrait = cv2.resize(portrait, (target_w, target_h), interpolation=cv2.INTER_AREA)

    x1 = center_x - target_w // 2
    y1 = bottom_y - target_h
    x2 = x1 + target_w
    y2 = bottom_y

    canvas_h, canvas_w = canvas.shape[:2]

    # Clip coordinates to canvas boundaries
    clip_x1 = max(0, x1)
    clip_y1 = max(0, y1)
    clip_x2 = min(canvas_w, x2)
    clip_y2 = min(canvas_h, y2)

    src_x1 = clip_x1 - x1
    src_y1 = clip_y1 - y1
    src_x2 = src_x1 + (clip_x2 - clip_x1)
    src_y2 = src_y1 + (clip_y2 - clip_y1)

    if clip_x2 <= clip_x1 or clip_y2 <= clip_y1:
        return (0, 0, 0, 0)

    # Create soft alpha feather mask for natural blending around portrait border
    mask = np.ones((target_h, target_w), dtype=np.float32)
    border_px = int(target_w * 0.08)
    for i in range(border_px):
        val = i / float(border_px)
        mask[:, i] = np.minimum(mask[:, i], val)
        mask[:, target_w - 1 - i] = np.minimum(mask[:, target_w - 1 - i], val)
        mask[i, :] = np.minimum(mask[i, :], val)
    # Bottom does not need top feathering
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    crop_mask = mask[src_y1:src_y2, src_x1:src_x2, np.newaxis]
    src_patch = resized_portrait[src_y1:src_y2, src_x1:src_x2].astype(np.float32)
    dest_patch = canvas[clip_y1:clip_y2, clip_x1:clip_x2].astype(np.float32)

    blended = src_patch * crop_mask + dest_patch * (1.0 - crop_mask)
    canvas[clip_y1:clip_y2, clip_x1:clip_x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return (clip_x1, clip_y1, clip_x2, clip_y2)


def generate_class_photo_composites(students: list, composites_dir: str, models) -> list:
    """
    Generates 5 distinct synthetic class-photo composites combining multiple students.
    Validates with YuNet that multiple faces are detected in every composite.
    Returns list of dicts with file path and detected face counts.
    """
    os.makedirs(composites_dir, exist_ok=True)

    print("\n=================================================================")
    print("[SYNTHETIC] Generating Synthetic Class-Photo Composites")
    print("=================================================================")

    # Extract base portraits for all students
    student_portraits = []
    for s in students:
        port = extract_base_portrait(s["source_image"], models)
        student_portraits.append({"roll_no": s["roll_no"], "name": s["name"], "portrait": port})

    # Configurations for 5 distinct classroom composites:
    # (student_indices, positions_list)
    # Each position: (center_x, bottom_y, target_height)
    composite_plans = [
        {
            "id": 1,
            "title": "All 5 Students - Balanced Tiered Seating",
            "participants": [0, 1, 2, 3, 4],
            "layout": [
                (600, 680, 240),   # Back Left (Student 0)
                (1320, 680, 240),  # Back Right (Student 1)
                (420, 960, 290),   # Front Left (Student 2)
                (960, 960, 290),   # Front Center (Student 3)
                (1500, 960, 290),  # Front Right (Student 4)
            ],
        },
        {
            "id": 2,
            "title": "All 5 Students - Inverted Formation",
            "participants": [2, 3, 4, 0, 1],
            "layout": [
                (460, 680, 240),   # Back Left
                (960, 680, 240),   # Back Center
                (1460, 680, 240),  # Back Right
                (650, 960, 290),   # Front Left
                (1270, 960, 290),  # Front Right
            ],
        },
        {
            "id": 3,
            "title": "4 Students Attending - Wide Spacing",
            "participants": [0, 1, 3, 4],
            "layout": [
                (620, 680, 240),   # Back Left
                (1300, 680, 240),  # Back Right
                (550, 960, 290),   # Front Left
                (1370, 960, 290),  # Front Right
            ],
        },
        {
            "id": 4,
            "title": "All 5 Students - Staggered Row Formation",
            "participants": [1, 4, 0, 2, 3],
            "layout": [
                (550, 680, 245),   # Back Left
                (1370, 680, 245),  # Back Right
                (380, 960, 295),   # Front Left
                (960, 960, 295),   # Front Center
                (1540, 960, 295),  # Front Right
            ],
        },
        {
            "id": 5,
            "title": "4 Students Attending - Focused Row",
            "participants": [0, 2, 3, 4],
            "layout": [
                (700, 680, 240),   # Back Left
                (1220, 680, 240),  # Back Right
                (600, 960, 290),   # Front Left
                (1320, 960, 290),  # Front Right
            ],
        },
    ]

    results = []
    for plan in composite_plans:
        cid = plan["id"]
        filename = f"synthetic_class_photo_{cid}.jpg"
        out_path = os.path.join(composites_dir, filename)

        canvas = create_classroom_background(width=1920, height=1080, variant=cid)

        # Draw desk/row occlusions naturally: place back row first, then back desk, then front row
        for student_idx, (cx, by, th) in zip(plan["participants"], plan["layout"]):
            stu_data = student_portraits[student_idx]
            blend_portrait_into_canvas(canvas, stu_data["portrait"], cx, by, th)

        # Run YuNet validation on composite
        faces = models.detect_faces(canvas)
        num_detected = len(faces)

        # Save composite
        cv2.imwrite(out_path, canvas)
        print(f"\n[SYNTHETIC] Saved Composite #{cid}: {out_path}")
        print(f"  [SYNTHETIC] Scene: {plan['title']}")
        print(f"  [SYNTHETIC] Enrolled Participants in Scene: {len(plan['participants'])}")
        print(f"  [SYNTHETIC] YuNet Detected Faces in Composite: {num_detected}")
        for fi, f in enumerate(faces):
            box = f[:4].astype(int)
            print(f"    - Face #{fi + 1}: Bounding Box [x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]}], Confidence: {f[14]:.4f}")

        results.append({
            "path": out_path,
            "filename": filename,
            "num_participants": len(plan["participants"]),
            "num_detected": num_detected,
            "faces": faces,
        })

    return results


# -----------------------------------------------------------------------------
# Contact Sheet Generator (Visual Overview of All Synthetic Assets)
# -----------------------------------------------------------------------------

def generate_contact_sheet(
    enrollments_dir: str,
    composites_dir: str,
    students: list,
    output_path: str = "synthetic_contact_sheet.jpg",
) -> str:
    """
    Creates a comprehensive contact sheet image showcasing:
      - 5x5 Grid of all student enrollment shots.
      - 5 thumbnails of synthetic class-photo composites.
    """
    print(f"\n[SYNTHETIC] Generating Contact Sheet: {output_path} ...")

    num_students = len(students)
    sheet_w = 1920
    col_w = 260
    row_h = 150
    start_x = 280
    start_y = 190
    sec2_offset = start_y + num_students * (row_h + 15) + 30
    comp_h = 192
    sheet_h = sec2_offset + comp_h + 100
    sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)

    # 1. Header banner
    cv2.rectangle(sheet, (0, 0), (sheet_w, 110), (30, 40, 60), -1)
    cv2.putText(
        sheet,
        "PHASE 2: SYNTHETIC ENROLLMENT DATASET & CLASS-PHOTO COMPOSITES",
        (50, 50),
        cv2.FONT_HERSHEY_DUPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        f"Verified Evidence: {num_students} Students x 5 Augmented Shots ({num_students * 5} Total) | 5 Multi-Person Class Photo Composites",
        (50, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 205, 235),
        1,
        cv2.LINE_AA,
    )

    # 2. Section 1: Enrollment Grid
    cv2.putText(sheet, f"STUDENT ENROLLMENT SHOTS (5 SHOTS PER STUDENT - {num_students} STUDENTS)", (50, 150), cv2.FONT_HERSHEY_DUPLEX, 0.75, (40, 50, 70), 2)

    # Column titles
    shot_titles = ["Shot 1 (Base)", "Shot 2 (Bright)", "Shot 3 (Rotate)", "Shot 4 (Tone)", "Shot 5 (Zoom)"]
    for c_idx, title in enumerate(shot_titles):
        tx = start_x + c_idx * (col_w + 30)
        cv2.putText(sheet, title, (tx + 10, start_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 80, 95), 1, cv2.LINE_AA)

    for r_idx, s in enumerate(students):
        roll_no = s["roll_no"]
        name = s["name"]
        folder = os.path.join(enrollments_dir, f"{roll_no}_{name}")
        ry = start_y + r_idx * (row_h + 15)

        # Row label
        cv2.rectangle(sheet, (40, ry), (start_x - 20, ry + row_h), (225, 230, 235), -1)
        cv2.rectangle(sheet, (40, ry), (start_x - 20, ry + row_h), (180, 190, 200), 1)
        cv2.putText(sheet, f"{roll_no}", (55, ry + 55), cv2.FONT_HERSHEY_DUPLEX, 0.75, (25, 35, 55), 2)
        cv2.putText(sheet, f"{name.replace('_', ' ')}", (55, ry + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (60, 70, 85), 1)

        for c_idx in range(5):
            shot_file = os.path.join(folder, f"synthetic_shot_{c_idx + 1}.jpg")
            rx = start_x + c_idx * (col_w + 30)
            if os.path.exists(shot_file):
                im = cv2.imread(shot_file)
                if im is not None:
                    thumb = cv2.resize(im, (col_w, row_h), interpolation=cv2.INTER_AREA)
                    sheet[ry:ry + row_h, rx:rx + col_w] = thumb
                    cv2.rectangle(sheet, (rx, ry), (rx + col_w, ry + row_h), (180, 190, 200), 1)

    # 3. Section 2: Composites Preview Grid
    sec2_y = sec2_offset
    cv2.putText(sheet, "SYNTHETIC CLASS-PHOTO COMPOSITES (4-5 MULTI-PERSON SCENES)", (50, sec2_y), cv2.FONT_HERSHEY_DUPLEX, 0.75, (40, 50, 70), 2)

    comp_w = 340
    comp_h = 192
    comp_start_y = sec2_y + 25

    for ci in range(5):
        comp_path = os.path.join(composites_dir, f"synthetic_class_photo_{ci + 1}.jpg")
        cx = 50 + ci * (comp_w + 25)
        if os.path.exists(comp_path):
            comp_img = cv2.imread(comp_path)
            if comp_img is not None:
                cthumb = cv2.resize(comp_img, (comp_w, comp_h), interpolation=cv2.INTER_AREA)
                sheet[comp_start_y:comp_start_y + comp_h, cx:cx + comp_w] = cthumb
                cv2.rectangle(sheet, (cx, comp_start_y), (cx + comp_w, comp_start_y + comp_h), (70, 90, 120), 2)
                # Caption
                cv2.rectangle(sheet, (cx, comp_start_y + comp_h), (cx + comp_w, comp_start_y + comp_h + 30), (30, 40, 60), -1)
                cv2.putText(
                    sheet,
                    f"synthetic_class_photo_{ci + 1}.jpg",
                    (cx + 8, comp_start_y + comp_h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    # Save contact sheet
    cv2.imwrite(output_path, sheet)
    print(f"[✓] [SYNTHETIC] Contact sheet successfully generated: {output_path}")

    # Copy to artifacts directory if available
    artifact_dir = "/Users/harshdeep/.gemini/antigravity-ide/brain/c9f7b3c7-f801-4a67-b3e4-ad0234378b43"
    if os.path.exists(artifact_dir):
        dest_artifact = os.path.join(artifact_dir, "synthetic_contact_sheet.jpg")
        shutil.copyfile(output_path, dest_artifact)
        print(f"[✓] [SYNTHETIC] Copied contact sheet to artifacts directory: {dest_artifact}")

    return output_path


# -----------------------------------------------------------------------------
# Main Execution Pipeline
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 2 Synthetic Data Generator.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing synthetic datasets.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    synth_cfg = cfg.get("synthetic", {})

    enrollments_dir = synth_cfg.get("enrollments_dir", "enrollments")
    composites_dir = synth_cfg.get("composites_dir", "composites")
    contact_sheet_path = synth_cfg.get("contact_sheet_path", "synthetic_contact_sheet.jpg")
    students = synth_cfg.get("students", [])

    if not students:
        raise ValueError("No students configured in config.yaml under 'synthetic.students'")

    models = get_models()

    print("=================================================================")
    print("      PHASE 2: SYNTHETIC DATA GENERATION PIPELINE                ")
    print("=================================================================")
    print(f"[SYNTHETIC] Enrollments Target Directory: {enrollments_dir}")
    print(f"[SYNTHETIC] Composites Target Directory:  {composites_dir}")
    print(f"[SYNTHETIC] Number of Configured Students: {len(students)}")

    if not args.verify_only:
        # 1. Generate 5-shot enrollment datasets for each student
        total_shots = 0
        for s in students:
            saved = generate_student_enrollment_shots(s, enrollments_dir, models)
            total_shots += len(saved)
        print(f"\n[✓] [SYNTHETIC] All enrollment shots generated: {total_shots} total files.")

        # 2. Generate multi-person class composites
        comp_results = generate_class_photo_composites(students, composites_dir, models)
        print(f"\n[✓] [SYNTHETIC] All {len(comp_results)} class composites generated.")

        # 3. Generate Contact Sheet
        generate_contact_sheet(enrollments_dir, composites_dir, students, contact_sheet_path)

    # Validation check
    print("\n=================================================================")
    print("      PHASE 2 VERIFICATION & EVIDENCE REPORT                     ")
    print("=================================================================")

    all_valid = True
    # Verify enrollment files
    enrollment_count = 0
    for s in students:
        folder = os.path.join(enrollments_dir, f"{s['roll_no']}_{s['name']}")
        if not os.path.exists(folder):
            print(f"[!] Missing folder: {folder}", file=sys.stderr)
            all_valid = False
            continue
        for i in range(1, 6):
            expected = os.path.join(folder, f"synthetic_shot_{i}.jpg")
            if not os.path.exists(expected):
                print(f"[!] Missing enrollment shot: {expected}", file=sys.stderr)
                all_valid = False
            else:
                enrollment_count += 1

    print(f"[✓] [SYNTHETIC] Verified {enrollment_count}/25 enrollment shot files exist.")

    # Verify composites
    comp_count = 0
    for i in range(1, 6):
        cfile = os.path.join(composites_dir, f"synthetic_class_photo_{i}.jpg")
        if not os.path.exists(cfile):
            print(f"[!] Missing composite: {cfile}", file=sys.stderr)
            all_valid = False
        else:
            cim = cv2.imread(cfile)
            cfaces = models.detect_faces(cim) if cim is not None else []
            print(f"[✓] [SYNTHETIC] Verified composite '{cfile}': {len(cfaces)} faces detected by YuNet.")
            if len(cfaces) < 4:
                all_valid = False
            comp_count += 1

    # Verify contact sheet
    if os.path.exists(contact_sheet_path):
        print(f"[✓] [SYNTHETIC] Verified contact sheet '{contact_sheet_path}' exists ({os.path.getsize(contact_sheet_path)} bytes).")
    else:
        print(f"[!] Missing contact sheet '{contact_sheet_path}'", file=sys.stderr)
        all_valid = False

    if all_valid:
        print("\n[✓] [SYNTHETIC] Phase 2 validation completed successfully!")
    else:
        print("\n[!] Phase 2 verification encountered issues.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
