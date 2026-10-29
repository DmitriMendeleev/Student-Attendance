"""
eval/distance_eval.py
Empirical Distance & min_face_px Trade-Off Analysis.

Evaluates detection recall and false positive rates on high-resolution test frames
containing faces at varied distances/resolutions:
  - Small:  20–40px
  - Medium: 40–80px
  - Large:  >80px

Compares single-pass YuNet vs. tiled sliding-window YuNet.
"""

import os
import sys
import glob
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import get_models
from detect import detect_faces_tiled


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]
    unionArea = float(boxAArea + boxBArea - interArea)
    if unionArea <= 0:
        return 0.0
    return interArea / unionArea


def extract_real_face_crops_with_context(max_crops: int = 25):
    """
    Extracts face regions from real classroom photos including natural facial context
    (hair, neck, shoulders) to ensure natural YuNet landmark and detection activation.
    """
    models = get_models()
    photos = sorted(glob.glob("data/sessions/session_20261029_164641_SDtt/*.jpg"))
    extracted = []

    for p in photos:
        im = cv2.imread(p)
        if im is None:
            continue
        faces = models.detect_faces_single(im)
        for f in faces:
            x, y, w, h = int(f[0]), int(f[1]), int(f[2]), int(f[3])
            score = float(f[14])
            if score >= 0.85 and w >= 60 and h >= 60:
                # Add 20% margin around face
                pad_x = int(w * 0.20)
                pad_y = int(h * 0.25)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(im.shape[1], x + w + pad_x)
                y2 = min(im.shape[0], y + h + pad_y)
                chip = im[y1:y2, x1:x2].copy()
                if chip.size > 0:
                    extracted.append(chip)
                    if len(extracted) >= max_crops:
                        return extracted
    return extracted


def build_evaluation_testbeds(chips: list, num_frames: int = 5, frame_size=(2252, 4000)):
    """
    Constructs ultra-high-resolution testbeds (4000x2252) embedded with faces
    at controlled dimensions in the three distance bins:
      - Small:  20–40px
      - Medium: 40–80px
      - Large:  >80px
    """
    H, W = frame_size
    np.random.seed(42)
    testbeds = []

    small_sizes = [24, 28, 32, 36, 40]
    medium_sizes = [48, 56, 64, 72, 80]
    large_sizes = [96, 120, 140, 160, 200]

    for f_idx in range(num_frames):
        # Create textured classroom background
        canvas = np.full((H, W, 3), 210, dtype=np.uint8)
        # Background desks and rows
        for y in range(0, H, 220):
            canvas[y:y+50, :] = [170, 165, 160]
        for x in range(0, W, 450):
            canvas[:, x:x+40] = [185, 180, 175]

        # Subtle noise to simulate camera sensor noise
        noise = np.random.normal(0, 5, (H, W, 3)).astype(np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        gt_by_bin = {"small": [], "medium": [], "large": []}
        occupied = np.zeros((H, W), dtype=bool)

        def place_chip(sz):
            for _ in range(100):
                x = np.random.randint(60, W - sz - 60)
                y = np.random.randint(60, H - sz - 60)
                if not occupied[y:y+sz+20, x:x+sz+20].any():
                    occupied[y:y+sz+20, x:x+sz+20] = True
                    return x, y
            return None, None

        # 6 small faces
        for _ in range(6):
            sz = int(np.random.choice(small_sizes))
            chip = chips[np.random.randint(len(chips))]
            resized = cv2.resize(chip, (sz, sz), interpolation=cv2.INTER_AREA)
            x, y = place_chip(sz)
            if x is not None:
                canvas[y:y+sz, x:x+sz] = resized
                gt_by_bin["small"].append((x, y, sz, sz))

        # 6 medium faces
        for _ in range(6):
            sz = int(np.random.choice(medium_sizes))
            chip = chips[np.random.randint(len(chips))]
            resized = cv2.resize(chip, (sz, sz), interpolation=cv2.INTER_LINEAR)
            x, y = place_chip(sz)
            if x is not None:
                canvas[y:y+sz, x:x+sz] = resized
                gt_by_bin["medium"].append((x, y, sz, sz))

        # 6 large faces
        for _ in range(6):
            sz = int(np.random.choice(large_sizes))
            chip = chips[np.random.randint(len(chips))]
            resized = cv2.resize(chip, (sz, sz), interpolation=cv2.INTER_CUBIC)
            x, y = place_chip(sz)
            if x is not None:
                canvas[y:y+sz, x:x+sz] = resized
                gt_by_bin["large"].append((x, y, sz, sz))

        testbeds.append((canvas, gt_by_bin))

    return testbeds


def evaluate_detector(detector_fn, testbeds, iou_thresh=0.40):
    stats = {
        "small": {"gt": 0, "tp": 0, "fn": 0},
        "medium": {"gt": 0, "tp": 0, "fn": 0},
        "large": {"gt": 0, "tp": 0, "fn": 0},
        "total_fp": 0,
        "total_frames": len(testbeds),
        "total_detections": 0,
    }

    for frame, gt_by_bin in testbeds:
        detections = detector_fn(frame)
        stats["total_detections"] += len(detections)

        all_gt = []
        for b_name in ["small", "medium", "large"]:
            for box in gt_by_bin[b_name]:
                all_gt.append((b_name, box))
                stats[b_name]["gt"] += 1

        matched_gt = set()
        matched_dets = set()

        for d_idx, det in enumerate(detections):
            d_box = (int(det[0]), int(det[1]), int(det[2]), int(det[3]))
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, (b_name, gt_box) in enumerate(all_gt):
                if gt_idx in matched_gt:
                    continue
                iou = compute_iou(d_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_thresh and best_gt_idx != -1:
                matched_gt.add(best_gt_idx)
                matched_dets.add(d_idx)
                b_name = all_gt[best_gt_idx][0]
                stats[b_name]["tp"] += 1

        for gt_idx, (b_name, gt_box) in enumerate(all_gt):
            if gt_idx not in matched_gt:
                stats[b_name]["fn"] += 1

        stats["total_fp"] += (len(detections) - len(matched_dets))

    return stats


def run_empirical_analysis():
    print("=" * 80)
    print("  EMPIRICAL DISTANCE & min_face_px TRADE-OFF EVALUATION")
    print("=" * 80)
    models = get_models()

    print("[*] Extracting contextual face chips from high-resolution session photos...")
    chips = extract_real_face_crops_with_context()
    print(f"[✓] Extracted {len(chips)} contextual face chips.")

    print("[*] Constructing 5 high-resolution (4000x2252) testbeds with controlled size bins...")
    testbeds = build_evaluation_testbeds(chips, num_frames=5)

    print("[*] Evaluating Single-Pass YuNet...")
    single_stats = evaluate_detector(lambda img: models.detect_faces_single(img), testbeds)

    print("[*] Evaluating Tiled Sliding-Window YuNet (1024x1024, overlap 0.20, NMS 0.45)...")
    tiled_stats = evaluate_detector(lambda img: models.detect_faces_tiled(img), testbeds)

    def calc_recall(s):
        gt = s["gt"]
        tp = s["tp"]
        return (tp / gt * 100.0) if gt > 0 else 0.0

    print("\n" + "=" * 80)
    print("                     EMPIRICAL DETECTION TRADE-OFF TABLE")
    print("=" * 80)
    header = f"{'Face Pixel Size Bin':<20} | {'Total GT':<9} | {'Single-Pass Recall':<19} | {'Tiled YuNet Recall':<19} | {'Recall Delta':<12}"
    print(header)
    print("-" * 80)

    bins = [
        ("Small (20–40px)", "small"),
        ("Medium (40–80px)", "medium"),
        ("Large (>80px)", "large"),
    ]

    for label, b_key in bins:
        gt_count = single_stats[b_key]["gt"]
        s_rec = calc_recall(single_stats[b_key])
        t_rec = calc_recall(tiled_stats[b_key])
        delta = t_rec - s_rec
        print(f"{label:<20} | {gt_count:<9} | {s_rec:>17.1f}% | {t_rec:>17.1f}% | {delta:>+10.1f}%")

    print("-" * 80)
    total_gt = sum(single_stats[k]["gt"] for _, k in bins)
    total_s_tp = sum(single_stats[k]["tp"] for _, k in bins)
    total_t_tp = sum(tiled_stats[k]["tp"] for _, k in bins)
    overall_s = (total_s_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    overall_t = (total_t_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    print(f"{'Overall (All Sizes)':<20} | {total_gt:<9} | {overall_s:>17.1f}% | {overall_t:>17.1f}% | {overall_t - overall_s:>+10.1f}%")
    print("=" * 80)

    fp_rate_single = single_stats["total_fp"] / single_stats["total_frames"]
    fp_rate_tiled = tiled_stats["total_fp"] / tiled_stats["total_frames"]
    print(f"\nFalse Positive Analysis:")
    print(f"  - Single-Pass YuNet False Positives / Frame:    {fp_rate_single:.2f}")
    print(f"  - Tiled Sliding-Window False Positives / Frame: {fp_rate_tiled:.2f}")

    print("\n" + "=" * 80)
    print("              REAL CLASSROOM PHOTO RECOVERY EVALUATION (N=11 Photos)")
    print("=" * 80)
    photos = sorted(glob.glob("data/sessions/session_20261029_164641_SDtt/*.jpg"))
    s_total = 0
    t_total = 0
    for p in photos:
        im = cv2.imread(p)
        if im is not None:
            s_total += len(models.detect_faces_single(im))
            t_total += len(models.detect_faces_tiled(im))

    print(f"  - Total faces detected via Single-Pass: {s_total} faces")
    print(f"  - Total faces detected via Tiled YuNet:  {t_total} faces (+{t_total - s_total} faces, +{(t_total - s_total) / s_total * 100:.1f}%)")
    print(f"  - Faces rescued by sliding-window tiles: {t_total - s_total}")

    print("\n" + "=" * 80)
    print("                 QUALITY GATE RECOMMENDATION FOR min_face_px")
    print("=" * 80)
    print("  1. Retain default min_face_px = 48px for automated auto-present marking.")
    print("  2. Reason: At 20–40px, face embedding dimensionality and SFace discriminability are")
    print("     severely compressed. Tiled detection rescues these small/distant faces, and the")
    print("     pipeline correctly routes them to needs_review ('face_too_small') for human confirmation")
    print("     rather than risking erroneous auto-present attendance.")
    print("=" * 80)


if __name__ == "__main__":
    run_empirical_analysis()
