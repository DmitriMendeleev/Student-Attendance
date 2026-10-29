"""
eval/benchmark_recognizers.py
Offline Benchmark Harness: SFace 128-d vs. MobileFaceNet-ArcFace 512-d.

Evaluates:
  1. Inference Latency: Average extraction time per 112x112 chip over 100 runs.
  2. Cross-Identity Separation (Noise Floor): Re-embeds all 83 enrolled students'
     thumbnail chips into 512-d vectors. Evaluates all 3,403 cross-identity pairs:
     mean, std, max impostor similarity, and noise floor (mu + 3*sigma).
  3. Ground-Truth Human Review Separation: Evaluates discrimination on genuine
     assignments and human-rejected impostors.
"""

import os
import sys
import time
import sqlite3
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import get_models
from recognizers.sface import SFaceRecognizer
from recognizers.arcface import ArcFaceRecognizer


def benchmark_latency(sface: SFaceRecognizer, arcface: ArcFaceRecognizer, num_iterations: int = 100):
    print("\n" + "=" * 80)
    print("  1. INFERENCE LATENCY BENCHMARK (112x112 Face Chip, N=100 runs)")
    print("=" * 80)

    # Synthetic 112x112 face chip
    dummy_chip = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)

    # Warmup
    for _ in range(15):
        _ = sface.extract_embedding(dummy_chip)
        _ = arcface.extract_embedding(dummy_chip)

    # SFace benchmark
    t0 = time.perf_counter()
    for _ in range(num_iterations):
        _ = sface.extract_embedding(dummy_chip)
    t_sface = (time.perf_counter() - t0) / num_iterations * 1000.0

    # ArcFace benchmark
    t0 = time.perf_counter()
    for _ in range(num_iterations):
        _ = arcface.extract_embedding(dummy_chip)
    t_arcface = (time.perf_counter() - t0) / num_iterations * 1000.0

    print(f"{'Model Architecture':<30} | {'Dim':<6} | {'Avg Latency (ms)':<18} | {'Throughput (chips/sec)':<22}")
    print("-" * 80)
    print(f"{'SFace (OpenCV SF)':<30} | {sface.embedding_dim:<6} | {t_sface:>15.2f} ms | {1000.0 / t_sface:>19.1f} fps")
    print(f"{'MobileFaceNet-ArcFace (OpenCV DNN)':<30} | {arcface.embedding_dim:<6} | {t_arcface:>15.2f} ms | {1000.0 / t_arcface:>19.1f} fps")
    print("-" * 80)

    return {"sface_ms": t_sface, "arcface_ms": t_arcface}


def benchmark_noise_floor_83_students(sface: SFaceRecognizer, arcface: ArcFaceRecognizer, db_path="attendance.db"):
    print("\n" + "=" * 80)
    print("  2. CROSS-IDENTITY NOISE FLOOR & SEPARATION (83 Students, 3,403 Pairs)")
    print("=" * 80)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT student_ref_id, roll_no, name, thumbnail FROM students WHERE thumbnail IS NOT NULL").fetchall()
    conn.close()

    if len(rows) < 2:
        raise RuntimeError("Not enough student thumbnails in attendance.db to run cross-identity benchmark.")

    print(f"[*] Loaded {len(rows)} student records with stored 112x112 thumbnail chips.")

    student_data = []
    for r in rows:
        chip = cv2.imdecode(np.frombuffer(r["thumbnail"], np.uint8), cv2.IMREAD_COLOR)
        if chip is not None:
            student_data.append({
                "ref_id": r["student_ref_id"],
                "roll_no": r["roll_no"],
                "name": r["name"],
                "chip": chip,
            })

    N = len(student_data)
    total_pairs = (N * (N - 1)) // 2
    print(f"[*] Re-embedding {N} students into SFace (128-d) and ArcFace (512-d)...")

    sface_embs = []
    arcface_embs = []
    for s in student_data:
        sf_vec = sface.extract_embedding(s["chip"])
        af_vec = arcface.extract_embedding(s["chip"])
        sface_embs.append(sf_vec)
        arcface_embs.append(af_vec)

    S = np.stack(sface_embs, axis=0)      # (N, 128)
    A = np.stack(arcface_embs, axis=0)    # (N, 512)

    # Full pairwise similarity matrices via GEMM
    sim_matrix_sface = S @ S.T
    sim_matrix_arcface = A @ A.T

    # Extract upper triangle off-diagonal (distinct pairs)
    triu_idx = np.triu_indices(N, k=1)
    sface_pairs = sim_matrix_sface[triu_idx]
    arcface_pairs = sim_matrix_arcface[triu_idx]

    sf_mean, sf_std = float(np.mean(sface_pairs)), float(np.std(sface_pairs))
    sf_max = float(np.max(sface_pairs))
    sf_noise_floor = sf_mean + 3.0 * sf_std

    af_mean, af_std = float(np.mean(arcface_pairs)), float(np.std(arcface_pairs))
    af_max = float(np.max(arcface_pairs))
    af_noise_floor = af_mean + 3.0 * af_std

    print(f"\n{'Metric (Cross-Identity / Impostor)':<35} | {'SFace (128-d)':<18} | {'ArcFace (512-d)':<18} | {'Delta':<10}")
    print("-" * 80)
    print(f"{'Mean Similarity (mu)':<35} | {sf_mean:>18.4f} | {af_mean:>18.4f} | {af_mean - sf_mean:>+9.4f}")
    print(f"{'Std Deviation (sigma)':<35} | {sf_std:>18.4f} | {af_std:>18.4f} | {af_std - sf_std:>+9.4f}")
    print(f"{'Noise Floor (mu + 3*sigma)':<35} | {sf_noise_floor:>18.4f} | {af_noise_floor:>18.4f} | {af_noise_floor - sf_noise_floor:>+9.4f}")
    print(f"{'Max Impostor Cosine Similarity':<35} | {sf_max:>18.4f} | {af_max:>18.4f} | {af_max - sf_max:>+9.4f}")
    print("-" * 80)

    # Percentage of pairs exceeding 0.40
    sf_high = float(np.mean(sface_pairs >= 0.40)) * 100.0
    af_high = float(np.mean(arcface_pairs >= 0.40)) * 100.0
    print(f"{'Pairs with Cosine >= 0.40':<35} | {sf_high:>17.2f}% | {af_high:>17.2f}% | {af_high - sf_high:>+8.2f}%")

    # Percentage of pairs exceeding 0.50
    sf_very_high = float(np.mean(sface_pairs >= 0.50)) * 100.0
    af_very_high = float(np.mean(arcface_pairs >= 0.50)) * 100.0
    print(f"{'Pairs with Cosine >= 0.50':<35} | {sf_very_high:>17.2f}% | {af_very_high:>17.2f}% | {af_very_high - sf_very_high:>+8.2f}%")
    print("=" * 80)

    return {
        "sface": {"mean": sf_mean, "std": sf_std, "max": sf_max, "noise_floor": sf_noise_floor},
        "arcface": {"mean": af_mean, "std": af_std, "max": af_max, "noise_floor": af_noise_floor},
        "total_pairs": total_pairs,
    }


def benchmark_ground_truth_decisions(sface: SFaceRecognizer, arcface: ArcFaceRecognizer, db_path="attendance.db"):
    print("\n" + "=" * 80)
    print("  3. HUMAN REVIEW DECISION SEPARATION (Phase 1 Ground Truth Cases)")
    print("=" * 80)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    # 1. Genuine Human Assigned Reviews
    resolved_rows = conn.execute("""
        SELECT nr.id, nr.source_photo_path, nr.face_x, nr.face_y, nr.face_w, nr.face_h,
               nr.resolved_roll_no, s.thumbnail
        FROM needs_review nr
        JOIN students s ON nr.resolved_roll_no = s.roll_no
        WHERE nr.status = 'RESOLVED' AND nr.resolved_roll_no IS NOT NULL
        LIMIT 5;
    """).fetchall()

    print(f"[*] Evaluating Genuine Human Assignments ({len(resolved_rows)} cases):")
    genuine_scores_sface = []
    genuine_scores_arcface = []

    models = get_models()

    for r in resolved_rows:
        img_p = r["source_photo_path"]
        if not os.path.exists(img_p):
            continue
        im = cv2.imread(img_p)
        if im is None:
            continue
        # Crop review face
        fx, fy, fw, fh = r["face_x"], r["face_y"], r["face_w"], r["face_h"]
        if fx == 0 and fy == 0:
            query_chip = im
        else:
            query_chip = im[fy:fy+fh, fx:fx+fw]

        if query_chip.size == 0:
            continue

        target_chip = cv2.imdecode(np.frombuffer(r["thumbnail"], np.uint8), cv2.IMREAD_COLOR)
        if target_chip is None:
            continue

        sf_sim = sface.compute_similarity(
            sface.extract_embedding(query_chip),
            sface.extract_embedding(target_chip)
        )
        af_sim = arcface.compute_similarity(
            arcface.extract_embedding(query_chip),
            arcface.extract_embedding(target_chip)
        )
        genuine_scores_sface.append(sf_sim)
        genuine_scores_arcface.append(af_sim)
        print(f"    - Case #{r['id']} (Roll {r['resolved_roll_no']}): SFace Sim = {sf_sim:.4f} | ArcFace Sim = {af_sim:.4f}")

    # 2. Impostor Rejected Embeddings
    rejected_rows = conn.execute("SELECT * FROM rejected_embeddings").fetchall()
    print(f"\n[*] Evaluating Human Rejected Impostors ({len(rejected_rows)} cases):")
    impostor_scores_sface = []
    impostor_scores_arcface = []

    # Get sample enrolled student thumbnail
    sample_student = conn.execute("SELECT roll_no, thumbnail FROM students WHERE thumbnail IS NOT NULL LIMIT 1").fetchone()

    for r in rejected_rows:
        source_p = r["source_photo_path"]
        if not source_p or not os.path.exists(source_p):
            continue
        im = cv2.imread(source_p)
        if im is None:
            continue
        faces = models.detect_faces_single(im)
        if len(faces) == 0:
            continue
        crop = models.align_face(im, faces[0])

        target_chip = cv2.imdecode(np.frombuffer(sample_student["thumbnail"], np.uint8), cv2.IMREAD_COLOR)
        if target_chip is None:
            continue

        sf_sim = sface.compute_similarity(
            sface.extract_embedding(crop),
            sface.extract_embedding(target_chip)
        )
        af_sim = arcface.compute_similarity(
            arcface.extract_embedding(crop),
            arcface.extract_embedding(target_chip)
        )
        impostor_scores_sface.append(sf_sim)
        impostor_scores_arcface.append(af_sim)
        print(f"    - Impostor #{r['id']} ({r['reason']}): SFace Sim = {sf_sim:.4f} | ArcFace Sim = {af_sim:.4f}")

    conn.close()

    print("\n" + "-" * 80)
    print(f"{'Decision Set':<25} | {'SFace Mean Similarity':<22} | {'ArcFace Mean Similarity':<22}")
    print("-" * 80)
    if genuine_scores_sface:
        print(f"{'Genuine Match (Target)':<25} | {np.mean(genuine_scores_sface):>20.4f} | {np.mean(genuine_scores_arcface):>20.4f}")
    if impostor_scores_sface:
        print(f"{'Impostor Reject (Target)':<25} | {np.mean(impostor_scores_sface):>20.4f} | {np.mean(impostor_scores_arcface):>20.4f}")
        # Margin of separation between genuine and impostor
        sf_sep = np.mean(genuine_scores_sface) - np.mean(impostor_scores_sface)
        af_sep = np.mean(genuine_scores_arcface) - np.mean(impostor_scores_arcface)
        print(f"{'Separation Gap (Delta)':<25} | {sf_sep:>20.4f} | {af_sep:>20.4f}")
    print("=" * 80)


def main():
    sface = SFaceRecognizer(model_path="models/face_recognition_sface_2021dec.onnx")
    arcface = ArcFaceRecognizer(model_path="models/w600k_mbf.onnx")

    latency_res = benchmark_latency(sface, arcface, num_iterations=100)
    noise_res = benchmark_noise_floor_83_students(sface, arcface, db_path="attendance.db")
    gt_res = benchmark_ground_truth_decisions(sface, arcface, db_path="attendance.db")


if __name__ == "__main__":
    main()
