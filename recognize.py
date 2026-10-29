#!/usr/bin/env python3
"""
recognize.py
Phase 4: Runtime Vectorized Face Recognition Engine.

Features:
  1. In-memory Gallery Tensor of shape (N, 5, 128) float32 loaded from SQLite BLOBs.
  2. Per query: all N x 5 cosine similarities evaluated in ONE vectorized NumPy BLAS dot product.
  3. Max per student gives (N,) scores.
  4. Margin = best score minus second-best DISTINCT student's score.
  5. Strictly zero Python loops over students or templates during matching.
  6. Integration with calibration.json for empirical threshold and margin evaluation.
  7. Consistent alignment via alignCrop (identical to enroll.py).
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2

import db
from models import get_models

DEFAULT_CALIBRATION_FILE = "calibration.json"
FALLBACK_THRESHOLD = 0.40
FALLBACK_MARGIN = 0.05


class RecognitionEngine:
    """
    High-performance face recognition engine.
    Loads all enrolled students into an in-memory (N, 5, 128) float32 tensor
    and executes single-shot vectorized cosine similarity matching.
    """

    def __init__(
        self,
        db_path: str = "attendance.db",
        config_path: str = "config.yaml",
        calibration_path: str = DEFAULT_CALIBRATION_FILE,
    ):
        self.db_path = db_path
        self.config_path = config_path
        self.calibration_path = calibration_path

        self.models = get_models(config_path)

        # In-memory gallery attributes
        self.gallery_tensor = np.empty((0, 1, 512), dtype=np.float32)
        self.roll_numbers = []
        self.names = []
        self.student_ref_ids = []
        self.num_students = 0
        self.course_id = None

        # Load calibration parameters
        self.threshold = FALLBACK_THRESHOLD
        self.margin_threshold = FALLBACK_MARGIN
        self.calibration_metadata = {}
        self.load_calibration(calibration_path)

        # Load enrolled gallery from SQLite
        self.reload_gallery()

    def load_calibration(self, calibration_path: str = DEFAULT_CALIBRATION_FILE):
        """Loads empirical operating threshold and margin from config.yaml or calibration.json."""
        import yaml
        is_arcface = getattr(self.models.recognizer, "model_name", "") == "arcface"

        cfg = {}
        if hasattr(self, "config_path") and os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r") as f:
                    cfg = yaml.safe_load(f) or {}
            except Exception:
                pass

        rec_cfg = cfg.get("recognition", {})
        default_thresh = 0.50 if is_arcface else FALLBACK_THRESHOLD
        default_margin = 0.08 if is_arcface else FALLBACK_MARGIN
        default_noise = 0.3822 if is_arcface else 0.5096

        self.threshold = float(rec_cfg.get("threshold", default_thresh))
        self.margin_threshold = float(rec_cfg.get("margin_threshold", default_margin))
        self.noise_floor = float(rec_cfg.get("noise_floor", default_noise))
        self.calibration_metadata = {}

        if not is_arcface and os.path.exists(calibration_path):
            try:
                with open(calibration_path, "r") as f:
                    data = json.load(f)
                    calib_rec = data.get("recommended_config", {})
                    self.threshold = float(calib_rec.get("score_threshold", data.get("threshold", self.threshold)))
                    self.margin_threshold = float(calib_rec.get("margin_threshold", data.get("margin", self.margin_threshold)))
                    self.noise_floor = float(calib_rec.get("noise_floor", data.get("noise_floor", self.noise_floor)))
                    self.calibration_metadata = data
            except Exception as e:
                print(f"[!] Warning: Failed to parse calibration file '{calibration_path}': {e}", file=sys.stderr)

        print(
            f"[*] Operating parameters ({self.models.recognizer.model_name}): "
            f"Threshold={self.threshold:.4f}, Margin={self.margin_threshold:.4f}, NoiseFloor={self.noise_floor:.4f}"
        )

    def reload_gallery(self, course_id: int = None):
        """
        Loads enrolled student BLOBs from attendance.db into
        in-memory (N, K_max, D) float32 array.
        When course_id is specified, strictly restricts gallery to students enrolled in that cohort.
        Supports variable templates per student (padded with zeros for vectorization) and dynamic dimensions.
        """
        self.course_id = course_id
        active_model = self.models.recognizer.model_name
        D = self.models.recognizer.embedding_dim

        if course_id is not None:
            students = db.get_students_for_course(course_id, db_path=self.db_path, model_name=active_model)
            if len(students) == 0:
                students = db.get_students_for_course(course_id, db_path=self.db_path, model_name=None)
        else:
            students = db.get_all_students(self.db_path, model_name=active_model)
            if len(students) == 0:
                students = db.get_all_students(self.db_path, model_name=None)

        self.num_students = len(students)

        if self.num_students == 0:
            self.gallery_tensor = np.empty((0, 1, D), dtype=np.float32)
            self.roll_numbers = []
            self.names = []
            self.student_ref_ids = []
            return

        D = students[0]["embeddings"].shape[-1]

        tensors = []
        self.roll_numbers = []
        self.names = []
        self.student_ref_ids = []

        # Find maximum template count across enrolled students
        k_max = 1
        for s in students:
            emb = s["embeddings"]
            emb_arr = np.asarray(emb, dtype=np.float32)
            if emb_arr.ndim == 1:
                emb_arr = emb_arr.reshape(1, -1)
            k_max = max(k_max, emb_arr.shape[0])

        for s in students:
            emb = s["embeddings"]
            emb_arr = np.asarray(emb, dtype=np.float32)
            if emb_arr.ndim == 1:
                emb_arr = emb_arr.reshape(1, -1)

            # Ensure unit normalized along axis 1
            norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
            norms = np.where(norms < 1e-6, 1.0, norms)
            normed_emb = emb_arr / norms

            # Pad to (k_max, D) with zeros if student has fewer than k_max templates
            k_i = normed_emb.shape[0]
            if k_i < k_max:
                padded = np.zeros((k_max, D), dtype=np.float32)
                padded[:k_i] = normed_emb
                tensors.append(padded)
            else:
                tensors.append(normed_emb)

            self.roll_numbers.append(s["roll_no"])
            self.names.append(s["name"])
            self.student_ref_ids.append(s["student_ref_id"])

        # Stack into (N, K_max, D) tensor
        self.gallery_tensor = np.stack(tensors, axis=0).astype(np.float32)

        # Load negative evidence (human-rejected face embeddings)
        rejected_records = db.get_all_rejected_embeddings(self.db_path)
        valid_rejected = []
        if rejected_records:
            for r in rejected_records:
                r_emb = np.asarray(r["embedding"], dtype=np.float32).flatten()
                if r_emb.shape[0] == D:
                    valid_rejected.append(r_emb)
        if valid_rejected:
            self.rejected_tensor = np.stack(valid_rejected, axis=0).astype(np.float32)
        else:
            self.rejected_tensor = np.empty((0, D), dtype=np.float32)

        cohort_str = f"cohort course_id={course_id}" if course_id is not None else "global gallery"
        print(
            f"[✓] Loaded {cohort_str} into memory: shape={self.gallery_tensor.shape}, "
            f"dtype={self.gallery_tensor.dtype} ({self.num_students} enrolled students, {len(self.rejected_tensor)} rejected embeddings)"
        )

    def match_vectorized(self, query_embedding: np.ndarray) -> dict:
        """
        Matches a single D-dimensional query embedding against the entire in-memory gallery.
        
        Execution:
          1. Single BLAS matrix multiplication computes all N x K_max similarities at once.
          2. Max per student produces (N,) scores.
          3. Margin = best score minus second-best DISTINCT student's score.
          4. Negative Evidence: Evaluates similarity to human-rejected faces in rejected_embeddings.
          
        Constraint: ZERO Python loops over students or templates.
        
        Returns:
            dict with match decision, roll_no, name, confidence, margin, winning template,
            runner-up details, and negative evidence flags.
        """
        if self.num_students == 0:
            return {
                "match": False,
                "reason": "Gallery is empty (0 enrolled students)",
                "roll_no": None,
                "name": None,
                "student_ref_id": None,
                "candidate_roll_no": None,
                "candidate_name": None,
                "confidence": 0.0,
                "margin": 0.0,
                "winning_template_idx": -1,
                "second_best_roll_no": None,
                "second_best_score": 0.0,
                "negative_match": False,
                "max_rejected_score": 0.0,
            }

        # Ensure normalized 1D float32 array
        q = np.asarray(query_embedding, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-6:
            q = q / q_norm

        N = self.num_students
        K_max = self.gallery_tensor.shape[1]
        D = self.gallery_tensor.shape[2]

        # Step 1: All N x K_max cosine similarities in ONE vectorized operation
        flat_gallery = self.gallery_tensor.reshape(N * K_max, D)
        all_sims_flat = flat_gallery @ q  # BLAS GEMV: shape (N*K_max,)
        sims_matrix = all_sims_flat.reshape(N, K_max)  # shape (N, K_max)

        # Step 2: Max per student gives (N,) scores and winning template indices
        student_scores = np.max(sims_matrix, axis=1)  # shape (N,)
        winning_template_indices = np.argmax(sims_matrix, axis=1)  # shape (N,)

        # Step 3: Margin = best score minus second-best DISTINCT student's score
        if N >= 2:
            top2_indices = np.argpartition(student_scores, -2)[-2:]
            top2_sorted = top2_indices[np.argsort(-student_scores[top2_indices])]
            best_idx = int(top2_sorted[0])
            runner_up_idx = int(top2_sorted[1])

            best_score = float(student_scores[best_idx])
            runner_up_score = float(student_scores[runner_up_idx])
            margin = float(best_score - runner_up_score)
            winning_template = int(winning_template_indices[best_idx])

            best_roll_no = self.roll_numbers[best_idx]
            best_name = self.names[best_idx]
            best_ref_id = self.student_ref_ids[best_idx]
            runner_up_roll_no = self.roll_numbers[runner_up_idx]
        else:
            best_idx = 0
            best_score = float(student_scores[0])
            runner_up_score = 0.0
            margin = float(best_score)
            winning_template = int(winning_template_indices[0])

            best_roll_no = self.roll_numbers[0]
            best_name = self.names[0]
            best_ref_id = self.student_ref_ids[0]
            runner_up_roll_no = None

        # Step 3.5: Negative Evidence Check (against human-rejected faces)
        negative_match = False
        max_rejected_score = 0.0
        if hasattr(self, "rejected_tensor") and len(self.rejected_tensor) > 0 and self.rejected_tensor.shape[1] == D:
            rej_sims = self.rejected_tensor @ q
            max_rejected_score = float(np.max(rej_sims))
            if max_rejected_score >= self.threshold:
                negative_match = True
            # If query is closer to a rejected face than best student or above noise floor and competitive:
            if max_rejected_score >= best_score or (max_rejected_score >= self.noise_floor and max_rejected_score >= best_score - 0.05):
                negative_match = True

        # Match Decision Rule: score >= threshold AND margin >= margin_threshold AND NOT negative_match
        is_match = (best_score >= self.threshold) and (margin >= self.margin_threshold) and (not negative_match)

        return {
            "match": bool(is_match),
            "roll_no": best_roll_no if is_match else None,
            "name": best_name if is_match else None,
            "student_ref_id": best_ref_id if is_match else None,
            "candidate_roll_no": best_roll_no,
            "candidate_name": best_name,
            "confidence": best_score,
            "margin": margin,
            "winning_template_idx": winning_template,
            "second_best_roll_no": runner_up_roll_no,
            "second_best_score": runner_up_score,
            "negative_match": bool(negative_match),
            "max_rejected_score": float(max_rejected_score),
            "threshold": float(self.threshold),
            "margin_threshold": float(self.margin_threshold),
            "all_student_scores": student_scores,
        }

    def recognize_face(self, image: np.ndarray, face_box: np.ndarray) -> dict:
        """
        Full recognition path for a single detected face box in an image:
          1. Landmark alignment via models.align_face (exact alignCrop path as enroll.py).
          2. SFace 128-d feature extraction with L2 normalization.
          3. One-shot vectorized matching against gallery.
        """
        # Landmark-based alignCrop
        aligned_chip = self.models.align_face(image, face_box)

        # Feature extraction via BaseFaceRecognizer interface
        query_feat = self.models.recognizer.extract_embedding(aligned_chip)

        # Vectorized matching
        match_result = self.match_vectorized(query_feat)
        match_result["face_box"] = face_box[:4].astype(int)
        match_result["yunet_score"] = float(face_box[14])
        match_result["aligned_chip"] = aligned_chip
        return match_result

    def recognize_frame(self, image: np.ndarray, tiled: bool = True) -> list:
        """
        Detects all faces in image using YuNet (tiled sliding-window on high-res)
        and recognizes each against the gallery.
        """
        faces = self.models.detect_faces(image, tiled=tiled)
        results = []
        for face_data in faces:
            res = self.recognize_face(image, face_data)
            results.append(res)
        return results


def run_benchmark(engine: RecognitionEngine, num_queries: int = 100):
    """Benchmarks vectorized matching latency against the currently loaded gallery."""
    print("\n" + "=" * 70)
    print(f"      GALLERY RECOGNITION BENCHMARK (N = {engine.num_students} Students)")
    print("=" * 70)
    import time

    if engine.num_students == 0:
        print("[!] Cannot benchmark empty gallery.")
        return

    # Random unit query
    np.random.seed(42)
    q = np.random.randn(128).astype(np.float32)
    q = q / np.linalg.norm(q)

    # Warmup
    for _ in range(10):
        _ = engine.match_vectorized(q)

    times = []
    for _ in range(num_queries):
        t0 = time.perf_counter()
        _ = engine.match_vectorized(q)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms

    mean_ms = float(np.mean(times))
    min_ms = float(np.min(times))
    max_ms = float(np.max(times))
    p95_ms = float(np.percentile(times, 95))

    print(f"Executed {num_queries} queries:")
    print(f"  - Mean Latency:  {mean_ms:.4f} ms")
    print(f"  - Min Latency:   {min_ms:.4f} ms")
    print(f"  - Max Latency:   {max_ms:.4f} ms")
    print(f"  - 95th % Latency: {p95_ms:.4f} ms")
    print("=" * 70)


def annotate_and_save_image(image_path: str, engine: RecognitionEngine, output_path: str = None) -> str:
    """Runs multi-face recognition on an image and writes annotated output with bounding boxes."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image from '{image_path}'")

    results = engine.recognize_frame(img)
    annotated = img.copy()

    print(f"\n[*] Recognized {len(results)} face(s) in '{image_path}':")
    for idx, r in enumerate(results):
        box = r["face_box"]
        x, y, w, h = box
        matched = r["match"]
        roll_no = r["roll_no"] if matched else "UNKNOWN"
        name = r["name"] if matched else r["candidate_name"]
        conf = r["confidence"]
        margin = r["margin"]

        color = (0, 200, 0) if matched else (0, 0, 220)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

        label = f"{roll_no}: {conf:.2f} (+{margin:.2f})"
        cv2.putText(
            annotated,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        match_str = f"[MATCH: {roll_no} - {name}]" if matched else f"[REJECTED: best={name} ({conf:.2f}), margin={margin:.2f}]"
        print(f"  - Face #{idx + 1}: {match_str} Box=[x={x}, y={y}, w={w}, h={h}] Conf={conf:.4f} Margin={margin:.4f}")

    if output_path is None:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_recognized{ext}"

    cv2.imwrite(output_path, annotated)
    print(f"[✓] Saved annotated recognition preview to '{output_path}'")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Runtime Vectorized Face Recognition Engine.")
    parser.add_argument("--image", help="Path to input image for face recognition.")
    parser.add_argument("--output", default=None, help="Path to save annotated recognition output.")
    parser.add_argument("--db-path", default="attendance.db", help="Path to SQLite attendance database.")
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION_FILE, help="Path to calibration.json.")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark on in-memory gallery.")

    args = parser.parse_args()

    engine = RecognitionEngine(
        db_path=args.db_path,
        calibration_path=args.calibration,
    )

    if args.benchmark:
        run_benchmark(engine)
        return

    if args.image:
        annotate_and_save_image(args.image, engine, args.output)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
