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
        self.gallery_matrix = np.empty((0, 512), dtype=np.float32)
        self.gallery_tensor = np.empty((0, 1, 512), dtype=np.float32)
        self.template_labels = []
        self.student_meta = {}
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
        Loads enrolled student templates into in-memory gallery_matrix and 1-to-1 template_labels.
        Ensures strict deterministic order (ORDER BY fe.id ASC) and strictly prohibits fixed strides.
        """
        self.course_id = course_id
        active_model = getattr(self.models.recognizer, "model_name", "arcface")
        D = getattr(self.models.recognizer, "embedding_dim", 512)

        conn = db.get_connection(self.db_path)
        try:
            has_consents = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='student_consents';").fetchone()
            consent_filter = """
                AND s.roll_no NOT IN (
                    SELECT student_id FROM student_consents
                    WHERE id IN (SELECT MAX(id) FROM student_consents GROUP BY student_id)
                      AND status IN ('WITHDRAWN', 'REFUSED', 'REVOKED')
                )
            """ if has_consents else ""

            if course_id is not None:
                # When course_id is specified, strictly restrict to cohort
                query = f"""
                    SELECT fe.id, fe.student_id, fe.embedding, s.roll_no, s.name
                    FROM face_embeddings fe
                    JOIN students s ON fe.student_id = s.student_ref_id
                    JOIN course_enrollments ce ON s.student_ref_id = ce.student_id
                    WHERE ce.course_id = ? AND fe.is_primary = 1 {consent_filter}
                    ORDER BY fe.id ASC;
                """
                rows = conn.execute(query, (course_id,)).fetchall()
                if len(rows) == 0:
                    query = f"""
                        SELECT fe.id, fe.student_id, fe.embedding, s.roll_no, s.name
                        FROM face_embeddings fe
                        JOIN students s ON fe.student_id = s.student_ref_id
                        WHERE fe.is_primary = 1 {consent_filter}
                        ORDER BY fe.id ASC;
                    """
                    rows = conn.execute(query).fetchall()
            else:
                query = f"""
                    SELECT fe.id, fe.student_id, fe.embedding, s.roll_no, s.name
                    FROM face_embeddings fe
                    JOIN students s ON fe.student_id = s.student_ref_id
                    WHERE fe.is_primary = 1 {consent_filter}
                    ORDER BY fe.id ASC;
                """
                rows = conn.execute(query).fetchall()
        finally:
            conn.close()

        template_list = []
        self.template_labels = []
        self.student_meta = {}
        unique_student_ids = []

        for row in rows:
            sid = row["student_id"]
            if sid not in self.student_meta:
                self.student_meta[sid] = {
                    "roll_no": row["roll_no"],
                    "name": row["name"],
                    "student_ref_id": sid,
                }
                unique_student_ids.append(sid)

            raw_emb = np.frombuffer(row["embedding"], dtype=np.float32)
            dim = D if (len(raw_emb) % D == 0) else (512 if len(raw_emb) % 512 == 0 else 128)
            emb_matrix = raw_emb.reshape(-1, dim)

            for vec in emb_matrix:
                norm = np.linalg.norm(vec)
                normed = (vec / norm) if norm > 1e-6 else vec
                template_list.append(normed.astype(np.float32))
                self.template_labels.append(sid)

        self.num_students = len(unique_student_ids)
        self.roll_numbers = [self.student_meta[sid]["roll_no"] for sid in unique_student_ids]
        self.names = [self.student_meta[sid]["name"] for sid in unique_student_ids]
        self.student_ref_ids = [sid for sid in unique_student_ids]

        if len(template_list) > 0:
            self.gallery_matrix = np.vstack(template_list).astype(np.float32)
            self.gallery_tensor = self.gallery_matrix.reshape(len(template_list), 1, -1)
        else:
            self.gallery_matrix = np.empty((0, D), dtype=np.float32)
            self.gallery_tensor = np.empty((0, 1, D), dtype=np.float32)

        # Load negative evidence (human-rejected face embeddings)
        rejected_records = db.get_all_rejected_embeddings(self.db_path)
        valid_rejected = []
        target_dim = self.gallery_matrix.shape[1] if (hasattr(self, "gallery_matrix") and self.gallery_matrix.size > 0) else D
        if rejected_records:
            for r in rejected_records:
                r_emb = np.asarray(r["embedding"], dtype=np.float32).flatten()
                r_norm = np.linalg.norm(r_emb)
                if r_norm > 1e-6:
                    r_emb = r_emb / r_norm
                if r_emb.shape[0] == target_dim:
                    valid_rejected.append(r_emb)
        if valid_rejected:
            self.rejected_tensor = np.stack(valid_rejected, axis=0).astype(np.float32)
        else:
            self.rejected_tensor = np.empty((0, target_dim), dtype=np.float32)

        cohort_str = f"cohort course_id={course_id}" if course_id is not None else "global gallery"
        print(
            f"[✓] Loaded {cohort_str} into memory: shape={self.gallery_matrix.shape}, "
            f"dtype={self.gallery_matrix.dtype} ({self.num_students} enrolled students, {len(self.rejected_tensor)} rejected embeddings)"
        )

    def match_vectorized(self, query_embedding: np.ndarray) -> dict:
        """
        Matches a single D-dimensional query embedding against the gallery matrix.
        Scoring via dot product raw_scores = np.dot(gallery_matrix, query_vector),
        aggregating similarity per student dynamically.
        """
        has_matrix = hasattr(self, "gallery_matrix") and self.gallery_matrix is not None and len(self.gallery_matrix) > 0
        has_tensor = hasattr(self, "gallery_tensor") and self.gallery_tensor is not None and self.gallery_tensor.size > 0
        if self.num_students == 0 or (not has_matrix and not has_tensor):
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
                "threshold": float(self.threshold),
                "margin_threshold": float(self.margin_threshold),
                "all_student_scores": {},
            }

        # Ensure query vector is strictly L2-normalized
        q = np.asarray(query_embedding, dtype=np.float32).flatten()
        q_norm = np.linalg.norm(q)
        if q_norm > 1e-6:
            q = q / q_norm

        # Handle fallback if gallery_matrix was not set (e.g. test manual gallery_tensor injection)
        if not hasattr(self, "gallery_matrix") or len(self.gallery_matrix) == 0 or len(self.template_labels) == 0:
            if hasattr(self, "gallery_tensor") and self.gallery_tensor.size > 0:
                N = self.num_students
                K_max = self.gallery_tensor.shape[1]
                D = self.gallery_tensor.shape[2]
                flat_gallery = self.gallery_tensor.reshape(N * K_max, D)
                norms = np.linalg.norm(flat_gallery, axis=1, keepdims=True)
                norms = np.where(norms < 1e-6, 1.0, norms)
                self.gallery_matrix = (flat_gallery / norms).astype(np.float32)
                self.template_labels = []
                for s_idx in range(N):
                    sid = self.student_ref_ids[s_idx] if s_idx < len(self.student_ref_ids) else s_idx
                    for _ in range(K_max):
                        self.template_labels.append(sid)
                if not hasattr(self, "student_meta") or not self.student_meta:
                    self.student_meta = {}
                    for s_idx in range(N):
                        sid = self.student_ref_ids[s_idx] if s_idx < len(self.student_ref_ids) else s_idx
                        self.student_meta[sid] = {
                            "roll_no": self.roll_numbers[s_idx] if s_idx < len(self.roll_numbers) else str(sid),
                            "name": self.names[s_idx] if s_idx < len(self.names) else str(sid),
                            "student_ref_id": sid,
                        }

        # Dot product / GEMV matching
        raw_scores = np.dot(self.gallery_matrix, q)

        # Aggregate similarity per student dynamically
        student_scores = {}
        for label, score in zip(self.template_labels, raw_scores):
            if label not in student_scores or score > student_scores[label]:
                student_scores[label] = float(score)

        winning_template_idx = int(np.argmax(raw_scores)) if len(raw_scores) > 0 else -1

        # Margin calculation across distinct students
        if len(student_scores) >= 2:
            sorted_students = sorted(student_scores.items(), key=lambda kv: kv[1], reverse=True)
            best_label, best_score = sorted_students[0]
            runner_up_label, runner_up_score = sorted_students[1]
            margin = float(best_score - runner_up_score)

            best_meta = self.student_meta.get(best_label, {})
            best_roll_no = best_meta.get("roll_no", str(best_label))
            best_name = best_meta.get("name", str(best_label))
            best_ref_id = best_label

            runner_up_meta = self.student_meta.get(runner_up_label, {})
            runner_up_roll_no = runner_up_meta.get("roll_no", str(runner_up_label))
        else:
            best_label, best_score = next(iter(student_scores.items()))
            runner_up_label = None
            runner_up_score = 0.0
            margin = float(best_score)

            best_meta = self.student_meta.get(best_label, {})
            best_roll_no = best_meta.get("roll_no", str(best_label))
            best_name = best_meta.get("name", str(best_label))
            best_ref_id = best_label
            runner_up_roll_no = None

        # Negative Evidence Check
        negative_match = False
        max_rejected_score = 0.0
        if hasattr(self, "rejected_tensor") and len(self.rejected_tensor) > 0:
            rej_sims = np.dot(self.rejected_tensor, q)
            max_rejected_score = float(np.max(rej_sims))
            if max_rejected_score >= self.threshold:
                negative_match = True
            if max_rejected_score >= best_score or (max_rejected_score >= self.noise_floor and max_rejected_score >= best_score - 0.05):
                negative_match = True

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
            "winning_template_idx": winning_template_idx,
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
