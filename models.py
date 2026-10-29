"""
models.py
Thread-safe Singleton loader for OpenCV YuNet (face detector) and SFace (face recognizer).
Provides dynamic input resizing, landmark-based face alignment, 128-d embedding extraction,
and identity matching.
"""

import os
import sys
import threading
import numpy as np
import cv2
import yaml


class ModelLoader:
    """
    Thread-safe Singleton class managing YuNet and SFace model instances.
    Ensures model weights are parsed into memory exactly once per process.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, config_path: str = "config.yaml"):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(ModelLoader, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, config_path: str = "config.yaml"):
        if self._initialized:
            return

        with self._lock:
            if self._initialized:
                return

            self.config = self._load_config(config_path)

            yunet_cfg = self.config.get("models", {}).get("yunet", {})
            sface_cfg = self.config.get("models", {}).get("sface", {})

            yunet_path = yunet_cfg.get("path", "models/face_detection_yunet_2023mar.onnx")
            sface_path = sface_cfg.get("path", "models/face_recognition_sface_2021dec.onnx")

            if not os.path.exists(yunet_path):
                raise FileNotFoundError(
                    f"FATAL: YuNet model not found at '{yunet_path}'. "
                    f"Run `python download_models.py` first."
                )
            if not os.path.exists(sface_path):
                raise FileNotFoundError(
                    f"FATAL: SFace model not found at '{sface_path}'. "
                    f"Run `python download_models.py` first."
                )

            # Detector hyperparameters
            self.conf_threshold = float(yunet_cfg.get("conf_threshold", 0.8))
            self.nms_threshold = float(yunet_cfg.get("nms_threshold", 0.3))
            self.top_k = int(yunet_cfg.get("top_k", 5000))
            self.initial_input_size = tuple(yunet_cfg.get("input_size", [320, 320]))

            # Recognizer hyperparameters
            self.cosine_threshold = float(sface_cfg.get("cosine_threshold", 0.363))
            self.l2_threshold = float(sface_cfg.get("l2_threshold", 1.128))

            # Initialize OpenCV DNN models
            self.detector = cv2.FaceDetectorYN.create(
                model=yunet_path,
                config="",
                input_size=self.initial_input_size,
                score_threshold=self.conf_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )

            # SFace instance retained for landmark-based affine alignment (.alignCrop)
            raw_sface = cv2.FaceRecognizerSF.create(
                model=sface_path,
                config="",
            )
            self._aligner = raw_sface

            # Active recognizer selection
            rec_cfg = self.config.get("models", {}).get("recognizer", {})
            if isinstance(rec_cfg, str):
                active_rec = rec_cfg.lower()
            elif isinstance(rec_cfg, dict):
                active_rec = str(rec_cfg.get("active", "sface")).lower()
            else:
                active_rec = "sface"

            if active_rec == "arcface":
                from recognizers.arcface import ArcFaceRecognizer
                arcface_path = "models/w600k_mbf.onnx"
                if isinstance(rec_cfg, dict) and "path" in rec_cfg:
                    arcface_path = rec_cfg["path"]
                self.recognizer = ArcFaceRecognizer(model_path=arcface_path)
            else:
                from recognizers.sface import SFaceRecognizer
                self.recognizer = SFaceRecognizer(sface_instance=raw_sface)

            self._current_input_size = self.initial_input_size
            self._initialized = True

    def _load_config(self, config_path: str) -> dict:
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                return yaml.safe_load(f) or {}
        return {}

    def detect_faces_single(self, image: np.ndarray) -> np.ndarray:
        """
        Direct single-pass face detection using YuNet on image.
        Dynamically adjusts detector input size to match image dimensions.
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is None or empty.")

        h, w = image.shape[:2]
        if self._current_input_size != (w, h):
            self.detector.setInputSize((w, h))
            self._current_input_size = (w, h)

        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return np.empty((0, 15), dtype=np.float32)
        return faces

    def detect_faces_tiled(
        self,
        image: np.ndarray,
        tile_width: int = None,
        tile_height: int = None,
        overlap_fraction: float = None,
        nms_iou_threshold: float = None,
        tiling_enabled: bool = True,
    ) -> np.ndarray:
        """
        Performs sliding-window tiled detection using YuNet with boundary NMS.
        """
        from detect import detect_faces_tiled
        return detect_faces_tiled(
            image=image,
            models=self,
            tile_width=tile_width,
            tile_height=tile_height,
            overlap_fraction=overlap_fraction,
            nms_iou_threshold=nms_iou_threshold,
            tiling_enabled=tiling_enabled,
        )

    def detect_faces(self, image: np.ndarray, tiled: bool = False) -> np.ndarray:
        """
        Detect faces in image using YuNet.
        If tiled is True and image resolution exceeds tile dimensions,
        executes sliding-window tiled detection with boundary NMS.
        Returns:
            np.ndarray of shape (N, 15) where N is number of detected faces.
            Each row contains: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rc, y_rc, x_lc, y_lc, score]
            Returns empty array of shape (0, 15) if no face is detected.
        """
        if tiled:
            return self.detect_faces_tiled(image)
        return self.detect_faces_single(image)

    def align_face(self, image: np.ndarray, face_box: np.ndarray) -> np.ndarray:
        """
        Align and crop face using landmark-based affine transformation.
        Returns 112x112 aligned BGR face chip.
        """
        if image is None or face_box is None:
            raise ValueError("Image and face_box must be provided.")
        if hasattr(self.recognizer, "alignCrop"):
            return self.recognizer.alignCrop(image, face_box)
        return self._aligner.alignCrop(image, face_box)

    def extract_feature(self, image: np.ndarray, face_box: np.ndarray) -> np.ndarray:
        """
        Extract L2-normalized embedding vector from face.
        """
        aligned_face = self.align_face(image, face_box)
        return self.recognizer.extract_embedding(aligned_face)

    def match(self, feature1: np.ndarray, feature2: np.ndarray, metric: str = "cosine") -> float:
        """
        Compare two feature embeddings.
        metric: 'cosine' (higher is more similar)
                'l2' (lower is more similar)
        """
        if hasattr(self.recognizer, "match") and metric.lower() in ("cosine", "l2"):
            f1 = feature1.reshape(1, -1)
            f2 = feature2.reshape(1, -1)
            if metric.lower() == "cosine":
                return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))
            elif metric.lower() == "l2":
                return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_NORM_L2))
        return float(self.recognizer.compute_similarity(feature1, feature2))

    def is_same_person(self, feature1: np.ndarray, feature2: np.ndarray, metric: str = "cosine") -> bool:
        score = self.match(feature1, feature2, metric)
        if metric.lower() == "cosine":
            return score >= self.cosine_threshold
        else:
            return score <= self.l2_threshold


def get_models(config_path: str = "config.yaml") -> ModelLoader:
    """Module-level accessor for the singleton ModelLoader."""
    return ModelLoader(config_path)
