"""
recognizers/arcface.py
MobileFaceNet-ArcFace 512-dimensional face recognizer using OpenCV DNN.
"""

import os
import cv2
import numpy as np
from recognizers.base import BaseFaceRecognizer


class ArcFaceRecognizer(BaseFaceRecognizer):
    """
    MobileFaceNet-ArcFace 512-dimensional face recognizer.
    Loads ONNX weights via OpenCV DNN (zero extra pip dependencies).
    Standardizes input face chips to 112x112 RGB normalized via (X - 127.5) / 127.5.
    Outputs L2-normalized 512-dimensional float32 feature vectors.
    """

    def __init__(self, model_path: str = "models/w600k_mbf.onnx"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ArcFace ONNX model not found at: {model_path}")

        self._model_path = model_path
        self._net = cv2.dnn.readNetFromONNX(model_path)
        # Configure OpenCV DNN backend/target for optimal CPU execution
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @property
    def model_name(self) -> str:
        return "arcface"

    @property
    def model_version(self) -> str:
        return "w600k_mbf"

    @property
    def embedding_dim(self) -> int:
        return 512

    @property
    def distance_metric(self) -> str:
        return "cosine"

    def extract_embedding(self, face_chip: np.ndarray) -> np.ndarray:
        """
        Extracts 512-dimensional L2-normalized float32 embedding vector from aligned 112x112 face chip.
        Preprocesses BGR image via (X - 127.5) / 127.5 with BGR->RGB channel swap.
        """
        if face_chip is None or face_chip.size == 0:
            raise ValueError("face_chip cannot be None or empty.")

        # Ensure chip is 112x112
        if face_chip.shape[0] != 112 or face_chip.shape[1] != 112:
            face_chip = cv2.resize(face_chip, (112, 112), interpolation=cv2.INTER_LINEAR)

        blob = cv2.dnn.blobFromImage(
            image=face_chip,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False
        )

        self._net.setInput(blob)
        raw_feat = self._net.forward().flatten().astype(np.float32)

        norm = np.linalg.norm(raw_feat)
        if norm > 1e-6:
            return raw_feat / norm
        return raw_feat

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Computes cosine similarity (dot product of L2-normalized vectors) in range [-1.0, 1.0].
        """
        return float(np.dot(embedding1.flatten(), embedding2.flatten()))

    def feature(self, face_chip: np.ndarray) -> np.ndarray:
        """Backward-compatible alias matching cv2.FaceRecognizerSF.feature signature."""
        return self.extract_embedding(face_chip).reshape(1, -1)
