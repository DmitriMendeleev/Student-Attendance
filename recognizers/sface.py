"""
recognizers/sface.py
SFace recognition model implementation adhering to BaseFaceRecognizer interface.
"""

import os
import cv2
import numpy as np
from recognizers.base import BaseFaceRecognizer


class SFaceRecognizer(BaseFaceRecognizer):
    """
    OpenCV SFace 128-dimensional face recognizer.
    Wraps cv2.FaceRecognizerSF providing the BaseFaceRecognizer contract
    alongside backward-compatible methods (.feature, .alignCrop, .match).
    """

    def __init__(self, model_path: str = None, sface_instance: cv2.FaceRecognizerSF = None):
        if sface_instance is not None:
            self._sface = sface_instance
        elif model_path is not None and os.path.exists(model_path):
            self._sface = cv2.FaceRecognizerSF.create(model=model_path, config="")
        else:
            raise ValueError(f"SFaceRecognizer requires valid model_path or sface_instance. Given: {model_path}")

    @property
    def model_name(self) -> str:
        return "sface"

    @property
    def model_version(self) -> str:
        return "2021dec"

    @property
    def embedding_dim(self) -> int:
        return 128

    @property
    def distance_metric(self) -> str:
        return "cosine"

    def extract_embedding(self, face_chip: np.ndarray) -> np.ndarray:
        """
        Extracts 128-d L2-normalized float32 embedding vector from aligned 112x112 face chip.
        """
        if face_chip is None or face_chip.size == 0:
            raise ValueError("face_chip cannot be None or empty.")

        raw = self._sface.feature(face_chip).flatten().astype(np.float32)
        norm = np.linalg.norm(raw)
        if norm > 1e-6:
            return raw / norm
        return raw

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Computes cosine similarity between two 128-d unit vectors.
        """
        f1 = embedding1.reshape(1, -1)
        f2 = embedding2.reshape(1, -1)
        return float(self._sface.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))

    # Backward-compatible API delegates matching cv2.FaceRecognizerSF
    def alignCrop(self, image: np.ndarray, face_box: np.ndarray) -> np.ndarray:
        return self._sface.alignCrop(image, face_box)

    def feature(self, face_chip: np.ndarray) -> np.ndarray:
        return self._sface.feature(face_chip)

    def match(self, f1: np.ndarray, f2: np.ndarray, metric: int = cv2.FaceRecognizerSF_FR_COSINE) -> float:
        return float(self._sface.match(f1, f2, metric))
