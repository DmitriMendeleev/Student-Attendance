"""
recognizers/base.py
Abstract base class defining the face recognition model interface.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseFaceRecognizer(ABC):
    """
    Abstract interface for face recognition feature extractors.
    All recognizer implementations (SFace, ArcFace, AdaFace, etc.)
    must conform to this contract.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the recognition model architecture (e.g. 'sface', 'arcface')."""
        pass

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Version or checkpoint tag of the model (e.g. '2021dec', 'r50_v1')."""
        pass

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the output embedding vector (e.g. 128, 512)."""
        pass

    @property
    @abstractmethod
    def distance_metric(self) -> str:
        """Primary distance/similarity metric used for matching ('cosine' or 'l2')."""
        pass

    @abstractmethod
    def extract_embedding(self, face_chip: np.ndarray) -> np.ndarray:
        """
        Extracts an L2-normalized 1D feature embedding vector from an aligned face chip.

        Args:
            face_chip: np.ndarray of shape (H, W, 3) in BGR color space.
                       Usually 112x112 px aligned face image.
        Returns:
            np.ndarray of shape (embedding_dim,), dtype float32, with unit L2 norm.
        """
        pass

    @abstractmethod
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Computes pairwise similarity between two embeddings using the model's metric.
        For 'cosine', returns dot product in range [-1, 1].
        """
        pass
