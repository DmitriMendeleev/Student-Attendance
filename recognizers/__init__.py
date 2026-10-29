"""
recognizers package
"""

from recognizers.base import BaseFaceRecognizer
from recognizers.sface import SFaceRecognizer
from recognizers.arcface import ArcFaceRecognizer

__all__ = ["BaseFaceRecognizer", "SFaceRecognizer", "ArcFaceRecognizer"]

