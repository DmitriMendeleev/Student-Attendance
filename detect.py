"""
detect.py
Tiled Sliding-Window Face Detection with Boundary NMS for High-Resolution Imagery.
"""

import os
import yaml
import cv2
import numpy as np


def load_capture_config(config_path: str = "config.yaml") -> dict:
    """Loads capture and tiling configuration with robust defaults."""
    defaults = {
        "tile_width": 1024,
        "tile_height": 1024,
        "overlap_fraction": 0.20,
        "nms_iou_threshold": 0.45,
        "tiling_enabled": True,
    }
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
                if cfg and "capture" in cfg:
                    cap = cfg["capture"]
                    defaults["tile_width"] = int(cap.get("tile_width", defaults["tile_width"]))
                    defaults["tile_height"] = int(cap.get("tile_height", defaults["tile_height"]))
                    defaults["overlap_fraction"] = float(cap.get("overlap_fraction", defaults["overlap_fraction"]))
                    defaults["nms_iou_threshold"] = float(cap.get("nms_iou_threshold", defaults["nms_iou_threshold"]))
                    defaults["tiling_enabled"] = bool(cap.get("tiling_enabled", defaults["tiling_enabled"]))
        except Exception:
            pass
    return defaults


def compute_tile_starts(total_length: int, tile_len: int, overlap_fraction: float) -> list:
    """
    Computes 1D tile start coordinates with guaranteed full coverage.
    Ensures the final tile snaps exactly to total_length - tile_len.
    """
    if total_length <= tile_len:
        return [0]

    step = max(1, int(round(tile_len * (1.0 - overlap_fraction))))
    starts = []
    pos = 0
    while pos + tile_len < total_length:
        starts.append(pos)
        pos += step

    # Snap final boundary tile
    starts.append(max(0, total_length - tile_len))
    return sorted(list(set(starts)))


def translate_face_coordinates(face_or_faces: np.ndarray, x_offset: int, y_offset: int) -> np.ndarray:
    """
    Translates YuNet detection coordinates from tile-relative to global image space.
    Accurately shifts bbox (x, y) and all 5 facial landmark pairs (re, le, nt, rc, lc),
    while preserving bbox width, height, and detection confidence score.
    Supports both 1D (15,) and 2D (N, 15) arrays.
    """
    if face_or_faces is None or len(face_or_faces) == 0:
        return face_or_faces

    res = np.array(face_or_faces, copy=True, dtype=np.float32)
    landmark_x_indices = [4, 6, 8, 10, 12]

    if res.ndim == 1:
        res[0] += x_offset
        res[1] += y_offset
        for k in landmark_x_indices:
            res[k] += x_offset
            res[k + 1] += y_offset
    elif res.ndim == 2:
        res[:, 0] += x_offset
        res[:, 1] += y_offset
        for k in landmark_x_indices:
            res[:, k] += x_offset
            res[:, k + 1] += y_offset

    return res


def apply_nms_detections(faces: np.ndarray, iou_threshold: float = 0.45) -> np.ndarray:
    """
    Applies Non-Maximum Suppression (NMS) across detections from overlapping tiles.
    Eliminates redundant detections at tile boundaries, keeping the detection with
    the highest confidence score.
    """
    if faces is None or len(faces) <= 1:
        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    boxes = [[int(round(f[0])), int(round(f[1])), int(round(f[2])), int(round(f[3]))] for f in faces]
    scores = [float(f[14]) for f in faces]

    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes,
        scores=scores,
        score_threshold=0.0,
        nms_threshold=iou_threshold
    )

    if len(indices) == 0:
        return np.empty((0, 15), dtype=np.float32)

    keep_idx = np.array(indices).flatten()
    return faces[keep_idx]


def detect_faces_tiled(
    image: np.ndarray,
    models,
    tile_width: int = None,
    tile_height: int = None,
    overlap_fraction: float = None,
    nms_iou_threshold: float = None,
    tiling_enabled: bool = None,
) -> np.ndarray:
    """
    Performs sliding-window tiled detection using YuNet.
    
    1. If tiling is disabled or image dimensions <= tile dimensions:
       Falls back cleanly to single-pass detection on the entire image.
    2. For high-resolution images:
       Extracts sliding tiles with configured overlap, detects faces on each tile,
       translates all coordinates precisely back to global frame coordinates,
       and performs boundary NMS deduplication.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is None or empty.")

    cfg = load_capture_config()
    tile_w = tile_width if tile_width is not None else cfg["tile_width"]
    tile_h = tile_height if tile_height is not None else cfg["tile_height"]
    overlap = overlap_fraction if overlap_fraction is not None else cfg["overlap_fraction"]
    nms_thresh = nms_iou_threshold if nms_iou_threshold is not None else cfg["nms_iou_threshold"]
    enabled = tiling_enabled if tiling_enabled is not None else cfg["tiling_enabled"]

    H, W = image.shape[:2]

    # Fallback to single-pass if disabled or smaller than tile dimensions
    if not enabled or (W <= tile_w and H <= tile_h):
        return models.detect_faces_single(image)

    # Compute sliding tile coordinates
    x_starts = compute_tile_starts(W, tile_w, overlap)
    y_starts = compute_tile_starts(H, tile_h, overlap)

    all_detections = []

    for y0 in y_starts:
        y1 = min(H, y0 + tile_h)
        for x0 in x_starts:
            x1 = min(W, x0 + tile_w)
            tile = image[y0:y1, x0:x1]

            tile_faces = models.detect_faces_single(tile)
            if len(tile_faces) > 0:
                translated = translate_face_coordinates(tile_faces, x0, y0)
                for f in translated:
                    all_detections.append(f)

    if len(all_detections) == 0:
        return np.empty((0, 15), dtype=np.float32)

    merged_detections = np.array(all_detections, dtype=np.float32)
    # Deduplicate via NMS across tile boundaries
    final_faces = apply_nms_detections(merged_detections, iou_threshold=nms_thresh)
    return final_faces
