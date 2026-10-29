"""
eval/clustering.py
Phase 6: Unresolved Review Queue Clustering.

Clusters unassigned/low-confidence face crops in the needs_review queue using
Cosine Distance DBSCAN. Allows reviewers to bulk-assign or bulk-reject visually
similar face crops.
Strictly zero extra pip dependencies (uses pure NumPy vectorization).
"""

import os
import sys
import sqlite3
import numpy as np
import cv2
from collections import deque

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import db
from models import get_models


def dbscan_cosine(
    embeddings: np.ndarray,
    eps: float = 0.35,
    min_samples: int = 2
) -> np.ndarray:
    """
    Pure NumPy implementation of DBSCAN clustering under Cosine Distance.
    
    Args:
        embeddings: np.ndarray of shape (N, D), float32.
        eps: Maximum cosine distance (1.0 - cos_sim) to be considered in neighborhood.
             e.g., eps=0.35 corresponds to cosine similarity >= 0.65.
        min_samples: Minimum number of points required to form a dense core region.
        
    Returns:
        labels: np.ndarray of shape (N,), dtype int.
                Cluster indices >= 0, or -1 for noise.
    """
    N = embeddings.shape[0]
    if N == 0:
        return np.empty((0,), dtype=int)

    # Unit-normalize embeddings along axis 1
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-6, 1.0, norms)
    normed = embeddings / norms

    # Pairwise Cosine Distance: Dist = 1.0 - (normed @ normed.T)
    sim_matrix = normed @ normed.T
    # Numerical clip to [-1.0, 1.0]
    sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
    dist_matrix = 1.0 - sim_matrix

    labels = np.full(N, -1, dtype=int)  # -1 represents unassigned / noise
    visited = np.zeros(N, dtype=bool)
    cluster_id = 0

    for i in range(N):
        if visited[i]:
            continue
        visited[i] = True

        # Find neighbors within distance eps
        neighbors = np.where(dist_matrix[i] <= eps)[0]

        if len(neighbors) < min_samples:
            labels[i] = -1  # Mark as noise
        else:
            labels[i] = cluster_id
            queue = deque(neighbors.tolist())

            while queue:
                curr = queue.popleft()
                if not visited[curr]:
                    visited[curr] = True
                    curr_neighbors = np.where(dist_matrix[curr] <= eps)[0]
                    if len(curr_neighbors) >= min_samples:
                        queue.extend(curr_neighbors.tolist())

                if labels[curr] == -1:
                    labels[curr] = cluster_id

            cluster_id += 1

    return labels


def cluster_unresolved_review(
    db_path: str = "attendance.db",
    session_id: int = None,
    eps: float = 0.35,
    min_samples: int = 2,
    model_override = None
) -> dict:
    """
    Clusters unresolved needs_review items in database.
    
    Args:
        db_path: Path to attendance SQLite database.
        session_id: Optional session filter. If None, clusters across all unresolved items.
        eps: DBSCAN cosine distance threshold (default: 0.35, similarity >= 0.65).
        min_samples: Minimum cluster size (default: 2).
        model_override: Optional ModelLoader or ArcFaceRecognizer instance.
        
    Returns:
        dict containing:
          - total_items: int
          - num_clusters: int
          - clusters: list of cluster groupings
          - noise: list of unclustered items
    """
    conn = db.get_connection(db_path)
    try:
        if session_id is not None:
            items = conn.execute(
                """
                SELECT id, session_id, source_photo_path, face_x, face_y, face_w, face_h,
                       candidate_roll_no, confidence, margin, reason, status
                FROM needs_review
                WHERE status = 'UNRESOLVED' AND session_id = ?
                ORDER BY id ASC;
                """,
                (session_id,)
            ).fetchall()
        else:
            items = conn.execute(
                """
                SELECT id, session_id, source_photo_path, face_x, face_y, face_w, face_h,
                       candidate_roll_no, confidence, margin, reason, status
                FROM needs_review
                WHERE status = 'UNRESOLVED'
                ORDER BY id ASC;
                """,
            ).fetchall()
    finally:
        conn.close()

    if not items:
        return {
            "total_items": 0,
            "num_clusters": 0,
            "clusters": [],
            "noise": [],
        }

    models = model_override if model_override is not None else get_models()

    valid_items = []
    embeddings_list = []

    for it in items:
        photo_path = it["source_photo_path"]
        if not os.path.exists(photo_path):
            continue

        im = cv2.imread(photo_path)
        if im is None or im.size == 0:
            continue

        x = max(0, it["face_x"])
        y = max(0, it["face_y"])
        w = it["face_w"]
        h = it["face_h"]

        crop = im[y : y + h, x : x + w]
        if crop.size == 0:
            continue

        chip = cv2.resize(crop, (112, 112))
        emb = models.recognizer.extract_embedding(chip)
        embeddings_list.append(emb)
        valid_items.append(dict(it))

    if not embeddings_list:
        return {
            "total_items": len(items),
            "num_clusters": 0,
            "clusters": [],
            "noise": [dict(it) for it in items],
        }

    emb_matrix = np.stack(embeddings_list, axis=0).astype(np.float32)
    labels = dbscan_cosine(emb_matrix, eps=eps, min_samples=min_samples)

    clusters_map = {}
    noise_list = []

    for idx, (label, item) in enumerate(zip(labels, valid_items)):
        item_summary = {
            "review_id": item["id"],
            "session_id": item["session_id"],
            "source_photo": os.path.basename(item["source_photo_path"]),
            "candidate_roll_no": item["candidate_roll_no"],
            "confidence": item["confidence"],
            "reason": item["reason"],
        }
        if label == -1:
            noise_list.append(item_summary)
        else:
            if label not in clusters_map:
                clusters_map[label] = {
                    "cluster_id": int(label),
                    "size": 0,
                    "representative_review_id": item["id"],
                    "items": [],
                }
            clusters_map[label]["items"].append(item_summary)
            clusters_map[label]["size"] += 1

    sorted_clusters = sorted(clusters_map.values(), key=lambda c: c["size"], reverse=True)

    return {
        "total_items": len(valid_items),
        "num_clusters": len(sorted_clusters),
        "clusters": sorted_clusters,
        "noise": noise_list,
    }


if __name__ == "__main__":
    db_file = sys.argv[1] if len(sys.argv) > 1 else "attendance.db"
    res = cluster_unresolved_review(db_path=db_file)
    print(f"[*] Unresolved Review Queue Clustering:")
    print(f"    Total items:  {res['total_items']}")
    print(f"    Clusters:     {res['num_clusters']}")
    print(f"    Noise items:  {len(res['noise'])}")
    for c in res["clusters"]:
        print(f"    - Cluster #{c['cluster_id']} (size={c['size']}, rep_id={c['representative_review_id']}): {[it['review_id'] for it in c['items']]}")
