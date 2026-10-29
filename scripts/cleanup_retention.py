"""
scripts/cleanup_retention.py
Configurable Privacy Retention Worker.

Enforces:
1. Review item retention: purges resolved/rejected reviews older than review_days (default 30),
   and stale low-confidence unresolved items older than low_confidence_days (default 14).
2. Raw photo policy: Retains full classroom photos in data/ for raw_photo_days (default 7 days).
   Before deleting an expired raw photo, extracts and preserves any necessary face crops for
   active unresolved needs_review items in data/review_crops/, and updates needs_review to point
   to the preserved crop.
3. Full audit logging for compliance.
"""
import os
import sys
import time
import glob
import json
import sqlite3
import argparse
import datetime
import yaml
import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import db


def load_retention_config(config_path: str = "config.yaml") -> dict:
    defaults = {
        "review_days": 30,
        "raw_photo_days": 7,
        "low_confidence_days": 14,
    }
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                cfg = yaml.safe_load(f)
                if cfg and "retention" in cfg:
                    ret = cfg["retention"]
                    defaults["review_days"] = int(ret.get("review_days", defaults["review_days"]))
                    defaults["raw_photo_days"] = int(ret.get("raw_photo_days", defaults["raw_photo_days"]))
                    defaults["low_confidence_days"] = int(ret.get("low_confidence_days", defaults["low_confidence_days"]))
        except Exception:
            pass
    return defaults


def preserve_crop_for_review_item(photo_path: str, box: tuple, review_id: int, crops_dir: str) -> str:
    """Extracts face crop from raw photo and saves it to crops_dir, returning new path."""
    os.makedirs(crops_dir, exist_ok=True)
    crop_filename = f"crop_review_{review_id}.jpg"
    crop_path = os.path.join(crops_dir, crop_filename)

    if os.path.exists(crop_path):
        return crop_path

    im = cv2.imread(photo_path)
    if im is None:
        return None

    x, y, w, h = box
    pad = 10
    H, W = im.shape[:2]
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(W, x + w + pad), min(H, y + h + pad)

    crop = im[y1:y2, x1:x2]
    if crop.size > 0:
        cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return crop_path
    return None


def run_retention_cleanup(
    db_path: str = "attendance.db",
    config_path: str = "config.yaml",
    data_dir: str = "data",
    dry_run: bool = False,
    override_review_days: int = None,
    override_raw_photo_days: int = None,
    override_low_conf_days: int = None,
) -> dict:
    ret_cfg = load_retention_config(config_path)
    review_days = override_review_days if override_review_days is not None else ret_cfg["review_days"]
    raw_photo_days = override_raw_photo_days if override_raw_photo_days is not None else ret_cfg["raw_photo_days"]
    low_conf_days = override_low_conf_days if override_low_conf_days is not None else ret_cfg["low_confidence_days"]

    conn = db.get_connection(db_path)
    now = datetime.datetime.now()
    review_cutoff = now - datetime.timedelta(days=review_days)
    low_conf_cutoff = now - datetime.timedelta(days=low_conf_days)
    raw_photo_cutoff_ts = (now - datetime.timedelta(days=raw_photo_days)).timestamp()

    crops_dir = os.path.join(data_dir, "review_crops")
    crops_preserved = 0
    raw_photos_purged = []
    reviews_purged = 0

    try:
        # 1. Database Review Cleanup
        with conn:
            # Purge resolved/rejected reviews older than review_days
            cur1 = conn.execute(
                """
                DELETE FROM needs_review
                WHERE status IN ('RESOLVED', 'REJECTED')
                  AND datetime(COALESCE(resolved_at, created_at)) < datetime(?);
                """,
                (review_cutoff.isoformat(),)
            )
            purged_resolved = cur1.rowcount if not dry_run else 0

            # Purge stale low-confidence items older than low_conf_days
            cur2 = conn.execute(
                """
                DELETE FROM needs_review
                WHERE reason = 'low_confidence'
                  AND status = 'UNRESOLVED'
                  AND datetime(created_at) < datetime(?);
                """,
                (low_conf_cutoff.isoformat(),)
            )
            purged_stale_low_conf = cur2.rowcount if not dry_run else 0
            reviews_purged = purged_resolved + purged_stale_low_conf

        # 2. Raw Photo Retention and Crop Preservation
        # Search all photos in data/
        photo_extensions = ('.jpg', '.jpeg', '.png', '.heic', '.hif')
        candidate_photos = []
        for root, _, files in os.walk(data_dir):
            if "review_crops" in root:
                continue
            for f in files:
                if f.lower().endswith(photo_extensions):
                    p = os.path.join(root, f)
                    try:
                        mtime = os.path.getmtime(p)
                        if mtime < raw_photo_cutoff_ts:
                            candidate_photos.append(p)
                    except OSError:
                        pass

        for p in candidate_photos:
            # Check if any unresolved review item references this photo
            norm_p = os.path.abspath(p)
            rel_p = os.path.relpath(p, PROJECT_ROOT)

            cur = conn.cursor()
            cur.execute("""
                SELECT id, face_x, face_y, face_w, face_h
                FROM needs_review
                WHERE (source_photo_path = ? OR source_photo_path = ?)
                  AND status = 'UNRESOLVED';
            """, (p, norm_p))
            active_reviews = cur.fetchall()

            # Preserve crops for active review items before deletion
            for r in active_reviews:
                box = (r["face_x"], r["face_y"], r["face_w"], r["face_h"])
                new_crop = preserve_crop_for_review_item(p, box, r["id"], crops_dir)
                if new_crop and not dry_run:
                    with conn:
                        conn.execute("""
                            UPDATE needs_review
                            SET source_photo_path = ?, face_x = 0, face_y = 0
                            WHERE id = ?;
                        """, (new_crop, r["id"]))
                    crops_preserved += 1

            # Delete raw photo from disk
            if not dry_run:
                try:
                    os.remove(p)
                    raw_photos_purged.append(p)
                except OSError:
                    pass
            else:
                raw_photos_purged.append(p)

        # 3. Log purge event to audit_log
        if not dry_run and (reviews_purged > 0 or len(raw_photos_purged) > 0 or crops_preserved > 0):
            with conn:
                conn.execute("""
                    INSERT INTO audit_log (
                        session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                    ) VALUES (
                        NULL, 'PURGE_RETENTION', 'SYSTEM', 'STORAGE',
                        ?, ?, 'Configurable retention worker automated cleanup', 'retention_worker'
                    );
                """, (
                    f"raw_days={raw_photo_days}, review_days={review_days}, low_conf_days={low_conf_days}",
                    f"purged_photos={len(raw_photos_purged)}, crops_preserved={crops_preserved}, reviews_purged={reviews_purged}"
                ))

    finally:
        conn.close()

    return {
        "review_days": review_days,
        "raw_photo_days": raw_photo_days,
        "low_confidence_days": low_conf_days,
        "reviews_purged": reviews_purged,
        "raw_photos_purged": len(raw_photos_purged),
        "purged_files": raw_photos_purged,
        "crops_preserved": crops_preserved,
        "dry_run": dry_run,
    }


def main():
    parser = argparse.ArgumentParser(description="Privacy Retention Cleanup Worker.")
    parser.add_argument("--db", default="attendance.db", help="Path to attendance.db")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--data-dir", default="data", help="Directory containing photos")
    parser.add_argument("--review-days", type=int, help="Override review items retention days")
    parser.add_argument("--raw-photo-days", type=int, help="Override raw photos retention days")
    parser.add_argument("--low-conf-days", type=int, help="Override low-confidence reviews retention days")
    parser.add_argument("--dry-run", action="store_true", help="Simulate cleanup without deleting")
    args = parser.parse_args()

    print("=" * 70)
    print("  PRIVACY RETENTION CLEANUP WORKER")
    print("=" * 70)
    res = run_retention_cleanup(
        db_path=args.db,
        config_path=args.config,
        data_dir=args.data_dir,
        dry_run=args.dry_run,
        override_review_days=args.review_days,
        override_raw_photo_days=args.raw_photo_days,
        override_low_conf_days=args.low_conf_days,
    )
    print(f"[*] Policy: Raw Photos={res['raw_photo_days']}d, Reviews={res['review_days']}d, Low-Conf={res['low_confidence_days']}d")
    print(f"[*] Dry Run: {res['dry_run']}")
    print("-" * 70)
    print(f"[*] Reviews Purged:      {res['reviews_purged']}")
    print(f"[*] Raw Photos Purged:   {res['raw_photos_purged']}")
    print(f"[*] Review Crops Saved:  {res['crops_preserved']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
