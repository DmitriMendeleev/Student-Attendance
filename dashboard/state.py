"""
dashboard/state.py
Shared configuration, per-request database connection, and calibration state.
"""
import os
import sys
import json
import secrets
import yaml
from flask import g

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import db

DEFAULT_CONFIG_PATH = os.path.join(PARENT_DIR, "config.yaml")
DEFAULT_CALIBRATION_PATH = os.path.join(PARENT_DIR, "calibration.json")

def load_app_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    dash_cfg = cfg.get("dashboard", {})
    batch_cfg = cfg.get("batch", {})
    rec_cfg = cfg.get("recognizer", {})
    active_rec = str(rec_cfg.get("active", "arcface")).lower()
    emb_dim = 512 if active_rec == "arcface" else 128
    rec_name = "ArcFace" if active_rec == "arcface" else "SFace"

    # Secret key must come from environment or config, never hardcoded default
    secret_key = os.environ.get("FLASK_SECRET_KEY") or dash_cfg.get("secret_key")
    if not secret_key:
        secret_key = secrets.token_hex(32)
        print("[SECURITY NOTICE] No secret_key in config or env. Generated random in-memory secret_key.", file=sys.stderr)

    return {
        "password_hash": dash_cfg.get("password_hash"),
        "password": dash_cfg.get("password"),
        "secret_key": str(secret_key),
        "host": "127.0.0.1",
        "port": int(dash_cfg.get("port", 5001)),
        "db_path": os.path.join(PARENT_DIR, cfg.get("database", {}).get("path", "attendance.db")),
        "min_face_px": int(batch_cfg.get("min_face_px", 48)),
        "blur_threshold": float(batch_cfg.get("blur_threshold", 50.0)),
        "active_recognizer": active_rec,
        "recognizer_name": rec_name,
        "embedding_dim": emb_dim,
    }


APP_CONFIG = load_app_config()



def get_db():
    if "db" not in g:
        g.db = db.get_connection(APP_CONFIG["db_path"])
    return g.db


def close_db(error):
    db_conn = g.pop("db", None)
    if db_conn is not None:
        db_conn.close()


# -----------------------------------------------------------------------------
# Authentication Helpers
# -----------------------------------------------------------------------------


def get_active_calibration() -> dict:
    if os.path.exists(DEFAULT_CALIBRATION_PATH):
        try:
            with open(DEFAULT_CALIBRATION_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "mode": "UNKNOWN",
        "threshold": 0.79,
        "margin": 0.15,
        "warning": "No calibration file found.",
    }


# -----------------------------------------------------------------------------
# Base CSS Style Block (Inline, Self-Contained, Modern Aesthetic)
# -----------------------------------------------------------------------------

