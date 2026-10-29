#!/usr/bin/env python3
"""
scripts/set_admin_password.py
Utility to hash and set the admin dashboard password in config.yaml.
Uses Werkzeug PBKDF2:SHA256 password hashing.
"""

import os
import sys
import getpass
import argparse
import yaml
from werkzeug.security import generate_password_hash, check_password_hash

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.yaml")


def set_password(config_path: str = DEFAULT_CONFIG_PATH, password: str = None) -> bool:
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at '{config_path}'", file=sys.stderr)
        return False

    if not password:
        p1 = getpass.getpass("Enter new admin password: ")
        if not p1:
            print("Error: Password cannot be empty.", file=sys.stderr)
            return False
        p2 = getpass.getpass("Confirm new admin password: ")
        if p1 != p2:
            print("Error: Passwords do not match.", file=sys.stderr)
            return False
        password = p1

    hashed = generate_password_hash(password, method="pbkdf2:sha256")

    # Quick verification
    if not check_password_hash(hashed, password):
        print("Error: Hash self-verification failed.", file=sys.stderr)
        return False

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    if "dashboard" not in cfg:
        cfg["dashboard"] = {}

    cfg["dashboard"]["password_hash"] = hashed
    # Remove plaintext password if it exists
    cfg["dashboard"].pop("password", None)

    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"✓ Successfully updated admin password hash in {config_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set hashed admin password for Attendance Dashboard.")
    parser.add_argument("--password", "-p", help="Password string (interactive prompt if omitted)")
    parser.add_argument("--config", "-c", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    args = parser.parse_args()

    success = set_password(args.config, args.password)
    sys.exit(0 if success else 1)
