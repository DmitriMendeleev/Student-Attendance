"""
migrations/runner.py
Schema migration runner with automatic pre-migration backup and reversible transitions.
"""

import os
import sys
import shutil
import sqlite3
import datetime

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "attendance.db")

# Registered migrations list in execution order
from migrations import migration_001
from migrations import migration_002
from migrations import migration_003
from migrations import migration_004

MIGRATIONS = [
    migration_001,
    migration_002,
    migration_003,
    migration_004,
]


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema_version_table(conn: sqlite3.Connection):
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER PRIMARY KEY,
                applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                description TEXT NOT NULL
            );
        """)


def get_current_version(conn: sqlite3.Connection) -> int:
    init_schema_version_table(conn)
    row = conn.execute("SELECT MAX(version) as max_v FROM schema_version;").fetchone()
    if row and row["max_v"] is not None:
        return int(row["max_v"])
    return 0


def backup_database(db_path: str, target_version: int, action: str = "up") -> str:
    """Takes an automatic atomic SQLite backup before applying any migration."""
    if not os.path.exists(db_path):
        return None

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"{os.path.basename(db_path)}.pre_migration_v{target_version}_{action}_{timestamp}.bak"
    backup_path = os.path.join(os.path.dirname(os.path.abspath(db_path)), backup_filename)

    src_conn = sqlite3.connect(db_path)
    dst_conn = sqlite3.connect(backup_path)
    try:
        src_conn.backup(dst_conn)
        print(f"[*] Pre-migration backup created: {backup_path}")
        return backup_path
    finally:
        dst_conn.close()
        src_conn.close()


def run_migrations(db_path: str = DEFAULT_DB_PATH) -> int:
    """Applies all pending migrations in order."""
    conn = get_connection(db_path)
    try:
        current_v = get_current_version(conn)
        applied_count = 0

        for m in MIGRATIONS:
            if m.VERSION > current_v:
                # 1. Automatic backup before migration
                backup_database(db_path, m.VERSION, "up")

                print(f"[*] Applying migration {m.VERSION}: {m.DESCRIPTION}...")
                m.up(conn)
                with conn:
                    conn.execute(
                        "INSERT INTO schema_version (version, description) VALUES (?, ?);",
                        (m.VERSION, m.DESCRIPTION)
                    )
                current_v = m.VERSION
                applied_count += 1
                print(f"[✓] Migration {m.VERSION} applied successfully.")

        if applied_count == 0:
            print(f"[*] Schema is already up to date at version {current_v}.")
        return current_v
    finally:
        conn.close()


def rollback_to(db_path: str, target_version: int) -> int:
    """Rolls back applied migrations down to target_version."""
    conn = get_connection(db_path)
    try:
        current_v = get_current_version(conn)
        if target_version >= current_v:
            print(f"[*] Current version {current_v} is already <= target version {target_version}.")
            return current_v

        # Roll back in reverse order
        for m in reversed(MIGRATIONS):
            if m.VERSION > target_version and m.VERSION <= current_v:
                backup_database(db_path, m.VERSION, "down")
                print(f"[*] Reverting migration {m.VERSION}: {m.DESCRIPTION}...")
                m.down(conn)
                with conn:
                    conn.execute("DELETE FROM schema_version WHERE version = ?;", (m.VERSION,))
                current_v = m.VERSION - 1
                print(f"[✓] Migration {m.VERSION} reverted successfully.")

        return current_v
    finally:
        conn.close()


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "up"
    path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DB_PATH

    if action == "status":
        c = get_connection(path)
        v = get_current_version(c)
        c.close()
        print(f"Current Schema Version: {v}")
    elif action == "down":
        target = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        rollback_to(path, target)
    else:
        run_migrations(path)
