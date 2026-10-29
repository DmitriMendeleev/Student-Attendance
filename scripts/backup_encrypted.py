"""
scripts/backup_encrypted.py
AES-256 Encrypted Backup and Restore Utility.

Provides offline, encrypted backups of attendance.db and config.yaml
without requiring third-party pip dependencies. Uses OpenSSL AES-256-CBC
with PBKDF2 key derivation and random salting.

Usage:
  # Create encrypted backup
  python scripts/backup_encrypted.py --dest /path/to/backup_dir --password "MySecretPassphrase"

  # Restore from encrypted backup
  python scripts/backup_encrypted.py --restore /path/to/backup.tar.enc --dest /path/to/restore_dir --password "MySecretPassphrase"
"""
import os
import sys
import tarfile
import sqlite3
import tempfile
import argparse
import datetime
import subprocess
import getpass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_sqlite_snapshot(src_db_path: str, dst_snapshot_path: str):
    """Creates a consistent online snapshot of SQLite database using backup API."""
    src_conn = sqlite3.connect(src_db_path)
    dst_conn = sqlite3.connect(dst_snapshot_path)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def encrypt_file_openssl(input_path: str, output_path: str, password: str):
    """Encrypts input_path to output_path using OpenSSL AES-256-CBC with PBKDF2."""
    cmd = [
        "openssl", "enc", "-aes-256-cbc",
        "-pbkdf2",
        "-salt",
        "-in", input_path,
        "-out", output_path,
        "-pass", f"pass:{password}",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OpenSSL encryption failed: {res.stderr.strip()}")
    # Restrict permissions to owner only
    os.chmod(output_path, 0o600)


def decrypt_file_openssl(input_path: str, output_path: str, password: str):
    """Decrypts input_path to output_path using OpenSSL AES-256-CBC with PBKDF2."""
    cmd = [
        "openssl", "enc", "-d", "-aes-256-cbc",
        "-pbkdf2",
        "-in", input_path,
        "-out", output_path,
        "-pass", f"pass:{password}",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OpenSSL decryption failed (incorrect password or corrupted file): {res.stderr.strip()}")


def backup_encrypted(
    dest_dir: str,
    password: str,
    db_path: str = "attendance.db",
    config_path: str = "config.yaml",
) -> str:
    """Creates an AES-256 encrypted tarball containing db snapshot and config."""
    os.makedirs(dest_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_filename = f"attendance_backup_{timestamp}.tar.enc"
    final_output_path = os.path.join(dest_dir, out_filename)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_tar = os.path.join(temp_dir, "archive.tar")
        temp_db_snap = os.path.join(temp_dir, "attendance.db")

        # 1. Consistent DB snapshot
        if os.path.exists(db_path):
            create_sqlite_snapshot(db_path, temp_db_snap)
        else:
            raise FileNotFoundError(f"Database file not found: {db_path}")

        # 2. Bundle into tar
        with tarfile.open(temp_tar, "w") as tar:
            tar.add(temp_db_snap, arcname="attendance.db")
            if os.path.exists(config_path):
                tar.add(config_path, arcname="config.yaml")

        # 3. Encrypt via OpenSSL AES-256-CBC
        encrypt_file_openssl(temp_tar, final_output_path, password)

    return final_output_path


def restore_encrypted(
    encrypted_file: str,
    dest_dir: str,
    password: str,
) -> list:
    """Decrypts and extracts archive into dest_dir."""
    if not os.path.exists(encrypted_file):
        raise FileNotFoundError(f"Backup file not found: {encrypted_file}")
    os.makedirs(dest_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_tar = os.path.join(temp_dir, "decrypted.tar")
        decrypt_file_openssl(encrypted_file, temp_tar, password)

        extracted_files = []
        with tarfile.open(temp_tar, "r") as tar:
            for member in tar.getmembers():
                tar.extract(member, path=dest_dir)
                extracted_files.append(os.path.join(dest_dir, member.name))
                # Set 0600 on extracted sensitive files
                os.chmod(os.path.join(dest_dir, member.name), 0o600)

    return extracted_files


def main():
    parser = argparse.ArgumentParser(description="AES-256 Encrypted Backup and Restore for Face Attendance System.")
    parser.add_argument("--dest", default="backups", help="Destination folder for backup or restoration")
    parser.add_argument("--db", default="attendance.db", help="Path to attendance.db")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--password", help="Encryption/decryption password (or uses BACKUP_PASSWORD env var / prompt)")
    parser.add_argument("--restore", help="Path to .tar.enc file to restore from")
    args = parser.parse_args()

    password = args.password or os.environ.get("BACKUP_PASSWORD")
    if not password:
        password = getpass.getpass("Enter AES-256 Passphrase: ")
    if not password:
        print("[!] Error: Passphrase cannot be empty.", file=sys.stderr)
        sys.exit(1)

    if args.restore:
        print(f"[*] Restoring from encrypted backup: {args.restore} -> {args.dest}")
        files = restore_encrypted(args.restore, args.dest, password)
        print(f"[✓] Successfully restored {len(files)} files:")
        for f in files:
            print(f"    - {f}")
    else:
        print(f"[*] Creating AES-256 encrypted backup -> {args.dest}")
        out_path = backup_encrypted(args.dest, password, db_path=args.db, config_path=args.config)
        print(f"[✓] Backup created successfully: {out_path} ({os.path.getsize(out_path)} bytes, mode 0600)")


if __name__ == "__main__":
    main()
