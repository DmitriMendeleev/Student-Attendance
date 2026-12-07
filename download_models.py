#!/usr/bin/env python3
"""
download_models.py
Downloads and verifies OpenCV Zoo YuNet (face detection) and SFace (face recognition) ONNX models.
Enforces SHA256 checksum validation on all download sources (both primary and fallback URLs),
confirming hashes directly from config.yaml and failing loudly on missing or corrupted files.
"""

import os
import sys
import hashlib
import urllib.request
import yaml

DEFAULT_CONFIG_PATH = "config.yaml"


def compute_sha256(filepath: str, block_size: int = 65536) -> str:
    """Compute SHA256 hex digest of a file in chunks."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Cannot compute SHA256: file not found at '{filepath}'")
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_file(filepath: str, expected_sha256: str) -> bool:
    """Verify that a model file exists and matches expected SHA256. Fails loudly on mismatch."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"FATAL: Missing model file: '{filepath}'")

    computed_hash = compute_sha256(filepath)
    if computed_hash.lower() != expected_sha256.lower():
        raise ValueError(
            f"FATAL: SHA256 checksum mismatch for '{filepath}'!\n"
            f"  Expected: {expected_sha256}\n"
            f"  Computed: {computed_hash}"
        )
    return True


def download_source(url: str, dest_path: str, expected_sha256: str):
    """Download a file from a single URL with streaming progress and verify integrity."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    temp_path = dest_path + ".tmp"

    print(f"[*] Attempting download from: {url}")
    print(f"    Expected SHA256: {expected_sha256}")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response, open(temp_path, "wb") as out_file:
        total_size = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        block_size = 65536

        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            if total_size > 0:
                percent = (downloaded / total_size) * 100
                sys.stdout.write(f"\r    Progress: {downloaded}/{total_size} bytes ({percent:.1f}%)")
            else:
                sys.stdout.write(f"\r    Progress: {downloaded} bytes")
            sys.stdout.flush()
        print()

    # Atomic rename once download is complete
    if os.path.exists(dest_path):
        os.remove(dest_path)
    os.rename(temp_path, dest_path)

    # Verify checksum immediately
    print(f"[*] Verifying SHA256 checksum for {dest_path} ...")
    verify_file(dest_path, expected_sha256)
    print(f"[✓] Successfully verified: {dest_path} (SHA256: {expected_sha256})")


def download_model(model_name: str, sources: list, dest_path: str):
    """
    Attempt download from sources (primary then fallback).
    Every source carries an identical SHA256 verification.
    Fails loudly if all sources fail or if checksum verification fails.
    """
    last_error = None
    for source in sources:
        url = source["url"]
        sha256 = source["sha256"]
        try:
            download_source(url, dest_path, sha256)
            return
        except Exception as err:
            print(f"[!] Warning: Download failed from {url}: {err}", file=sys.stderr)
            last_error = err

    raise RuntimeError(f"FATAL: All download sources failed for '{dest_path}': {last_error}")


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at '{config_path}'")
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download and verify OpenCV Zoo YuNet & SFace models.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing models, fail loudly if missing or corrupted.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files already exist.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models_cfg = cfg.get("models", {})

    print("=================================================================")
    print("      YuNet & SFace Model Acquisition and Verification           ")
    print("=================================================================")

    for key in ["yunet", "sface"]:
        if key not in models_cfg:
            continue

        m = models_cfg[key]
        dest = m.get("path", f"models/{m.get('name')}")
        primary = m.get("primary", {})
        fallback = m.get("fallback", {})

        # Build list of sources with their verified hashes
        sources = []
        if primary and "url" in primary:
            sources.append({"url": primary["url"], "sha256": primary["sha256"], "type": "PRIMARY"})
        if fallback and "url" in fallback:
            sources.append({"url": fallback["url"], "sha256": fallback["sha256"], "type": "FALLBACK"})

        # Confirm identical hashes
        expected_sha256 = primary.get("sha256") or m.get("sha256")
        for s in sources:
            if s["sha256"].lower() != expected_sha256.lower():
                raise ValueError(
                    f"FATAL: Source {s['type']} hash for {key} does not match expected hash!\n"
                    f"  Source: {s['sha256']}\n  Expected: {expected_sha256}"
                )

        print(f"\nModel [{key.upper()}]:")
        print(f"  Target Path:    {dest}")
        print(f"  Primary URL:    {primary.get('url')} (SHA256: {primary.get('sha256')})")
        print(f"  Fallback URL:   {fallback.get('url')} (SHA256: {fallback.get('sha256')})")
        print(f"  Confirmed Hash: {expected_sha256}")

        if args.verify_only:
            try:
                verify_file(dest, expected_sha256)
                print(f"[✓] {key.upper()} verified successfully.")
            except Exception as ex:
                print(f"[!] Loud verification failure for {key.upper()}: {ex}", file=sys.stderr)
                sys.exit(1)
            continue

        if os.path.exists(dest) and not args.force:
            try:
                verify_file(dest, expected_sha256)
                print(f"[✓] Already downloaded and verified: {dest}")
                continue
            except Exception as e:
                print(f"[!] Existing file corrupted or invalid ({e}). Re-downloading...")

        download_model(key, sources, dest)

    # Ensure ArcFace MobileFaceNet (w600k_mbf.onnx) is downloaded & verified
    arcface_dest = "models/w600k_mbf.onnx"
    arcface_sha256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
    if args.verify_only:
        verify_file(arcface_dest, arcface_sha256)
        print("[✓] ARCFACE verified successfully.")
    elif os.path.exists(arcface_dest) and not args.force:
        try:
            verify_file(arcface_dest, arcface_sha256)
            print(f"[✓] Already downloaded and verified: {arcface_dest}")
        except Exception as e:
            print(f"[!] Existing file corrupted or invalid ({e}). Re-downloading...")
            os.remove(arcface_dest)

    if not args.verify_only and not os.path.exists(arcface_dest):
        import zipfile
        zip_url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
        zip_path = "models/buffalo_sc.zip"
        print(f"\nModel [ARCFACE]:\n  Target Path:    {arcface_dest}\n  Primary URL:    {zip_url}")
        req = urllib.request.Request(
            zip_url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(zip_path, "wb") as out_f:
            out_f.write(resp.read())
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("w600k_mbf.onnx", "models")
        os.remove(zip_path)
        verify_file(arcface_dest, arcface_sha256)
        print(f"[✓] Successfully verified: {arcface_dest} (SHA256: {arcface_sha256})")

    print("\n[✓] All models acquired and verified successfully!")


if __name__ == "__main__":
    main()
