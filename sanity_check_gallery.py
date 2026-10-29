#!/usr/bin/env python3
"""
sanity_check_gallery.py
Gallery Sanity Check for Face Attendance System.

Verifies that the enrolled gallery contains only distinct physical individuals.
Computes pairwise cosine similarity across ALL gallery templates between distinct roll_nos.
Flags any two distinct roll_nos crossing threshold (default 0.90), which indicates
duplicate physical people (synthetic twins / duplicate enrollments) and blocks calibration.
"""

import sys
import argparse
import numpy as np

import db

DEFAULT_DUPLICATE_THRESHOLD = 0.90


def check_gallery_sanity(
    db_path: str = "attendance.db",
    threshold: float = DEFAULT_DUPLICATE_THRESHOLD,
    verbose: bool = True,
) -> tuple:
    """
    Computes pairwise cosine similarities across all enrolled student templates in the gallery.
    
    Args:
        db_path: Path to SQLite database.
        threshold: Cosine similarity cutoff (default 0.90) for duplicate identity flagging.
        verbose: Whether to print detailed table and summary.
        
    Returns:
        (passed: bool, flagged_pairs: list, max_cross_sim: float, pairwise_records: list)
    """
    students = db.get_all_students(db_path)
    num_students = len(students)

    if verbose:
        print("\n" + "=" * 88)
        print("                 GALLERY TEMPLATE PAIRWISE SANITY CHECK                  ")
        print("=" * 88)
        print(f"[*] Database:           {db_path}")
        print(f"[*] Enrolled Students:  {num_students}")
        print(f"[*] Duplicate Cutoff:   Cosine Similarity >= {threshold:.2f}")

    if num_students < 2:
        if verbose:
            print(f"[!] Need at least 2 enrolled students for pairwise sanity check (found {num_students}).")
            print("=" * 88)
        return (True, [], 0.0, [])

    pairwise_records = []
    flagged_pairs = []
    max_cross_sim = -1.0
    top_pair = None

    for i in range(num_students):
        for j in range(i + 1, num_students):
            s1, s2 = students[i], students[j]
            roll1, name1 = s1["roll_no"], s1["name"]
            roll2, name2 = s2["roll_no"], s2["name"]
            emb1, emb2 = s1["embeddings"], s2["embeddings"]

            # Pairwise cosine similarity matrix across all template combinations
            sim_matrix = np.dot(emb1, emb2.T)
            p_max = float(np.max(sim_matrix))
            p_mean = float(np.mean(sim_matrix))
            p_min = float(np.min(sim_matrix))

            record = {
                "roll_1": roll1,
                "name_1": name1,
                "roll_2": roll2,
                "name_2": name2,
                "max_sim": p_max,
                "mean_sim": p_mean,
                "min_sim": p_min,
                "is_duplicate": p_max >= threshold,
            }
            pairwise_records.append(record)

            if p_max > max_cross_sim:
                max_cross_sim = p_max
                top_pair = (roll1, name1, roll2, name2, p_max)

            if p_max >= threshold:
                flagged_pairs.append(record)

    # Sort records by max similarity descending
    pairwise_records.sort(key=lambda r: r["max_sim"], reverse=True)

    if verbose:
        print("\nPairwise Cross-Identity Cosine Similarities (All Template Pairs):")
        print("-" * 88)
        header = f"{'Student 1':<22} | {'Student 2':<22} | {'Max Sim':<9} | {'Mean Sim':<9} | {'Status':<15}"
        print(header)
        print("-" * 88)

        for r in pairwise_records:
            s1_label = f"{r['roll_1']} ({r['name_1'][:12]})"
            s2_label = f"{r['roll_2']} ({r['name_2'][:12]})"
            status_str = f"FLAGGED (>= {threshold:.2f})" if r["is_duplicate"] else "OK (Distinct)"
            print(f"{s1_label:<22} | {s2_label:<22} | {r['max_sim']:<9.4f} | {r['mean_sim']:<9.4f} | {status_str:<15}")

        print("-" * 88)

        if flagged_pairs:
            print("\n[CRITICAL FAILURE] DUPLICATE PHYSICAL IDENTITIES DETECTED IN GALLERY:")
            for fp in flagged_pairs:
                print(
                    f"  [!] {fp['roll_1']} ({fp['name_1']}) <-> {fp['roll_2']} ({fp['name_2']}): "
                    f"Max Cosine Sim = {fp['max_sim']:.4f} >= {threshold:.2f} (BLOCKS CALIBRATION)"
                )
            print("\n[!] Reason: Multiple roll numbers correspond to the same physical individual.")
            print("[!] This causes margin collapse (~0) and prevents automated attendance acceptance.")
            print("=" * 88 + "\n")
        else:
            print(f"\n[✓ PASS] Gallery sanity check passed successfully!")
            print(f"  - Total student pairs evaluated: {len(pairwise_records)}")
            print(f"  - Max cross-identity similarity: {max_cross_sim:.4f} ({top_pair[0]} vs {top_pair[2]})")
            print(f"  - Threshold cutoff:             {threshold:.2f}")
            print(f"  - Flagged duplicate pairs:      0")
            print(f"  - Gallery status:               Clean & distinct (safe for calibration & decisioning).")
            print("=" * 88 + "\n")

    passed = (len(flagged_pairs) == 0)
    return passed, flagged_pairs, max_cross_sim, pairwise_records


def main():
    parser = argparse.ArgumentParser(description="Gallery Pairwise Cosine Similarity Sanity Check.")
    parser.add_argument("--db-path", default="attendance.db", help="Path to SQLite attendance database.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_DUPLICATE_THRESHOLD,
        help="Similarity threshold to flag duplicate physical people (default: 0.90).",
    )
    args = parser.parse_args()

    passed, flagged_pairs, max_cross_sim, _ = check_gallery_sanity(
        db_path=args.db_path,
        threshold=args.threshold,
        verbose=True,
    )

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
