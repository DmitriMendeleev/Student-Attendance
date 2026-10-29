"""
scripts/reconcile_review_queue.py
One-off utility to reconcile and deduplicate the review backlog.

Scans attendance.db for unresolved needs_review items:
1. Auto-suppresses review items where the candidate student is already marked PRESENT in that session.
2. Reports before and after counts of unresolved review items.
"""
import os
import sys
import argparse
import sqlite3

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "attendance.db")


def reconcile_review_queue(db_path: str = DEFAULT_DB_PATH) -> dict:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Initial unresolved count
    cur.execute("SELECT COUNT(*) as cnt FROM needs_review WHERE status = 'UNRESOLVED';")
    before_count = cur.fetchone()["cnt"]

    # Find unresolved items eligible for suppression:
    # student is candidate in needs_review AND marked PRESENT in the same session
    cur.execute("""
        SELECT nr.id, nr.session_id, nr.candidate_roll_no, nr.confidence, nr.reason, s.session_name
        FROM needs_review nr
        JOIN sessions s ON nr.session_id = s.id
        JOIN attendance a ON nr.session_id = a.session_id AND nr.candidate_roll_no = a.roll_no
        WHERE nr.status = 'UNRESOLVED' AND a.status = 'PRESENT'
        ORDER BY nr.session_id, nr.id;
    """)
    eligible_items = cur.fetchall()

    suppressed_by_session = {}
    for item in eligible_items:
        sid = item["session_id"]
        sname = item["session_name"]
        suppressed_by_session.setdefault((sid, sname), []).append(item)

    # Perform reconciliation update
    suppressed_count = 0
    with conn:
        for item in eligible_items:
            cur.execute("""
                UPDATE needs_review
                SET status = 'RESOLVED',
                    resolved_roll_no = candidate_roll_no,
                    resolved_at = CURRENT_TIMESTAMP
                WHERE id = ?;
            """, (item["id"],))
            suppressed_count += 1

            # Log reconciliation to audit_log
            cur.execute("""
                INSERT INTO audit_log (
                    session_id, action, target_type, target_id, previous_value, new_value, reason, performed_by
                ) VALUES (
                    ?, 'MANUAL_EDIT', 'NEEDS_REVIEW', ?, 'status=UNRESOLVED', 'status=RESOLVED',
                    ?, 'system_reconciliation'
                );
            """, (
                item["session_id"],
                str(item["id"]),
                f"Auto-suppressed: candidate {item['candidate_roll_no']} confirmed PRESENT in session",
            ))

    # After unresolved count
    cur.execute("SELECT COUNT(*) as cnt FROM needs_review WHERE status = 'UNRESOLVED';")
    after_count = cur.fetchone()["cnt"]

    conn.close()

    return {
        "before_unresolved": before_count,
        "after_unresolved": after_count,
        "suppressed_count": suppressed_count,
        "by_session": suppressed_by_session,
    }


def main():
    parser = argparse.ArgumentParser(description="Reconcile and deduplicate needs_review backlog.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Path to attendance.db")
    args = parser.parse_args()

    print("=" * 70)
    print("  REVIEW BACKLOG RECONCILIATION & DEDUPLICATION PASS")
    print("=" * 70)
    print(f"[*] Database: {args.db}")

    res = reconcile_review_queue(args.db)

    print(f"[*] Before Unresolved Items: {res['before_unresolved']}")
    print(f"[*] Items Auto-Suppressed:    {res['suppressed_count']}")
    print(f"[*] After Unresolved Items:  {res['after_unresolved']}")
    print("-" * 70)

    if res["by_session"]:
        print("Suppression Breakdown by Session:")
        for (sid, sname), items in res["by_session"].items():
            print(f"  - Session {sid} ('{sname}'): {len(items)} items suppressed")
            for it in items[:5]:
                print(f"      Item #{it['id']}: roll_no={it['candidate_roll_no']} (conf={it['confidence']:.4f}, reason={it['reason']})")
            if len(items) > 5:
                print(f"      ... and {len(items) - 5} more items")
    else:
        print("[*] No unsuppressed review entries matched existing PRESENT attendance.")

    print("=" * 70)
    reduction_pct = (res["suppressed_count"] / res["before_unresolved"] * 100) if res["before_unresolved"] > 0 else 0
    print(f"[✓] Reconciliation complete. Backlog reduced by {reduction_pct:.1f}%.")


if __name__ == "__main__":
    main()
