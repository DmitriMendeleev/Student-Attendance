"""
eval/inventory.py
Label inventory inspection and sample size assessment tool.

Queries attendance.db and audit_log to determine:
- Count of human confirmed decisions (ASSIGN_ROLL_NO)
- Count of human rejected decisions (REJECT_FACE)
- Count of active sessions
- Count of unique enrolled students
- Review queue backlog (UNRESOLVED)
- Statistical sufficiency assessment for ROC / 99% precision calibration
"""
import os
import sqlite3
import math
from typing import Dict, Any


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95):
    """Computes Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    # 1.96 for 95% confidence
    z = 1.959963984540054 if confidence == 0.95 else 2.5758293035489004
    p = successes / total
    denominator = 1 + (z**2) / total
    centre_adjusted_probability = p + (z**2) / (2 * total)
    adjusted_std_dev = math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)
    lower_bound = (centre_adjusted_probability - z * adjusted_std_dev) / denominator
    upper_bound = (centre_adjusted_probability + z * adjusted_std_dev) / denominator
    return (max(0.0, float(lower_bound)), min(1.0, float(upper_bound)))


def get_label_inventory(db_path: str = "attendance.db") -> Dict[str, Any]:
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found at {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # 1. Enrolled students
    cur.execute("SELECT COUNT(DISTINCT roll_no) as cnt FROM students;")
    num_students = cur.fetchone()["cnt"]

    # 2. Enrolled templates in face_embeddings
    try:
        cur.execute("SELECT COUNT(*) as cnt FROM face_embeddings;")
        num_embeddings = cur.fetchone()["cnt"]
    except sqlite3.OperationalError:
        num_embeddings = 0

    # 3. Sessions
    cur.execute("SELECT id, session_name, session_date FROM sessions ORDER BY id;")
    sessions = [dict(r) for r in cur.fetchall()]
    num_sessions = len(sessions)

    # 4. Attendance rows
    cur.execute("SELECT COUNT(*) as total, SUM(CASE WHEN manual=0 THEN 1 ELSE 0 END) as auto_cnt, SUM(CASE WHEN manual=1 THEN 1 ELSE 0 END) as manual_cnt FROM attendance;")
    att_row = cur.fetchone()
    total_attendance = att_row["total"] or 0
    auto_attendance = att_row["auto_cnt"] or 0
    manual_attendance = att_row["manual_cnt"] or 0

    # 5. Needs review
    cur.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(CASE WHEN status='UNRESOLVED' THEN 1 ELSE 0 END) as unresolved,
            SUM(CASE WHEN status='RESOLVED' THEN 1 ELSE 0 END) as resolved,
            SUM(CASE WHEN status='REJECTED' THEN 1 ELSE 0 END) as rejected
        FROM needs_review;
    """)
    nr_row = cur.fetchone()
    total_review = nr_row["total"] or 0
    unresolved_review = nr_row["unresolved"] or 0
    resolved_review = nr_row["resolved"] or 0
    rejected_review = nr_row["rejected"] or 0

    # 6. Audit log human decisions
    cur.execute("""
        SELECT action, COUNT(*) as cnt
        FROM audit_log
        GROUP BY action;
    """)
    audit_counts = {r["action"]: r["cnt"] for r in cur.fetchall()}
    human_assigned = audit_counts.get("ASSIGN_ROLL_NO", 0)
    human_rejected = audit_counts.get("REJECT_FACE", 0)
    human_manual_edits = audit_counts.get("MANUAL_EDIT", 0)

    # Breakdown of human review decisions per session
    cur.execute("""
        SELECT session_id, action, COUNT(*) as cnt
        FROM audit_log
        WHERE action IN ('ASSIGN_ROLL_NO', 'REJECT_FACE')
        GROUP BY session_id, action;
    """)
    per_session_labels = {}
    for r in cur.fetchall():
        sid = r["session_id"]
        if sid not in per_session_labels:
            per_session_labels[sid] = {"ASSIGN_ROLL_NO": 0, "REJECT_FACE": 0}
        per_session_labels[sid][r["action"]] = r["cnt"]

    conn.close()

    # Sufficiency check:
    # Under Constraint 5, ONLY human-verified labels (Assign / Reject) may be used.
    # Total human evaluation events = human_assigned + human_rejected.
    # Minimum required for session train/test split: at least 2 sessions with both positive and negative labels,
    # and at least ~50-100 total verified events to achieve meaningful statistical confidence intervals.
    total_human_decisions = human_assigned + human_rejected
    sessions_with_labels = len(per_session_labels)

    sufficient = (
        human_assigned >= 30
        and human_rejected >= 20
        and sessions_with_labels >= 4
    )

    reason = []
    if human_assigned < 30:
        reason.append(f"Insufficient human-confirmed genuine matches ({human_assigned} < 30 required).")
    if human_rejected < 20:
        reason.append(f"Insufficient human-confirmed negative rejections ({human_rejected} < 20 required).")
    if sessions_with_labels < 4:
        reason.append(f"Labels span only {sessions_with_labels} sessions (< 4 required for session-level cross-validation).")
    if unresolved_review > 0:
        reason.append(f"High unresolved backlog in needs_review ({unresolved_review} candidates pending manual review).")

    return {
        "unique_students": num_students,
        "enrolled_embeddings": num_embeddings,
        "total_sessions": num_sessions,
        "sessions": sessions,
        "attendance": {
            "total": total_attendance,
            "auto_accepted": auto_attendance,
            "manual_assigned": manual_attendance,
        },
        "needs_review": {
            "total": total_review,
            "unresolved": unresolved_review,
            "resolved": resolved_review,
            "rejected": rejected_review,
        },
        "human_decisions": {
            "ASSIGN_ROLL_NO": human_assigned,
            "REJECT_FACE": human_rejected,
            "MANUAL_EDIT": human_manual_edits,
            "total_verified_events": total_human_decisions,
            "per_session": per_session_labels,
        },
        "is_sample_size_sufficient": sufficient,
        "insufficiency_reasons": reason,
    }


def print_inventory_report(inv: Dict[str, Any]):
    print("=" * 70)
    print("  PHASE 1 GROUND TRUTH LABEL INVENTORY REPORT")
    print("=" * 70)
    print(f"[*] Enrolled Students:        {inv['unique_students']}")
    print(f"[*] Enrolled Embeddings:      {inv['enrolled_embeddings']}")
    print(f"[*] Active Sessions:          {inv['total_sessions']}")
    print("-" * 70)
    print("Human-Verified Decisions (audit_log):")
    print(f"  - Confirmed Assignments (ASSIGN_ROLL_NO): {inv['human_decisions']['ASSIGN_ROLL_NO']}")
    print(f"  - Confirmed Rejections  (REJECT_FACE):    {inv['human_decisions']['REJECT_FACE']}")
    print(f"  - Manual Edits          (MANUAL_EDIT):    {inv['human_decisions']['MANUAL_EDIT']}")
    print(f"  - Total Human Decisions:                  {inv['human_decisions']['total_verified_events']}")
    print("-" * 70)
    print("Per-Session Human Decision Breakdown:")
    for sid, counts in inv['human_decisions']['per_session'].items():
        print(f"  Session {sid:2d}: ASSIGN={counts.get('ASSIGN_ROLL_NO', 0):2d}, REJECT={counts.get('REJECT_FACE', 0):2d}")
    if not inv['human_decisions']['per_session']:
        print("  None")
    print("-" * 70)
    print("Attendance & Review Queue:")
    print(f"  - Auto-Accepted Attendance: {inv['attendance']['auto_accepted']} (NOT eligible for training/eval per Constraint 5)")
    print(f"  - Manual Attendance:        {inv['attendance']['manual_assigned']}")
    print(f"  - Unresolved in Review:     {inv['needs_review']['unresolved']}")
    print(f"  - Resolved in Review:       {inv['needs_review']['resolved']}")
    print(f"  - Rejected in Review:       {inv['needs_review']['rejected']}")
    print("=" * 70)
    if inv["is_sample_size_sufficient"]:
        print("[✓] SAMPLE SIZE ASSESSMENT: SUFFICIENT for statistical calibration.")
    else:
        print("[!] SAMPLE SIZE ASSESSMENT: INSUFFICIENT for statistical calibration.")
        for r in inv["insufficiency_reasons"]:
            print(f"    - {r}")
    print("=" * 70)


if __name__ == "__main__":
    inv = get_label_inventory("attendance.db")
    print_inventory_report(inv)
