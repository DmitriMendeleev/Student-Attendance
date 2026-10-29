"""
eval/drift_monitor.py
Phase 6: Lightweight Drift Monitoring and Confidence Tracking.

1. Computes per-session confidence metrics (mean, std, min, max, count).
2. Detects student-level performance drift: Flags students whose confidence drops
   below 0.45 across 3 consecutive sessions.
"""

import os
import sys
import json
import sqlite3
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import db


def get_session_confidence_metrics(db_path: str = "attendance.db") -> list:
    """
    Computes per-session confidence distribution statistics.
    Returns list of dicts ordered chronologically by session date and ID.
    """
    conn = db.get_connection(db_path)
    try:
        sessions = conn.execute(
            """
            SELECT s.id, s.session_name, s.session_date, s.course_id
            FROM sessions s
            ORDER BY s.session_date ASC, s.id ASC;
            """
        ).fetchall()

        metrics = []
        for s in sessions:
            sid = s["id"]
            records = conn.execute(
                """
                SELECT confidence FROM attendance
                WHERE session_id = ? AND status = 'PRESENT';
                """,
                (sid,)
            ).fetchall()

            if not records:
                metrics.append({
                    "session_id": sid,
                    "session_name": s["session_name"],
                    "session_date": s["session_date"],
                    "course_id": s["course_id"],
                    "present_count": 0,
                    "mean_confidence": 0.0,
                    "std_confidence": 0.0,
                    "min_confidence": 0.0,
                    "max_confidence": 0.0,
                })
                continue

            confs = np.array([float(r["confidence"]) for r in records], dtype=np.float32)
            metrics.append({
                "session_id": sid,
                "session_name": s["session_name"],
                "session_date": s["session_date"],
                "course_id": s["course_id"],
                "present_count": len(confs),
                "mean_confidence": float(np.mean(confs)),
                "std_confidence": float(np.std(confs)),
                "min_confidence": float(np.min(confs)),
                "max_confidence": float(np.max(confs)),
            })

        return metrics
    finally:
        conn.close()


def detect_student_drift(
    db_path: str = "attendance.db",
    window_size: int = 3,
    threshold: float = 0.45,
) -> list:
    """
    Detects students exhibiting confidence drift:
    Flags students whose attendance confidence drops below threshold across window_size
    consecutive attended sessions.
    
    Args:
        db_path: SQLite DB path.
        window_size: Number of consecutive sessions (default: 3).
        threshold: Confidence threshold below which drift is flagged (default: 0.45).
        
    Returns:
        List of flagged student dicts with chronological session details.
    """
    conn = db.get_connection(db_path)
    try:
        # Retrieve all enrolled students
        students = conn.execute(
            "SELECT student_ref_id, roll_no, name FROM students ORDER BY roll_no ASC;"
        ).fetchall()

        flagged_students = []

        for st in students:
            sid = st["student_ref_id"]
            roll = st["roll_no"]
            name = st["name"]

            # Query attendance records chronologically
            att_records = conn.execute(
                """
                SELECT a.session_id, a.confidence, a.status, s.session_name, s.session_date
                FROM attendance a
                JOIN sessions s ON a.session_id = s.id
                WHERE a.student_ref_id = ? AND a.status = 'PRESENT'
                ORDER BY s.session_date ASC, s.id ASC;
                """,
                (sid,)
            ).fetchall()

            if len(att_records) < window_size:
                continue

            consecutive_low = []
            for r in att_records:
                conf = float(r["confidence"])
                if conf < threshold:
                    consecutive_low.append({
                        "session_id": r["session_id"],
                        "session_name": r["session_name"],
                        "session_date": r["session_date"],
                        "confidence": conf,
                    })
                    if len(consecutive_low) >= window_size:
                        # Found drift window
                        avg_conf = float(np.mean([x["confidence"] for x in consecutive_low[-window_size:]]))
                        flagged_students.append({
                            "roll_no": roll,
                            "student_ref_id": sid,
                            "name": name,
                            "consecutive_low_count": len(consecutive_low),
                            "window_mean_confidence": avg_conf,
                            "threshold": threshold,
                            "flagged_sessions": consecutive_low[-window_size:],
                        })
                        break
                else:
                    consecutive_low = []

        return flagged_students
    finally:
        conn.close()


def generate_drift_report(
    db_path: str = "attendance.db",
    window_size: int = 3,
    threshold: float = 0.45,
    output_path: str = None
) -> dict:
    """
    Generates a full drift monitoring report combining session stats and drift alerts.
    """
    session_metrics = get_session_confidence_metrics(db_path)
    flagged = detect_student_drift(db_path, window_size=window_size, threshold=threshold)

    overall_mean = 0.0
    valid_sessions = [s for s in session_metrics if s["present_count"] > 0]
    if valid_sessions:
        overall_mean = float(np.mean([s["mean_confidence"] for s in valid_sessions]))

    report = {
        "total_sessions": len(session_metrics),
        "overall_mean_confidence": overall_mean,
        "flagged_drift_students_count": len(flagged),
        "flagged_students": flagged,
        "session_metrics": session_metrics,
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

    return report


def main():
    db_file = sys.argv[1] if len(sys.argv) > 1 else "attendance.db"
    rep = generate_drift_report(db_path=db_file)
    print(f"=========================================================================")
    print(f"[*] ATTENDANCE CONFIDENCE & DRIFT MONITOR REPORT")
    print(f"=========================================================================")
    print(f"[*] Total Sessions:           {rep['total_sessions']}")
    print(f"[*] Overall Mean Confidence:  {rep['overall_mean_confidence']:.4f}")
    print(f"[*] Flagged Drift Students:   {rep['flagged_drift_students_count']}")
    print(f"-------------------------------------------------------------------------")
    for s in rep["session_metrics"][:10]:
        print(f"  Session #{s['session_id']:2d} ({s['session_date']}): N={s['present_count']:2d}, μ={s['mean_confidence']:.4f}, σ={s['std_confidence']:.4f}")
    if rep["flagged_students"]:
        print(f"-------------------------------------------------------------------------")
        print(f"[!] DRIFT WARNINGS (Average confidence < 0.45 across 3 sessions):")
        for st in rep["flagged_students"]:
            print(f"  - [{st['roll_no']}] {st['name']}: μ={st['window_mean_confidence']:.4f} across sessions {[x['session_id'] for x in st['flagged_sessions']]}")


if __name__ == "__main__":
    main()
