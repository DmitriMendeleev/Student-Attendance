"""
db/__init__.py
Modular SQLite persistence layer.
Re-exports all public DB functions for backward compatibility with legacy `import db`.
"""

from .connection import (
    DEFAULT_DB_PATH,
    get_db_path_from_config,
    get_connection,
    init_db,
    log_audit,
)

from .students import (
    enroll_student,
    get_student,
    get_all_students,
    record_student_consent,
    get_student_consent,
    enroll_opt_out_student,
    withdraw_student_consent,
    grant_student_consent,
    get_student_consent_map,
    delete_student_data,
    delete_student,
    add_learned_template,
    rollback_learned_template,
)

from .sessions import (
    create_session,
    find_session,
    get_or_create_session,
    get_session,
    get_session_coverage,
    create_course,
    enroll_student_in_course,
    get_courses,
    get_course,
    get_session_course_id,
    set_session_course_id,
    get_students_for_course,
)

from .attendance import (
    record_attendance_sticky,
    mark_attendance,
    get_attendance_records,
    update_attendance_manual,
    unmark_student_present,
    stream_attendance_csv,
    stream_session_export_csv,
)

from .review_queue import (
    check_needs_review_exists,
    insert_needs_review,
    get_needs_review_records,
    record_rejected_face,
    get_unresolved_needs_review,
    get_needs_review_item,
    resolve_needs_review_assigned,
    resolve_needs_review_rejected,
    get_all_rejected_embeddings,
    unassign_review_item,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "get_db_path_from_config",
    "get_connection",
    "init_db",
    "log_audit",
    "enroll_student",
    "get_student",
    "get_all_students",
    "record_student_consent",
    "get_student_consent",
    "enroll_opt_out_student",
    "withdraw_student_consent",
    "grant_student_consent",
    "get_student_consent_map",
    "delete_student_data",
    "delete_student",
    "add_learned_template",
    "rollback_learned_template",
    "create_session",
    "find_session",
    "get_or_create_session",
    "get_session",
    "get_session_coverage",
    "create_course",
    "enroll_student_in_course",
    "get_courses",
    "get_course",
    "get_session_course_id",
    "set_session_course_id",
    "get_students_for_course",
    "record_attendance_sticky",
    "mark_attendance",
    "get_attendance_records",
    "update_attendance_manual",
    "unmark_student_present",
    "stream_attendance_csv",
    "stream_session_export_csv",
    "check_needs_review_exists",
    "insert_needs_review",
    "get_needs_review_records",
    "record_rejected_face",
    "get_unresolved_needs_review",
    "get_needs_review_item",
    "resolve_needs_review_assigned",
    "resolve_needs_review_rejected",
    "get_all_rejected_embeddings",
    "unassign_review_item",
]
