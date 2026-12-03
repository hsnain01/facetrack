"""SQLite database layer with privacy-by-design controls for the attendance system."""

from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
import threading
from datetime import date as date_type
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from utils.crypto import decrypt_embedding, encrypt_embedding

logger = logging.getLogger(__name__)


def normalize_course_list(
    courses: Optional[Sequence[str]] = None,
    primary_course: Optional[str] = None,
) -> List[str]:
    """Return trimmed, case-insensitively deduplicated course names preserving order."""
    merged: List[str] = []
    seen: set[str] = set()
    candidates: List[str] = []
    if courses:
        candidates.extend(str(c) for c in courses if c is not None)
    if primary_course is not None:
        candidates.append(str(primary_course))
    for item in candidates:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged


def init_db(db_path: str) -> "AttendanceDB":
    """Initialize SQLite schema at ``db_path`` and return an ``AttendanceDB`` handle."""
    return AttendanceDB(db_path)


class AttendanceDB:
    """Thread-safe SQLite database manager for students, encrypted templates, attendance, and audit logs."""

    def __init__(self, db_path: str, retention_days: int = 120) -> None:
        self.db_path = db_path
        self.retention_days = int(retention_days)
        if db_path != ":memory:":
            parent_dir = os.path.dirname(os.path.abspath(self.db_path))
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        self._lock = threading.RLock()
        self.conn: Optional[sqlite3.Connection] = sqlite3.connect(
            db_path, check_same_thread=False
        )
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _get_conn(self) -> sqlite3.Connection:
        if self.conn is None:
            raise RuntimeError("Database connection is closed.")
        return self.conn

    def _create_tables(self) -> None:
        """Create tables and perform lightweight additive schema migrations."""
        with self._lock:
            conn = self._get_conn()
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    roll_no TEXT UNIQUE NOT NULL,
                    course TEXT NOT NULL DEFAULT 'CS101 - Intro to Computer Science',
                    enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP,
                    embedding_path TEXT,
                    embedding_enc BLOB,
                    image_paths TEXT NOT NULL DEFAULT '[]',
                    consent_given BOOLEAN DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    is_active BOOLEAN DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER REFERENCES students(id) ON DELETE SET NULL,
                    student_name TEXT NOT NULL DEFAULT 'Unknown',
                    roll_no TEXT NOT NULL DEFAULT 'N/A',
                    course TEXT NOT NULL,
                    date TEXT,
                    time TEXT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    confidence FLOAT DEFAULT 0.0,
                    liveness_score FLOAT DEFAULT 0.0,
                    liveness_method TEXT DEFAULT 'texture_only',
                    method TEXT DEFAULT 'arcface',
                    status TEXT NOT NULL DEFAULT 'present',
                    flagged BOOLEAN DEFAULT 0,
                    image_path TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    reviewed_at TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS access_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    user_name TEXT DEFAULT 'system',
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    details TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS enrollment_images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER REFERENCES students(id) ON DELETE CASCADE,
                    image_hash TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS student_courses (
                    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
                    course TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (student_id, course)
                );
                """
            )
            # Ensure newer columns exist if upgrading an older DB file
            self._ensure_columns(
                conn,
                "students",
                {
                    "course": "TEXT NOT NULL DEFAULT 'CS101 - Intro to Computer Science'",
                    "expires_at": "TIMESTAMP",
                    "embedding_enc": "BLOB",
                    "image_paths": "TEXT NOT NULL DEFAULT '[]'",
                    "consent_given": "BOOLEAN DEFAULT 1",
                    "status": "TEXT NOT NULL DEFAULT 'active'",
                },
            )
            self._ensure_columns(
                conn,
                "attendance",
                {
                    "student_name": "TEXT NOT NULL DEFAULT 'Unknown'",
                    "roll_no": "TEXT NOT NULL DEFAULT 'N/A'",
                    "date": "TEXT",
                    "time": "TEXT",
                    "liveness_method": "TEXT DEFAULT 'texture_only'",
                    "status": "TEXT NOT NULL DEFAULT 'present'",
                    "image_path": "TEXT NOT NULL DEFAULT ''",
                    "reviewed_at": "TIMESTAMP",
                },
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_course ON attendance(course);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attendance_flagged ON attendance(flagged);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_student_courses_course ON student_courses(course);")
            # Backfill legacy single-course enrollments into student_courses without overwriting edited records
            conn.execute(
                """
                INSERT OR IGNORE INTO student_courses (student_id, course)
                SELECT s.id, TRIM(s.course)
                FROM students s
                WHERE TRIM(COALESCE(s.course, '')) != ''
                  AND NOT EXISTS (
                      SELECT 1 FROM student_courses sc WHERE sc.student_id = s.id
                  )
                """
            )
            conn.commit()

    @staticmethod
    def _ensure_columns(
        conn: sqlite3.Connection, table: str, columns: Dict[str, str]
    ) -> None:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for col_name, col_def in columns.items():
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    @staticmethod
    def _normalize_date(value: Optional[Union[str, date_type, datetime]]) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, (datetime, date_type)):
            return value.strftime("%Y-%m-%d")
        return str(value).strip()[:10]

    @staticmethod
    def _row_to_student_dict(
        row: sqlite3.Row, enrolled_courses: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        data = dict(row)
        data["is_active"] = bool(data.get("is_active", 1))
        data["consent_given"] = bool(data.get("consent_given", 1))
        courses = normalize_course_list(
            courses=enrolled_courses,
            primary_course=data.get("course"),
        )
        data["courses"] = courses
        data["course"] = courses[0] if courses else str(data.get("course") or "")
        try:
            data["image_paths"] = json.loads(data.get("image_paths") or "[]")
        except (json.JSONDecodeError, TypeError):
            data["image_paths"] = []
        return data

    def _get_student_courses_map(self) -> Dict[int, List[str]]:
        """Return {student_id: [course, ...]} from student_courses ordered by assignment."""
        with self._lock:
            rows = (
                self._get_conn()
                .execute(
                    """
                    SELECT student_id, course
                    FROM student_courses
                    ORDER BY created_at ASC, course ASC
                    """
                )
                .fetchall()
            )
        course_map: Dict[int, List[str]] = {}
        for row in rows:
            sid = int(row["student_id"])
            course_name = str(row["course"] or "").strip()
            if course_name:
                course_map.setdefault(sid, []).append(course_name)
        return course_map

    @staticmethod
    def _row_to_attendance_dict(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["flagged"] = bool(data.get("flagged", 0))
        ts = str(data.get("timestamp") or "")
        if not data.get("date") and len(ts) >= 10:
            data["date"] = ts[:10]
        if not data.get("time") and len(ts) >= 19:
            data["time"] = ts[11:19]
        if not data.get("student_name"):
            data["student_name"] = data.get("name") or "Unknown"
        return data

    def enroll_student(
        self,
        name: str,
        roll_no: str,
        embedding_path: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
        encryption_key: Optional[Union[bytes, str]] = None,
        course: str = "CS101 - Intro to Computer Science",
        courses: Optional[Sequence[str]] = None,
        image_paths: Optional[List[str]] = None,
        consent_given: bool = True,
        retention_days: Optional[int] = None,
    ) -> int:
        """Insert a new student with an encrypted embedding, enrolled courses, and expiry."""
        enrolled_courses = normalize_course_list(courses=courses, primary_course=course)
        if not enrolled_courses:
            raise ValueError("At least one enrolled course is required.")
        primary_course = enrolled_courses[0]

        now = datetime.now()
        days = int(retention_days if retention_days is not None else self.retention_days)
        expires_at = (now + timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        enrolled_at = now.strftime("%Y-%m-%d %H:%M:%S")

        embedding_blob: Optional[bytes] = None
        if embedding is not None:
            arr = np.asarray(embedding, dtype=np.float32).ravel()
            if encryption_key is not None:
                embedding_blob = encrypt_embedding(arr, encryption_key)
            else:
                raise ValueError("encryption_key is required when storing embedding in database.")

        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                """
                INSERT INTO students (
                    name, roll_no, course, enrolled_at, expires_at,
                    embedding_path, embedding_enc, image_paths, consent_given,
                    status, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', 1)
                """,
                (
                    name.strip(),
                    roll_no.strip(),
                    primary_course,
                    enrolled_at,
                    expires_at,
                    embedding_path,
                    embedding_blob,
                    json.dumps(image_paths or []),
                    1 if consent_given else 0,
                ),
            )
            student_id = int(cursor.lastrowid)
            conn.executemany(
                "INSERT OR IGNORE INTO student_courses (student_id, course) VALUES (?, ?)",
                [(student_id, c) for c in enrolled_courses],
            )
            conn.commit()
            self.log_access(
                action="ENROLL_STUDENT",
                details=(
                    f"student_id={student_id}, roll_no={roll_no.strip()}, "
                    f"course={primary_course}, courses={' | '.join(enrolled_courses)}, "
                    f"encrypted={embedding_blob is not None or bool(embedding_path)}, expires_at={expires_at}"
                ),
            )
            return student_id

    def update_student_courses(
        self, student_id: int, courses: Sequence[str]
    ) -> Optional[Dict[str, Any]]:
        """Replace a student's enrolled courses list and keep primary course synced."""
        normalized_courses = normalize_course_list(courses=courses)
        if not normalized_courses:
            raise ValueError("At least one enrolled course is required.")

        with self._lock:
            existing = self.get_student(student_id)
            if existing is None:
                return None

            conn = self._get_conn()
            conn.execute("DELETE FROM student_courses WHERE student_id = ?", (student_id,))
            conn.executemany(
                "INSERT OR IGNORE INTO student_courses (student_id, course) VALUES (?, ?)",
                [(student_id, c) for c in normalized_courses],
            )
            conn.execute(
                "UPDATE students SET course = ? WHERE id = ?",
                (normalized_courses[0], student_id),
            )
            conn.commit()

        self.log_access(
            action="UPDATE_STUDENT_COURSES",
            details=(
                f"student_id={student_id}, name={existing['name']}, roll_no={existing['roll_no']}, "
                f"course={normalized_courses[0]}, courses={' | '.join(normalized_courses)}"
            ),
        )
        return self.get_student(student_id)

    def get_all_student_embeddings(
        self,
        encryption_key: Optional[Union[bytes, str]] = None,
        course: Optional[str] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Decrypt and return active student embeddings, optionally filtered to one course."""
        course_filter = str(course or "").strip().lower()
        with self._lock:
            rows = (
                self._get_conn()
                .execute(
                    """
                    SELECT id, name, roll_no, course, embedding_path, embedding_enc
                    FROM students
                    WHERE is_active = 1 AND status = 'active'
                    """
                )
                .fetchall()
            )
            course_map = self._get_student_courses_map()

        gallery: Dict[int, Dict[str, Any]] = {}
        for row in rows:
            sid = int(row["id"])
            enrolled_courses = normalize_course_list(
                courses=course_map.get(sid),
                primary_course=row["course"],
            )
            if course_filter and not any(c.lower() == course_filter for c in enrolled_courses):
                continue

            emb: Optional[np.ndarray] = None
            enc_blob = row["embedding_enc"]
            emb_path = row["embedding_path"]

            try:
                if enc_blob is not None and encryption_key is not None:
                    emb = decrypt_embedding(bytes(enc_blob), encryption_key)
                elif emb_path and os.path.exists(emb_path):
                    if emb_path.endswith(".enc") and encryption_key is not None:
                        with open(emb_path, "rb") as fh:
                            emb = decrypt_embedding(fh.read(), encryption_key)
                    elif emb_path.endswith(".npy"):
                        emb = np.load(emb_path, allow_pickle=False)
            except Exception as exc:
                logger.error("Failed to decrypt embedding for student_id=%d: %s", sid, exc)
                continue

            if emb is not None:
                gallery[sid] = {
                    "id": sid,
                    "name": row["name"],
                    "roll_no": row["roll_no"],
                    "course": enrolled_courses[0] if enrolled_courses else row["course"],
                    "courses": enrolled_courses,
                    "embedding": np.asarray(emb, dtype=np.float32).ravel(),
                }
        return gallery

    def mark_attendance(
        self,
        student_id: Optional[int],
        course: str,
        confidence: float,
        liveness_score: float,
        method: str = "arcface",
        flagged: bool = False,
        student_name: str = "Unknown",
        roll_no: str = "N/A",
        status: Optional[str] = None,
        liveness_method: str = "texture_only",
        image_path: str = "",
        notes: str = "",
    ) -> bool:
        """Mark attendance while preventing duplicate PRESENT records for same student+course+day.

        Returns True if a new row was inserted, False if skipped due to duplicate marking.
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        effective_status = status or ("flagged" if flagged else "present")

        with self._lock:
            conn = self._get_conn()
            if student_id is not None and effective_status == "present":
                existing = conn.execute(
                    """
                    SELECT id FROM attendance
                    WHERE student_id = ?
                      AND course = ?
                      AND COALESCE(date, DATE(timestamp)) = ?
                      AND status = 'present'
                    LIMIT 1
                    """,
                    (student_id, course, date_str),
                ).fetchone()
                if existing is not None:
                    logger.debug(
                        "Duplicate attendance skipped for student_id=%d course=%s date=%s",
                        student_id,
                        course,
                        date_str,
                    )
                    return False

            if student_id is not None and student_name == "Unknown":
                student = self.get_student(student_id)
                if student:
                    student_name = student["name"]
                    roll_no = student["roll_no"]

            conn.execute(
                """
                INSERT INTO attendance (
                    student_id, student_name, roll_no, course, date, time, timestamp,
                    confidence, liveness_score, liveness_method, method,
                    status, flagged, image_path, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    student_name,
                    roll_no,
                    course,
                    date_str,
                    time_str,
                    timestamp_str,
                    round(float(confidence), 4),
                    round(float(liveness_score), 4),
                    liveness_method,
                    method,
                    effective_status,
                    1 if flagged else 0,
                    image_path,
                    notes,
                ),
            )
            conn.commit()
            self.log_access(
                action="MARK_ATTENDANCE" if not flagged else "FLAG_ATTENDANCE",
                details=(
                    f"student_id={student_id}, name={student_name}, course={course}, "
                    f"status={effective_status}, conf={confidence:.3f}, live={liveness_score:.3f}"
                ),
            )
            return True

    def get_attendance(
        self,
        course: Optional[str] = None,
        date: Optional[Union[str, date_type, datetime]] = None,
        student_id: Optional[int] = None,
        status: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Query attendance records joined with student metadata."""
        query = """
            SELECT
                a.id,
                a.student_id,
                COALESCE(NULLIF(a.student_name, ''), s.name, 'Unknown') AS student_name,
                COALESCE(NULLIF(a.student_name, ''), s.name, 'Unknown') AS name,
                COALESCE(NULLIF(a.roll_no, ''), s.roll_no, 'N/A') AS roll_no,
                a.course,
                COALESCE(a.date, DATE(a.timestamp)) AS date,
                COALESCE(a.time, TIME(a.timestamp)) AS time,
                a.timestamp,
                a.confidence,
                a.liveness_score,
                a.liveness_method,
                a.method,
                a.status,
                a.flagged,
                a.image_path,
                a.notes,
                a.reviewed_at
            FROM attendance a
            LEFT JOIN students s ON a.student_id = s.id
            WHERE 1=1
        """
        params: List[Any] = []

        if course:
            query += " AND a.course = ?"
            params.append(course)
        if date:
            query += " AND COALESCE(a.date, DATE(a.timestamp)) = ?"
            params.append(self._normalize_date(date))
        if student_id is not None:
            query += " AND a.student_id = ?"
            params.append(student_id)
        if status:
            query += " AND a.status = ?"
            params.append(status)

        query += " ORDER BY a.timestamp DESC, a.id DESC"
        if limit is not None and limit > 0:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._lock:
            rows = self._get_conn().execute(query, params).fetchall()
            return [self._row_to_attendance_dict(row) for row in rows]

    def export_csv(
        self,
        course: Optional[str],
        start_date: Optional[Union[str, date_type, datetime]],
        end_date: Optional[Union[str, date_type, datetime]],
        output_path: str,
    ) -> str:
        """Export filtered attendance records to a CSV file and return its filepath."""
        query = """
            SELECT
                a.id,
                a.student_id,
                COALESCE(NULLIF(a.student_name, ''), s.name, 'Unknown') AS student_name,
                COALESCE(NULLIF(a.roll_no, ''), s.roll_no, 'N/A') AS roll_no,
                a.course,
                COALESCE(a.date, DATE(a.timestamp)) AS date,
                COALESCE(a.time, TIME(a.timestamp)) AS time,
                a.timestamp,
                a.confidence,
                a.liveness_score,
                a.liveness_method,
                a.method,
                a.status,
                a.flagged,
                a.notes
            FROM attendance a
            LEFT JOIN students s ON a.student_id = s.id
            WHERE 1=1
        """
        params: List[Any] = []
        if course:
            query += " AND a.course = ?"
            params.append(course)
        if start_date:
            query += " AND COALESCE(a.date, DATE(a.timestamp)) >= ?"
            params.append(self._normalize_date(start_date))
        if end_date:
            query += " AND COALESCE(a.date, DATE(a.timestamp)) <= ?"
            params.append(self._normalize_date(end_date))
        query += " ORDER BY a.timestamp ASC, a.id ASC"

        with self._lock:
            rows = self._get_conn().execute(query, params).fetchall()

        records = [self._row_to_attendance_dict(row) for row in rows]
        abs_output = os.path.abspath(output_path)
        parent_dir = os.path.dirname(abs_output)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        fieldnames = [
            "id", "student_id", "student_name", "roll_no", "course",
            "date", "time", "timestamp", "confidence", "liveness_score",
            "liveness_method", "method", "status", "flagged", "notes",
        ]
        with open(abs_output, "w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for record in records:
                writer.writerow(record)

        self.log_access(
            action="EXPORT_CSV",
            details=f"count={len(records)}, course={course or 'ALL'}, path={abs_output}",
        )
        return abs_output

    def delete_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        """Delete a student, their embedding file, attendance references, and return metadata."""
        student = self.get_student(student_id)
        if student is None:
            return None

        emb_path = student.get("embedding_path")
        if emb_path and os.path.exists(emb_path):
            try:
                os.remove(emb_path)
            except OSError:
                pass

        for path in student.get("image_paths", []):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

        roll_no = str(student.get("roll_no") or "").strip()
        with self._lock:
            conn = self._get_conn()
            # Clean up any flagged/attendance snapshot files for this student
            att_imgs = conn.execute(
                """
                SELECT image_path FROM attendance
                WHERE (student_id = ? OR (? != '' AND LOWER(roll_no) = LOWER(?)))
                  AND image_path != ''
                """,
                (student_id, roll_no, roll_no),
            ).fetchall()
            for row in att_imgs:
                p = row["image_path"]
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

            conn.execute(
                "DELETE FROM attendance WHERE student_id = ? OR (? != '' AND LOWER(roll_no) = LOWER(?))",
                (student_id, roll_no, roll_no),
            )
            conn.execute("DELETE FROM enrollment_images WHERE student_id = ?", (student_id,))
            conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
            conn.commit()

        self.log_access(
            action="DELETE_STUDENT",
            details=f"student_id={student_id}, roll_no={roll_no} (GDPR erasure)",
        )
        return student

    def delete_attendance_record(self, attendance_id: int) -> bool:
        """Delete a single attendance record and any attached snapshot image."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT id, student_id, roll_no, course, image_path FROM attendance WHERE id = ?",
                (attendance_id,),
            ).fetchone()
            if row is None:
                return False

            img_path = row["image_path"]
            if img_path and os.path.exists(img_path):
                try:
                    os.remove(img_path)
                except OSError:
                    pass

            conn.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
            conn.commit()

        self.log_access(
            action="DELETE_ATTENDANCE",
            details=f"attendance_id={attendance_id}, roll_no={row['roll_no']}, course={row['course']}",
        )
        return True

    def get_flagged(self, course: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all flagged attendance records requiring manual confirmation."""
        query = """
            SELECT
                a.id,
                a.student_id,
                COALESCE(NULLIF(a.student_name, ''), s.name, 'Unknown') AS student_name,
                COALESCE(NULLIF(a.roll_no, ''), s.roll_no, 'N/A') AS roll_no,
                a.course,
                COALESCE(a.date, DATE(a.timestamp)) AS date,
                COALESCE(a.time, TIME(a.timestamp)) AS time,
                a.timestamp,
                a.confidence,
                a.liveness_score,
                a.liveness_method,
                a.method,
                a.status,
                a.flagged,
                a.image_path,
                a.notes
            FROM attendance a
            LEFT JOIN students s ON a.student_id = s.id
            WHERE (a.flagged = 1 OR a.status = 'flagged')
        """
        params: List[Any] = []
        if course:
            query += " AND a.course = ?"
            params.append(course)
        query += " ORDER BY a.timestamp DESC, a.id DESC"

        with self._lock:
            rows = self._get_conn().execute(query, params).fetchall()
            return [self._row_to_attendance_dict(row) for row in rows]

    def update_attendance(
        self, attendance_id: int, present: bool, notes: str = ""
    ) -> bool:
        """Manually confirm (present=True) or reject (present=False) a flagged attendance record."""
        reviewed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_status = "present" if present else "absent"

        with self._lock:
            conn = self._get_conn()
            existing = conn.execute(
                "SELECT id, student_id, course, image_path FROM attendance WHERE id = ?",
                (attendance_id,),
            ).fetchone()
            if existing is None:
                return False

            conn.execute(
                """
                UPDATE attendance
                SET status = ?,
                    flagged = 0,
                    notes = CASE WHEN ? != '' THEN ? ELSE notes END,
                    reviewed_at = ?
                WHERE id = ?
                """,
                (new_status, notes.strip(), notes.strip(), reviewed_at, attendance_id),
            )
            conn.commit()

        self.log_access(
            action="APPROVE_ATTENDANCE" if present else "REJECT_ATTENDANCE",
            details=(
                f"attendance_id={attendance_id}, student_id={existing['student_id']}, "
                f"course={existing['course']}, new_status={new_status}"
            ),
        )
        return True

    def set_retention_period(self, days: int) -> None:
        """Update retention period (in days) for future enrollments."""
        if days < 1:
            raise ValueError("Retention period must be >= 1 day.")
        self.retention_days = int(days)

    def cleanup_expired(self) -> int:
        """Purge students whose retention period has expired. Returns number purged."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            expired_rows = (
                self._get_conn()
                .execute(
                    "SELECT id FROM students WHERE expires_at IS NOT NULL AND expires_at <= ?",
                    (now_str,),
                )
                .fetchall()
            )
        count = 0
        for row in expired_rows:
            if self.delete_student(int(row["id"])):
                count += 1
        if count > 0:
            self.log_access(
                action="RETENTION_CLEANUP",
                details=f"Purged {count} expired student biometric record(s).",
            )
        return count

    def log_access(
        self, action: str, user: str = "system", details: str = ""
    ) -> int:
        """Insert an audit log entry."""
        with self._lock:
            conn = self._get_conn()
            cursor = conn.execute(
                "INSERT INTO access_logs (action, user_name, details) VALUES (?, ?, ?)",
                (action, user, details),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_access_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent privacy & security access logs."""
        with self._lock:
            rows = (
                self._get_conn()
                .execute(
                    "SELECT * FROM access_logs ORDER BY timestamp DESC, id DESC LIMIT ?",
                    (int(limit),),
                )
                .fetchall()
            )
            return [dict(row) for row in rows]

    def get_stats(self) -> Dict[str, Any]:
        """Return dashboard summary counts."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        with self._lock:
            conn = self._get_conn()
            total_students = conn.execute(
                "SELECT COUNT(*) FROM students WHERE is_active = 1 AND status = 'active'"
            ).fetchone()[0]
            today_attendance = conn.execute(
                "SELECT COUNT(*) FROM attendance WHERE COALESCE(date, DATE(timestamp)) = ? AND status = 'present'",
                (today_str,),
            ).fetchone()[0]
            flagged_count = conn.execute(
                "SELECT COUNT(*) FROM attendance WHERE flagged = 1 OR status = 'flagged'"
            ).fetchone()[0]

        rate = round((today_attendance / total_students) * 100.0, 1) if total_students > 0 else 0.0
        return {
            "total_students": int(total_students),
            "today_attendance": int(today_attendance),
            "flagged_count": int(flagged_count),
            "flagged_cases": int(flagged_count),
            "attendance_rate": min(rate, 100.0),
            "today_date": today_str,
        }

    def get_distinct_courses(self) -> List[str]:
        """Return distinct courses from attendance, students, and student_courses tables."""
        with self._lock:
            rows = (
                self._get_conn()
                .execute(
                    """
                    SELECT DISTINCT course FROM attendance WHERE course != ''
                    UNION
                    SELECT DISTINCT course FROM students WHERE course != ''
                    UNION
                    SELECT DISTINCT course FROM student_courses WHERE course != ''
                    ORDER BY course ASC
                    """
                )
                .fetchall()
            )
            return [row["course"] for row in rows]

    def get_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM students WHERE id = ?", (student_id,)
            ).fetchone()
            if row is None:
                return None
            course_rows = conn.execute(
                """
                SELECT course FROM student_courses
                WHERE student_id = ?
                ORDER BY created_at ASC, course ASC
                """,
                (student_id,),
            ).fetchall()
            enrolled_courses = [str(r["course"]) for r in course_rows]
            return self._row_to_student_dict(row, enrolled_courses=enrolled_courses)

    def get_student_by_roll(self, roll_no: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM students WHERE LOWER(roll_no) = LOWER(?)",
                (roll_no.strip(),),
            ).fetchone()
            if row is None:
                return None
            course_rows = conn.execute(
                """
                SELECT course FROM student_courses
                WHERE student_id = ?
                ORDER BY created_at ASC, course ASC
                """,
                (int(row["id"]),),
            ).fetchall()
            enrolled_courses = [str(r["course"]) for r in course_rows]
            return self._row_to_student_dict(row, enrolled_courses=enrolled_courses)

    def get_all_students(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = (
                self._get_conn()
                .execute("SELECT * FROM students WHERE is_active = 1 ORDER BY id DESC")
                .fetchall()
            )
            course_map = self._get_student_courses_map()
            return [
                self._row_to_student_dict(row, enrolled_courses=course_map.get(int(row["id"])))
                for row in rows
            ]

    def close(self) -> None:
        with self._lock:
            if self.conn is not None:
                self.conn.close()
                self.conn = None

    def __enter__(self) -> "AttendanceDB":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
