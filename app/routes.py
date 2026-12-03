"""Main blueprint routes for dashboard, enrollment, multi-face & live attendance, review, students, and audit logs."""

from __future__ import annotations

import base64
import csv
import functools
import hmac
import io
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

from flask import (
    Blueprint,
    Response,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

main = Blueprint("main", __name__)

_DATA_URL_RE = re.compile(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", re.DOTALL)
_KV_DETAIL_RE = re.compile(r"(?:^|,\s*)([a-zA-Z0-9_]+)=([^,]+)")


def _is_admin() -> bool:
    return bool(session.get("is_admin", False))


def _current_actor() -> str:
    if _is_admin():
        return str(session.get("admin_user") or "admin")
    return "student"


def _safe_next_url(target: str) -> str:
    cleaned = (target or "").strip()
    if cleaned.startswith("/") and not cleaned.startswith("//"):
        return cleaned
    return ""


def admin_required(view_func):
    """Restrict access to authenticated Admin (teacher/instructor) sessions."""

    @functools.wraps(view_func)
    def wrapped(*args, **kwargs):
        if _is_admin():
            return view_func(*args, **kwargs)
        wants_json = (
            request.path.startswith("/api/")
            or request.method == "DELETE"
            or request.is_json
            or request.accept_mimetypes.best == "application/json"
        )
        if wants_json:
            return jsonify({"success": False, "error": "Admin authentication required."}), 401
        flash("Please sign in as Admin (Instructor) to access that section.", "warning")
        next_target = _safe_next_url(request.full_path.rstrip("?"))
        return redirect(url_for("main.admin_login", next=next_target))

    return wrapped


def _parse_audit_log_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Parse raw audit log text into structured columns for tabular rendering."""
    action = str(entry.get("action") or "EVENT").strip()
    details = str(entry.get("details") or "").strip()

    kv: Dict[str, str] = {}
    for key, val in _KV_DETAIL_RE.findall(details):
        kv[key.strip()] = val.strip()

    target_parts: List[str] = []
    if kv.get("name"):
        target_parts.append(kv["name"])
    if kv.get("roll_no"):
        roll_clean = kv["roll_no"].replace(" (GDPR erasure)", "").strip()
        target_parts.append(f"Roll {roll_clean}")
    if kv.get("student_id"):
        target_parts.append(f"Student #{kv['student_id']}")
    if kv.get("attendance_id"):
        target_parts.append(f"Record #{kv['attendance_id']}")
    if kv.get("user"):
        target_parts.append(f"Admin: {kv['user']}")
    target_display = " • ".join(target_parts) if target_parts else "—"

    course_display = kv.get("course") or "—"

    summary_parts: List[str] = []
    if kv.get("status"):
        summary_parts.append(f"status: {kv['status']}")
    if kv.get("new_status"):
        summary_parts.append(f"new status: {kv['new_status']}")
    if kv.get("conf"):
        try:
            summary_parts.append(f"confidence: {float(kv['conf']) * 100:.1f}%")
        except ValueError:
            summary_parts.append(f"conf: {kv['conf']}")
    if kv.get("best_sim"):
        try:
            summary_parts.append(f"best match: {float(kv['best_sim']) * 100:.1f}%")
        except ValueError:
            summary_parts.append(f"best_sim: {kv['best_sim']}")
    if kv.get("live"):
        try:
            summary_parts.append(f"liveness: {float(kv['live']) * 100:.1f}%")
        except ValueError:
            summary_parts.append(f"live: {kv['live']}")
    if kv.get("encrypted"):
        summary_parts.append(f"encrypted: {kv['encrypted']}")
    if kv.get("expires_at"):
        summary_parts.append(f"expires: {kv['expires_at']}")
    if kv.get("courses"):
        summary_parts.append(f"courses: {kv['courses']}")
    if kv.get("enrolled_in"):
        summary_parts.append(f"enrolled in: {kv['enrolled_in']}")
    if kv.get("records") or kv.get("count"):
        cnt = kv.get("records") or kv.get("count")
        summary_parts.append(f"rows: {cnt}")
    if kv.get("date"):
        summary_parts.append(f"date: {kv['date']}")
    if "GDPR erasure" in details:
        summary_parts.append("GDPR erasure")

    summary_display = " • ".join(summary_parts) if summary_parts else (details or "—")

    if action in {
        "MARK_ATTENDANCE",
        "ENROLL_STUDENT",
        "APPROVE_ATTENDANCE",
        "ADMIN_LOGIN",
        "UPDATE_STUDENT_COURSES",
    }:
        action_tone = "present"
    elif action in {"FLAG_ATTENDANCE", "EXPORT_CSV", "EXPORT_AUDIT_LOGS", "RETENTION_CLEANUP"}:
        action_tone = "flagged"
    elif action in {
        "UNKNOWN_REJECTED",
        "NOT_ENROLLED_REJECTED",
        "DELETE_STUDENT",
        "DELETE_ATTENDANCE",
        "REJECT_ATTENDANCE",
        "ADMIN_LOGIN_FAILED",
        "UPLOAD_ATTENDANCE_BLOCKED",
    }:
        action_tone = "absent"
    else:
        action_tone = "neutral"

    return {
        "id": entry.get("id", ""),
        "timestamp": entry.get("timestamp", ""),
        "action": action,
        "action_tone": action_tone,
        "user_name": entry.get("user_name") or "system",
        "target": target_display,
        "course": course_display,
        "summary": summary_display,
        "details": details,
    }


def _allowed_filename(filename: str) -> bool:
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def _decode_base64_image(data_url: str) -> bytes:
    """Decode a base64 image data URI into raw image bytes."""
    payload = data_url.strip()
    match = _DATA_URL_RE.match(payload)
    raw_b64 = match.group(2) if match else payload
    return base64.b64decode(raw_b64, validate=True)


def _get_components():
    db = current_app.config["DB"]
    pipeline = current_app.config["PIPELINE"]
    enrollment = current_app.config["ENROLLMENT_MANAGER"]
    return db, pipeline, enrollment


def _get_course_choices() -> List[str]:
    db, _, _ = _get_components()
    defaults = list(current_app.config.get("DEFAULT_COURSES", []))
    existing = db.get_distinct_courses()
    merged = list(defaults)
    for course in existing:
        if course not in merged:
            merged.append(course)
    return merged


def _snapshot_url_from_path(image_path: str) -> str:
    """Convert an internal static/uploads/... path into a Flask static URL."""
    if not image_path or not os.path.exists(image_path):
        return ""
    static_root = os.path.abspath(os.path.join(current_app.root_path, "static"))
    abs_img = os.path.abspath(image_path)
    if abs_img.startswith(static_root):
        rel = os.path.relpath(abs_img, static_root).replace(os.sep, "/")
        return url_for("static", filename=rel)
    return ""


def _render_dashboard_page():
    """Render Admin dashboard with today's statistics and last 20 attendance entries."""
    db, _, _ = _get_components()
    stats = db.get_stats()
    recent_attendance = db.get_attendance(limit=20)
    detector = current_app.config["DETECTOR"]
    recognizer = current_app.config["RECOGNIZER"]
    liveness = current_app.config["LIVENESS"]
    system_info = {
        "detector": detector.backend,
        "recognizer": f"{recognizer.model_type} ({recognizer.arcface_model})"
        if recognizer.model_type == "arcface"
        else recognizer.model_type,
        "liveness": f"Texture (LBP+FFT) + Blink ({liveness.blink_detector.backend if liveness.blink_detector else 'unavailable'})",
        "accept_threshold": current_app.config["RECOGNITION_THRESHOLD"],
        "flag_threshold": current_app.config["FLAG_THRESHOLD"],
        "liveness_threshold": current_app.config["LIVENESS_THRESHOLD"],
        "retention_days": current_app.config["RETENTION_DAYS"],
    }
    return render_template(
        "dashboard.html",
        stats=stats,
        recent_attendance=recent_attendance,
        system_info=system_info,
    )


def _render_attendance_page():
    """Render Student live check-in view or Admin attendance management view."""
    db, _, _ = _get_components()
    courses = _get_course_choices()
    today = datetime.now().strftime("%Y-%m-%d")

    if not _is_admin():
        return render_template(
            "attendance.html",
            records=[],
            courses=courses,
            selected_course="",
            selected_date="",
            today=today,
            last_result=None,
            is_admin_view=False,
        )

    selected_course = request.args.get("course", "").strip()
    selected_date = request.args.get("date", "").strip()
    records = db.get_attendance(
        course=selected_course or None,
        date=selected_date or None,
    )
    return render_template(
        "attendance.html",
        records=records,
        courses=courses,
        selected_course=selected_course,
        selected_date=selected_date,
        today=today,
        last_result=None,
        is_admin_view=True,
    )


@main.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    """Authenticate instructor/admin access to management pages."""
    next_url = _safe_next_url(request.values.get("next", ""))
    if _is_admin():
        return redirect(next_url or url_for("main.dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        expected_user = str(current_app.config.get("ADMIN_USERNAME", "admin"))
        expected_pass = str(current_app.config.get("ADMIN_PASSWORD", "admin123"))

        valid_user = hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
        valid_pass = hmac.compare_digest(password.encode("utf-8"), expected_pass.encode("utf-8"))

        db, _, _ = _get_components()
        if valid_user and valid_pass:
            session["is_admin"] = True
            session["admin_user"] = expected_user
            db.log_access(
                action="ADMIN_LOGIN",
                user=expected_user,
                details=f"user={expected_user}",
            )
            flash("Signed in as Admin.", "success")
            return redirect(next_url or url_for("main.dashboard"))

        db.log_access(
            action="ADMIN_LOGIN_FAILED",
            user=username or "unknown",
            details=f"user={username or 'unknown'}",
        )
        flash("Invalid admin username or password.", "danger")

    return render_template("admin_login.html", next_url=next_url)


@main.route("/admin/logout", methods=["POST"])
def admin_logout():
    """Sign out of Admin session and return to Student live check-in view."""
    if _is_admin():
        db, _, _ = _get_components()
        actor = _current_actor()
        db.log_access(action="ADMIN_LOGOUT", user=actor, details=f"user={actor}")
    session.pop("is_admin", None)
    session.pop("admin_user", None)
    flash("Signed out of Admin session.", "info")
    return redirect(url_for("main.attendance"))


@main.route("/", methods=["GET"])
def dashboard():
    """Student view lands directly on Live Attendance; Admin lands on Dashboard."""
    if not _is_admin():
        return _render_attendance_page()
    return _render_dashboard_page()


@main.route("/admin", methods=["GET"])
@main.route("/dashboard", methods=["GET"])
@admin_required
def admin_dashboard():
    """Explicit Admin dashboard route."""
    return _render_dashboard_page()


@main.route("/enroll", methods=["GET", "POST"])
@admin_required
def enroll():
    """Render enrollment page (GET) or process student enrollment (POST)."""
    db, pipeline, _ = _get_components()
    courses = _get_course_choices()

    if request.method == "GET":
        return render_template("enroll.html", courses=courses)

    name = request.form.get("name", "").strip()
    roll_no = request.form.get("roll_no", "").strip()
    selected_courses = [c.strip() for c in request.form.getlist("courses") if c.strip()]
    single_course = request.form.get("course", "").strip()
    if not selected_courses:
        fallback_course = single_course or (
            courses[0] if courses else "CS101 - Intro to Computer Science"
        )
        selected_courses = [fallback_course]
    course = selected_courses[0]
    consent_given = request.form.get("consent_given") in ("on", "true", "1", "yes")

    if not consent_given:
        flash(
            "Signed informed consent confirmation is mandatory before enrolling biometric templates.",
            "danger",
        )
        return redirect(url_for("main.enroll"))

    if not name or not roll_no:
        flash("Student name and roll number are required.", "danger")
        return redirect(url_for("main.enroll"))

    if db.get_student_by_roll(roll_no):
        flash(f"A student with roll number '{roll_no}' is already enrolled.", "warning")
        return redirect(url_for("main.enroll"))

    image_bytes_list: List[bytes] = []
    for uploaded_file in request.files.getlist("images"):
        if not uploaded_file or not uploaded_file.filename:
            continue
        if not _allowed_filename(uploaded_file.filename):
            flash(
                f"Unsupported file format for '{uploaded_file.filename}'. Allowed: PNG, JPG, JPEG, WEBP, BMP.",
                "warning",
            )
            continue
        raw = uploaded_file.read()
        if raw:
            image_bytes_list.append(raw)

    for idx, data_url in enumerate(request.form.getlist("captured_images")):
        if not data_url or not data_url.strip():
            continue
        try:
            raw = _decode_base64_image(data_url)
            if raw:
                image_bytes_list.append(raw)
        except Exception:
            flash(f"Webcam capture #{idx + 1} could not be decoded.", "warning")

    if not image_bytes_list:
        flash(
            "Please upload at least one valid image or capture photos using the webcam.",
            "danger",
        )
        return redirect(url_for("main.enroll"))

    try:
        _, frames_count = pipeline.enroll_from_bytes(
            name=name,
            roll_no=roll_no,
            course=course,
            courses=selected_courses,
            images_bytes=image_bytes_list,
            consent_given=consent_given,
            keep_raw_images=bool(current_app.config.get("KEEP_RAW_ENROLLMENT_IMAGES", False)),
            enrollment_folder=current_app.config.get("ENROLLMENT_FOLDER"),
        )
    except Exception as exc:
        flash(f"Failed to enroll student: {exc}", "danger")
        return redirect(url_for("main.enroll"))

    flash(
        f"Enrolled {name} ({roll_no}) in {', '.join(selected_courses)} with Fernet-encrypted template from {frames_count} sample(s). Raw photos were minimized.",
        "success",
    )
    return redirect(url_for("main.students"))


@main.route("/attendance", methods=["GET"])
def attendance():
    """Render live camera check-in (Student) or attendance + management view (Admin)."""
    return _render_attendance_page()


@main.route("/attendance/live", methods=["GET"])
def attendance_live():
    """Render attendance page scrolled/focused to live camera check-in."""
    return redirect(url_for("main.attendance") + "#live-camera")


@main.route("/attendance/mark", methods=["POST"])
def mark_attendance():
    """Photo upload attendance marking is disabled; only live webcam check-in is allowed."""
    db, _, _ = _get_components()
    db.log_access(
        action="UPLOAD_ATTENDANCE_BLOCKED",
        user=_current_actor(),
        details="Photo upload rejected; live camera capture required",
    )
    msg = "Uploading photos to mark attendance is disabled. Please use Live Webcam Check-In."
    if request.is_json or request.accept_mimetypes.best == "application/json":
        return jsonify({"success": False, "error": msg}), 403
    flash(msg, "warning")
    return redirect(url_for("main.attendance")), 403


@main.route("/api/attendance/live", methods=["POST"])
def api_attendance_live():
    """JSON endpoint for multi-frame live webcam attendance & anti-spoofing check-in."""
    _, pipeline, _ = _get_components()
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    courses = _get_course_choices()
    course = str(payload.get("course", "")).strip() or (
        courses[0] if courses else "CS101 - Intro to Computer Science"
    )
    strategy = str(payload.get("liveness_strategy", "combined")).strip().lower()
    raw_frames = payload.get("frames") or []

    frames_bytes: List[bytes] = []
    for item in raw_frames:
        if isinstance(item, str) and item.strip():
            try:
                frames_bytes.append(_decode_base64_image(item))
            except Exception:
                continue

    if not frames_bytes:
        return jsonify({"success": False, "error": "No valid webcam frames received."}), 400

    result = pipeline.process_attendance_frames(
        frames_bytes=frames_bytes,
        course=course,
        liveness_strategy=strategy,
    )
    status_code = 200 if result["success"] else 422
    return jsonify(result), status_code


@main.route("/attendance/export", methods=["POST"])
@admin_required
def export_attendance():
    """Export filtered attendance records as a downloadable CSV file."""
    db, _, _ = _get_components()
    course = request.form.get("course", "").strip()
    date = request.form.get("date", "").strip()

    records = db.get_attendance(
        course=course or None,
        date=date or None,
    )

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "ID",
            "Name",
            "Roll No",
            "Course",
            "Date",
            "Time",
            "Confidence",
            "Liveness Score",
            "Liveness Method",
            "Recognition Method",
            "Status",
            "Flagged",
            "Notes",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec["id"],
                rec["student_name"],
                rec["roll_no"],
                rec["course"],
                rec["date"],
                rec["time"],
                f"{rec['confidence']:.4f}",
                f"{rec['liveness_score']:.4f}",
                rec.get("liveness_method", ""),
                rec.get("method", ""),
                rec["status"],
                "Yes" if rec["flagged"] else "No",
                rec.get("notes", ""),
            ]
        )

    db.log_access(
        action="EXPORT_CSV",
        user=_current_actor(),
        details=f"records={len(records)}, course={course or 'ALL'}, date={date or 'ALL'}",
    )
    suffix = date if date else datetime.now().strftime("%Y%m%d")
    filename = f"attendance_{suffix}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@main.route("/review", methods=["GET"])
@admin_required
def review():
    """Render flagged attendance cases requiring manual confirmation or rejection."""
    db, _, _ = _get_components()
    flagged_records = db.get_flagged()
    for rec in flagged_records:
        rec["snapshot_url"] = _snapshot_url_from_path(rec.get("image_path", ""))
    return render_template("review.html", records=flagged_records)


@main.route("/review/update", methods=["POST"])
@admin_required
def update_review():
    """Confirm or reject a flagged attendance record."""
    db, _, _ = _get_components()
    record_id = request.form.get("record_id", type=int)
    action = request.form.get("action", "").strip().lower()
    notes = request.form.get("notes", "").strip()

    if not record_id or action not in {"confirm", "reject"}:
        flash("Invalid review request parameters.", "danger")
        return redirect(url_for("main.review"))

    try:
        updated = db.update_attendance(
            attendance_id=record_id,
            present=(action == "confirm"),
            notes=notes,
        )
    except Exception as exc:
        flash(f"Unable to update flagged record: {exc}", "danger")
        return redirect(url_for("main.review"))

    if not updated:
        flash(f"Flagged record #{record_id} was not found.", "warning")
    elif action == "confirm":
        flash(f"Record #{record_id} confirmed as Present.", "success")
    else:
        flash(f"Record #{record_id} rejected and marked Absent.", "info")

    return redirect(url_for("main.review"))


@main.route("/students", methods=["GET"])
@admin_required
def students():
    """Render list of enrolled students."""
    db, _, _ = _get_components()
    student_list = db.get_all_students()
    return render_template(
        "students.html",
        students=student_list,
        student_count=len(student_list),
        courses=_get_course_choices(),
    )


@main.route("/students/<int:student_id>/courses", methods=["POST"])
@admin_required
def update_student_courses(student_id: int):
    """Update the list of courses an existing student is enrolled in."""
    _, _, enrollment = _get_components()
    selected_courses = [c.strip() for c in request.form.getlist("courses") if c.strip()]
    if not selected_courses:
        flash("Please select at least one course for the student.", "warning")
        return redirect(url_for("main.students"))

    try:
        updated = enrollment.update_student_courses(student_id, selected_courses)
    except Exception as exc:
        flash(f"Failed to update courses: {exc}", "danger")
        return redirect(url_for("main.students"))

    if not updated:
        flash(f"Student #{student_id} could not be found.", "warning")
    else:
        flash(
            f"Updated courses for {updated['name']} ({updated['roll_no']}): {', '.join(updated['courses'])}.",
            "success",
        )
    return redirect(url_for("main.students"))


@main.route("/students/delete/<int:student_id>", methods=["POST"])
@admin_required
def delete_student(student_id: int):
    """Delete an enrolled student and all associated biometric & attendance data."""
    _, _, enrollment = _get_components()
    deleted = enrollment.remove_student(student_id)
    if not deleted:
        flash(f"Student #{student_id} could not be found.", "warning")
        return redirect(url_for("main.students"))

    flash(
        f"Deleted all data for {deleted['name']} ({deleted['roll_no']}): encrypted template, snapshots, and attendance records erased.",
        "success",
    )
    return redirect(url_for("main.students"))


@main.route("/students/<int:student_id>", methods=["DELETE"])
@admin_required
def api_delete_student(student_id: int):
    """REST API endpoint to delete a student and purge all biometric data."""
    _, _, enrollment = _get_components()
    deleted = enrollment.remove_student(student_id)
    if not deleted:
        return jsonify({"success": False, "error": "Student not found"}), 404
    return jsonify({"success": True, "deleted": deleted["roll_no"]})


@main.route("/students/delete-by-roll", methods=["POST"])
@admin_required
def delete_student_by_roll():
    """Delete all data for a student identified by Roll Number."""
    db, _, enrollment = _get_components()
    roll_no = request.form.get("roll_no", "").strip()
    if not roll_no:
        flash("Please enter a Roll Number to delete.", "warning")
        return redirect(url_for("main.students"))

    student = db.get_student_by_roll(roll_no)
    if not student:
        flash(f"No enrolled student found with Roll Number '{roll_no}'.", "warning")
        return redirect(url_for("main.students"))

    deleted = enrollment.remove_student(int(student["id"]))
    flash(
        f"Deleted all data for {deleted['name']} ({deleted['roll_no']}): encrypted template, snapshots, and attendance records erased.",
        "success",
    )
    return redirect(url_for("main.students"))


@main.route("/attendance/delete/<int:record_id>", methods=["POST"])
@admin_required
def delete_attendance_record(record_id: int):
    """Delete a single attendance record."""
    db, _, _ = _get_components()
    if db.delete_attendance_record(record_id):
        flash(f"Deleted attendance record #{record_id}.", "success")
    else:
        flash(f"Attendance record #{record_id} was not found.", "warning")
    return redirect(url_for("main.attendance"))


@main.route("/students/cleanup", methods=["POST"])
@admin_required
def cleanup_expired_students():
    """Trigger retention policy cleanup manually."""
    db, _, enrollment = _get_components()
    purged = db.cleanup_expired()
    enrollment.refresh_database()
    flash(f"Retention cleanup finished: purged {purged} expired profile(s).", "info")
    return redirect(url_for("main.students"))


@main.route("/logs", methods=["GET"])
@admin_required
def access_logs():
    """Render privacy & security audit logs in structured table form."""
    db, _, _ = _get_components()
    raw_logs = db.get_access_logs(limit=250)
    parsed_logs = [_parse_audit_log_entry(entry) for entry in raw_logs]
    action_types = sorted({entry["action"] for entry in parsed_logs})
    return render_template("logs.html", logs=parsed_logs, action_types=action_types)


@main.route("/logs/export", methods=["POST"])
@admin_required
def export_audit_logs():
    """Export audit log entries as a structured CSV table."""
    db, _, _ = _get_components()
    raw_logs = db.get_access_logs(limit=500)
    parsed_logs = [_parse_audit_log_entry(entry) for entry in raw_logs]

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Action", "Actor", "Student / Target", "Course", "Summary", "Raw Details"])
    for row in parsed_logs:
        writer.writerow([
            row["id"],
            row["timestamp"],
            row["action"],
            row["user_name"],
            row["target"],
            row["course"],
            row["summary"],
            row["details"],
        ])

    db.log_access(
        action="EXPORT_AUDIT_LOGS",
        user=_current_actor(),
        details=f"records={len(parsed_logs)}",
    )
    filename = f"audit_logs_{datetime.now().strftime('%Y%m%d')}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@main.route("/api/stats", methods=["GET"])
@admin_required
def api_stats():
    """JSON endpoint returning dashboard summary statistics."""
    db, _, _ = _get_components()
    return jsonify(db.get_stats())
