"""Main blueprint routes for dashboard, enrollment, multi-face & live attendance, review, students, and audit logs."""

from __future__ import annotations

import base64
import csv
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
    url_for,
)

main = Blueprint("main", __name__)

_DATA_URL_RE = re.compile(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", re.DOTALL)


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


@main.route("/", methods=["GET"])
def dashboard():
    """Render dashboard with today's statistics and last 20 attendance entries."""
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


@main.route("/enroll", methods=["GET", "POST"])
def enroll():
    """Render enrollment page (GET) or process student enrollment (POST)."""
    db, pipeline, _ = _get_components()
    courses = _get_course_choices()

    if request.method == "GET":
        return render_template("enroll.html", courses=courses)

    name = request.form.get("name", "").strip()
    roll_no = request.form.get("roll_no", "").strip()
    course = request.form.get("course", "").strip() or (
        courses[0] if courses else "CS101 - Intro to Computer Science"
    )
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
            images_bytes=image_bytes_list,
            consent_given=consent_given,
            keep_raw_images=bool(current_app.config.get("KEEP_RAW_ENROLLMENT_IMAGES", False)),
            enrollment_folder=current_app.config.get("ENROLLMENT_FOLDER"),
        )
    except Exception as exc:
        flash(f"Failed to enroll student: {exc}", "danger")
        return redirect(url_for("main.enroll"))

    flash(
        f"Enrolled {name} ({roll_no}) with Fernet-encrypted template from {frames_count} sample(s). Raw photos were minimized.",
        "success",
    )
    return redirect(url_for("main.students"))


@main.route("/attendance", methods=["GET"])
def attendance():
    """Render attendance marking (photo + live multi-frame camera) and records."""
    db, _, _ = _get_components()
    selected_course = request.args.get("course", "").strip()
    selected_date = request.args.get("date", "").strip()

    records = db.get_attendance(
        course=selected_course or None,
        date=selected_date or None,
    )
    courses = _get_course_choices()
    today = datetime.now().strftime("%Y-%m-%d")

    return render_template(
        "attendance.html",
        records=records,
        courses=courses,
        selected_course=selected_course,
        selected_date=selected_date,
        today=today,
        last_result=None,
    )


@main.route("/attendance/live", methods=["GET"])
def attendance_live():
    """Render attendance page scrolled/focused to live camera check-in."""
    return redirect(url_for("main.attendance") + "#live-camera")


@main.route("/attendance/mark", methods=["POST"])
def mark_attendance():
    """Detect all faces in uploaded image, recognize each, verify liveness, and record attendance."""
    db, pipeline, _ = _get_components()
    courses = _get_course_choices()
    course = request.form.get("course", "").strip() or (
        courses[0] if courses else "CS101 - Intro to Computer Science"
    )
    strategy = request.form.get("liveness_strategy", "combined").strip().lower()

    frames_bytes: List[bytes] = []
    uploaded_file = request.files.get("image")
    if uploaded_file and uploaded_file.filename:
        if not _allowed_filename(uploaded_file.filename):
            flash("Invalid image format. Allowed: PNG, JPG, JPEG, WEBP, BMP.", "danger")
            return redirect(url_for("main.attendance"))
        raw = uploaded_file.read()
        if raw:
            frames_bytes.append(raw)
    else:
        for data_url in request.form.getlist("captured_image"):
            if data_url and data_url.strip():
                try:
                    frames_bytes.append(_decode_base64_image(data_url))
                except Exception:
                    pass

    if not frames_bytes:
        flash("Please upload an image or capture frames to mark attendance.", "danger")
        return redirect(url_for("main.attendance"))

    result = pipeline.process_attendance_frames(
        frames_bytes=frames_bytes,
        course=course,
        liveness_strategy=strategy,
    )

    if not result["success"]:
        flash(result["error"] or "Failed to process image.", "danger")
        return redirect(url_for("main.attendance"))

    present_cnt = sum(1 for f in result["faces"] if f["status"] == "present")
    dup_cnt = sum(1 for f in result["faces"] if f["status"] == "duplicate")
    flag_cnt = sum(1 for f in result["faces"] if f["status"] == "flagged")
    unk_cnt = sum(1 for f in result["faces"] if f["status"] == "rejected")

    flash(
        f"Processed {result['faces_detected']} face(s) in {result['latency_ms']:.0f} ms — "
        f"Present: {present_cnt}, Already Marked: {dup_cnt}, Flagged: {flag_cnt}, Unknown Rejected: {unk_cnt}.",
        "success" if (flag_cnt == 0 and unk_cnt == 0) else "warning",
    )

    records = db.get_attendance(course=course)
    today = datetime.now().strftime("%Y-%m-%d")
    return render_template(
        "attendance.html",
        records=records,
        courses=courses,
        selected_course=course,
        selected_date="",
        today=today,
        last_result=result,
    )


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
def review():
    """Render flagged attendance cases requiring manual confirmation or rejection."""
    db, _, _ = _get_components()
    flagged_records = db.get_flagged()
    for rec in flagged_records:
        rec["snapshot_url"] = _snapshot_url_from_path(rec.get("image_path", ""))
    return render_template("review.html", records=flagged_records)


@main.route("/review/update", methods=["POST"])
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
def students():
    """Render list of enrolled students."""
    db, _, _ = _get_components()
    student_list = db.get_all_students()
    return render_template(
        "students.html",
        students=student_list,
        student_count=len(student_list),
    )


@main.route("/students/delete/<int:student_id>", methods=["POST"])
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
def api_delete_student(student_id: int):
    """REST API endpoint to delete a student and purge all biometric data."""
    _, _, enrollment = _get_components()
    deleted = enrollment.remove_student(student_id)
    if not deleted:
        return jsonify({"success": False, "error": "Student not found"}), 404
    return jsonify({"success": True, "deleted": deleted["roll_no"]})


@main.route("/students/delete-by-roll", methods=["POST"])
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
def delete_attendance_record(record_id: int):
    """Delete a single attendance record."""
    db, _, _ = _get_components()
    if db.delete_attendance_record(record_id):
        flash(f"Deleted attendance record #{record_id}.", "success")
    else:
        flash(f"Attendance record #{record_id} was not found.", "warning")
    return redirect(url_for("main.attendance"))


@main.route("/students/cleanup", methods=["POST"])
def cleanup_expired_students():
    """Trigger retention policy cleanup manually."""
    db, _, enrollment = _get_components()
    purged = db.cleanup_expired()
    enrollment.refresh_database()
    flash(f"Retention cleanup finished: purged {purged} expired profile(s).", "info")
    return redirect(url_for("main.students"))


@main.route("/logs", methods=["GET"])
def access_logs():
    """Render privacy & security audit logs."""
    db, _, _ = _get_components()
    logs = db.get_access_logs(limit=150)
    return render_template("logs.html", logs=logs)


@main.route("/api/stats", methods=["GET"])
def api_stats():
    """JSON endpoint returning dashboard summary statistics."""
    db, _, _ = _get_components()
    return jsonify(db.get_stats())
