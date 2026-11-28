# Informed Consent Form — Automated Face Recognition Attendance System

**Study / Project Title:** Automated Attendance via Face Recognition with Anti-Spoofing Liveness Detection  
**Project Context:** University Artificial Intelligence Course — Complex Computing Problem (CCP) Assignment  
**System Location:** Local Classroom / Laboratory Workstation (Offline / Localhost Deployment)

---

## 1. Project Description

You are invited to participate in an academic software demonstration and evaluation of an **Automated Attendance via Face Recognition** system developed for a university Artificial Intelligence course assignment. The purpose of this system is to verify student attendance from live webcam video or uploaded images while testing anti-spoofing (liveness detection) techniques that distinguish real human faces from photographs or screen replays.

Participation in the biometric portion of this project is **completely voluntary**. If you choose not to participate, or if you withdraw at any time, your attendance will be recorded through standard manual roll-call without any academic or administrative penalty.

---

## 2. Information Collected

If you consent to participate, the following data will be collected solely for enrollment, attendance verification, and system accuracy evaluation:

1. **Identity & Academic Metadata:**
   - Full Name
   - Student Registration / Roll Number
   - Enrolled Course Code and Section
   - Consent timestamp and record expiration date
2. **Facial Images (Enrollment Only / Temporary Processing):**
   - 3 to 5 front-facing photographs (captured via webcam or uploaded image) during initial registration.
   - Live video frames processed transiently in memory during attendance sessions (not permanently saved unless an anti-spoofing or low-confidence event is flagged for administrator review).
3. **Biometric Mathematical Embeddings:**
   - A 512-dimensional numerical vector (ArcFace embedding) and, for academic comparison only, an LBPH histogram representation derived from your facial geometry.
4. **Attendance & Verification Logs:**
   - Attendance timestamps, course session identifiers, similarity scores, and liveness verification flags (eye-blink detected / LBP texture score).

---

## 3. How Your Data Is Stored and Protected

We apply strict **Privacy-by-Design** controls to safeguard your biometric information:

- **Local-Only Processing:** All face detection, embedding generation, and liveness checks run locally on the authorized project machine. Facial images and biometric templates are **never uploaded to external cloud services or third-party APIs**.
- **Encryption at Rest:** Stored facial embeddings are encrypted before being written to the local SQLite database using **Fernet symmetric authenticated encryption** (`AES-128-CBC` + `HMAC-SHA256`).
- **Key Isolation & Access Control:** The decryption key (`data/.encryption_key`) is stored separately with restricted file permissions and is excluded from version control. Only the course instructor and authorized project team members can access the admin dashboard.
- **Data Minimization:** After encrypted embeddings are generated during enrollment, raw enrollment images are deleted (or restricted exclusively to explicit, separately consented evaluation subsets).

---

## 4. Data Retention Period

- **Active Retention:** Your encrypted biometric embeddings and attendance logs will be retained only for the duration of the current academic semester plus a **30-day grade-audit and project-evaluation window** (maximum **120 days** from enrollment, configurable via `RETENTION_DAYS`).
- **Automatic Purge:** At the end of the retention period, an automated cleanup procedure permanently deletes your encrypted facial embeddings, any associated images, and linkable biometric records.
- **Anonymized Academic Metrics:** Aggregate performance metrics (such as overall system FAR, FRR, or EER) reported in the CCP project report will contain **no personally identifiable information or recognizable images**.

---

## 5. Right to Withdraw

Your participation is entirely voluntary:

- You may **decline to participate** before enrollment without providing any reason.
- You may **withdraw from the biometric attendance system at any point** during the semester by notifying the course instructor or project lead in writing or in person.
- Choosing to decline or withdraw will **never** affect your course grade, attendance standing, or relationship with the university; an alternate manual check-in method will be used immediately.

---

## 6. Right to Deletion (Erasure)

Upon withdrawing consent or submitting a deletion request at any time:

1. All of your **encrypted facial embeddings** will be permanently deleted from the SQLite database (`ON DELETE CASCADE`).
2. Any **stored enrollment photographs or flagged review frames** associated with your Student ID will be permanently erased from disk.
3. Deletion will be completed within **48 hours** of your request (or immediately via the Admin Dashboard deletion tool), and a confirmation notice will be issued to you.

---

## 7. Potential Risks and Safeguards

| Potential Risk | Likelihood | Mitigation & Safeguard |
| :--- | :--- | :--- |
| **False Rejection / Inconvenience** (system fails to recognize you or flags a valid check-in) | Low–Medium | Flagged attempts enter an instructor/admin review queue, and manual attendance check-in is immediately available. |
| **Unauthorized Access to Biometric Data** | Low | Embeddings are Fernet-encrypted at rest, stored locally offline without cloud transmission, and purged after the retention period. |
| **Misclassification by Liveness Check** (e.g., glasses glare or missed blink) | Low–Medium | System falls back to a human-reviewed `FLAG` status rather than penalizing the student automatically. |
| **Impersonation / Spoofing Attempt Against Your Identity** | Low | Dual anti-spoofing checks (LBP texture + EAR blink detection) flag suspicious attempts for security review. |

---

## 8. Contact Information

If you have questions about this project, wish to inspect your stored records, or want to exercise your right to withdraw or delete your data, please contact:

- **Course Instructor / Project Supervisor:**  
  Name: `________________________________________`  
  Department: `Department of Computer Science / Artificial Intelligence`  
  Email: `________________________________________`  
  Office / Phone: `________________________________`

- **Student Project Lead / Data Custodian:**  
  Name: `________________________________________`  
  Student ID: `____________________________________`  
  Email: `________________________________________`

- **Institutional Ethics / Academic Integrity Office (if applicable):**  
  Office: `________________________________________`  
  Email: `________________________________________`

---

## 9. Participant Consent Declaration & Signatures

Please initial or check each box to confirm your understanding:

- [ ] I have read and understood the project description, data collection practices, and retention policy above.
- [ ] I understand that my facial embeddings will be stored locally in encrypted form and deleted automatically after the retention period (maximum 120 days).
- [ ] I understand that participation is voluntary and that I may withdraw and request permanent deletion of my biometric data at any time without academic penalty.
- [ ] *(Optional — check only if applicable)* I also consent to the inclusion of anonymized quantitative evaluation results derived from my test captures in the CCP academic report (no identifiable images will be published).

**I voluntarily consent to participate in the Automated Face Recognition Attendance System.**

| Role | Full Name | ID / Title | Signature | Date |
| :--- | :--- | :--- | :--- | :--- |
| **Participant (Student)** | `________________________` | `______________` | `____________________` | `____/____/20__` |
| **Project Lead / Witness** | `________________________` | `______________` | `____________________` | `____/____/20__` |

**Withdrawal / Deletion Request Log (Office Use Only):**  
Date Request Received: `____/____/20__` | Executed By: `____________________` | Verification Confirmed Date: `____/____/20__`
