#!/usr/bin/env bash
set -euo pipefail

PLIST_PATH="$HOME/Library/LaunchAgents/com.facetrack.attendance.plist"
LABEL="com.facetrack.attendance"
UID_NUM="$(id -u)"

launchctl bootout "gui/${UID_NUM}/${LABEL}" 2>/dev/null || true
rm -f "$PLIST_PATH"
echo "Stopped and removed persistent service: ${LABEL}"
