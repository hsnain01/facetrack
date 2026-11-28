#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/husnain/.gemini/antigravity/scratch/face-attendance-system"
cd "$PROJECT_DIR"

export MPLCONFIGDIR="$PROJECT_DIR/data/.mplcache"
mkdir -p "$MPLCONFIGDIR"

echo "============================================================"
echo " FaceTrack Attendance System (http://127.0.0.1:5001)"
echo " Keep this Terminal window open (you can close Antigravity)."
echo " Press Ctrl+C to stop the server."
echo "============================================================"

# Open browser after brief model load delay
(sleep 3 && open "http://127.0.0.1:5001") >/dev/null 2>&1 &

exec /Library/Developer/CommandLineTools/usr/bin/python3 "$PROJECT_DIR/run.py" --host 127.0.0.1 --port 5001
