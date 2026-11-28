#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/husnain/.gemini/antigravity/scratch/face-attendance-system"
cd "$PROJECT_DIR"

echo "=================================================================="
echo " FaceTrack Public HTTPS Share Tunnel"
echo " Ensuring local server on 127.0.0.1:5001 is reachable..."
echo " Keep this window open while sharing the URL; Ctrl+C to stop."
echo "=================================================================="

if ! curl -s -o /dev/null http://127.0.0.1:5001/; then
    echo "Local server not detected on 5001; starting it in background for this session..."
    export MPLCONFIGDIR="$PROJECT_DIR/data/.mplcache"
    mkdir -p "$MPLCONFIGDIR"
    /Library/Developer/CommandLineTools/usr/bin/python3 "$PROJECT_DIR/run.py" --host 127.0.0.1 --port 5001 >/dev/null 2>&1 &
    sleep 4
fi

echo "Opening public HTTPS tunnel via localhost.run..."
exec ssh -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -T -R 80:127.0.0.1:5001 nokey@localhost.run
