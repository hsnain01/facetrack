#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/Users/husnain/.gemini/antigravity/scratch/face-attendance-system"
echo "Starting public HTTPS tunnel to http://127.0.0.1:5001 ..."
echo "Trying Cloudflare Quick Tunnel first (falls back to localhost.run if ISP times out)..."

if ! "${PROJECT_DIR}/bin/cloudflared" tunnel --edge-ip-version 4 --protocol http2 --url http://127.0.0.1:5001; then
    echo "Cloudflare Quick Tunnel unavailable on this network; switching to SSH HTTPS tunnel (localhost.run)..."
    exec ssh -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -T -R 80:127.0.0.1:5001 nokey@localhost.run
fi
