#!/usr/bin/env bash
set -e

mkdir -p /tmp/models/hf /tmp/models/torch

HANDLER_URL="https://raw.githubusercontent.com/tamilindian47-ux/PugaiAaadu/refs/heads/main/handler.py"

if [ -n "$HANDLER_URL" ]; then
    echo "[entrypoint] Fetching latest handler.py..."
    if [ -n "${GITHUB_TOKEN:-}" ]; then
        curl -fsSL --retry 3 -H "Authorization: token ${GITHUB_TOKEN}" "$HANDLER_URL" -o /app/handler.py || \
            echo "[entrypoint] Fetch failed, using bundled /app/handler.py"
    else
        curl -fsSL --retry 3 "$HANDLER_URL" -o /app/handler.py || \
            echo "[entrypoint] Fetch failed, using bundled /app/handler.py"
    fi
fi

exec python3 -u /app/handler.py
