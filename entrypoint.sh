#!/usr/bin/env bash
set -e

mkdir -p /tmp/models/hf /tmp/models/torch

# Optional: paste your raw GitHub handler.py URL here to hot-reload without Docker rebuild.
HANDLER_URL=""

if [ -n "$HANDLER_URL" ]; then
    echo "[entrypoint] Fetching latest handler.py..."
    curl -fsSL --retry 3 "$HANDLER_URL" -o /app/handler.py || \
        echo "[entrypoint] Fetch failed, using bundled /app/handler.py"
fi

exec python3 -u /app/handler.py
