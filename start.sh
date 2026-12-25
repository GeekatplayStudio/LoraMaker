#!/usr/bin/env bash
# Geekatplay LoRA Maker - launcher for Linux and macOS.   ./start.sh [--port 7861] [--host 0.0.0.0] [--no-browser]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "[ERROR] The studio is not installed yet (no venv folder). Run ./install.sh first." >&2
  exit 1
fi
if ! "$PY" -c "import uvicorn, fastapi, torch" >/dev/null 2>&1; then
  echo "[ERROR] The Python environment is incomplete or damaged. Run ./install.sh; it repairs it." >&2
  "$PY" "$HERE/scripts/check_install.py" --skip-app || true
  exit 1
fi
cd "$HERE"
exec "$PY" "$HERE/run_app.py" "$@"
