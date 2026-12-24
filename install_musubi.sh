#!/usr/bin/env bash
# Geekatplay LoRA Maker - optional musubi-tuner environment (Z-Image / Qwen-Image / Wan / MiniMax-H3 / HunyuanVideo) for Linux / macOS.
# Usage: ./install_musubi.sh [root_dir]   (default: ./external)   TORCH_INDEX=https://download.pytorch.org/whl/cu130 for RTX 50xx
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$HERE/external}"
REPO="$ROOT/musubi-tuner"
VENV="$ROOT/musubi_venv"

command -v git >/dev/null || { echo "git is required"; exit 1; }
PY=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null && "$cand" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)'; then PY="$cand"; break; fi
done
[ -n "$PY" ] || { echo "musubi-tuner needs Python 3.10 - 3.12"; exit 1; }
mkdir -p "$ROOT"
if [ ! -d "$REPO/src/musubi_tuner" ]; then
  echo "[INFO] Cloning kohya-ss/musubi-tuner"
  git clone --depth 1 https://github.com/kohya-ss/musubi-tuner.git "$REPO"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "[INFO] Creating venv $VENV"
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools --quiet
if [ "$(uname -s)" = "Darwin" ]; then
  "$VENV/bin/python" -m pip install --upgrade torch torchvision
else
  "$VENV/bin/python" -m pip install --upgrade torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
fi
"$VENV/bin/python" -m pip install -e "$REPO"
"$VENV/bin/python" -m pip install bitsandbytes prodigyopt || true
( cd "$REPO" && "$VENV/bin/python" -c "import torch, accelerate, safetensors, toml, musubi_tuner; print('[OK] musubi-tuner importable | torch', torch.__version__, '| CUDA', torch.cuda.is_available())" )

SETTINGS="$HERE/user_settings.json"
"$PY" - "$SETTINGS" "$REPO" "$VENV/bin/python" <<'PYEOF'
import json, sys, os
path, root, py = sys.argv[1:4]
data = {}
if os.path.exists(path):
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        data = {}
data["MUSUBI_ROOT"] = os.path.abspath(root)
data["MUSUBI_PYTHON"] = os.path.abspath(py)
json.dump(data, open(path, "w", encoding="utf-8"), indent=2)
print("updated", path)
PYEOF
echo "musubi-tuner ready: MUSUBI_ROOT=$REPO MUSUBI_PYTHON=$VENV/bin/python. Restart the studio."
