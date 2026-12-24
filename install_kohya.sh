#!/usr/bin/env bash
# Geekatplay LoRA Maker - optional kohya sd-scripts environment (FLUX / SD3 LoRA training) for Linux / macOS.
# Usage: ./install_kohya.sh [root_dir]   (default: ./external)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${1:-$HERE/external}"
BRANCH="${KOHYA_BRANCH:-sd3}"
SCRIPTS="$ROOT/sd-scripts"
VENV="$ROOT/kohya_venv"

command -v git >/dev/null || { echo "git is required"; exit 1; }
PY=${PYTHON:-python3}
mkdir -p "$ROOT"
if [ ! -d "$SCRIPTS/library" ]; then
  echo "[INFO] Cloning kohya-ss/sd-scripts ($BRANCH)"
  git clone --depth 1 --branch "$BRANCH" https://github.com/kohya-ss/sd-scripts.git "$SCRIPTS"
fi
if [ ! -x "$VENV/bin/python" ]; then
  echo "[INFO] Creating venv $VENV"
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools --quiet
if [ "$(uname -s)" = "Darwin" ]; then
  "$VENV/bin/python" -m pip install torch torchvision
else
  "$VENV/bin/python" -m pip install torch torchvision --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
fi
( cd "$SCRIPTS" && "$VENV/bin/python" -m pip install -r requirements.txt && "$VENV/bin/python" -m pip install bitsandbytes prodigyopt lion-pytorch || true )
( cd "$SCRIPTS" && "$VENV/bin/python" -c "import torch, toml, voluptuous, imagesize, library.train_util; print('[OK] kohya importable | torch', torch.__version__, '| CUDA', torch.cuda.is_available())" )

SETTINGS="$HERE/user_settings.json"
"$PY" - "$SETTINGS" "$SCRIPTS" "$VENV/bin/python" <<'PYEOF'
import json, sys, os
path, root, py = sys.argv[1:4]
data = {}
if os.path.exists(path):
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception:
        data = {}
data["KOHYA_ROOT"] = os.path.abspath(root)
data["KOHYA_PYTHON"] = os.path.abspath(py)
json.dump(data, open(path, "w", encoding="utf-8"), indent=2)
print("updated", path)
PYEOF
echo "kohya ready: KOHYA_ROOT=$SCRIPTS KOHYA_PYTHON=$VENV/bin/python. Restart the studio."
