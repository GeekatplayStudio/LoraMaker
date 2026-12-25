#!/usr/bin/env bash
# Geekatplay LoRA Maker - optional musubi-tuner environment for Linux / macOS
# (Z-Image, Qwen-Image, Wan 2.1 / 2.2, MiniMax-H3, HunyuanVideo LoRA training).
#
#   ./install_musubi.sh [root_dir] [--update] [--recreate] [--torch cu126|cu130|cpu]
#
# Puts kohya-ss/musubi-tuner in <root_dir>/musubi-tuner (default ./external) with its own environment
# and registers it in user_settings.json.  Safe to run again.
#   MUSUBI_REF=v0.3.6   TORCH_INDEX=<url>   PYTHON=/path/to/python3.12
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/install_common.sh
. "$HERE/scripts/install_common.sh"

ROOT="$HERE/external"; UPDATE=0; RECREATE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --update) UPDATE=1 ;;
    --recreate) RECREATE=1 ;;
    --torch) shift; TORCH="${1:-}" ;;
    --torch=*) TORCH="${1#*=}" ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "Unknown option: $1" ;;
    *) ROOT="$1" ;;
  esac
  shift
done
mkdir -p "$ROOT"; ROOT="$(cd "$ROOT" && pwd)"
REPO="$ROOT/musubi-tuner"; VENV="$ROOT/musubi_venv"
need_space "$ROOT" 12

checkout https://github.com/kohya-ss/musubi-tuner.git "$REPO" src/musubi_tuner "${MUSUBI_REF:-}" "$UPDATE"
# musubi-tuner's pinned packages have no builds for Python 3.13 yet
ensure_venv "$VENV" "12 11 10" "$RECREATE"
if [ -n "${TORCH_INDEX:-}" ]; then
  pip_run "$VENV_PY" install --upgrade torch torchvision --index-url "$TORCH_INDEX" || die "Installing PyTorch failed."
else
  install_torch_for_machine "$VENV_PY"
fi
CONSTRAINTS="$(torch_constraints "$VENV_PY")"
trap 'rm -f "$CONSTRAINTS"' EXIT

info "Installing musubi-tuner and its packages"
pip_run "$VENV_PY" install -e "$REPO" -c "$CONSTRAINTS" || die "Installing musubi-tuner failed. The lines above show the reason."
"$VENV_PY" -m pip install bitsandbytes prodigyopt -c "$CONSTRAINTS" --disable-pip-version-check || warn "The optional optimizers (bitsandbytes, prodigyopt) could not be installed. AdamW still works."

info "Checking the environment"
( cd "$REPO" && "$VENV_PY" -c "import torch, accelerate, safetensors, toml, musubi_tuner; print('  [ OK ] musubi-tuner imports | torch', torch.__version__, '| CUDA', torch.cuda.is_available())" ) || die "musubi-tuner cannot be imported in its environment (see the error above)."

set_settings "$HERE/user_settings.json" "$VENV_PY" "MUSUBI_ROOT=$REPO" "MUSUBI_PYTHON=$VENV_PY"
summary "musubi-tuner is ready and registered with the studio."
echo "    MUSUBI_ROOT=$REPO"
echo "    MUSUBI_PYTHON=$VENV_PY"
echo "  Restart the studio; Z-Image, Qwen-Image, Wan and MiniMax-H3 then show as trainable."
