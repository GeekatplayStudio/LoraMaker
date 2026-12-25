#!/usr/bin/env bash
# Geekatplay LoRA Maker - optional kohya sd-scripts environment (FLUX.1 / SD3 LoRA training) for Linux / macOS.
#
#   ./install_kohya.sh [root_dir] [--update] [--recreate] [--torch cu126|cu130|cpu]
#
# Puts kohya-ss/sd-scripts in <root_dir>/sd-scripts (default ./external) with its own environment and
# registers it in user_settings.json.  Safe to run again.
#   KOHYA_BRANCH=sd3   TORCH_INDEX=<url>   PYTHON=/path/to/python3.12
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
    -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "Unknown option: $1" ;;
    *) ROOT="$1" ;;
  esac
  shift
done
mkdir -p "$ROOT"; ROOT="$(cd "$ROOT" && pwd)"
SCRIPTS="$ROOT/sd-scripts"; VENV="$ROOT/kohya_venv"
need_space "$ROOT" 12

checkout https://github.com/kohya-ss/sd-scripts.git "$SCRIPTS" library/train_util.py "${KOHYA_BRANCH:-sd3}" "$UPDATE"
# sd-scripts' pinned packages have no builds for Python 3.13 yet
ensure_venv "$VENV" "12 11 10" "$RECREATE"
if [ -n "${TORCH_INDEX:-}" ]; then
  pip_run "$VENV_PY" install --upgrade torch torchvision --index-url "$TORCH_INDEX" || die "Installing PyTorch failed."
else
  install_torch_for_machine "$VENV_PY"
fi
CONSTRAINTS="$(torch_constraints "$VENV_PY")"
trap 'rm -f "$CONSTRAINTS"' EXIT

info "Installing the sd-scripts packages"
# requirements.txt ends with "-e .", so pip has to run inside the checkout
( cd "$SCRIPTS" && pip_run "$VENV_PY" install -r requirements.txt -c "$CONSTRAINTS" ) || die "Installing the sd-scripts packages failed. The lines above show the reason."
"$VENV_PY" -m pip install bitsandbytes prodigyopt lion-pytorch -c "$CONSTRAINTS" --disable-pip-version-check || warn "The optional optimizers (bitsandbytes, prodigyopt, lion-pytorch) could not be installed. AdamW still works."

info "Checking the environment"
( cd "$SCRIPTS" && "$VENV_PY" -c "import torch, toml, voluptuous, imagesize, library.train_util; print('  [ OK ] sd-scripts imports | torch', torch.__version__, '| CUDA', torch.cuda.is_available())" ) || die "sd-scripts cannot be imported in its environment (see the error above)."

set_settings "$HERE/user_settings.json" "$VENV_PY" "KOHYA_ROOT=$SCRIPTS" "KOHYA_PYTHON=$VENV_PY"
summary "kohya sd-scripts is ready and registered with the studio."
echo "    KOHYA_ROOT=$SCRIPTS"
echo "    KOHYA_PYTHON=$VENV_PY"
echo "  Restart the studio; FLUX.1 and SD3 then show as trainable."
