#!/usr/bin/env bash
# Geekatplay LoRA Maker - installer for Linux and macOS.
#
#   ./install.sh [--recreate] [--torch cu126|cu130|cpu]
#
# Safe to run as often as you like.  It creates ./venv when it is missing, rebuilds it when it is
# broken, installs the PyTorch build that fits the machine, installs or updates the packages in
# requirements.txt and then checks that everything really works.
#   PYTHON=/path/to/python3.12 ./install.sh     build the environment from this Python
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/install_common.sh
. "$HERE/scripts/install_common.sh"

RECREATE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --recreate) RECREATE=1 ;;
    --torch) shift; TORCH="${1:-}" ;;
    --torch=*) TORCH="${1#*=}" ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "Unknown option: $1  (see ./install.sh --help)" ;;
  esac
  shift
done
case "${TORCH:-auto}" in auto|cu126|cu130|cpu) ;; *) die "--torch must be cu126, cu130 or cpu" ;; esac

echo "=============================================================="
echo "  Geekatplay LoRA Maker - installation"
echo "  https://github.com/GeekatplayStudio/LoraMaker.git"
echo "=============================================================="
[ -f "$HERE/requirements.txt" ] || die "requirements.txt is missing next to install.sh. Download the whole project."
need_space "$HERE" 12

# Python 3.12 preferred: it is what the project is tested on
ensure_venv "$HERE/venv" "12 11 13 10" "$RECREATE"
install_torch_for_machine "$VENV_PY"

CONSTRAINTS="$(torch_constraints "$VENV_PY")"
trap 'rm -f "$CONSTRAINTS"' EXIT
info "Installing and updating the studio packages (requirements.txt)"
pip_run "$VENV_PY" install --upgrade -r "$HERE/requirements.txt" -c "$CONSTRAINTS" || die "Installing the studio packages failed. The lines above show the reason (usually: no internet connection, or a full disk)."
[ "$(torch_tag "$VENV_PY")" = "$TORCH_BUILD" ] || die "PyTorch changed build while the packages were installed. Please report this."

info "Checking the environment"
EXPECT=(); [ "$TORCH_BUILD" = default ] || EXPECT=(--expect-build "$TORCH_BUILD")
"$VENV_PY" "$HERE/scripts/check_install.py" ${EXPECT[@]+"${EXPECT[@]}"} || die "The environment check found problems (listed above)."
"$VENV_PY" -m pip check --disable-pip-version-check >/dev/null 2>&1 || warn "pip reports version conflicts between packages (run: venv/bin/python -m pip check). The check above passed, so the studio should still work."

summary "Geekatplay LoRA Maker is installed.  Start it with ./start.sh"
echo "  Optional trainers: ./install_musubi.sh (Z-Image, Qwen-Image, Wan, MiniMax-H3, HunyuanVideo), ./install_kohya.sh (FLUX.1, SD3)"
