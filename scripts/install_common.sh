#!/usr/bin/env bash
# Geekatplay LoRA Maker - shared helpers for install.sh, install_kohya.sh and install_musubi.sh.
# Sourced, never run on its own.  Works with bash 3.2 (the one macOS ships).

WARNINGS=()
info() { printf '[INFO] %s\n' "$*"; }
ok()   { printf '[ OK ] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; WARNINGS+=("$*"); }
die()  { printf '\n[ERROR] %s\n' "$*" >&2; exit 1; }

summary() {
  echo
  echo "=============================================================="
  echo "  $1"
  if [ "${#WARNINGS[@]}" -gt 0 ]; then
    echo "  Finished with ${#WARNINGS[@]} warning(s):"
    for w in "${WARNINGS[@]}"; do echo "   - $w"; done
  fi
  echo "=============================================================="
}

# pip with retries for flaky connections; one repeat of the whole command.
pip_run() {
  local py="$1"; shift
  "$py" -m pip "$@" --disable-pip-version-check --retries 5 --timeout 30 && return 0
  warn "pip failed; trying once more in 5 seconds"
  sleep 5
  "$py" -m pip "$@" --disable-pip-version-check --retries 5 --timeout 30
}

# py_ok <python> <min minor> <max minor>: a 64-bit Python 3.min - 3.max
py_ok() {
  "$1" -c "import sys, struct; sys.exit(0 if sys.version_info[0] == 3 and $2 <= sys.version_info[1] <= $3 and struct.calcsize('P') == 8 else 1)" >/dev/null 2>&1
}

# find_python "<preferred minors, best first>"  ->  prints the interpreter, or returns 1.
# $PYTHON, when set, is the only candidate.
find_python() {
  local preferred="$1" min=99 max=0 m cand
  for m in $preferred; do [ "$m" -lt "$min" ] && min=$m; [ "$m" -gt "$max" ] && max=$m; done
  if [ -n "${PYTHON:-}" ]; then
    py_ok "$PYTHON" "$min" "$max" || die "PYTHON=$PYTHON is not a working 64-bit Python 3.$min - 3.$max."
    echo "$PYTHON"; return 0
  fi
  for m in $preferred; do
    for cand in "python3.$m" "$HOME/.local/bin/python3.$m" "/opt/homebrew/bin/python3.$m" "/usr/local/bin/python3.$m"; do
      if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand" "$m" "$m"; then command -v "$cand"; return 0; fi
    done
  done
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && py_ok "$cand" "$min" "$max"; then command -v "$cand"; return 0; fi
  done
  if command -v uv >/dev/null 2>&1; then
    for m in $preferred; do
      cand="$(uv python find "3.$m" 2>/dev/null | tail -n 1)" || cand=""
      if [ -n "$cand" ] && py_ok "$cand" "$m" "$m"; then echo "$cand"; return 0; fi
    done
  fi
  return 1
}

python_help() {
  local range="$1" found=""
  command -v python3 >/dev/null 2>&1 && found=" (found: $(python3 --version 2>&1))"
  case "$(uname -s)" in
    Darwin) die "Python $range is required$found. Install it with:  brew install python@3.12   (or from https://www.python.org/downloads/), then run this installer again." ;;
    *)      die "Python $range is required$found. Install it with your package manager, for example:  sudo apt install python3.12 python3.12-venv   |   sudo dnf install python3.12   |   uv python install 3.12 . Then run this installer again, or point it at an interpreter:  PYTHON=/path/to/python3.12 $0" ;;
  esac
}

# venv_state <dir> <min> <max>  ->  missing | ok | broken
venv_state() {
  local dir="$1"
  [ -d "$dir" ] || { echo missing; return; }
  if [ ! -x "$dir/bin/python" ]; then
    if [ -z "$(ls -A "$dir" 2>/dev/null)" ]; then echo missing; else echo broken; fi
    return
  fi
  if py_ok "$dir/bin/python" "$2" "$3"; then echo ok; else echo broken; fi
}

# ensure_venv <dir> "<preferred minors>" [recreate]  ->  sets VENV_PY
ensure_venv() {
  local dir="$1" preferred="$2" recreate="${3:-0}" min=99 max=0 m state base
  for m in $preferred; do [ "$m" -lt "$min" ] && min=$m; [ "$m" -gt "$max" ] && max=$m; done
  state="$(venv_state "$dir" "$min" "$max")"
  [ "$state" = ok ] && [ "$recreate" = 1 ] && state=broken
  # look for a Python before anything is deleted, so that a failed search leaves the old environment in place
  base=""
  if [ "$state" != ok ]; then base="$(find_python "$preferred")" || python_help "3.$min - 3.$max"; fi
  if [ "$state" = broken ]; then
    warn "The environment in $dir cannot be used (it does not start, or its Python version is not 3.$min - 3.$max). It will be rebuilt."
    if [ ! -f "$dir/pyvenv.cfg" ] && [ ! -d "$dir/lib" ]; then
      die "$dir exists but is not a Python virtual environment, so it was left alone. Move or delete that folder and run the installer again."
    fi
    rm -rf "$dir" || die "Could not remove $dir. Delete it by hand and run the installer again."
    state=missing
  fi
  if [ "$state" = missing ]; then
    info "Creating the environment $dir with $("$base" --version 2>&1) ($base)"
    if ! "$base" -m venv "$dir" >/dev/null 2>&1; then
      # Debian / Ubuntu ship Python without ensurepip unless python3-venv is installed
      rm -rf "$dir"
      warn "'$base -m venv' failed (on Debian / Ubuntu this means the python3-venv package is missing). Building the environment without it and fetching pip directly."
      "$base" -m venv --without-pip "$dir" || die "Could not create a virtual environment with $base. Install the venv module (Debian / Ubuntu:  sudo apt install python3-venv) and run the installer again."
      local getpip; getpip="$(mktemp)"
      if command -v curl >/dev/null 2>&1; then curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$getpip"
      elif command -v wget >/dev/null 2>&1; then wget -q https://bootstrap.pypa.io/get-pip.py -O "$getpip"
      else rm -rf "$dir"; die "Neither curl nor wget is installed, so pip cannot be fetched. Install python3-venv (sudo apt install python3-venv) and run the installer again."; fi
      "$dir/bin/python" "$getpip" --quiet || { rm -rf "$dir" "$getpip"; die "pip could not be installed into the new environment. Install python3-venv (sudo apt install python3-venv) and run the installer again."; }
      rm -f "$getpip"
    fi
  else
    info "Using the existing environment $dir (missing and outdated packages will be updated)."
  fi
  VENV_PY="$dir/bin/python"
  if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    warn "pip does not work in this environment; repairing it."
    "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 || die "pip could not be repaired in $dir. Run the installer again with --recreate."
  fi
  "$VENV_PY" -m pip install --upgrade pip setuptools wheel --quiet --disable-pip-version-check || warn "pip itself could not be updated; continuing with the installed version."
}

# torch_build  ->  prints cu130 | cu126 | cpu | default   (default = the wheel on PyPI: macOS)
# Same rule as the Windows installer.  $TORCH overrides the detection.
torch_build() {
  if [ -n "${TORCH:-}" ] && [ "$TORCH" != auto ]; then echo "$TORCH"; return; fi
  if [ "$(uname -s)" = Darwin ]; then echo default; return; fi
  command -v nvidia-smi >/dev/null 2>&1 || { echo cpu; return; }
  local line name driver cc
  line="$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null | sort -t, -k3 -n | tail -n 1)" || line=""
  [ -n "$line" ] || line="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1)" || line=""
  [ -n "$line" ] || { echo cpu; return; }
  driver="$(echo "$line" | awk -F, '{gsub(/ /,"",$2); split($2,a,"."); print a[1]+0}')"
  cc="$(echo "$line" | awk -F, '{gsub(/ /,"",$3); print ($3==""?0:$3)*10}' | cut -d. -f1)"
  if [ "${cc:-0}" -ge 120 ]; then echo cu130
  elif [ "${driver:-0}" -ge 580 ] && [ "${cc:-0}" -ge 75 ]; then echo cu130
  else echo cu126; fi
}

torch_tag() {   # build tag of the installed torch: cu130 / cpu / default / none / broken
  "$1" - <<'PY' 2>/dev/null || echo none
import importlib.metadata as m
try:
    v = m.version("torch")
except m.PackageNotFoundError:
    print("none"); raise SystemExit
try:
    import torch, torchvision  # noqa: F401
except Exception:
    print("broken"); raise SystemExit
print(v.split("+", 1)[1] if "+" in v else "default")
PY
}

cuda_works() { "$1" -c "import torch; x = torch.ones(4, device='cuda'); assert float((x * 2).sum()) == 8.0" >/dev/null 2>&1; }

# install_torch <python> <build>
install_torch() {
  local py="$1" build="$2" have
  have="$(torch_tag "$py")"
  if [ "$have" != none ] && [ "$have" != "$build" ]; then
    info "Replacing PyTorch build '$have' with '$build'."
    "$py" -m pip uninstall -y torch torchvision torchaudio --disable-pip-version-check >/dev/null 2>&1 || true
  fi
  "$py" -m pip uninstall -y torchaudio --disable-pip-version-check >/dev/null 2>&1 || true
  info "Installing PyTorch ($build)"
  if [ "$build" = default ]; then
    pip_run "$py" install --upgrade torch torchvision || die "Installing PyTorch failed. The lines above show the reason."
  else
    pip_run "$py" install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/$build" || die "Installing PyTorch failed. The lines above show the reason."
  fi
  have="$(torch_tag "$py")"
  [ "$have" = "$build" ] || die "PyTorch build '$build' could not be installed (found '$have')."
}

# install_torch_for_machine <python>  ->  sets TORCH_BUILD
install_torch_for_machine() {
  local py="$1"
  TORCH_BUILD="$(torch_build)"
  case "$TORCH_BUILD" in
    cpu) [ -z "${TORCH:-}" ] || [ "$TORCH" = auto ] && warn "No NVIDIA graphics card was found. Installing the CPU build of PyTorch: everything works, but training is very slow." ;;
    cu*) info "NVIDIA card: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1) -> PyTorch build $TORCH_BUILD" ;;
  esac
  install_torch "$py" "$TORCH_BUILD"
  case "$TORCH_BUILD" in
    cu*)
      if cuda_works "$py"; then ok "The graphics card computes with PyTorch $TORCH_BUILD."
      elif [ "$TORCH_BUILD" = cu130 ] && { [ -z "${TORCH:-}" ] || [ "$TORCH" = auto ]; }; then
        warn "PyTorch cu130 cannot use this card. Trying the cu126 build instead."
        TORCH_BUILD=cu126; install_torch "$py" "$TORCH_BUILD"
        cuda_works "$py" && ok "The graphics card computes with PyTorch cu126." || warn "PyTorch still cannot use the graphics card. Update the NVIDIA driver and run the installer again; until then training runs on the CPU."
      else
        warn "PyTorch $TORCH_BUILD is installed but cannot use the graphics card. Update the NVIDIA driver and run the installer again; until then training runs on the CPU."
      fi ;;
  esac
}

# torch_constraints <python>  ->  prints the path of a pip constraints file pinning the installed PyTorch,
# so that no later "pip install" replaces the chosen build with another one from PyPI.
torch_constraints() {
  local f; f="$(mktemp)"
  "$1" -c "import importlib.metadata as m; print('torch==' + m.version('torch')); print('torchvision==' + m.version('torchvision'))" > "$f" || die "PyTorch is not installed correctly in this environment."
  echo "$f"
}

# checkout <url> <dir> <marker path> <branch or tag, may be empty> <update 0|1>
checkout() {
  local url="$1" dir="$2" marker="$3" ref="$4" update="${5:-0}"
  command -v git >/dev/null 2>&1 || die "git is required. Install it with your package manager (sudo apt install git  |  brew install git) and run this installer again."
  if [ -e "$dir" ] && [ ! -e "$dir/$marker" ]; then
    if [ -n "$(ls -A "$dir" 2>/dev/null | grep -v '^\.git$')" ] && [ ! -d "$dir/.git" ]; then
      die "$dir exists but is not a checkout of $url, so it was left alone. Move or delete that folder and run the installer again."
    fi
    warn "$dir is an unfinished download; fetching it again."
    rm -rf "$dir"
  fi
  if [ ! -e "$dir" ]; then
    info "Downloading $url"
    if [ -n "$ref" ]; then
      git clone --depth 1 --branch "$ref" "$url" "$dir" || { sleep 5; rm -rf "$dir"; git clone --depth 1 --branch "$ref" "$url" "$dir"; } || die "Could not download $url. Check the internet connection and run the installer again."
    else
      git clone --depth 1 "$url" "$dir" || { sleep 5; rm -rf "$dir"; git clone --depth 1 "$url" "$dir"; } || die "Could not download $url. Check the internet connection and run the installer again."
    fi
  elif [ "$update" = 1 ]; then
    info "Updating $dir"
    if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
      warn "The checkout $dir has local changes, so it was not updated."
    else
      # the checkout is shallow, so the new version replaces the old one instead of being merged
      # shellcheck disable=SC2086
      git -C "$dir" fetch --depth 1 origin $ref && git -C "$dir" reset --hard FETCH_HEAD || warn "The checkout could not be updated (no connection?). Keeping the version that is there."
    fi
  else
    info "Using the existing checkout $dir (run with --update to fetch the newest version)."
  fi
}

# set_settings <user_settings.json> <python> KEY=value ...   (keeps the other keys; a damaged file is backed up)
set_settings() {
  local file="$1" py="$2"; shift 2
  "$py" - "$file" "$@" <<'PY'
import json, os, shutil, sys, time
path, pairs = sys.argv[1], sys.argv[2:]
data = {}
if os.path.exists(path):
    try:
        with open(path, encoding="utf-8-sig") as f:
            text = f.read()
        data = json.loads(text) if text.strip() else {}
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except Exception as e:
        backup = f"{path}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(path, backup)
        print(f"[WARN] user_settings.json could not be read ({e}). A copy was saved as {backup} and a new file was started.")
        data = {}
for pair in pairs:
    key, value = pair.split("=", 1)
    data[key] = value
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, path)
PY
}

need_space() {   # need_space <dir> <GB>
  local free
  free="$(df -Pk "$1" 2>/dev/null | awk 'NR==2 {printf "%d", $4/1048576}')" || return 0
  [ -n "$free" ] && [ "$free" -lt "$2" ] && warn "Only $free GB are free in $1; about $2 GB are needed. The installation may stop with 'No space left on device'."
  return 0
}
