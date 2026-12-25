# Installing Geekatplay LoRA Maker

The installers can be run as often as you like. Each run brings the environment to a working state
from wherever it is: nothing there, half installed, outdated, or damaged. They never touch anything
outside the project folder (apart from the normal pip download cache).

## What you need

| | |
| --- | --- |
| System | Windows 10 / 11 (64-bit). Linux and macOS work with `install.sh`. |
| Python | 3.10 – 3.13, 64-bit. **3.12 is the tested version.** Not 3.14 yet. |
| Disk | About 8 GB for the studio with a CUDA build of PyTorch (1.5 GB for the CPU build). Each optional trainer adds about 7 GB. |
| Graphics card | NVIDIA with 6 GB or more is strongly recommended. Without one everything works, but training is very slow. |
| Git | Only for the optional trainers (`install_kohya`, `install_musubi`) and for `git clone`. |
| Internet | Needed during installation. |

You do not have to install PyTorch, CUDA or any Python package yourself.

## Windows

1. Get the project: `git clone https://github.com/GeekatplayStudio/LoraMaker.git`, or download the ZIP
   from GitHub (*Code → Download ZIP*) and unpack **all** of it.
2. Double-click **`install.bat`**.
3. When it finishes, answer `Y` to start the studio, or double-click **`start.bat`** later.

If no suitable Python is installed, the installer offers to install Python 3.12 with `winget`
(for your user only). You can also install it yourself from <https://www.python.org/downloads/>.

### What `install.bat` does

1. Finds a Python 3.10 – 3.13. It looks at the `py` launcher, `PATH`, the usual install folders and
   Pythons managed by `uv`, and prefers 3.12. The Microsoft Store placeholder is ignored.
2. Creates `venv\`. An existing `venv` is reused. One that does not start any more (for example
   because the Python it was built from was uninstalled), or that uses an unsupported Python
   version, is deleted and built again.
3. Reads the graphics card and driver with `nvidia-smi` and installs the matching PyTorch build:

   | Machine | Build |
   | --- | --- |
   | RTX 50-series | `cu130` (needs NVIDIA driver 580 or newer) |
   | RTX 20-series or newer, driver 580 or newer | `cu130` |
   | Any other NVIDIA card (driver 528 or newer) | `cu126` |
   | No NVIDIA card | `cpu` |

   It then runs a small computation on the card. If `cu130` cannot use the card, it switches to
   `cu126` by itself. A PyTorch of a different build, a damaged PyTorch and a left-over
   `torchaudio` are replaced or removed.
4. Installs and updates the packages in `requirements.txt`. PyTorch is pinned during this step, so
   pip cannot replace the CUDA build with the CPU-only one from PyPI.
5. Runs `scripts\check_install.py`, which imports every package, checks the minimum versions,
   checks that torchvision matches torch, computes on the graphics card and imports the studio.

The installer stops with one `[ERROR]` line that says what to do. Everything is also written to
`install.log` (and pip's own details to `install.pip.log`).

### Options

`install.bat` passes its arguments on to `install.ps1`:

| Option | Effect |
| --- | --- |
| `-Torch cu126` / `cu130` / `cpu` | Use this PyTorch build instead of detecting it. |
| `-Python C:\path\python.exe` | Build the environment from this Python. |
| `-Recreate` | Delete `venv` and build it again from nothing. |
| `-InstallPython` | Install Python 3.12 with winget without asking, when no Python is found. |
| `-NoLaunch` | Do not ask to start the studio at the end. |

Example: `install.bat -Recreate -Torch cu126`

PowerShell users can run `powershell -ExecutionPolicy Bypass -File install.ps1` directly. Windows
blocks `.\install.ps1` by default (“running scripts is disabled on this system”); the `.bat` files
avoid that.

## Linux and macOS

```bash
git clone https://github.com/GeekatplayStudio/LoraMaker.git
cd LoraMaker
./install.sh            # --torch cu126|cu130|cpu to choose the build, --recreate to rebuild venv
./start.sh
```

`install.sh` follows the same steps. On Linux it picks `cu130` / `cu126` / `cpu` by the same rule;
on macOS it installs the standard PyTorch (Apple Metal). If only an unsupported Python is installed
it tells you the command for your system; `PYTHON=/path/to/python3.12 ./install.sh` uses a specific
one. On Debian / Ubuntu without the `python3-venv` package it builds the environment anyway and
fetches pip directly.

The test suite is run on Windows only. The Linux installer is tested on Ubuntu; the macOS path is
checked by the GitHub workflow.

## Optional trainers

The built-in trainer covers SD 1.5, SD 2 and SDXL. Other models need one of two external trainers.
Each gets its own environment under `external\`, so its pinned package versions never touch the
studio's, and each is registered in `user_settings.json` automatically.

| Trainer | Models | Windows | Linux / macOS |
| --- | --- | --- | --- |
| musubi-tuner | Z-Image, Qwen-Image, Wan 2.1 / 2.2, MiniMax-H3, HunyuanVideo | `install_musubi.bat` | `./install_musubi.sh` |
| kohya sd-scripts | FLUX.1, SD3 | `install_kohya.bat` | `./install_kohya.sh` |

They need Git and Python 3.10 – 3.12 (their pinned packages have no Python 3.13 builds; if you only
have 3.13 the installer says so and offers 3.12). Restart the studio afterwards.

Options (Windows / shell): `-Update` / `--update` fetches the newest trainer code into an existing
checkout (skipped when you changed files there); `-Recreate` / `--recreate` rebuilds the
environment; `-Root D:\trainers` / a folder as first argument installs somewhere else;
`-Torch` / `--torch` chooses the PyTorch build; `-Ref v0.3.6` / `MUSUBI_REF=v0.3.6` installs a
specific musubi-tuner release.

An existing kohya_ss or fluxgym installation can be used instead: *Settings → kohya sd-scripts
directory* and *Python interpreter for kohya*.

## Updating

```
git pull
install.bat          (Linux / macOS: ./install.sh)
```

Running the installer after an update installs packages that became necessary and updates old ones.
Close the studio first: the installer refuses to change an environment that is in use.

## Checking and repairing

- `venv\Scripts\python scripts\check_install.py` lists every part of the environment and what is
  wrong with it. It changes nothing.
- `install.bat` repairs whatever the check reports.
- `install.bat -Recreate` starts over with a new `venv`. Your projects, settings and models are not
  in `venv` and are kept.
- `verify_training.bat` trains a few real steps and proves that training works on this machine
  (`--tiny` needs no graphics card and no model).
- `start.bat` runs the check itself when the environment does not start, and offers to run the
  installer.

## When something goes wrong

| What you see | Cause and fix |
| --- | --- |
| `Python 3.10 - 3.13 (64-bit) is required` | No usable Python. Install 3.12 from python.org (tick *Add python.exe to PATH*) or accept the winget offer. A 32-bit Python or 3.14 does not count. |
| `The studio is still running from ...\venv` | Close the studio window (and stop any training), then run the installer again. |
| `... failed (pip exit code 1)` with `SSLError`, `ConnectionError` or `ReadTimeout` above it | The download was interrupted. Run the installer again; it continues with what is already downloaded. Behind a company proxy set `HTTPS_PROXY` first. |
| `No space left on device` / `[Errno 28]` | Free disk space (about 8 GB) and run again. `pip cache purge` frees the download cache. |
| `file name too long` | The folder path is too deep. Move the project closer to the drive root, for example `C:\LoraMaker`. |
| `Access is denied` while packages are installed | A program is using the environment, or an antivirus is scanning it. Close the studio, wait a moment, run again. |
| `PyTorch ... is installed but cannot use the graphics card` | The NVIDIA driver is too old or damaged. Install the current driver from nvidia.com and run the installer again. |
| `nvidia-smi is installed but did not answer` | Same: reinstall the NVIDIA driver. The installer continues with the `cu126` build. |
| The wrong PyTorch build was chosen | `install.bat -Torch cu126` (or `cu130`, `cpu`). |
| `venv exists but is not a Python virtual environment` | There is a folder called `venv` with other content. The installer does not delete it; move it away. |
| `git is required` (optional trainers) | Install Git from <https://git-scm.com/download/win> (or `winget install Git.Git`), open a new window, run again. |
| `user_settings.json could not be read` | The file was damaged. The installer saved it as `user_settings.json.damaged-<date>` and started a new one; re-enter your folders in *Settings*. |
| `Port 7860 is in use by another program; using 7861 instead` | Not an error. ComfyUI front ends, A1111 and Forge use the same default port; the studio takes the next free one. `start.bat --port 9000` chooses one. |
| The window closes immediately | Open *Command Prompt* in the project folder and run `install.bat` there to read the message, or open `install.log`. |

If none of this helps, open an issue and attach `install.log`.
