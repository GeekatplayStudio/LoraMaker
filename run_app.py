"""Geekatplay LoRA Maker Application Launcher
Geekatplay Studio - Vladimir Chopine
Repository: https://github.com/GeekatplayStudio/LoraMaker.git
"""

import os
import sys
import time
import socket
import argparse
import webbrowser
from pathlib import Path

if not ((3, 10) <= sys.version_info[:2] < (3, 14)):
    sys.exit(f"Python 3.10 - 3.13 is required, this is {sys.version.split()[0]}. Run install.bat (Windows) or ./install.sh.")
try:
    import uvicorn
except ImportError:
    sys.exit("The studio's packages are not installed in this Python. Run install.bat (Windows) or ./install.sh, "
             "then start with start.bat or ./start.sh.")

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Ensure Windows terminal doesn't crash on emoji characters
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from app.core.config import settings
from app.services.hardware_service import HardwareService

def port_is_free(host: str, port: int) -> bool:
    """True when nothing is listening on host:port (checked by binding, as the server will)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            if sys.platform != "win32":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
        return True
    except OSError:
        return False


def pick_port(host: str, wanted: int, explicit: bool, tries: int = 20) -> int:
    """The wanted port, or the next free one when it was not asked for by name.

    7860 is also the default of ComfyUI front ends built on Gradio and of A1111 / Forge, so a
    clash is common.  A port given with --port is never changed silently.
    """
    if port_is_free(host, wanted):
        return wanted
    if explicit:
        sys.exit(f"Port {wanted} is already in use by another program. Close it, or start with another --port.")
    for port in range(wanted + 1, wanted + 1 + tries):
        if port_is_free(host, port):
            print(f"  Port {wanted} is in use by another program; using {port} instead.", flush=True)
            return port
    sys.exit(f"No free port between {wanted} and {wanted + tries}. Start with --port <number>.")


def main():
    parser = argparse.ArgumentParser(description=f"Launch {settings.APP_NAME}")
    parser.add_argument("--host", default=settings.HOST, help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help=f"Port to bind (default: {settings.PORT}, or the next free one)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open browser")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    args.port = pick_port(args.host, args.port if args.port is not None else settings.PORT, explicit=args.port is not None)
    # the app builds its list of allowed browser origins from the port, also in a --reload child process
    settings.PORT = args.port
    os.environ["PORT"] = str(args.port)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    hw = HardwareService.get_hardware_profile()

    print("=" * 72)
    print(f"  ⚡ {settings.APP_NAME} v{settings.VERSION}")
    print(f"  🎨 {settings.APP_TAGLINE}")
    print(f"  👤 Author: {settings.AUTHOR} ({settings.STUDIO})")
    print(f"  ⭐ Repository: {settings.REPOSITORY}")
    print("-" * 72)
    print(f"  💻 Hardware: {hw['device_name']} ({hw['total_vram_gb']}GB VRAM) [{hw['tier_name']}]")
    print(f"  🧠 System RAM: {hw['system_ram_gb']}GB | CPU Cores: {hw['cpu_cores_logical']}")
    print(f"  ⚙️  Ollama Host: {settings.OLLAMA_HOST}")
    print(f"  🌐 Studio UI: {url}")
    print("=" * 72)

    if not args.no_browser:
        import threading
        def open_browser():
            time.sleep(1.2)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)

if __name__ == "__main__":
    main()
