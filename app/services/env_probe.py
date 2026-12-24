"""Background, cached import checks for the trainer environments.

Proving that a trainer environment works means importing torch / transformers in
*its* interpreter, which takes seconds on an SSD and minutes on a busy hard
drive.  Three rules keep that from hurting the user:

* Pages never wait: ``check(wait=False)`` returns the cached answer or a
  ``checking`` placeholder while a background thread does the work.  Starting a
  training run uses ``wait=True`` and gets the real answer.
* A timeout is not evidence that an environment is broken, so it is reported as
  ``timed_out`` and never cached.
* A successful check is remembered on disk until the environment changes.
  Failures are only remembered in memory.

Checks run one at a time: several environments importing torch in parallel from
one disk are slower than the same checks in sequence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_SECONDS = 420


class EnvProbe:
    CACHE_FILE: Path = settings.BASE_DIR / ".cache" / "trainer_probes.json"

    _lock = threading.RLock()
    _run_lock = threading.Lock()  # one import check at a time
    _memory: Dict[str, Dict[str, Any]] = {}
    _running: Dict[str, threading.Thread] = {}
    _disk_loaded_from: Optional[Path] = None

    # ------------------------------------------------------------------ cache key
    @staticmethod
    def _site_packages(python_exe: str) -> Optional[Path]:
        env_root = Path(python_exe).parent.parent
        win = env_root / "Lib" / "site-packages"
        if win.is_dir():
            return win
        return next(iter(sorted(env_root.glob("lib/python*/site-packages"))), None)

    @classmethod
    def fingerprint(cls, name: str, python_exe: str, code: str, watch: Iterable[Path] = ()) -> str:
        """Changes whenever packages are (un)installed, the checkout moves on, or the check itself is edited."""
        parts: List[str] = [name, str(python_exe), code]
        site = cls._site_packages(python_exe)
        for p in [Path(python_exe), *([site] if site else []), *watch]:
            try:
                parts.append(f"{p}|{p.stat().st_mtime_ns}")
            except OSError:
                parts.append(f"{p}|missing")
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    @classmethod
    def _load_disk(cls) -> None:
        if cls._disk_loaded_from == cls.CACHE_FILE:
            return
        cls._disk_loaded_from = cls.CACHE_FILE
        try:
            data = json.loads(cls.CACHE_FILE.read_text(encoding="utf-8"))
            for key, value in data.items():
                if isinstance(value, dict) and value.get("ok") is True:
                    cls._memory.setdefault(key, value)
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning("Ignoring unreadable probe cache %s: %s", cls.CACHE_FILE, exc)

    @classmethod
    def _save_disk(cls) -> None:
        good = {k: v for k, v in cls._memory.items() if v.get("ok")}
        try:
            cls.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = cls.CACHE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(good, indent=2), encoding="utf-8")
            os.replace(tmp, cls.CACHE_FILE)
        except OSError as exc:
            logger.warning("Could not save probe cache %s: %s", cls.CACHE_FILE, exc)

    @classmethod
    def clear(cls) -> None:
        """Forget every result, on disk too, so the next check runs for real."""
        with cls._lock:
            cls._memory.clear()
            cls._save_disk()

    # ------------------------------------------------------------------ running
    @staticmethod
    def _execute(python_exe: str, code: str, args: List[str], cwd: Optional[str]) -> Dict[str, Any]:
        try:
            proc = subprocess.run([python_exe, "-c", code, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=PROBE_TIMEOUT_SECONDS, cwd=cwd, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "timed_out": True, "python": python_exe,
                    "reason": f"The environment check did not finish within {PROBE_TIMEOUT_SECONDS // 60} minutes (computer or disk very busy). It will be tried again."}
        except Exception as exc:
            return {"ok": False, "python": python_exe, "reason": f"{type(exc).__name__}: {exc}"}
        # libraries may print notices before the marker line
        ok_line = next((line.strip() for line in (proc.stdout or "").splitlines() if line.startswith("OK")), None)
        if proc.returncode == 0 and ok_line:
            return {"ok": True, "python": python_exe, "reason": ok_line}
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"ok": False, "python": python_exe, "reason": err[-1] if err else f"exit code {proc.returncode}"}

    @classmethod
    def _run(cls, key: str, name: str, python_exe: str, code: str, args: List[str], cwd: Optional[str]) -> None:
        try:
            with cls._run_lock:
                result = cls._execute(python_exe, code, args, cwd)
            with cls._lock:
                cls._memory[key] = result
                if result["ok"]:
                    cls._save_disk()
            if not result["ok"]:
                logger.warning("%s environment check failed: %s", name, result["reason"])
        finally:
            with cls._lock:
                cls._running.pop(key, None)

    @classmethod
    def check(cls, name: str, python_exe: str, code: str, args: Iterable[str] = (), cwd: Optional[str] = None,
              watch: Iterable[Path] = (), wait: bool = True) -> Dict[str, Any]:
        """``{"ok", "python", "reason"}`` plus ``checking`` (still running) or ``timed_out``."""
        key = cls.fingerprint(name, python_exe, code, watch)
        with cls._lock:
            cls._load_disk()
            cached = cls._memory.get(key)
            if cached and not cached.get("timed_out"):
                return dict(cached)
            thread = cls._running.get(key)
            if thread is None:
                thread = threading.Thread(target=cls._run, args=(key, name, python_exe, code, list(args), cwd), daemon=True, name=f"probe-{name}")
                cls._running[key] = thread
                thread.start()
        if not wait:
            return {"ok": False, "checking": True, "python": python_exe, "reason": f"Checking the {name} environment (first check after an install or update can take a few minutes)."}
        thread.join()
        with cls._lock:
            return dict(cls._memory.get(key) or {"ok": False, "python": python_exe, "reason": "The environment check was interrupted; try again."})
