"""Tiny in-memory background job registry.

Used for long-running, cancellable work that the UI polls: automatic frame
extraction, batch captioning and image imports.  Each job runs on a daemon
thread and exposes progress/log/result fields.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class JobHandle:
    def __init__(self, job: Dict[str, Any]):
        self._job = job
        self._cancel = threading.Event()

    # progress helpers used by workers
    def set_total(self, total: int) -> None:
        self._job["total"] = int(total)

    def advance(self, n: int = 1, message: Optional[str] = None) -> None:
        self._job["done"] = int(self._job.get("done", 0)) + n
        total = max(1, int(self._job.get("total", 0)) or 1)
        self._job["progress_percent"] = round(min(100.0, 100.0 * self._job["done"] / total), 1)
        if message:
            self.log(message)

    def log(self, message: str) -> None:
        self._job["message"] = message
        self._job["log"].append(message)
        if len(self._job["log"]) > 400:
            self._job["log"] = self._job["log"][-400:]

    def set_result(self, key: str, value: Any) -> None:
        self._job.setdefault("result", {})[key] = value

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        self._cancel.set()


class JobService:
    _jobs: Dict[str, Dict[str, Any]] = {}
    _handles: Dict[str, JobHandle] = {}
    _lock = threading.Lock()

    @classmethod
    def start(cls, job_type: str, fn: Callable[[JobHandle], Any], *, scope: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run ``fn(handle)`` on a thread. ``fn`` returns the final result dict."""
        with cls._lock:
            # one active job per (type, scope) – e.g. one caption batch per project
            for j in cls._jobs.values():
                if j["type"] == job_type and j.get("scope") == scope and j["status"] == "running":
                    return j
            job_id = uuid.uuid4().hex[:12]
            job: Dict[str, Any] = {
                "id": job_id,
                "type": job_type,
                "scope": scope,
                "status": "running",
                "progress_percent": 0.0,
                "done": 0,
                "total": 0,
                "message": "Starting…",
                "log": [],
                "result": {},
                "error": None,
                "started_at": time.time(),
                "finished_at": None,
                "meta": meta or {},
            }
            cls._jobs[job_id] = job
            handle = JobHandle(job)
            cls._handles[job_id] = handle

        def runner():
            try:
                result = fn(handle)
                if isinstance(result, dict):
                    job["result"].update(result)
                job["status"] = "cancelled" if handle.cancelled else "completed"
                if job["status"] == "completed":
                    job["progress_percent"] = 100.0
            except Exception as exc:  # noqa: BLE001
                logger.exception("Job %s (%s) failed", job_id, job_type)
                job["status"] = "failed"
                job["error"] = f"{type(exc).__name__}: {exc}"
                job["log"].append(job["error"])
            finally:
                job["finished_at"] = time.time()

        threading.Thread(target=runner, daemon=True, name=f"job-{job_type}-{job_id}").start()
        return job

    @classmethod
    def get(cls, job_id: str) -> Optional[Dict[str, Any]]:
        return cls._jobs.get(job_id)

    @classmethod
    def latest(cls, job_type: str, scope: Optional[str] = None) -> Optional[Dict[str, Any]]:
        matches = [j for j in cls._jobs.values() if j["type"] == job_type and (scope is None or j.get("scope") == scope)]
        if not matches:
            return None
        return max(matches, key=lambda j: j["started_at"])

    @classmethod
    def list(cls, job_type: Optional[str] = None) -> List[Dict[str, Any]]:
        return [j for j in cls._jobs.values() if job_type is None or j["type"] == job_type]

    @classmethod
    def cancel(cls, job_id: str) -> bool:
        handle = cls._handles.get(job_id)
        if handle and cls._jobs[job_id]["status"] == "running":
            handle.cancel()
            cls._jobs[job_id]["message"] = "Cancellation requested…"
            return True
        return False
