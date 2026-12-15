"""SQLite-backed job store so job status survives restarts. Results hold summaries only (never uploaded
files) and are purged after the retention period or on DELETE."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


class JobStore:
    def __init__(self, path: str | Path = ":memory:", retention_hours: int = 24, workers: int = 2):
        self.retention = retention_hours * 3600
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, owner TEXT, status TEXT, "
                         "result TEXT, error TEXT, created REAL)")
        self._db.commit()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        # jobs that were running when the process died can never finish: mark them failed, don't leave them hanging
        self._exec("UPDATE jobs SET status='failed', error='Interrupted by a restart.' "
                   "WHERE status IN ('queued','running')")

    def _exec(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.fetchall()

    def submit(self, owner: str, fn: Callable[[], dict[str, Any]], timeout_s: float = 600) -> str:
        job_id = uuid.uuid4().hex
        self._exec("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (job_id, owner, "queued", None, None, time.time()))
        self._purge()

        def run() -> None:
            self._exec("UPDATE jobs SET status='running' WHERE id=?", (job_id,))
            inner = ThreadPoolExecutor(max_workers=1)
            fut = inner.submit(fn)
            try:
                res = fut.result(timeout=timeout_s)
                self._exec("UPDATE jobs SET status='done', result=? WHERE id=?", (json.dumps(res, default=str), job_id))
            except TimeoutError:
                self._exec("UPDATE jobs SET status='failed', error=? WHERE id=?", ("Timed out.", job_id))
            except Exception as exc:  # noqa: BLE001 - only a safe message is stored
                msg = getattr(exc, "user_message", None) or "The job failed."
                self._exec("UPDATE jobs SET status='failed', error=? WHERE id=?", (str(msg), job_id))
            finally:
                inner.shutdown(wait=False)

        self._pool.submit(run)
        return job_id

    def get(self, job_id: str, owner: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT id,status,result,error FROM jobs WHERE id=? AND owner=?", (job_id, owner))
        if not rows:
            return None
        i, status, result, error = rows[0]
        return {"job_id": i, "status": status, "result": json.loads(result) if result else None, "error": error}

    def delete(self, job_id: str, owner: str) -> bool:
        n = len(self._exec("SELECT 1 FROM jobs WHERE id=? AND owner=?", (job_id, owner)))
        self._exec("DELETE FROM jobs WHERE id=? AND owner=?", (job_id, owner))
        return bool(n)

    def _purge(self) -> None:
        self._exec("DELETE FROM jobs WHERE created < ?", (time.time() - self.retention,))
