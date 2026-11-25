"""Generic durable queue: no video, model, verdict or ranking concepts in this module."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from .deadlines import attempt_timeout
from .trajectory import redact


class TerminalJobError(RuntimeError):
    """A job which must not be retried automatically (e.g. human safety review)."""


class RetryExhaustedError(RuntimeError):
    """The executor already retried; require an explicit retry-failed to try again."""


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs (
          key TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'Pending',
          attempts INTEGER NOT NULL DEFAULT 0, result TEXT, error TEXT, terminal INTEGER DEFAULT 0
        );
        """)

    def add(self, jobs: Iterable[tuple[str, dict]]) -> None:
        self.db.executemany(
            "INSERT INTO jobs(key,payload) VALUES (?,?)",
            [(key, json.dumps(payload, ensure_ascii=False)) for key, payload in jobs],
        )
        self.db.commit()

    def rows(self) -> list[dict]:
        result = []
        for row in self.db.execute("SELECT * FROM jobs ORDER BY rowid"):
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            item["result"] = json.loads(item["result"]) if item["result"] else None
            result.append(item)
        return result

    def close(self):
        self.db.close()


async def schedule(
    store: Store,
    execute: Callable[[dict, int], Awaitable[dict[str, Any]]],
    *,
    workers: int,
    retries: int,
    timeout: float,
    resume: bool = False,
    retry_failed: bool = False,
) -> None:
    if resume:
        # Interrupted attempts get a fresh sandbox. Completed jobs are never repeated.
        store.db.execute("UPDATE jobs SET status='Pending' WHERE status='Running'")
        if retry_failed:
            store.db.execute(
                "UPDATE jobs SET status='Pending' WHERE status='Failed' AND terminal=0"
            )
        store.db.commit()
    queue: asyncio.Queue = asyncio.Queue()
    for row in store.rows():
        if row["status"] == "Pending":
            queue.put_nowait(row)

    async def worker():
        while not queue.empty():
            try:
                row = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            key = row["key"]
            for retry in range(retries + 1):
                store.db.execute(
                    "UPDATE jobs SET status='Running',attempts=attempts+1,error=NULL WHERE key=?",
                    (key,),
                )
                store.db.commit()
                attempt = store.db.execute(
                    "SELECT attempts FROM jobs WHERE key=?", (key,)
                ).fetchone()[0]
                try:
                    async with attempt_timeout(timeout) as deadline:
                        result = await execute(row["payload"], attempt)
                except asyncio.CancelledError:
                    # Keep Running for recovery; executor's finally block handles resources.
                    raise
                except Exception as exc:
                    terminal = isinstance(exc, TerminalJobError)
                    message = (
                        f"Sample attempt exceeded {timeout:g} seconds"
                        if isinstance(exc, TimeoutError) and deadline.expired()
                        else str(exc)
                    )
                    error = redact(f"{type(exc).__name__}: {message}")
                    store.db.execute(
                        "UPDATE jobs SET status='Failed',error=?,terminal=? WHERE key=?",
                        (error, int(terminal), key),
                    )
                    store.db.commit()
                    if terminal or isinstance(exc, RetryExhaustedError) or retry == retries:
                        break
                    # Backoff is queued work, so an interruption here resumes automatically.
                    store.db.execute("UPDATE jobs SET status='Pending' WHERE key=?", (key,))
                    store.db.commit()
                    await asyncio.sleep(min(2**retry, 30))
                else:
                    store.db.execute(
                        "UPDATE jobs SET status='Completed',result=?,terminal=0 WHERE key=?",
                        (json.dumps(redact(result), ensure_ascii=False), key),
                    )
                    store.db.commit()
                    break
            queue.task_done()

    async with asyncio.TaskGroup() as group:
        for _ in range(workers):
            group.create_task(worker())
