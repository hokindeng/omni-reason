"""Attempt deadline with admission-queue time excluded."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar

_deadline: ContextVar[asyncio.Timeout | None] = ContextVar("attempt_deadline", default=None)


@asynccontextmanager
async def attempt_timeout(seconds: float):
    async with asyncio.timeout(seconds) as deadline:
        token = _deadline.set(deadline)
        try:
            yield deadline
        finally:
            _deadline.reset(token)


@contextmanager
def admission_wait():
    """Pause only the enclosing attempt's timer, never external cancellation."""
    deadline = _deadline.get()
    when = deadline.when() if deadline else None
    if when is None or deadline.expired():
        yield
        return
    loop = asyncio.get_running_loop()
    remaining = when - loop.time()
    if remaining <= 0:
        yield
        return
    deadline.reschedule(None)
    try:
        yield
    finally:
        deadline.reschedule(loop.time() + remaining)
