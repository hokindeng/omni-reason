"""Run-local API admission control; retries remain owned by the Agents SDK."""

import asyncio
import logging
from collections import deque
from time import monotonic

from openai import DefaultAsyncHttpxClient

from .deadlines import admission_wait

QUOTA_ERRORS = {
    "insufficient_quota",
    "billing_hard_limit_reached",
    "organization_usage_limit_exceeded",
}
logger = logging.getLogger(__name__)


class AdaptiveAPIClient(DefaultAsyncHttpxClient):
    """Share one instance across a run's non-streaming judge and review requests."""

    def __init__(self, *, concurrency: int, **kwargs):
        super().__init__(**kwargs)
        self.ceiling = self.limit = concurrency
        self.active = 0
        self._condition = asyncio.Condition()
        self._limited = deque()
        self._last_change = float("-inf")
        self._stable_since = monotonic()
        self._successes = 0

    def _feedback(self, limited: bool):
        now = monotonic()
        while self._limited and now - self._limited[0] > 30:
            self._limited.popleft()
        previous = self.limit
        if limited:
            self._limited.append(now)
            self._stable_since = now
            self._successes = 0
            if len(self._limited) >= 3 and now - self._last_change >= 30:
                self.limit = max(1, self.limit - max(1, round(self.limit * 0.1)))
                self._limited.clear()
        else:
            self._successes += 1
            if now - self._stable_since >= 30 and self._successes >= self.limit:
                self.limit = min(self.ceiling, self.limit + 1)
                self._stable_since = now
                self._successes = 0
        if self.limit != previous:
            self._last_change = now
            logger.warning(
                "API concurrency %s -> %s (ceiling %s)", previous, self.limit, self.ceiling
            )

    async def send(self, *args, **kwargs):
        async with self._condition:
            if self.active >= self.limit:
                with admission_wait():
                    await self._condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
        try:
            response = await super().send(*args, **kwargs)
            if response.status_code == 429:
                await response.aread()
                try:
                    body = response.json()
                    error = body.get("error", {}) if isinstance(body, dict) else {}
                    code = error.get("code") if isinstance(error, dict) else None
                except ValueError:
                    code = None
                if code not in QUOTA_ERRORS:
                    self._feedback(limited=True)
            elif response.is_success:
                self._feedback(limited=False)
            return response
        finally:
            async with self._condition:
                self.active -= 1
                self._condition.notify_all()
