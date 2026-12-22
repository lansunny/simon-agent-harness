"""Domain-agnostic resilience primitives (stdlib only)."""

from __future__ import annotations

import threading
import time
from enum import StrEnum
from typing import Any, Callable


class FailureKind(StrEnum):
    TRANSIENT = "TRANSIENT"
    TIMEOUT = "TIMEOUT"
    RATE_LIMIT = "RATE_LIMIT"
    AUTH = "AUTH"
    BAD_INPUT = "BAD_INPUT"
    BUDGET = "BUDGET"
    CANCELLED = "CANCELLED"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    UNKNOWN = "UNKNOWN"


# Convenience module-level constants (also work with FailureKind.X).
TRANSIENT = FailureKind.TRANSIENT
TIMEOUT = FailureKind.TIMEOUT
RATE_LIMIT = FailureKind.RATE_LIMIT
AUTH = FailureKind.AUTH
BAD_INPUT = FailureKind.BAD_INPUT
BUDGET = FailureKind.BUDGET
CANCELLED = FailureKind.CANCELLED
CIRCUIT_OPEN = FailureKind.CIRCUIT_OPEN
UNKNOWN = FailureKind.UNKNOWN

_DEFAULT_RETRYABLE = {
    FailureKind.TRANSIENT: True,
    FailureKind.TIMEOUT: True,
    FailureKind.RATE_LIMIT: True,
    FailureKind.AUTH: False,
    FailureKind.BAD_INPUT: False,
    FailureKind.BUDGET: False,
    FailureKind.CANCELLED: False,
    FailureKind.CIRCUIT_OPEN: False,
    FailureKind.UNKNOWN: False,
}


def _coerce_kind(kind: Any) -> Any:
    if isinstance(kind, FailureKind):
        return kind
    if isinstance(kind, str):
        key = kind.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return FailureKind[key]
        except KeyError:
            return kind
    return kind


class DependencyFailure(RuntimeError):
    """Classified dependency failure carrying ``kind``, ``retryable`` and ``detail``."""

    def __init__(
        self,
        kind: Any = FailureKind.UNKNOWN,
        retryable: bool | None = None,
        detail: Any = "",
        *,
        message: str | None = None,
    ) -> None:
        self.kind = _coerce_kind(kind)
        if retryable is None:
            retryable = _DEFAULT_RETRYABLE.get(self.kind, False)
        self.retryable = bool(retryable)
        self.detail = detail
        if message is None:
            label = getattr(self.kind, "value", str(self.kind))
            message = f"{label}: {detail}" if detail not in ("", None) else label
        super().__init__(message)


def _detail_for(exc: BaseException) -> str:
    text = str(exc)
    return text if text else type(exc).__name__


def classify_failure(exc: BaseException | Any) -> DependencyFailure:
    """Map an arbitrary exception into a structured DependencyFailure."""
    if isinstance(exc, DependencyFailure):
        return exc
    detail = _detail_for(exc)
    # HTTP-like status attributes without requiring urllib specifics.
    status = getattr(exc, "code", None)
    if isinstance(status, int):
        if status == 429:
            return DependencyFailure(FailureKind.RATE_LIMIT, True, detail)
        if status in (401, 403):
            return DependencyFailure(FailureKind.AUTH, False, detail)
        if status in (408, 504):
            return DependencyFailure(FailureKind.TIMEOUT, True, detail)
        if status >= 500:
            return DependencyFailure(FailureKind.TRANSIENT, True, detail)
        if 400 <= status < 500:
            return DependencyFailure(FailureKind.BAD_INPUT, False, detail)
    if isinstance(exc, TimeoutError):
        return DependencyFailure(FailureKind.TIMEOUT, True, detail)
    if isinstance(exc, PermissionError):
        return DependencyFailure(FailureKind.AUTH, False, detail)
    if isinstance(exc, (ValueError, TypeError, KeyError, IndexError)):
        return DependencyFailure(FailureKind.BAD_INPUT, False, detail)
    if isinstance(exc, (ConnectionError, OSError)):
        return DependencyFailure(FailureKind.TRANSIENT, True, detail)
    lowered = detail.lower()
    if "rate limit" in lowered or "rate_limit" in lowered or "429" in lowered:
        return DependencyFailure(FailureKind.RATE_LIMIT, True, detail)
    if "timeout" in lowered or "timed out" in lowered:
        return DependencyFailure(FailureKind.TIMEOUT, True, detail)
    if "circuit" in lowered and "open" in lowered:
        return DependencyFailure(FailureKind.CIRCUIT_OPEN, False, detail)
    if "cancel" in lowered:
        return DependencyFailure(FailureKind.CANCELLED, False, detail)
    if "budget" in lowered:
        return DependencyFailure(FailureKind.BUDGET, False, detail)
    if "auth" in lowered or "unauthorized" in lowered or "forbidden" in lowered:
        return DependencyFailure(FailureKind.AUTH, False, detail)
    if isinstance(exc, RuntimeError):
        return DependencyFailure(FailureKind.UNKNOWN, False, detail)
    return DependencyFailure(FailureKind.UNKNOWN, False, detail)


class CircuitBreaker:
    """Small in-process circuit breaker: closed -> open -> half_open -> closed."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_seconds < 0:
            raise ValueError("recovery_seconds must be >= 0")
        self.failure_threshold = int(failure_threshold)
        self.recovery_seconds = float(recovery_seconds)
        self._clock = clock
        self._state = "closed"
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    def _refresh(self) -> str:
        if (
            self._state == "open"
            and self._opened_at is not None
            and self._clock() - self._opened_at >= self.recovery_seconds
        ):
            self._state = "half_open"
        return self._state

    @property
    def state(self) -> str:
        with self._lock:
            return self._refresh()

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    def allow(self) -> bool:
        with self._lock:
            state = self._refresh()
            if state == "closed":
                return True
            if state == "half_open":
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._state = "closed"
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            state = self._refresh()
            if state == "half_open":
                self._state = "open"
                self._failures = max(self._failures + 1, self.failure_threshold)
                self._opened_at = self._clock()
                return
            if state == "open":
                self._opened_at = self._clock()
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = "open"
                self._opened_at = self._clock()

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if not self.allow():
            raise DependencyFailure(
                FailureKind.CIRCUIT_OPEN,
                retryable=False,
                detail="circuit breaker is open",
            )
        try:
            result = fn(*args, **kwargs)
        except Exception:
            self.record_failure()
            raise
        self.record_success()
        return result


class BudgetMeter:
    """Atomic call/token budget meter."""

    def __init__(self, max_calls: int = 100, max_tokens: int = 500_000) -> None:
        if max_calls < 0 or max_tokens < 0:
            raise ValueError("budgets must be non-negative")
        self.max_calls = int(max_calls)
        self.max_tokens = int(max_tokens)
        self.used_calls = 0
        self.used_tokens = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        return self.used_calls

    @property
    def tokens(self) -> int:
        return self.used_tokens

    def consume(self, calls: int = 1, tokens: int = 0) -> None:
        if calls < 0 or tokens < 0:
            raise ValueError("calls and tokens must be non-negative")
        with self._lock:
            new_calls = self.used_calls + int(calls)
            new_tokens = self.used_tokens + int(tokens)
            if new_calls > self.max_calls or new_tokens > self.max_tokens:
                raise DependencyFailure(
                    FailureKind.BUDGET,
                    retryable=False,
                    detail=(
                        f"budget exceeded: calls {new_calls}/{self.max_calls}, "
                        f"tokens {new_tokens}/{self.max_tokens}"
                    ),
                )
            # Commit both counters only after both checks pass.
            self.used_calls = new_calls
            self.used_tokens = new_tokens

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self.used_calls,
                "tokens": self.used_tokens,
                "used_calls": self.used_calls,
                "used_tokens": self.used_tokens,
                "max_calls": self.max_calls,
                "max_tokens": self.max_tokens,
                "remaining_calls": self.max_calls - self.used_calls,
                "remaining_tokens": self.max_tokens - self.used_tokens,
            }


class ExecutionScope:
    """Cancellation and deadline checks with an injectable clock."""

    def __init__(
        self,
        deadline_ts: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.deadline_ts = deadline_ts
        self._clock = clock
        self._cancelled = False
        self._reason = ""

    def cancel(self, reason: str = "cancelled") -> None:
        self._cancelled = True
        self._reason = str(reason)

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def expired(self) -> bool:
        return self.deadline_ts is not None and self._clock() >= self.deadline_ts

    def remaining(self) -> float | None:
        if self.deadline_ts is None:
            return None
        return max(0.0, float(self.deadline_ts) - float(self._clock()))

    def check(self) -> None:
        if self._cancelled:
            raise DependencyFailure(
                FailureKind.CANCELLED,
                retryable=False,
                detail=self._reason or "cancelled",
            )
        if self.expired:
            raise DependencyFailure(
                FailureKind.TIMEOUT,
                retryable=True,
                detail="execution deadline exceeded",
            )


__all__ = [
    "FailureKind",
    "TRANSIENT",
    "TIMEOUT",
    "RATE_LIMIT",
    "AUTH",
    "BAD_INPUT",
    "BUDGET",
    "CANCELLED",
    "CIRCUIT_OPEN",
    "UNKNOWN",
    "DependencyFailure",
    "classify_failure",
    "CircuitBreaker",
    "BudgetMeter",
    "ExecutionScope",
]
