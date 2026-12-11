"""Optional per-request timing of the processing stages, to find which one costs the most.

Code marks a stage with ``with stage("detect"):``. Nothing is measured unless the request runs
inside ``profiled(True)`` (``PANELS_PROFILING``): outside it ``stage`` returns a shared no-op, so
the instrumentation is free to leave in. Stages nest; a stage inside another is named by its path
(``detect.hybrid.projection``), and the time of an inner stage is also part of its parent's.

The profile lives in a context variable, so it follows the request into the worker thread that
``run_in_threadpool`` starts (that thread gets a copy of the context, sharing the same object).
"""

from __future__ import annotations

import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType


class Profile:
    """Milliseconds spent per stage path, in the order the stages first ran."""

    def __init__(self) -> None:
        self.stages_ms: dict[str, float] = {}
        self._path: list[str] = []
        self._started = time.perf_counter()

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000

    def server_timing(self) -> str:
        """The ``Server-Timing`` header value, which browser dev tools show as a breakdown."""
        parts = [f"{name};dur={ms:.1f}" for name, ms in self.stages_ms.items()]
        parts.append(f"total;dur={self.total_ms:.1f}")
        return ", ".join(parts)

    def as_log_fields(self) -> dict[str, Any]:
        return {
            "total_ms": round(self.total_ms, 2),
            "stages_ms": {name: round(ms, 2) for name, ms in self.stages_ms.items()},
        }


class _Stage:
    def __init__(self, profile: Profile, name: str) -> None:
        self._profile = profile
        self._name = name
        self._key = ""
        self._started = 0.0

    def __enter__(self) -> None:
        self._profile._path.append(self._name)
        self._key = ".".join(self._profile._path)
        self._started = time.perf_counter()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        spent = (time.perf_counter() - self._started) * 1000
        stages = self._profile.stages_ms
        stages[self._key] = stages.get(self._key, 0.0) + spent
        self._profile._path.pop()


_current: ContextVar[Profile | None] = ContextVar("profile", default=None)
_NOOP = nullcontext()


def stage(name: str) -> AbstractContextManager[None]:
    """Time the ``with`` block as ``name`` in the active profile (a no-op when there is none)."""
    profile = _current.get()
    return _NOOP if profile is None else _Stage(profile, name)


@contextmanager
def profiled(enabled: bool) -> Iterator[Profile | None]:
    """Collect the stages of everything run inside the block; yields ``None`` when disabled."""
    if not enabled:
        yield None
        return
    profile = Profile()
    token = _current.set(profile)
    try:
        yield profile
    finally:
        _current.reset(token)
