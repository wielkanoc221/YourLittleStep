"""Kolejka zadań w tle (QThreadPool). Wyniki wracają sygnałem w wątku GUI."""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn: Callable[..., Any], args: tuple):
        super().__init__()
        self.fn, self.args = fn, args
        self.signals = _Signals()

    def run(self):
        try:
            res = self.fn(*self.args)
        except Exception:  # noqa: BLE001
            self.signals.failed.emit(traceback.format_exc(limit=3))
        else:
            self.signals.done.emit(res)


class JobQueue(QObject):
    """submit(fn, args, on_done, key=...) — przy tym samym `key` liczy się tylko najnowsze zadanie."""

    busy_changed = Signal(int)  # liczba aktywnych zadań
    error = Signal(str)

    def __init__(self, parent=None, max_threads: int | None = None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        if max_threads:
            self.pool.setMaxThreadCount(max_threads)
        self._gen: dict[str, int] = {}
        self._active = 0
        self._tasks: set[_Task] = set()  # trzymamy referencje do końca

    @property
    def active(self) -> int:
        return self._active

    def submit(self, fn, args=(), on_done=None, key: str | None = None) -> None:
        gen = None
        if key is not None:
            gen = self._gen[key] = self._gen.get(key, 0) + 1
        t = _Task(fn, tuple(args))
        self._tasks.add(t)

        def finish(res=None, err=None):
            self._tasks.discard(t)
            self._active -= 1
            self.busy_changed.emit(self._active)
            if err is not None:
                self.error.emit(err)
            elif on_done and (key is None or self._gen.get(key) == gen):
                on_done(res)

        t.signals.done.connect(lambda r: finish(res=r))
        t.signals.failed.connect(lambda e: finish(err=e))
        self._active += 1
        self.busy_changed.emit(self._active)
        self.pool.start(t)

    def wait(self, ms: int = -1) -> bool:
        return self.pool.waitForDone(ms)
