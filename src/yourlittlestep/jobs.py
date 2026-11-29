"""Kolejka zadań w tle. Wątki robocze → jeden stały mostek QObject → wyniki w wątku GUI."""
from __future__ import annotations

import itertools
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from PySide6.QtCore import QObject, Signal


class JobQueue(QObject):
    """submit(fn, args, on_done, key=...) — przy tym samym `key` liczy się tylko najnowsze zadanie."""

    busy_changed = Signal(int)  # liczba aktywnych zadań
    error = Signal(str)
    _finished = Signal(int, object, object)  # token, wynik, błąd (emitowany z wątku roboczego)

    def __init__(self, parent=None, max_threads: int | None = None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=max_threads or min(4, os.cpu_count() or 2))
        self._ids = itertools.count()
        self._pending: dict[int, tuple[Callable | None, str | None, int | None]] = {}
        self._gen: dict[str, int] = {}
        self._finished.connect(self._on_finished)  # QObject w wątku GUI → połączenie kolejkowane

    @property
    def active(self) -> int:
        return len(self._pending)

    def submit(self, fn: Callable[..., Any], args=(), on_done=None, key: str | None = None) -> None:
        gen = None
        if key is not None:
            gen = self._gen[key] = self._gen.get(key, 0) + 1
        token = next(self._ids)
        self._pending[token] = (on_done, key, gen)
        self.busy_changed.emit(self.active)
        self._pool.submit(self._run, token, fn, tuple(args))

    def _run(self, token, fn, args):
        try:
            res, err = fn(*args), None
        except Exception:  # noqa: BLE001
            res, err = None, traceback.format_exc(limit=3)
        try:
            self._finished.emit(token, res, err)
        except RuntimeError:  # obiekt zniszczony przy zamykaniu aplikacji
            pass

    def _on_finished(self, token, res, err):
        on_done, key, gen = self._pending.pop(token, (None, None, None))
        self.busy_changed.emit(self.active)
        if err is not None:
            self.error.emit(err)
        elif on_done and (key is None or self._gen.get(key) == gen):
            on_done(res)

    def wait(self) -> None:
        self._pool.shutdown(wait=True)
