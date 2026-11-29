"""Uruchamia pipeline SfM w osobnym procesie (anulowanie = zakończenie procesu, crash C++ nie zabija GUI)."""
from __future__ import annotations

import multiprocessing as mp
import queue as queue_mod
from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from yourlittlestep.sfm import SfmParams, worker_main


class SfmRunner(QObject):
    progress = Signal(float, str)  # 0..1, opis
    finished = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self._proc = None
        self._q = None
        self._timer = QTimer(self, interval=100)
        self._timer.timeout.connect(self._poll)

    @property
    def running(self) -> bool:
        return self._proc is not None

    def start(self, scenes: list[tuple[str, str]], work: Path, params: SfmParams, target=worker_main) -> None:
        assert not self.running
        self._q = self._ctx.Queue()
        self._proc = self._ctx.Process(target=target, args=(scenes, str(work), asdict(params), self._q), daemon=True)
        self._proc.start()
        self._timer.start()
        self.progress.emit(0.0, "Uruchamianie…")

    def cancel(self) -> None:
        if self._proc:
            self._proc.terminate()
            self._proc.join(5)
            self._cleanup()
            self.cancelled.emit()

    def _cleanup(self):
        self._timer.stop()
        self._proc = None
        self._q = None

    def _poll(self):
        try:
            while True:
                msg = self._q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    self.progress.emit(msg[2], msg[3])
                elif kind == "done":
                    self._proc.join(10)
                    self._cleanup()
                    self.finished.emit(msg[1])
                    return
                elif kind == "error":
                    self._proc.join(10)
                    self._cleanup()
                    self.failed.emit(msg[1])
                    return
        except queue_mod.Empty:
            pass
        if self._proc and not self._proc.is_alive():  # padł bez komunikatu (np. brak pamięci)
            code = self._proc.exitcode
            self._cleanup()
            self.failed.emit(f"Proces obliczeń zakończył się nieoczekiwanie (kod {code}). "
                             "Możliwy brak pamięci: zamknij inne programy i spróbuj ponownie.")
