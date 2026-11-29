import os
import time

from PySide6.QtCore import QCoreApplication

from yourlittlestep.sfm import SfmParams
from yourlittlestep.sfm_runner import SfmRunner


def fake_ok(scenes, work, params, q):
    q.put(("progress", "prep", 0.5, "pół"))
    q.put(("done", {"n": len(scenes), "h": params["camera_height_m"]}))


def fake_crash(scenes, work, params, q):
    os._exit(3)


def fake_slow(scenes, work, params, q):
    time.sleep(60)


def run(runner, cond, timeout=30):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        QCoreApplication.processEvents()
        time.sleep(0.02)


def test_runner_success(qapp, tmp_path):
    r, got, prog = SfmRunner(), [], []
    r.finished.connect(got.append)
    r.progress.connect(lambda f, m: prog.append(m))
    r.start([("a", "x"), ("b", "y")], tmp_path, SfmParams(camera_height_m=1.29), target=fake_ok)
    run(r, lambda: got)
    assert got == [{"n": 2, "h": 1.29}] and "pół" in prog and not r.running


def test_runner_crash_reported(qapp, tmp_path):
    r, err = SfmRunner(), []
    r.failed.connect(err.append)
    r.start([], tmp_path, SfmParams(), target=fake_crash)
    run(r, lambda: err)
    assert err and "kod 3" in err[0]


def test_runner_cancel(qapp, tmp_path):
    r, c = SfmRunner(), []
    r.cancelled.connect(lambda: c.append(1))
    r.start([], tmp_path, SfmParams(), target=fake_slow)
    run(r, lambda: False, timeout=1.5)
    t = time.time()
    r.cancel()
    assert c and not r.running and time.time() - t < 6
