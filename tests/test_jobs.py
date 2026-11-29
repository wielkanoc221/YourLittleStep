import time

from PySide6.QtCore import QCoreApplication

from yourlittlestep.jobs import JobQueue


def pump(cond, timeout=5):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        QCoreApplication.processEvents()
        time.sleep(0.01)


def test_results_and_latest_wins(qapp):
    q = JobQueue()
    got = []
    q.submit(lambda: (time.sleep(0.2), "old")[1], on_done=got.append, key="k")
    q.submit(lambda: "new", on_done=got.append, key="k")
    q.submit(lambda: 42, on_done=got.append)
    pump(lambda: q.active == 0)
    assert sorted(map(str, got)) == ["42", "new"]


def test_error_signal(qapp):
    q = JobQueue()
    errs = []
    q.error.connect(errs.append)
    q.submit(lambda: 1 / 0)
    pump(lambda: q.active == 0)
    assert errs and "ZeroDivisionError" in errs[0]
