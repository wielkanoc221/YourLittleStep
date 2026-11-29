"""Integracja: Qt → yls:// → Three.js wczytuje panoramę."""
import json

from PySide6.QtCore import QEventLoop, QTimer

from yourlittlestep.viewer_widget import ViewerWidget


def wait_for(qapp, fn, timeout_ms=20000, step_ms=100):
    loop = QEventLoop()
    result = {}
    elapsed = 0

    def tick():
        nonlocal elapsed
        r = fn()
        if r is not None:
            result["v"] = r
            loop.quit()
            return
        elapsed += step_ms
        if elapsed >= timeout_ms:
            loop.quit()
        else:
            QTimer.singleShot(step_ms, tick)

    QTimer.singleShot(0, tick)
    loop.exec()
    return result.get("v")


def js_state(qapp, view):
    box = {}
    view.page().runJavaScript("JSON.stringify(window.ylsViewer && window.ylsViewer.state)", 0, lambda v: box.update(v=v))
    wait_for(qapp, lambda: True if "v" in box else None, 5000, 20)
    return json.loads(box["v"]) if box.get("v") else None


def test_viewer_loads_panorama(qapp, test_pano):
    view = ViewerWidget()
    view.resize(800, 500)
    view.show()
    view.show_panorama(test_pano)
    state = wait_for(qapp, lambda: (s if (s := js_state(qapp, view)) and s["status"] in ("loaded", "error") else None))
    assert state is not None, "viewer nie odpowiedział"
    assert state["status"] == "loaded", state


def test_scheme_blocks_path_traversal(qapp, tmp_path):
    from yourlittlestep.scheme import SchemeHandler

    h = SchemeHandler(viewer_dir=tmp_path)
    (tmp_path / "index.html").write_text("x")
    assert h._resolve("viewer", "index.html") is not None
    assert h._resolve("viewer", "../../etc/passwd") is None
    assert h._resolve("other", "index.html") is None


def js_eval(qapp, view, js):
    box = {}
    view.page().runJavaScript(js, 0, lambda v: box.update(v=v))
    wait_for(qapp, lambda: True if "v" in box else None, 5000, 20)
    return box.get("v")


def test_orientation_convention(qapp, test_pano):
    """yaw=0 → środek obrazu; +yaw → w prawo. Ćwiartki: R | G | B | Y."""
    view = ViewerWidget()
    view.resize(400, 300)
    view.show()
    view.show_panorama(test_pano)
    wait_for(qapp, lambda: True if (s := js_state(qapp, view)) and s["status"] == "loaded" else None)
    expect = {-135: "R", -45: "G", 45: "B", 135: "Y"}
    for yaw, ch in expect.items():
        px = json.loads(js_eval(qapp, view, f"window.ylsViewer.setView({yaw}, 15, 60); JSON.stringify(window.ylsViewer.centerPixel())"))
        got = "RGBY"[[(200, 60, 60), (60, 160, 60), (60, 90, 200), (200, 180, 50)].index(
            min([(200, 60, 60), (60, 160, 60), (60, 90, 200), (200, 180, 50)], key=lambda c: sum((a - b) ** 2 for a, b in zip(c, px)))
        )]
        assert got == ch, (yaw, px)
