"""Adnotacje: model w projekcie (punkty, pomiary, nazwy pokoi) + narzędzia viewera (wskazanie, pomiar)."""
import math

from yourlittlestep.project import SCHEMA_VERSION, Project, migrate


def test_points_measures_roundtrip_and_remove(tmp_path):
    p = Project()
    pt = p.add_point([1, 2, 1.1], "Nowe okna", "2024, PCV", scene="s1")
    m = p.add_measure([0, 0, 0], [3, 4, 0])
    assert m["length_m"] == 5.0
    p.save(tmp_path / "a.ylsproj")
    q = Project.load(tmp_path / "a.ylsproj")
    assert q.annotations["points"][0]["title"] == "Nowe okna" and q.annotations["measures"][0]["length_m"] == 5.0
    assert q.remove_annotation(pt["id"]) and not q.annotations["points"]
    assert not q.remove_annotation("brak")


def test_migration_v6_to_v7():
    d = migrate({"schema_version": 6, "name": "x", "equipment": {"name": "p", "camera_height_m": 1.3, "nadir_cap_deg": 12}, "scenes": []})
    assert d["schema_version"] == SCHEMA_VERSION and d["annotations"] == {"rooms": {}, "points": [], "measures": []}


def test_room_names_survive_reprocessing():
    p = Project()
    p.layout = {"rooms": [{"id": "r1", "name": "Pomieszczenie 1", "scenes": ["a", "b", "c"]},
                          {"id": "r2", "name": "Pomieszczenie 2", "scenes": ["d", "e"]}]}
    p.set_room_name("r1", "Salon")
    p.set_room_name("r2", "Sypialnia")
    assert p.room_name("r1") == "Salon"
    # nowy rzut: inne id i kolejność, częściowo inne zdjęcia
    new = {"rooms": [{"id": "r1", "name": "Pomieszczenie 1", "scenes": ["d", "e", "f"]},
                     {"id": "r2", "name": "Pomieszczenie 2", "scenes": ["a", "b"]}]}
    p.apply_reconstruction({"poses": {}, "signature": "s", "created_at": "t", "stats": {}, "warnings": [], "missing": [],
                            "points_file": "", "layout": new})
    assert p.room_name("r1") == "Sypialnia" and p.room_name("r2") == "Salon"


def _room_tour(eye=((1, 0, 0), (0, 1, 0), (0, 0, 1))):
    sq = [[0, 0], [4, 0], [4, 3], [0, 3]]
    walls = [[*sq[i], *sq[(i + 1) % 4], 2.6] for i in range(4)]
    sc = {"heading_deg": 0.0, "position": [2, 1, 1.3], "rotation": [list(r) for r in eye], "ceiling": 2.6, "links": []}
    return {"start": "A", "walls": walls, "scenes": {"A": sc}, "annotations": {"points": [], "measures": []}}


def test_viewer_pick_hits_real_wall_and_measure_flow(qapp, tmp_path):
    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    view = ViewerWidget()
    view.resize(640, 400)
    view.show()
    view.set_tour(_room_tour())
    view.set_scene_url("A", make_test_pano(tmp_path / "a.jpg"))
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded", timeout_s=60)
    js(view, "window.ylsViewer.setView(0, 0, 90)")
    # środek ekranu: kamera w (2,1) patrzy na +Y → ściana y = 3, na wysokości oczu
    p = js(view, "window.ylsViewer.pickAt(320, 200)")
    assert p and abs(p[1] - 3.0) < 0.05 and abs(p[0] - 2.0) < 0.05 and abs(p[2] - 1.3) < 0.05, p
    # pomiar: dwa kliknięcia narzędziem → zdarzenie z punktami A, B
    got = []
    view.measured.connect(got.append)
    view.set_tool("measure")
    pump_until(lambda: False, 0.3)
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    w = view.focusProxy() or view
    for x in (220, 420):
        QTest.mouseClick(w, Qt.LeftButton, pos=QPoint(x, 200))
        pump_until(lambda: False, 0.4)
    assert pump_until(lambda: got, 5), "brak zdarzenia pomiaru"
    a, b = got[0]["a"], got[0]["b"]
    assert abs(a[1] - 3) < 0.06 and abs(b[1] - 3) < 0.06  # oba na ścianie
    assert 0.8 < math.dist(a, b) < 3.5
    # adnotacje w viewerze: punkt + pomiar → etykiety
    view.set_annotations({"points": [{"id": "x", "pos": [2, 2.9, 1.5], "title": "Okno"}],
                          "measures": [{"id": "m", "a": a, "b": b, "length_m": math.dist(a, b)}]})
    pump_until(lambda: False, 0.5)
    n = js(view, "document.querySelectorAll('.yls-mlabel, .yls-ptlabel').length")
    assert n == 2, n
