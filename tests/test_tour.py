"""Spacer: budowa grafu (czysta logika) + viewer (przejście hotspotem, ciągłość kierunku)."""
import json
import math

import numpy as np

from yourlittlestep.tour import build_tour


def R(psi):
    p = math.radians(psi)
    return np.column_stack([[math.cos(p), -math.sin(p), 0], [math.sin(p), math.cos(p), 0], [0, 0, 1.0]]).tolist()


def pose(x, y, psi=0.0):
    return {"position": [x, y, 1.3], "rotation": R(psi)}


def test_duplicates_merged_and_sharpest_kept():
    poses = {"a": pose(0, 0), "b": pose(0.02, 0), "c": pose(1.2, 0)}
    pairs = {("a", "b"): 5000, ("a", "c"): 300, ("b", "c"): 310}
    t = build_tour(poses, pairs, {"a": 10.0, "b": 20.0}, ["a", "b", "c"])
    assert t["duplicates"] == {"a": "b"} and set(t["scenes"]) == {"b", "c"}
    assert [l["to"] for l in t["scenes"]["b"]["links"]] == ["c"]


def test_angular_pruning_keeps_nearest_in_sector():
    # a → b (1 m) i a → c (2 m) w tym samym kierunku: zostaje tylko b; c osiągalne przez b
    poses = {"a": pose(0, 0), "b": pose(0, 1.0), "c": pose(0.05, 2.0), "d": pose(1.5, 0)}
    pairs = {("a", "b"): 300, ("a", "c"): 200, ("b", "c"): 300, ("a", "d"): 100}
    t = build_tour(poses, pairs, order=list("abcd"))
    assert sorted(l["to"] for l in t["scenes"]["a"]["links"]) == ["b", "d"]
    assert t["components"] == 1


def test_bridge_connects_components_and_hotspot_geometry():
    poses = {"a": pose(0, 0, 90), "b": pose(4.5, 0)}  # za daleko na zwykły link → most
    t = build_tour(poses, {("a", "b"): 40}, order=["a", "b"])
    assert t["components"] == 1 and t["bridges"] == [["a", "b"]]
    la = t["scenes"]["a"]["links"][0]
    # a patrzy na +X (psi=90), b leży na +X → hotspot na wprost, w dół do podłogi
    assert abs(la["yaw"]) < 1e-6 and la["pitch"] < -10
    assert np.allclose(la["vec"], [0, 4.5, -1.3], atol=1e-3)
    assert t["scenes"]["a"]["heading_deg"] == 90.0


# ---------- viewer ----------

def test_viewer_hotspot_transition_keeps_world_direction(qapp, tmp_path):
    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    a = make_test_pano(tmp_path / "a.jpg")
    b = make_test_pano(tmp_path / "b.jpg")
    view = ViewerWidget()
    view.resize(800, 500)
    view.show()
    events = []
    view.scene_changed.connect(events.append)
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    tour = {"start": "A", "scenes": {
        "A": {"name": "A", "heading_deg": 0.0, "position": [0, 0, 1.3], "rotation": eye, "radius": 2.5,
              "links": [{"to": "B", "distance": 1.5}]},
        "B": {"name": "B", "heading_deg": 90.0, "position": [0.75, 1.3, 1.3], "rotation": R(90), "radius": 2.5, "links": []}}}
    view.set_tour(tour)
    view.set_scene_url("A", a)
    view.set_scene_url("B", b)
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded", timeout_s=60)
    assert events == ["A"]
    js(view, "window.ylsViewer.setView(30, -35, 75)")
    hs = js(view, "window.ylsViewer.hotspots()")
    assert len(hs) == 1 and hs[0]["to"] == "B" and hs[0]["visible"], hs
    js(view, "window.ylsViewer.setView(0, 0, 75)")
    js(view, "(window.ylsViewer.goToLink('B'), 1)")
    assert pump_until(lambda: events == ["A", "B"], 10)
    # w trakcie ruchu kamera była między A i B (prawdziwy ruch, nie tylko przenikanie) — zapis z każdej klatki;
    # liczba klatek zależy od maszyny (programowy WebGL w CI: ~4 kl./s), więc sprawdzamy istotę, nie gęstość
    log = js(view, "window.ylsViewer.motionLog()")
    assert any(0.0 < t < 1.0 for t in log), log
    assert all(a <= b for a, b in zip(log, log[1:])) and log[-1] > 0.99, log
    v = js(view, "window.ylsViewer.getView()")
    assert v["scene"] == "B"
    # orientacja w świecie bez zmian: patrzyliśmy na azymut 0° (head_A=0, yaw=0) → w ramce B: 0° − 90°
    assert abs(v["yaw"] - (0 - 90)) < 0.5, v
    assert abs(v["pitch"]) < 0.5 and abs(v["fov"] - 75) < 0.5


def test_hotspots_all_visible_scenes_blocked_by_walls(qapp, tmp_path):
    """Ze ścianami: hotspoty do wszystkich widocznych scen (nie tylko linków); ściana zasłania, duplikat ukryty."""
    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    a = make_test_pano(tmp_path / "a.jpg")
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    sc = lambda x, y, **k: {"heading_deg": 0.0, "position": [x, y, 1.3], "rotation": eye, "ceiling": 2.6, "links": [], **k}  # noqa: E731
    tour = {"start": "A", "walls": [[-3, 2.0, 3, 2.0, 2.6]],  # ściana y=2 między A a C
            "scenes": {"A": sc(0, 0, links=[{"to": "B", "distance": 1.5}]), "B": sc(1.5, 0), "C": sc(0, 3.5),
                       "D": sc(-2.0, 0.5), "E": sc(0.05, 0.02, hidden=True)}}
    view = ViewerWidget()
    view.resize(600, 400)
    view.show()
    view.set_tour(tour)
    view.set_scene_url("A", a)
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded", timeout_s=60)
    hs = js(view, "window.ylsViewer.hotspots()")
    assert sorted(h["to"] for h in hs) == ["B", "D"], hs  # C za ścianą, E ukryty (duplikat)


def test_dollhouse_mode_roundtrip(qapp, tmp_path):
    """Rzut → tryb dollhouse (lot) → powrót do wskazanej sceny; zdarzenia need_dh i scene."""
    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    a = make_test_pano(tmp_path / "a.jpg")
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    sc = lambda x, y: {"heading_deg": 0.0, "position": [x, y, 1.3], "rotation": eye, "ceiling": 2.6, "links": []}  # noqa: E731
    sq = [[0, 0], [4, 0], [4, 3], [0, 3]]
    walls = [[*sq[i], *sq[(i + 1) % 4], 2.6] for i in range(4)]
    tour = {"start": "A", "walls": walls, "wall_rooms": ["r1"] * 4, "lintels": [],
            "rooms": [{"id": "r1", "name": "Salon", "polygon": sq, "ceiling": 2.6, "area": 12.0, "scenes": ["A", "B"]}],
            "scenes": {"A": sc(1, 1), "B": sc(3, 2)}}
    view = ViewerWidget()
    view.resize(640, 400)
    view.show()
    need, scenes, modes = [], [], []
    view.dh_needed.connect(lambda sid: (need.append(sid), view.set_scene_dh_url(sid, a)))
    view.scene_changed.connect(scenes.append)
    view.mode_changed.connect(modes.append)
    view.set_tour(tour)
    view.set_scene_url("A", a)
    view.set_scene_url("B", a)
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded", timeout_s=60)
    view.set_mode("dollhouse")
    assert pump_until(lambda: modes == ["dollhouse"], 10), modes
    assert sorted(need) == ["A", "B"]
    js(view, "(window.ylsViewer.setMode('pano', 'B'), 1)")
    assert pump_until(lambda: modes == ["dollhouse", "pano"], 10), modes
    assert scenes[-1] == "B" and js(view, "window.ylsViewer.getView()")["mode"] == "pano"


def test_walk_to_nearest_visible_point(qapp, tmp_path):
    """Klik w dowolne miejsce → najbliższy widoczny punkt (nie za ścianą, nie bliżej własnych stóp)."""
    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    a = make_test_pano(tmp_path / "a.jpg")
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    sc = lambda x, y: {"heading_deg": 0.0, "position": [x, y, 1.3], "rotation": eye, "ceiling": 2.6, "links": []}  # noqa: E731
    tour = {"start": "A", "walls": [[-3, 2.0, 3, 2.0, 2.6]],
            "scenes": {"A": sc(0, 0), "B": sc(1.5, 0), "C": sc(1.4, 2.6), "D": sc(-2.0, 0.5)}}
    view = ViewerWidget()
    view.resize(600, 400)
    view.show()
    events = []
    view.scene_changed.connect(events.append)
    view.set_tour(tour)
    for k in "ABCD":
        view.set_scene_url(k, a)
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded", timeout_s=60)
    assert js(view, "(window.ylsViewer.walkTo(0.1, -0.1), 1)") == 1
    pump_until(lambda: False, 0.5)
    assert events == ["A"]  # najbliżej własnych stóp → zostajemy
    js(view, "(window.ylsViewer.walkTo(1.3, 2.4), 1)")  # C jest najbliżej, ale za ścianą → B
    assert pump_until(lambda: events == ["A", "B"], 10), events


def test_furniture_files_load_through_yls_scheme(qapp, tmp_path):
    """Regresja: fetch() plików binarnych przez yls:// (flaga FetchApiAllowed) — inaczej meble nie docierają do viewera."""
    import struct

    import numpy as np

    from conftest import js, make_test_pano, pump_until
    from yourlittlestep.viewer_widget import ViewerWidget

    a = make_test_pano(tmp_path / "a.jpg")
    mesh = tmp_path / "mesh_r1.bin"
    v = np.array([[1, 1, 0.5], [2, 1, 0.5], [2, 2, 0.5]], "<f4")
    mesh.write_bytes(struct.pack("<ii", 3, 3) + v.tobytes() + np.array([0, 1, 2], "<u4").tobytes())
    dep = tmp_path / "depth_A.bin"
    dep.write_bytes(np.full((4, 8), 2.0, "<f2").tobytes())
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    sq = [[0, 0], [4, 0], [4, 3], [0, 3]]
    tour = {"start": "A", "walls": [[*sq[i], *sq[(i + 1) % 4], 2.6] for i in range(4)], "wall_rooms": ["r1"] * 4,
            "lintels": [], "rooms": [{"id": "r1", "polygon": sq, "ceiling": 2.6, "scenes": ["A"], "tex_cams": ["A"]}],
            "scenes": {"A": {"heading_deg": 0, "position": [1, 1, 1.3], "rotation": eye, "links": []}}}
    view = ViewerWidget()
    view.resize(400, 300)
    view.show()
    view.set_tour(tour)
    view.set_furniture({"rooms": {"r1": {"mesh": str(mesh)}}, "depth": {"A": str(dep)}, "depth_size": [8, 4]})
    view.set_scene_url("A", a)
    view.show_scene("A")
    st = pump_until(lambda: (lambda s: s if s and (s["meshes"] or s["errors"]) and s["depth"] + len(s["errors"]) >= 1 else None)(
        js(view, "window.ylsViewer.furnitureStatus()")), 15)
    assert st and st["meshes"] == 1 and st["depth"] == 1 and not st["errors"], st
