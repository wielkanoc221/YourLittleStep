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
    tour = {"start": "A", "scenes": {
        "A": {"name": "A", "heading_deg": 0.0, "links": [{"to": "B", "yaw": 30.0, "pitch": -25.0, "distance": 1.5, "vec": [0.75, 1.3, -0.7]}]},
        "B": {"name": "B", "heading_deg": 90.0, "links": []}}}
    view.set_tour(tour)
    view.set_scene_url("A", a)
    view.set_scene_url("B", b)
    view.show_scene("A")
    assert pump_until(lambda: (js(view, "window.ylsViewer.state") or {}).get("status") == "loaded")
    assert events == ["A"]
    js(view, "window.ylsViewer.setView(30, -20, 75)")
    hs = js(view, "window.ylsViewer.hotspots()")
    assert len(hs) == 1 and hs[0]["to"] == "B" and hs[0]["visible"], hs
    js(view, "window.ylsViewer.setView(0, 0, 75)")
    js(view, "(window.ylsViewer.goToLink('B'), 1)")
    assert pump_until(lambda: events == ["A", "B"], 10)
    pump_until(lambda: False, 0.5)  # domknięcie animacji FOV
    v = js(view, "window.ylsViewer.getView()")
    assert v["scene"] == "B"
    # kierunek świata zachowany: yaw_B = yaw_A(po obrocie 85% do 30°) + head_A − head_B
    assert abs(v["yaw"] - (0.85 * 30 + 0 - 90)) < 1.0, v
    assert abs(v["fov"] - 75) < 0.5
