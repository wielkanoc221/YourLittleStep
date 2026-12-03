"""Gęste 3D bez CUDA: przestrzeń robocza COLMAP + analityczne mapy głębi (zamiast patch match) → fuzja → siatka mebli."""
import numpy as np
import pytest

from yourlittlestep import dense as D

ROOM = {"id": "r1", "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]], "ceiling_m": 2.6, "scenes": ["a", "b", "c", "d"]}
BOX = (np.array([1.5, 1.2, 0.0]), np.array([2.3, 1.8, 0.75]))  # szafka 0.8 × 0.6 × 0.75 m
N = 160
LAYOUT = {"rooms": [ROOM], "walls": [[0, 0, 4, 0], [4, 0, 4, 3], [4, 3, 0, 3], [0, 3, 0, 0]], "openings": []}


def cast(C, dirs):
    """Odległość parametryczna t (punkt = C + t·dir) i normalna świata dla pokoju z pudełkiem."""
    t = np.full(len(dirs), np.inf)
    nrm = np.zeros((len(dirs), 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        for ax, val, n in [(0, 0, (1, 0, 0)), (0, 4, (-1, 0, 0)), (1, 0, (0, 1, 0)), (1, 3, (0, -1, 0)),
                           (2, 0, (0, 0, 1)), (2, 2.6, (0, 0, -1))]:
            s = (val - C[ax]) / dirs[:, ax]
            ok = (s > 1e-6) & (s < t)
            t[ok], nrm[ok] = s[ok], n
        lo, hi = BOX
        t0 = (lo - C) / dirs
        t1 = (hi - C) / dirs
        tn = np.minimum(t0, t1).max(1)
        tf = np.maximum(t0, t1).min(1)
        hit = (tn <= tf) & (tn > 0) & (tn < t)
        ax = np.argmax(np.minimum(t0, t1), 1)
        t[hit] = tn[hit]
        nn = np.zeros((len(dirs), 3))
        nn[np.arange(len(dirs)), ax] = -np.sign(dirs[np.arange(len(dirs)), ax])
        nrm[hit] = nn[hit]
    return t, nrm


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    work = tmp_path_factory.mktemp("dense")
    pos = {"a": (0.8, 0.6), "b": (3.2, 0.6), "c": (3.2, 2.4), "d": (0.8, 2.4)}
    poses = {k: {"position": [x, y, 1.3], "rotation": np.eye(3).tolist()} for k, (x, y) in pos.items()}
    rng = np.random.default_rng(0)
    pano = (rng.random((256, 512, 3)) * 255).astype(np.uint8)
    views = D.view_cams(poses, list(poses))
    src = D.pick_sources(views, {k: "r1" for k in poses}, {})
    ws = work / "dense"
    D.write_workspace(ws, views, src, {k: pano for k in poses}, nadir_cap_deg=14, n=N, layout=LAYOUT)
    g = np.arange(N) + 0.5 - N / 2
    u, v = np.meshgrid(g / (N / 2), g / (N / 2))
    c = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)  # kamera, z = 1 → t = głębia COLMAP
    for vw in views:
        dirs = c @ vw["R"]  # R^T c
        t, nw = cast(vw["C"], dirs)
        nc = nw @ vw["R"].T
        D.write_map(ws / "stereo" / "depth_maps" / f"{vw['name']}.geometric.bin", t.reshape(N, N))
        D.write_map(ws / "stereo" / "normal_maps" / f"{vw['name']}.geometric.bin", nc.reshape(N, N, 3))
    return work, poses, views, src


def test_views_match_face_dirs():
    from yourlittlestep.furniture import face_dirs

    for k, (yaw, pitch) in enumerate(D.VIEWS):
        d = face_dirs(yaw, pitch, 8)
        R = D.view_rotation(yaw, pitch)
        g = np.arange(8) + 0.5 - 4
        u, v = np.meshgrid(g / 4, g / 4)
        c = np.stack([u, v, np.ones_like(u)], -1) @ R.T
        c /= np.linalg.norm(c, axis=-1, keepdims=True)
        assert np.allclose(c, d, atol=1e-6), k


def test_map_roundtrip(tmp_path):
    a = np.random.default_rng(1).random((7, 5, 3)).astype(np.float32)
    D.write_map(tmp_path / "m.bin", a)
    assert np.array_equal(D.read_map(tmp_path / "m.bin"), a)


def test_workspace_readable_by_colmap(scene):
    import pycolmap

    work, poses, views, src = scene
    rec = pycolmap.Reconstruction(str(work / "dense" / "sparse"))
    assert rec.num_images() == len(views) == 32
    im = next(i for i in rec.images.values() if i.name == "a_0.jpg")
    # środek widoku „na wprost” sceny a: punkt 1 m przed kamerą → piksel środka
    X = np.array(poses["a"]["position"]) + np.array([0, 1.0, 0])
    p = rec.cameras[im.camera_id].img_from_cam(im.cam_from_world() * X)
    assert np.allclose(p, [N / 2, N / 2], atol=1e-3)
    assert all(src[v["name"]] for v in views)
    assert rec.num_points3D() > 300
    assert all(n.split("_")[0] != v["name"].split("_")[0] for v in views for n in src[v["name"]])


def test_fusion_and_room_mesh(scene):
    work, poses, views, src = scene
    xyz, nrm = D.fuse(work / "dense")
    assert len(xyz) > 5000
    # punkty leżą na powierzchniach sceny
    lo, hi = BOX
    inbox = np.all((xyz > lo - 0.03) & (xyz < hi + 0.03), 1)
    on_room = (np.minimum.reduce([abs(xyz[:, 0]), abs(xyz[:, 0] - 4), abs(xyz[:, 1]), abs(xyz[:, 1] - 3),
                                  abs(xyz[:, 2]), abs(xyz[:, 2] - 2.6)]) < 0.03)
    assert (inbox | on_room).mean() > 0.98
    F = D.assemble(work, xyz, nrm, poses, LAYOUT, None)
    r = F["rooms"]["r1"]
    assert r["mode"] == "dense" and F["mode"] == "dense"
    V = np.frombuffer(open(r["mesh"], "rb").read()[8:8 + 12 * int(np.frombuffer(open(r["mesh"], "rb").read(4), "<i4")[0])], "<f4").reshape(-1, 3)
    assert np.all(V.min(0) > lo - [0.08, 0.08, 0.0]) and np.all(V.max(0) < hi + [0.08, 0.08, 0.08])
    assert 0.3 < r["area_m2"] < 0.7 and 0.65 < r["max_h"] < 0.85
    assert set(F["depth"]) and all(open(p, "rb").read() for p in F["depth"].values())


def test_refs_subset_and_sources(scene):
    work, poses, views, src = scene
    refs = D.pick_refs({"rooms": [ROOM]}, poses, list(poses), 2)
    assert len(refs) == 2
    s2 = D.pick_sources(views, {k: "r1" for k in poses}, {}, 3, refs)
    assert set(n.rsplit("_", 1)[0] for n in s2) == refs  # tylko widoki referencyjne
    assert all(len(x) <= 3 for x in s2.values())
    # przebieg geometryczny czyta mapy źródeł → źródła tylko spośród widoków z własnymi mapami
    assert all(n.rsplit("_", 1)[0] in refs for x in s2.values() for n in x)
    assert all(s2.get(n) for x in s2.values() for n in x)  # każde źródło ma własną mapę (jest w patch-match.cfg)
    assert D.explain("", 3221225477).startswith("COLMAP przerwał")
    s3 = D.pick_sources(views, {k: "r1" for k in poses}, {}, 3, refs, src_any=True)
    assert any(n.rsplit("_", 1)[0] not in refs for x in s3.values() for n in x)  # tylko fotometrycznie


def test_sources_without_own_sources_are_pruned():
    """Widok bez źródeł nie trafia do patch-match.cfg → nie może być źródłem innego (awaria 0xC0000005)."""
    poses = {"a": (0, 0), "b": (1.4, 0), "c": (9, 0)}  # c za daleko od wszystkich
    poses = {k: {"position": [x, y, 1.3], "rotation": np.eye(3).tolist()} for k, (x, y) in poses.items()}
    views = D.view_cams(poses, list(poses))
    s = D.pick_sources(views, {}, {}, 4)
    assert not any(s[f"c_{k}.jpg"] for k in range(8)) and all(s.get(n) for x in s.values() for n in x)


def test_resolution_test_flow(tmp_path, monkeypatch):
    """Test rozdzielczości: wybór pokoju/widoków, dwa przebiegi, pokrycie mebli (patch match zastąpiony analitycznym)."""
    from PIL import Image

    rng = np.random.default_rng(2)
    paths, poses = {}, {}
    for k, (x, y) in {"a": (0.8, 0.6), "b": (3.2, 0.6), "c": (3.2, 2.4), "d": (0.8, 2.4)}.items():
        p = tmp_path / f"{k}.jpg"
        Image.fromarray((rng.random((128, 256, 3)) * 255).astype(np.uint8)).save(p)
        paths[k], poses[k] = str(p), {"position": [x, y, 1.3], "rotation": np.eye(3).tolist()}
    monkeypatch.setattr(D, "colmap_exe", lambda: tmp_path / "colmap.exe")

    def fake_pm(exe, ws, n_views, report=None, log=None, tier="standard", size=None, geom=True):
        assert not geom  # źródła bez własnych map → tylko przebieg fotometryczny (inaczej COLMAP 0xC0000005)
        rec = (ws / "stereo" / "patch-match.cfg").read_text().split("\n")[0::2][:-1] or []
        n = size
        g = np.arange(n) + 0.5 - n / 2
        u, v = np.meshgrid(g / (n / 2), g / (n / 2))
        c = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
        vs = {x["name"]: x for x in D.view_cams(poses, list(poses))}
        for name in rec:
            vw = vs[name]
            t, _ = cast(vw["C"], c @ vw["R"])
            t[rng.random(len(t)) > (0.1 if n == 64 else 0.3)] = 0  # wyższa rozdzielczość → większe pokrycie
            D.write_map(ws / "stereo" / "depth_maps" / f"{name}.photometric.bin", t.reshape(n, n))
            if report:
                report(1.0, "ok")

    monkeypatch.setattr(D, "patch_match", fake_pm)
    out = D.resolution_test(tmp_path / "w", poses, LAYOUT, {}, paths, 14, sizes=(64, 128))
    assert out["room"] == "r1" and len(out["views"]) == 4 and all(v.endswith(("_4.jpg", "_5.jpg", "_6.jpg", "_7.jpg")) for v in out["views"])
    a, b = out["sizes"]["64"], out["sizes"]["128"]
    assert 0 < a["furniture"] < b["furniture"] and b["all"] > 2 * a["all"]
    assert (tmp_path / "w" / "dense_test.json").exists()
