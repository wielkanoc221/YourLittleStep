import json

import pytest

from yourlittlestep.project import SCHEMA_VERSION, OpEntry, Project, migrate


def test_import_sorted_by_capture_time_and_dedup(pano_folder):
    p = Project()
    new = p.add_images(sorted(pano_folder.iterdir()))
    assert [s.name for s in p.scenes] == ["c", "b", "a", "square"]  # bez daty → na końcu
    assert len(new) == 4
    assert p.add_images([pano_folder / "a.jpg"]) == []  # duplikat
    sq = next(s for s in p.scenes if s.name == "square")
    assert any("2:1" in w for w in sq.warnings)
    assert p.scenes[0].captured_at == "2026-11-28T14:10:00"


def test_roundtrip_relative_paths(pano_folder, tmp_path):
    p = Project(name="Test")
    p.add_images(sorted(pano_folder.glob("*.jpg")))
    p.scenes[0].ops.append(OpEntry("exposure", {"ev": 0.5}))
    p.scenes[0].floor = 1
    p.equipment.camera_height_m = 1.42
    path = tmp_path / "proj" / "t.ylsproj"
    path.parent.mkdir()
    p.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["scenes"][0]["file"].startswith("../shots/")
    q = Project.load(path)
    assert q.to_dict() == p.to_dict()
    assert q.abs_file(q.scenes[0]) == (pano_folder / "c.jpg").resolve()


def test_project_moved_together_with_photos(pano_folder, tmp_path):
    p = Project()
    p.add_images([pano_folder / "a.jpg"])
    p.save(pano_folder / "p.ylsproj")
    assert p.scenes[0].file == "a.jpg"


def test_migration_from_v0():
    d = migrate({"name": "old", "scenes": [{"id": "1", "file": "x.jpg", "name": "x"}]})
    assert d["schema_version"] == SCHEMA_VERSION
    assert d["scenes"][0]["ops"] == [] and d["equipment"]["camera_height_m"] == 1.6


def test_newer_schema_rejected():
    with pytest.raises(ValueError):
        migrate({"schema_version": SCHEMA_VERSION + 1})


def test_default_scene_name_x5():
    from pathlib import Path

    from yourlittlestep.project import default_scene_name

    assert default_scene_name(Path("IMG_20261128_141152_00_024.jpg")) == "024"
    assert default_scene_name(Path("salon.jpg")) == "salon"


def test_migration_v1_to_v2_and_reconstruction(pano_folder, tmp_path):
    d = migrate({"schema_version": 1, "name": "x", "equipment": {"name": "p", "camera_height_m": 1.3, "nadir_cap_deg": 12},
                 "scenes": [{"id": "1", "file": "a.jpg", "name": "a", "ops": [], "warnings": []}]})
    assert d["schema_version"] == SCHEMA_VERSION and d["scenes"][0]["pose"] is None and d["reconstruction"] is None
    p = Project()
    p.add_images(sorted(pano_folder.glob("*.jpg")))
    sid = p.scenes[0].id
    pose = {"position": [0.0, 0.0, 1.29], "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    p.apply_reconstruction({"signature": "s", "created_at": "t", "stats": {}, "warnings": [], "missing": [p.scenes[1].id],
                            "points_file": "", "poses": {sid: pose}})
    assert p.scenes[0].pose == pose and p.scenes[1].pose is None
    p.save(tmp_path / "r.ylsproj")
    q = Project.load(tmp_path / "r.ylsproj")
    assert q.scenes[0].pose == pose and q.reconstruction["missing"] == [p.scenes[1].id]


def test_cli_survives_cp1252_console(monkeypatch, tmp_path):
    """Regresja: polskie znaki w postępie nie mogą wywalić CLI na konsoli Windows."""
    import io
    import sys

    from yourlittlestep import sfm

    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    sfm._utf8_console()
    print("Wykrywanie cech · zdjęć ±", flush=True)
    assert "Wykrywanie".encode() in raw.getvalue()


def test_sfm_signature_independent_of_scene_ids(pano_folder):
    from yourlittlestep.sfm import SfmParams, signature

    files = sorted(str(f) for f in pano_folder.glob("*.jpg"))
    a = signature([(f"id{i}", f) for i, f in enumerate(files)], SfmParams())
    b = signature([(f"other{i}", f) for i, f in enumerate(reversed(files))], SfmParams())
    assert a == b
    assert a != signature([(f"id{i}", f) for i, f in enumerate(files)], SfmParams(nadir_cap_deg=20))
