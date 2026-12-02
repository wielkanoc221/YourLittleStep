"""Wersjonowanie: jedno źródło numeru, spójność z viewerem, build info, zapis w projekcie."""
import json
import re
from pathlib import Path

from yourlittlestep import __version__
from yourlittlestep.build_info import full_version, info

ROOT = Path(__file__).resolve().parents[1]


def test_semver_and_single_source():
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
    assert 'dynamic = ["version"]' in (ROOT / "pyproject.toml").read_text()
    assert json.loads((ROOT / "viewer/package.json").read_text())["version"] == __version__


def test_changelog_has_current_version():
    assert f"## {__version__} " in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_build_info_dev_fallback():
    i = info()
    assert i["version"] == __version__ and (i["build"] == "dev" or i["build"].isdigit())
    assert full_version().startswith(__version__)


def test_viewer_bundle_reports_same_version():
    js = next((ROOT / "src/yourlittlestep/viewer_dist/assets").glob("index-*.js")).read_text(encoding="utf-8")
    assert f'"{__version__}"' in js


def test_project_records_app_version(tmp_path):
    from yourlittlestep.project import Project

    p = Project()
    p.save(tmp_path / "x.ylsproj")
    assert json.loads((tmp_path / "x.ylsproj").read_text(encoding="utf-8"))["app_version"].startswith(__version__)
    assert Project.load(tmp_path / "x.ylsproj").app_version.startswith(__version__)
