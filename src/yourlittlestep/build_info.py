"""Informacje o buildzie: numer wersji + build z CI + commit. W CI powstaje build_info.json obok tego pliku;
lokalnie (bez pliku) build = „dev”, a commit odczytywany z gita, jeśli dostępny."""
from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

from yourlittlestep import __version__

_FILE = Path(__file__).with_name("build_info.json")


@lru_cache(maxsize=1)
def info() -> dict:
    d = {"version": __version__, "build": "dev", "commit": "", "date": ""}
    try:
        d.update(json.loads(_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        try:
            d["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                         capture_output=True, text=True, timeout=3).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    d["version"] = __version__  # plik z CI nie może nadpisać numeru wersji
    return d


def full_version() -> str:
    """Np. „0.8.0 (build 142, a1b2c3d)” albo „0.8.0 (dev, a1b2c3d)”."""
    i = info()
    b = f"build {i['build']}" if i["build"] != "dev" else "dev"
    return f"{i['version']} ({b}{', ' + i['commit'] if i['commit'] else ''})"
