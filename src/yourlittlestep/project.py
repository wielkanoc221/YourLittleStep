"""Model projektu + zapis/odczyt JSON z wersjonowaniem schematu."""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image

SCHEMA_VERSION = 6
PROJECT_SUFFIX = ".ylsproj"
IMAGE_SUFFIXES = {".jpg", ".jpeg"}


@dataclass
class EquipmentProfile:
    name: str = "Insta360 X5 + kij"
    camera_height_m: float = 1.60  # środek obiektywu nad podłogą
    nadir_cap_deg: float = 12.0  # czapa maski statywu (od nadiru)


@dataclass
class OpEntry:
    op: str
    params: dict = field(default_factory=dict)
    enabled: bool = True


@dataclass
class Scene:
    id: str
    file: str  # względnie do katalogu projektu, gdy się da
    name: str
    width: int = 0
    height: int = 0
    captured_at: str | None = None  # ISO 8601
    floor: int = 0
    ops: list[OpEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Poza w układzie świata (geometry.py): {"position": [x,y,z] m, "rotation": 3×3 world_from_pano}
    pose: dict | None = None


@dataclass
class Project:
    name: str = "Nowy projekt"
    equipment: EquipmentProfile = field(default_factory=EquipmentProfile)
    scenes: list[Scene] = field(default_factory=list)
    # Wynik SfM: signature, created_at, stats, warnings, missing, points_file
    reconstruction: dict | None = None
    # Spacer: {"start", "duplicates": {dup: rep}, "scenes": {id: {"heading_deg", "links": [...]}}, "edges"}
    tour: dict | None = None
    # Rzut: {"rooms": [{id, polygon, area_m2, ceiling_m, scenes}], "openings", "walls", "manhattan_deg"}
    layout: dict | None = None
    # Meble 3D: {"rooms": {rid: {mesh, area_m2, tex_cams}}, "depth": {scene: plik}, "depth_size"}
    furniture: dict | None = None
    app_version: str | None = None  # wersja aplikacji, która ostatnio zapisała projekt
    # Retusz całego projektu: {"nadir": "inpaint"|"logo"|"none", "nadir_cap_deg", "faces": bool, "logo": ścieżka}
    retouch: dict = field(default_factory=lambda: {"nadir": "inpaint", "nadir_cap_deg": 14.0, "faces": True, "logo": None})
    schema_version: int = SCHEMA_VERSION
    path: Path | None = field(default=None, repr=False, compare=False)

    # --- ścieżki ---
    @property
    def base_dir(self) -> Path | None:
        return self.path.parent if self.path else None

    def abs_file(self, scene: Scene) -> Path:
        p = Path(scene.file)
        return p if p.is_absolute() or not self.base_dir else (self.base_dir / p).resolve()

    def _rel(self, p: Path) -> str:
        p = Path(p).resolve()
        if self.base_dir:
            try:
                return Path(os.path.relpath(p, self.base_dir)).as_posix()
            except ValueError:  # inny dysk na Windows
                pass
        return p.as_posix()

    def scene(self, scene_id: str) -> Scene:
        return next(s for s in self.scenes if s.id == scene_id)

    # --- import ---
    def add_images(self, files: list[Path]) -> list[Scene]:
        known = {self.abs_file(s) for s in self.scenes}
        new = []
        for f in files:
            f = Path(f).resolve()
            if f in known or f.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            new.append(scene_from_image(f, self._rel(f)))
        self.scenes.extend(new)
        self.scenes.sort(key=lambda s: (s.captured_at or "9999", s.name))
        return new

    # --- rekonstrukcja ---
    def sfm_inputs(self) -> list[tuple[str, str]]:
        return [(s.id, str(self.abs_file(s))) for s in self.scenes if self.abs_file(s).exists()]

    def apply_reconstruction(self, result: dict) -> None:
        poses = result["poses"]
        for s in self.scenes:
            s.pose = poses.get(s.id)
        self.reconstruction = {k: result[k] for k in ("signature", "created_at", "stats", "warnings", "missing", "points_file")}
        self.tour = result.get("tour")
        self.layout = result.get("layout")
        self.furniture = result.get("furniture")

    def viewer_tour(self) -> dict:
        """Dane spaceru dla viewera: wszystkie sceny (nazwa), linki tylko dla scen w grafie."""
        t = self.tour or {}
        scenes = {}
        for s in self.scenes:
            ts = (t.get("scenes") or {}).get(s.id, {})
            sc = {"name": s.name, "heading_deg": ts.get("heading_deg", 0.0), "links": ts.get("links", []),
                  "hidden": bool(s.pose is None or self.duplicate_of(s.id))}
            if s.pose:
                sc["position"] = s.pose["position"]
                sc["rotation"] = s.pose["rotation"]
                if s.pose.get("radius"):
                    sc["radius"] = s.pose["radius"]
                if s.pose.get("ceiling"):
                    sc["ceiling"] = s.pose["ceiling"]
            scenes[s.id] = sc
        start = t.get("start") or (self.scenes[0].id if self.scenes else None)
        out = {"start": start, "scenes": scenes}
        if self.layout and self.layout.get("walls"):
            out["walls"] = self.layout["walls"]
            out["wall_rooms"] = self.layout.get("wall_rooms", [])
            out["lintels"] = self.layout.get("lintels", [])
            hidden = {s.id for s in self.scenes if self.duplicate_of(s.id)}
            fr = (self.furniture or {}).get("rooms", {})
            out["rooms"] = [{"id": r["id"], "name": r.get("name") or r["id"], "polygon": r["polygon"],
                             "ceiling": r["ceiling_m"], "area": r["area_m2"],
                             "scenes": [x for x in r["scenes"] if x not in hidden],
                             **({"tex_cams": fr[r["id"]]["tex_cams"]} if r["id"] in fr else {})}
                            for r in self.layout["rooms"]]
        return out

    def room_of(self, scene_id: str) -> dict | None:
        if not self.layout:
            return None
        rid = self.layout.get("room_of", {}).get(scene_id)
        return next((r for r in self.layout["rooms"] if r["id"] == rid), None)

    def duplicate_of(self, scene_id: str) -> str | None:
        return ((self.tour or {}).get("duplicates") or {}).get(scene_id)

    def clear_reconstruction(self) -> None:
        self.furniture = None
        self.layout = None
        self.tour = None
        self.reconstruction = None
        for s in self.scenes:
            s.pose = None

    # --- zapis/odczyt ---
    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("path")
        return d

    def save(self, path: Path | None = None) -> None:
        if path is not None:
            old_abs = {s.id: self.abs_file(s) for s in self.scenes}
            self.path = Path(path).resolve()
            for s in self.scenes:  # przelicz ścieżki względne do nowej lokalizacji
                s.file = self._rel(old_abs[s.id])
        assert self.path, "brak ścieżki projektu"
        from yourlittlestep.build_info import full_version

        self.app_version = full_version()
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # zapis atomowy

    @classmethod
    def load(cls, path: Path) -> "Project":
        d = migrate(json.loads(Path(path).read_text(encoding="utf-8")))
        p = cls(
            name=d["name"],
            equipment=EquipmentProfile(**d["equipment"]),
            scenes=[
                Scene(**{**s, "ops": [OpEntry(**o) for o in s.get("ops", [])]}) for s in d["scenes"]
            ],
            reconstruction=d.get("reconstruction"),
            tour=d.get("tour"),
            layout=d.get("layout"),
            furniture=d.get("furniture"),
            app_version=d.get("app_version"),
            retouch=d.get("retouch") or {"nadir": "inpaint", "nadir_cap_deg": 14.0, "faces": True, "logo": None},
            schema_version=d["schema_version"],
        )
        p.path = Path(path).resolve()
        return p


# --- migracje: MIGRATIONS[n] podnosi dict z wersji n do n+1 ---
def _v0_to_v1(d: dict) -> dict:
    d.setdefault("equipment", asdict(EquipmentProfile()))
    for s in d.get("scenes", []):
        s.setdefault("floor", 0)
        s.setdefault("ops", [])
        s.setdefault("warnings", [])
    return d


def _v1_to_v2(d: dict) -> dict:
    d.setdefault("reconstruction", None)
    for s in d.get("scenes", []):
        s.setdefault("pose", None)
    return d


def _v2_to_v3(d: dict) -> dict:
    d.setdefault("tour", None)
    return d


def _v3_to_v4(d: dict) -> dict:
    d.setdefault("layout", None)
    return d


def _v4_to_v5(d: dict) -> dict:
    d.setdefault("furniture", None)
    return d


def _v5_to_v6(d: dict) -> dict:
    d.setdefault("retouch", {"nadir": "inpaint", "nadir_cap_deg": 14.0, "faces": True, "logo": None})
    return d


MIGRATIONS = {0: _v0_to_v1, 1: _v1_to_v2, 2: _v2_to_v3, 3: _v3_to_v4, 4: _v4_to_v5, 5: _v5_to_v6}


def migrate(d: dict) -> dict:
    v = d.get("schema_version", 0)
    if v > SCHEMA_VERSION:
        raise ValueError(f"Projekt z nowszej wersji aplikacji (schemat {v} > {SCHEMA_VERSION})")
    while v < SCHEMA_VERSION:
        d = MIGRATIONS[v](d)
        v += 1
        d["schema_version"] = v
    return d


# --- metadane ---
def read_capture_time(im: Image.Image) -> str | None:
    exif = im.getexif()
    raw = exif.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)
    if not raw:
        return None
    try:
        return datetime.strptime(str(raw).strip("\x00"), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None


_X5_NAME = re.compile(r"^(?:IMG|VID)_\d{8}_\d{6}_\d{2}_(\d+)$")


def default_scene_name(path: Path) -> str:
    """IMG_20261128_141152_00_024 → '024'; inne nazwy bez zmian."""
    m = _X5_NAME.match(path.stem)
    return m.group(1) if m else path.stem


def scene_from_image(path: Path, rel: str) -> Scene:
    with Image.open(path) as im:  # tylko nagłówek, bez dekodowania
        w, h = im.size
        t = read_capture_time(im)
    warn = []
    if abs(w / h - 2.0) > 0.01:
        warn.append(f"Proporcje {w}×{h} ≠ 2:1")
    if t is None:
        warn.append("Brak daty wykonania w EXIF")
    return Scene(id=uuid.uuid4().hex[:12], file=rel, name=default_scene_name(path), width=w, height=h, captured_at=t, warnings=warn)
