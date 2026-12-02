"""Wczytanie i walidacja panoram equirect, miniatury i podglądy (z cache)."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 300_000_000  # X5 72 MP mieści się z zapasem
PREVIEW_MAX_W = 8192  # limit tekstury WebGL na większości GPU
THUMB_W = 384


@dataclass
class PanoInfo:
    path: Path
    width: int
    height: int
    warnings: list[str]


def inspect(path: Path) -> PanoInfo:
    with Image.open(path) as im:
        w, h = im.size
    warn = []
    if abs(w / h - 2.0) > 0.01:
        warn.append(f"Proporcje {w}×{h} ≠ 2:1 — to nie jest panorama equirect?")
    return PanoInfo(Path(path), w, h, warn)


def _key(path: Path, *extra) -> str:
    st = Path(path).stat()
    raw = f"{Path(path).resolve()}|{st.st_mtime_ns}|{st.st_size}|" + "|".join(map(str, extra))
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _load_scaled(path: Path, max_w: int) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (max_w, max_w // 2))  # JPEG: dekodowanie w 1/2, 1/4, 1/8 → szybko
    im = ImageOps.exif_transpose(im).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, max_w // 2), Image.Resampling.LANCZOS)
    return im


def make_preview(path: Path, cache_dir: Path, max_w: int = PREVIEW_MAX_W, ops=None, retouch: dict | None = None) -> Path:
    """JPEG ≤ max_w: retusz projektu (statyw, twarze) + stos operacji sceny. Cache po pliku + parametrach."""
    from yourlittlestep import ops as ops_mod
    from yourlittlestep import retouch as retouch_mod

    ops = ops or []
    ops_sig = json.dumps([asdict(o) for o in ops], sort_keys=True)
    rt_sig = json.dumps(retouch, sort_keys=True) if retouch else ""
    out = Path(cache_dir) / f"{_key(path, max_w, ops_sig, rt_sig)}.jpg"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    im = retouch_mod.apply(_load_scaled(path, max_w), Path(path), Path(cache_dir) / "retouch", retouch)
    im = ops_mod.render(im, ops)
    tmp = out.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=92)
    tmp.replace(out)
    return out


def make_thumbnail(path: Path, cache_dir: Path, w: int = THUMB_W) -> Path:
    out = Path(cache_dir) / f"t_{_key(path, w)}.jpg"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        _load_scaled(path, w).save(tmp, "JPEG", quality=85)
        tmp.replace(out)
    return out
