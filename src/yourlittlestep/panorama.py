"""Wczytanie i walidacja panoram equirect + podgląd do viewera."""
import hashlib
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 300_000_000  # X5 72 MP mieści się z zapasem
PREVIEW_MAX_W = 8192  # limit tekstury WebGL na większości GPU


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


def make_preview(path: Path, cache_dir: Path, max_w: int = PREVIEW_MAX_W) -> Path:
    """Zwraca JPEG ≤ max_w szerokości (cache po hashu ścieżki+mtime+rozmiaru)."""
    path = Path(path)
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{max_w}".encode()).hexdigest()[:16]
    out = Path(cache_dir) / f"{key}.jpg"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, max_w // 2), Image.Resampling.LANCZOS)
        im.save(out, "JPEG", quality=92)
    return out
