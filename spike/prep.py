"""Zmniejsza panoramy do SfM: testdata/raw → testdata/sfm/<w>/images."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
W = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
SRC = Path("testdata/raw")
DST = Path(f"testdata/sfm/{W}/images")


def one(f: Path):
    out = DST / f.name
    if not out.exists():
        im = Image.open(f)
        im.draft("RGB", (W, W // 2))
        im.convert("RGB").resize((W, W // 2), Image.Resampling.LANCZOS).save(out, quality=95)
    return out.name


if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        print(len(list(ex.map(one, sorted(SRC.glob("*.jpg"))))), "→", DST)
