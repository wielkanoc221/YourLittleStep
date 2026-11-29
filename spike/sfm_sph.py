"""SfM sferyczny z własnymi parametrami + maska nadiru.
python spike/sfm_sph.py <images_dir> <out_dir> [--max-size N] [--feat N] [--peak F] [--nadir DEG] [--guided]"""
import argparse
import time
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("images", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--max-size", type=int, default=3200)
ap.add_argument("--feat", type=int, default=8192)
ap.add_argument("--peak", type=float, default=0.0066)
ap.add_argument("--nadir", type=float, default=0.0, help="maska czapy nadiru [°]")
ap.add_argument("--guided", action="store_true")
ap.add_argument("--mapper", default="incremental", choices=["incremental", "global"])
ap.add_argument("--reuse", action="store_true", help="użyj istniejącej bazy cech/dopasowań")
a = ap.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
db = a.out / "database.db"
if not a.reuse:
    db.unlink(missing_ok=True)
mask_dir = None
if a.nadir > 0:
    mask_dir = a.out / "masks"
    mask_dir.mkdir(exist_ok=True)
    for f in sorted(a.images.glob("*.jpg")):
        w, h = Image.open(f).size
        m = np.full((h, w), 255, np.uint8)
        m[int(h * (1 - a.nadir / 180)):, :] = 0  # czapa nadiru: dolne nadir/180 wysokości
        Image.fromarray(m).save(mask_dir / (f.name + ".png"))

t = time.time()
ex = pycolmap.FeatureExtractionOptions(use_gpu=False, max_image_size=a.max_size)
ex.sift.max_num_features = a.feat
ex.sift.peak_threshold = a.peak
reader = pycolmap.ImageReaderOptions(camera_model="EQUIRECTANGULAR")
if mask_dir:
    reader.mask_path = str(mask_dir)
if not a.reuse:
    pycolmap.extract_features(db, a.images, reader_options=reader, camera_mode=pycolmap.CameraMode.SINGLE, extraction_options=ex)
t1 = time.time()
if not a.reuse:
    mo = pycolmap.FeatureMatchingOptions(use_gpu=False, guided_matching=a.guided)
    pycolmap.match_exhaustive(db, matching_options=mo)
t2 = time.time()
rec_dir = a.out / ("sparse" if a.mapper == "incremental" else "sparse_global")
rec_dir.mkdir(exist_ok=True)
if a.mapper == "incremental":
    recs = pycolmap.incremental_mapping(db, a.images, rec_dir, pycolmap.IncrementalPipelineOptions(random_seed=0))
else:
    recs = pycolmap.global_mapping(db, a.images, rec_dir, pycolmap.GlobalPipelineOptions(random_seed=0))
t3 = time.time()
print(f"CZAS cechy {t1-t:.0f}s, dopasowanie {t2-t1:.0f}s, mapowanie {t3-t2:.0f}s, razem {t3-t:.0f}s")
total = len(list(a.images.glob("*.jpg")))
for i, r in recs.items():
    names = {im.name for im in r.images.values()}
    miss = sorted(f.name[-7:-4] for f in a.images.glob("*.jpg") if f.name not in names)
    print(f"MODEL {i}: {r.num_reg_images()}/{total} obrazów, punktów {r.num_points3D()}, błąd {r.compute_mean_reprojection_error():.2f}px, brak: {miss}")
