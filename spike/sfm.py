"""SfM panoram: python spike/sfm.py <images_dir> <out_dir> <spherical|perspective> [exhaustive|sequential]"""
import logging
import sys
import time
from pathlib import Path

from pycolmap.panorama import Mapper, Matcher, PanoramaReconstructionOptions, PanoRenderType, reconstruct

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
img, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
matcher = Matcher(sys.argv[4]) if len(sys.argv) > 4 else Matcher.EXHAUSTIVE
rt = PanoRenderType.SPHERICAL if mode == "spherical" else PanoRenderType.PERSPECTIVE_OVERLAPPING
out.mkdir(parents=True, exist_ok=True)
t = time.time()
recs = reconstruct(img, out, PanoramaReconstructionOptions(
    matcher=matcher, mapper=Mapper.INCREMENTAL, render_type=rt, use_gpu=False, show_progress=False))
print(f"CZAS {time.time()-t:.0f}s, modeli: {len(recs)}")
for i, r in recs.items():
    print(f"MODEL {i}: obrazów {r.num_reg_images()}, punktów {r.num_points3D()}, błąd reproj {r.compute_mean_reprojection_error():.2f}px")
