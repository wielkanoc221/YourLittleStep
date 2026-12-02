"""Pobiera oficjalny COLMAP 4.0.4 dla Windows z CUDA 12.9 (BSD) → src/yourlittlestep/colmap_cuda/bin.

Wersja 4.0.4, nie nowsza: od 4.1 build Windows używa CUDA 13, która nie obsługuje kart Maxwell/Pascal/Volta
(np. Quadro M1200, GTX 9xx/10xx). 4.0.4 ma kernele sm_50–sm_120 (sprawdzone w nagłówkach fatbin).

Tylko colmap.exe + potrzebne DLL (bez testów, .pdb i 350 MB providera CUDA dla ONNX). cudart64_12.dll jest
w paczce — u użytkownika wymagany jest jedynie sterownik NVIDIA. Uruchamiane w CI (cache) i lokalnie.
"""
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/colmap/colmap/releases/download/4.0.4/colmap-x64-windows-cuda.zip"
SHA256 = "f4496c3dd9ffccfb4bfda225401b738b545068302ab6487f5539b5b28861b143"
SKIP = ("onnxruntime_providers_cuda.dll", "onnxruntime_providers_tensorrt.dll", "gtest", "gmock", "Qt6Test.dll")
OUT = Path(__file__).resolve().parents[1] / "src" / "yourlittlestep" / "colmap_cuda"


def main() -> int:
    if (OUT / "bin" / "colmap.exe").exists() and (OUT / "SHA256").read_text().strip() == SHA256:
        print("colmap_cuda: już jest")
        return 0
    tmp = OUT.parent / "colmap_cuda.zip.part"
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != SHA256:
        tmp.unlink()
        raise SystemExit(f"SHA-256 się nie zgadza: {h}")
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "bin").mkdir(parents=True)
    with zipfile.ZipFile(tmp) as z:
        for n in z.namelist():
            name = n.rsplit("/", 1)[-1]
            if not n.startswith("bin/") or not name or any(s in name for s in SKIP):
                continue
            if name == "colmap.exe" or name.lower().endswith(".dll"):
                with z.open(n) as src, open(OUT / "bin" / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    tmp.unlink()
    (OUT / "SHA256").write_text(SHA256)
    (OUT / "ŹRÓDŁO.txt").write_text(f"COLMAP 4.0.4 (BSD-3-Clause), {URL}\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*")) / 1e6
    print(f"colmap_cuda: {len(list((OUT / 'bin').iterdir()))} plików, {size:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
