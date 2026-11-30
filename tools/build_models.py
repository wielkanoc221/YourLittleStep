"""Buduje modele ML aplikacji (powtarzalnie, z weryfikacją sum kontrolnych).

HorizonNet (ResNet34, wagi ZInD) → src/yourlittlestep/models/horizonnet_zind.onnx

Uruchomienie (PyTorch tylko do eksportu, nie trafia do aplikacji):
  uv run --no-project --index https://download.pytorch.org/whl/cpu \\
     --with torch==2.10.0 --with torchvision==0.25.0 --with onnx==1.20.1 --with onnxruntime==1.23.2 --with numpy \\
     python -I tools/build_models.py

Licencje: kod HorizonNet — MIT (tools/horizonnet/LICENSE). Wagi trenowane na ZInD (Zillow Indoor Dataset);
obowiązują warunki zbioru danych — patrz docs/PLAN.md (Licencje).
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "yourlittlestep" / "models" / "horizonnet_zind.onnx"
CACHE = ROOT / "tools" / ".cache"
HF_REV = "4eda3f5b7feea790c41b80db0e5557a8d30807cf"
WEIGHTS_URL = f"https://huggingface.co/sunset1995/HorizonNet/resolve/{HF_REV}/resnet50_rnn__zind.pth"
WEIGHTS_SHA256 = "b9607cea9c8fa447592bf8e6de511d9359dbd942ebc3996809f81f31b5282c8b"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / "resnet50_rnn__zind.pth"
    if not dst.exists() or sha256(dst) != WEIGHTS_SHA256:
        print("Pobieranie wag…", WEIGHTS_URL, flush=True)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(WEIGHTS_URL, tmp)
        got = sha256(tmp)
        if got != WEIGHTS_SHA256:
            tmp.unlink()
            sys.exit(f"Zła suma kontrolna wag: {got}")
        tmp.replace(dst)
    return dst


def export(weights: Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    import torchvision.models as tvm

    for name in ("resnet18", "resnet34", "resnet50"):  # bez pobierania wag ImageNet
        orig = getattr(tvm, name)
        setattr(tvm, name, lambda pretrained=False, _o=orig, **kw: _o(weights=None))
    sys.path.insert(0, str(ROOT / "tools" / "horizonnet"))
    import model as hm

    d = torch.load(weights, map_location="cpu", weights_only=True)  # tylko tensory, bez kodu z pliku
    net = hm.HorizonNet(**d["kwargs"])
    missing, unexpected = net.load_state_dict(d["state_dict"], strict=True), None
    net.eval()
    x = torch.rand(1, 3, 512, 1024)
    with torch.no_grad():
        bon, cor = net(x)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp.onnx")
    torch.onnx.export(net, x, tmp, input_names=["image"], output_names=["bon", "cor"], opset_version=17, dynamo=False)
    s = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    b2, c2 = s.run(None, {"image": x.numpy()})
    err = max(float(np.abs(b2 - bon.numpy()).max()), float(np.abs(c2 - cor.numpy()).max()))
    if err > 1e-3:
        sys.exit(f"ONNX różni się od PyTorch: {err}")
    tmp.replace(OUT)
    print(f"OK {OUT} ({OUT.stat().st_size / 1e6:.0f} MB), max różnica {err:.1e}")


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):  # konsola Windows (cp1252) a polskie znaki
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    if OUT.exists() and "--force" not in sys.argv:
        print("Model już istnieje:", OUT)
    else:
        export(fetch())
