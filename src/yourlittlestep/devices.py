"""Urządzenia obliczeniowe: wykrywanie karty NVIDIA i sesje ONNX na GPU (DirectML) z powrotem do CPU.

Tryb „gpu” przyspiesza dziś sieci neuronowe (obrys pokoi, głębia mebli, retusz). COLMAP (SfM) liczy na CPU
— wersja z CUDA to osobny krok (gęste 3D)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache

CURRENT = {"device": "cpu"}  # ustawiane przez pipeline / aplikację
USED: dict[str, str] = {}  # model → faktycznie użyty dostawca (diagnostyka)


@lru_cache(maxsize=1)
def detect_nvidia() -> dict:
    """{"available", "name", "driver", "memory_mb", "reason"} — z nvidia-smi (instalowany ze sterownikiem NVIDIA)."""
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        cand = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = cand if os.path.exists(cand) else None
    if not exe:
        return {"available": False, "reason": "Nie wykryto karty NVIDIA (brak sterownika / nvidia-smi)."}
    try:
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}  # bez okna konsoli
        out = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, **kw).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return {"available": False, "reason": f"nvidia-smi nie odpowiada: {e}"}
    if not out:
        return {"available": False, "reason": "Sterownik NVIDIA nie zgłasza żadnej karty."}
    name, driver, mem = [x.strip() for x in out.splitlines()[0].split(",")[:3]]
    return {"available": True, "name": name, "driver": driver, "memory_mb": int(float(mem)), "reason": ""}


def gpu_runtime_available() -> bool:
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:  # noqa: BLE001
        return False


def session(path, name: str | None = None, device: str | None = None):
    """InferenceSession na wybranym urządzeniu; przy błędzie GPU — po cichu CPU (zapis w USED)."""
    import onnxruntime as ort

    device = device or CURRENT["device"]
    name = name or os.path.basename(str(path))
    if device == "gpu" and gpu_runtime_available():
        so = ort.SessionOptions()
        so.enable_mem_pattern = False  # wymagane przez DirectML
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            s = ort.InferenceSession(str(path), so, providers=[
                ("DmlExecutionProvider", {"performance_preference": "high_performance", "device_filter": "gpu"}),
                "CPUExecutionProvider"])
            USED[name] = s.get_providers()[0]
            return _Safe(s, path, name)
        except Exception as e:  # noqa: BLE001
            USED[name] = f"CPUExecutionProvider (GPU niedostępne: {str(e)[:120]})"
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    USED.setdefault(name, "CPUExecutionProvider")
    return s


def describe(device: str) -> str:
    if device == "gpu":
        n = detect_nvidia()
        return f"GPU — {n.get('name', 'NVIDIA')}" if n["available"] else "GPU (niedostępne → CPU)"
    return "CPU"


class _Safe:
    """Sesja GPU, która przy pierwszym błędzie wykonania przełącza się na CPU (np. brak pamięci karty)."""

    def __init__(self, s, path, name):
        self._s, self._path, self._name = s, path, name

    def run(self, *a, **k):
        try:
            return self._s.run(*a, **k)
        except Exception as e:  # noqa: BLE001
            import onnxruntime as ort

            USED[self._name] = f"CPUExecutionProvider (błąd GPU: {str(e)[:120]})"
            self._s = ort.InferenceSession(str(self._path), providers=["CPUExecutionProvider"])
            return self._s.run(*a, **k)

    def __getattr__(self, k):
        return getattr(self._s, k)
