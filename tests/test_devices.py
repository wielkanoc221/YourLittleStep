"""Wybór urządzenia: wykrywanie NVIDIA, wyszarzenie opcji GPU, powrót do CPU w sesjach ONNX."""
from yourlittlestep import devices
from yourlittlestep.ui_panels import DeviceDialog


def test_gpu_option_disabled_without_nvidia(qapp):
    d = DeviceDialog({"available": False, "reason": "Nie wykryto karty NVIDIA."}, gpu_runtime=False, last="gpu")
    assert not d.gpu.isEnabled() and d.cpu.isChecked()
    assert d.device() == "cpu"


def test_gpu_option_enabled_and_remembered(qapp):
    nv = {"available": True, "name": "NVIDIA GeForce RTX 4070", "driver": "560", "memory_mb": 12282}
    d = DeviceDialog(nv, gpu_runtime=True, last="gpu")
    assert d.gpu.isEnabled() and d.gpu.isChecked() and "RTX 4070" in d.gpu.text()
    assert d.device() == "gpu"
    d2 = DeviceDialog(nv, gpu_runtime=True, last="cpu")
    assert d2.cpu.isChecked() and d2.device() == "cpu"


def test_gpu_needs_runtime(qapp):
    d = DeviceDialog({"available": True, "name": "RTX"}, gpu_runtime=False)
    assert not d.gpu.isEnabled()


def test_session_falls_back_to_cpu(tmp_path):
    import numpy as np
    from yourlittlestep.retouch import LAMA

    if not LAMA.exists():  # dowolny model z repo/cache
        import pytest
        pytest.skip("brak modeli")
    devices.USED.clear()
    s = devices.session(LAMA, "lama", device="gpu")  # w CI/Linux brak DirectML → CPU
    assert s.get_providers()[-1] == "CPUExecutionProvider"
    assert "lama" in devices.USED
    assert np is not None


def test_detect_nvidia_shape():
    r = devices.detect_nvidia()
    assert "available" in r and (r["available"] or r["reason"])


def test_dense_info_shown(qapp):
    from PySide6.QtWidgets import QLabel

    nv = {"available": True, "name": "RTX"}
    d = DeviceDialog(nv, gpu_runtime=False, dense=(True, ""))
    assert d.gpu.isEnabled()  # sama CUDA wystarczy
    assert any("Gęste 3D" in w.text() for w in d.findChildren(QLabel))


def test_dense_rejects_old_gpu(monkeypatch, tmp_path):
    from yourlittlestep import dense

    exe = tmp_path / "colmap.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("YLS_COLMAP_CUDA", str(exe))
    monkeypatch.setattr(devices, "detect_nvidia", lambda: {"available": True, "name": "GT 430", "compute_cap": 2.1, "memory_mb": 1024})
    ok, why = dense.available()
    assert not ok and "za stara" in why
    monkeypatch.setattr(devices, "detect_nvidia", lambda: {"available": True, "name": "Quadro M1200", "compute_cap": 5.0, "memory_mb": 4096})
    assert dense.available() == (True, "")


def test_colmap_error_messages():
    from yourlittlestep import dense

    line = "E20261202 21:58:35.590923  1904 patch_match_cuda.cu:1200] CUDA error: no kernel image is available for execution on the device"
    assert dense._strip_glog(line).startswith("CUDA error")
    assert "architektura" in dense.explain(dense._strip_glog(line), 1)
    assert "pamięci" in dense.explain("CUDA error: out of memory", 1)
    assert dense._ERR.search(line) and not dense._ERR.search("I20261202 21:58:35.59 1904 patch_match_options.cc:65] filter: 1")


def test_dense_tiers():
    from yourlittlestep import dense

    assert dense.auto_tier({"memory_mb": 4096, "compute_cap": 5.0}) == "fast"  # Quadro M1200
    assert dense.auto_tier({"memory_mb": 8192, "compute_cap": 8.6}) == "standard"  # RTX 3070
    assert dense.auto_tier({"memory_mb": 24564, "compute_cap": 8.9}) == "high"  # RTX 4090
    assert dense.tier_cost("fast", 100) < 0.2 * dense.tier_cost("standard", 100)
    # szacunek: 24 zdjęcia, 4 pokoje; szybka ≥ 8× krótsza niż standard bez ograniczenia widoków
    full = dense.tier_cost("standard", 24 * len(dense.VIEWS))
    assert dense.estimate_minutes("fast", 24, 4, 60.0) * 8 <= full


def test_quality_combo(qapp):
    nv = {"available": True, "name": "Quadro M1200", "memory_mb": 4096, "compute_cap": 5.0}
    d = DeviceDialog(nv, gpu_runtime=True, dense=(True, ""), auto_tier="fast", last_quality="high",
                     estimates={"fast": 55, "standard": 400, "high": 900})
    assert d.dense_quality() == "high" and "Szybka — ok. 55 min" in d.quality.itemText(0)
    assert "6 h 40 min" in d.quality.itemText(2)
    d.cpu.setChecked(True)
    assert not d.quality.isEnabled()
