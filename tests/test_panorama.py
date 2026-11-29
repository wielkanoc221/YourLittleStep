from PIL import Image

from yourlittlestep import panorama


def test_inspect_ok(test_pano):
    info = panorama.inspect(test_pano)
    assert (info.width, info.height) == (2048, 1024)
    assert info.warnings == []


def test_inspect_bad_ratio(tmp_path):
    p = tmp_path / "x.jpg"
    Image.new("RGB", (1000, 1000)).save(p)
    assert panorama.inspect(p).warnings


def test_preview_downscale_and_cache(test_pano, tmp_path):
    out = panorama.make_preview(test_pano, tmp_path, max_w=1024)
    with Image.open(out) as im:
        assert im.size == (1024, 512)
    assert panorama.make_preview(test_pano, tmp_path, max_w=1024) == out
