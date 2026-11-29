from PIL import Image

from yourlittlestep import ops
from yourlittlestep.project import OpEntry


def test_registry_has_exposure():
    assert "exposure" in ops.REGISTRY
    assert ops.REGISTRY["exposure"].defaults() == {"ev": 0.0}


def test_exposure_brightens_and_neutral_is_identity():
    im = Image.new("RGB", (4, 4), (100, 100, 100))
    assert ops.render(im, [OpEntry("exposure", {"ev": 0.0})]).getpixel((0, 0)) == (100, 100, 100)
    assert ops.render(im, [OpEntry("exposure", {"ev": 1.0})]).getpixel((0, 0))[0] > 130
    assert ops.render(im, [OpEntry("exposure", {"ev": 1.0}, enabled=False)]).getpixel((0, 0)) == (100, 100, 100)


def test_unknown_op_is_skipped():
    im = Image.new("RGB", (2, 2), (10, 20, 30))
    assert ops.render(im, [OpEntry("plugin_not_installed")]).getpixel((0, 0)) == (10, 20, 30)


def test_preview_cache_depends_on_ops(test_pano, tmp_path):
    from yourlittlestep.panorama import make_preview

    a = make_preview(test_pano, tmp_path, 512)
    b = make_preview(test_pano, tmp_path, 512, [OpEntry("exposure", {"ev": 1.0})])
    assert a != b and a.exists() and b.exists()
    assert make_preview(test_pano, tmp_path, 512, [OpEntry("exposure", {"ev": 1.0})]) == b
