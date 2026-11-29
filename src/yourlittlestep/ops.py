"""Niedestrukcyjny stos operacji: render = oryginał + kolejne operacje."""
from __future__ import annotations

from typing import Callable, ClassVar

from PIL import Image

from yourlittlestep.project import OpEntry

REGISTRY: dict[str, type["Operation"]] = {}


def register(cls: type["Operation"]) -> type["Operation"]:
    REGISTRY[cls.id] = cls
    return cls


class Operation:
    id: ClassVar[str]
    label: ClassVar[str]
    # {"param": {"type": "float", "label": str, "min":, "max":, "step":, "default":}}
    params_schema: ClassVar[dict] = {}

    @classmethod
    def defaults(cls) -> dict:
        return {k: v["default"] for k, v in cls.params_schema.items()}

    def apply(self, img: Image.Image, params: dict) -> Image.Image:
        raise NotImplementedError


def _srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lin_to_srgb(c: float) -> float:
    c = min(max(c, 0.0), 1.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


@register
class Exposure(Operation):
    id = "exposure"
    label = "Ekspozycja"
    params_schema = {"ev": {"type": "float", "label": "EV", "min": -3.0, "max": 3.0, "step": 0.1, "default": 0.0}}

    def apply(self, img, params):
        k = 2.0 ** float(params.get("ev", 0.0))
        lut = [round(255 * _lin_to_srgb(_srgb_to_lin(i / 255) * k)) for i in range(256)]
        return img.point(lut * len(img.getbands()))


def render(img: Image.Image, ops: list[OpEntry], progress: Callable[[float], None] | None = None) -> Image.Image:
    active = [o for o in ops if o.enabled]
    for i, o in enumerate(active):
        cls = REGISTRY.get(o.op)
        if cls is None:  # operacja z wtyczki, której brak → pomijamy, nie psujemy projektu
            continue
        img = cls().apply(img, {**cls.defaults(), **o.params})
        if progress:
            progress((i + 1) / len(active))
    return img
