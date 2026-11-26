"""Procedural textures (no third-party art). Deterministic for a given seed."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROAD_TEX_LENGTH_M = 12.0  # one V repeat of the asphalt texture


def _noise(h, w, seed, scales=(1, 4, 16), weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    for s, wt in zip(scales, weights):
        small = rng.random((max(1, h // s), max(1, w // s))).astype(np.float32)
        im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        acc += wt * (np.asarray(im, np.float32) / 255.0)
    return acc  # ~[0,1]


def _rgb(base, noise, amp) -> Image.Image:
    arr = np.asarray(base, np.float32)[None, None, :] + (noise[..., None] - 0.5) * amp
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def asphalt(center_line: bool = True) -> Image.Image:
    w, h = 512, 1024
    img = _rgb((68, 68, 70), _noise(h, w, 1, (1, 2, 8, 64), (0.4, 0.3, 0.2, 0.1)), 46)
    d = ImageDraw.Draw(img)
    white = (225, 225, 220)
    # solid edge lines (~0.15 m on a 7 m road)
    for u0 in (0.035, 0.945):
        d.rectangle([int(u0 * w), 0, int((u0 + 0.02) * w), h], fill=white)
    if center_line:
        # 4.5 m dash, 7.5 m gap along a 12 m repeat
        d.rectangle([int(0.49 * w), 0, int(0.51 * w), int(h * 4.5 / ROAD_TEX_LENGTH_M)], fill=white)
    return img.filter(ImageFilter.GaussianBlur(0.6))


def shoulder() -> Image.Image:
    return _rgb((112, 104, 92), _noise(256, 256, 2, (1, 3, 12), (0.5, 0.3, 0.2)), 70)


def grass() -> Image.Image:
    n = _noise(512, 512, 3, (1, 4, 32, 128), (0.35, 0.25, 0.25, 0.15))
    g = np.stack([60 + n * 40, 92 + n * 50, 40 + n * 25], -1)
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")


def facade(seed: int = 4) -> Image.Image:
    """256 px = 4 m wide, 256 px = 3 m tall (one storey, one window bay)."""
    rng = np.random.default_rng(seed)
    base = rng.choice([(196, 186, 170), (170, 160, 150), (205, 200, 190), (150, 120, 100)])
    img = _rgb(tuple(int(c) for c in base), _noise(256, 256, seed, (1, 4), (0.6, 0.4)), 30)
    d = ImageDraw.Draw(img)
    d.rectangle([70, 60, 186, 200], fill=(52, 62, 74))
    d.rectangle([70, 60, 186, 200], outline=(235, 235, 230), width=6)
    d.line([128, 60, 128, 200], fill=(235, 235, 230), width=4)
    return img


def roof() -> Image.Image:
    return _rgb((92, 88, 86), _noise(256, 256, 5, (1, 4, 16), (0.5, 0.3, 0.2)), 40)


def guardrail() -> Image.Image:
    w, h = 256, 128
    img = _rgb((170, 174, 178), _noise(h, w, 6, (1, 8), (0.7, 0.3)), 28)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 18, w, 26], fill=(205, 208, 212))
    d.rectangle([0, 52, w, 60], fill=(130, 134, 138))
    d.rectangle([0, 100, w, h], fill=(110, 110, 112))  # post/base band
    return img


def tree_sprite(seed: int = 7) -> Image.Image:
    """RGBA billboard: trunk + leafy crown, alpha-tested."""
    w, h = 256, 512
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(26):  # crown blobs
        cx = w / 2 + rng.normal(0, 30)
        cy = h * 0.42 + rng.normal(0, 70)
        r = rng.uniform(34, 70)
        a = np.maximum(a, 1 - ((xx - cx) ** 2 + (yy - cy) ** 2) / r**2)
    n = _noise(h, w, seed, (1, 3, 9), (0.4, 0.35, 0.25))
    crown = (a + (n - 0.5) * 0.9) > 0.25
    trunk = (np.abs(xx - w / 2) < 9) & (yy > h * 0.55)
    col = np.zeros((h, w, 4), np.uint8)
    shade = np.clip(0.55 + 0.6 * n - 0.25 * (yy / h), 0.2, 1.2)
    col[..., 0] = np.clip(78 * shade, 0, 255)
    col[..., 1] = np.clip(122 * shade, 0, 255)
    col[..., 2] = np.clip(56 * shade, 0, 255)
    col[trunk & ~crown, :3] = (78, 58, 40)
    col[..., 3] = np.where(crown | trunk, 255, 0)
    # transparent texels get foliage colour so mipmaps don't bleed dark halos
    col[col[..., 3] == 0, :3] = (66, 104, 48)
    return Image.fromarray(col, "RGBA")
