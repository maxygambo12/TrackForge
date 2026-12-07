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


def asphalt(center_line: bool = True, lanes: int = 2, oneway: bool = False, yellow_centre: bool = False) -> Image.Image:
    """Road surface across the full carriageway width (u 0..1), repeating every
    ROAD_TEX_LENGTH_M along it: solid edge lines, and a divider between every lane: dashed,
    except the centre of a two-way road with 4+ lanes (solid). center_line=False: plain.
    yellow_centre: the line between opposing traffic is yellow (the Americas, Korea, Norway,
    Finland, ...): dashed on two-lane roads, a double solid line on wider ones."""
    w, h = 512, 1024
    img = _rgb((68, 68, 70), _noise(h, w, 1, (1, 2, 8, 64), (0.4, 0.3, 0.2, 0.1)), 46)
    d = ImageDraw.Draw(img)
    white = (225, 225, 220)
    yellow = (226, 178, 40)
    # solid edge lines (~0.15 m on a 7 m road)
    for u0 in (0.035, 0.945):
        d.rectangle([int(u0 * w), 0, int((u0 + 0.02) * w), h], fill=white)
    if center_line and lanes > 1:
        lo, hi = 0.055, 0.945  # between the edge lines
        dash = int(h * 4.5 / ROAD_TEX_LENGTH_M)  # 4.5 m dash, 7.5 m gap along a 12 m repeat
        for k in range(1, lanes):
            u = lo + (hi - lo) * k / lanes
            centre = not oneway and 2 * k == lanes  # between the two directions
            solid = centre and lanes >= 4
            if centre and yellow_centre:
                if solid:  # double yellow
                    for du in (-0.014, 0.014):
                        d.rectangle([int((u + du - 0.006) * w), 0, int((u + du + 0.006) * w), h], fill=yellow)
                else:
                    d.rectangle([int((u - 0.01) * w), 0, int((u + 0.01) * w), dash], fill=yellow)
                continue
            d.rectangle([int((u - 0.01) * w), 0, int((u + 0.01) * w), h if solid else dash], fill=white)
    return img.filter(ImageFilter.GaussianBlur(0.6))


def shoulder() -> Image.Image:
    return _rgb((112, 104, 92), _noise(256, 256, 2, (1, 3, 12), (0.5, 0.3, 0.2)), 70)


def grass() -> Image.Image:
    n = _noise(512, 512, 3, (1, 4, 32, 128), (0.35, 0.25, 0.25, 0.15))
    g = np.stack([60 + n * 40, 92 + n * 50, 40 + n * 25], -1)
    return Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")


# Facade styles: (wall colour, window colour, frame colour, window box in px on a 256x256 tile,
# tile size in metres (width, storey height)). One tile = one window bay of one storey.
FACADES = {
    "house":      ((214, 200, 178), (58, 66, 78), (240, 238, 232), (78, 70, 178, 190), (4.0, 2.9)),
    "apartments": ((196, 186, 170), (52, 62, 74), (232, 232, 226), (64, 56, 192, 196), (3.6, 3.0)),
    "commercial": ((172, 176, 182), (70, 96, 118), (120, 124, 130), (14, 30, 242, 226), (3.5, 3.6)),
    "industrial": ((168, 162, 150), (88, 96, 104), (130, 130, 128), (40, 40, 216, 92), (6.0, 4.5)),
    "civic":      ((210, 196, 160), (40, 44, 56), (225, 215, 190), (96, 40, 160, 210), (4.5, 4.5)),
}


def facade(style: str = "apartments", seed: int = 4) -> Image.Image:
    wall, win, frame, (x0, y0, x1, y1), _ = FACADES.get(style, FACADES["apartments"])
    img = _rgb(wall, _noise(256, 256, seed, (1, 4, 16), (0.5, 0.3, 0.2)), 26)
    d = ImageDraw.Draw(img)
    if style == "commercial":  # glass curtain wall with mullions
        d.rectangle([x0, y0, x1, y1], fill=win)
        for x in range(x0, x1 + 1, 57):
            d.line([x, y0, x, y1], fill=frame, width=5)
        d.line([x0, (y0 + y1) // 2, x1, (y0 + y1) // 2], fill=frame, width=3)
    elif style == "industrial":  # ribbon window + cladding lines
        for y in range(0, 256, 16):
            d.line([0, y, 256, y], fill=tuple(max(0, c - 14) for c in wall), width=2)
        d.rectangle([x0, y0, x1, y1], fill=win, outline=frame, width=4)
    else:
        d.rectangle([x0, y0, x1, y1], fill=win)
        d.rectangle([x0, y0, x1, y1], outline=frame, width=7)
        d.line([(x0 + x1) // 2, y0, (x0 + x1) // 2, y1], fill=frame, width=4)
        if style == "civic":
            d.pieslice([x0, y0 - 40, x1, y0 + 40], 180, 360, fill=win, outline=frame, width=6)
    return img


def facade_scale(style: str) -> tuple[float, float]:
    return FACADES.get(style, FACADES["apartments"])[4]


def roof_tiles() -> Image.Image:
    """Terracotta tiles; one tile = 4 m x 4 m of roof."""
    w = h = 256
    img = _rgb((150, 72, 52), _noise(h, w, 9, (1, 4, 32), (0.4, 0.3, 0.3)), 34)
    d = ImageDraw.Draw(img)
    for y in range(0, h, 16):
        d.line([0, y, w, y], fill=(104, 48, 36), width=3)
    return img


def concrete() -> Image.Image:
    img = _rgb((150, 148, 142), _noise(256, 256, 13, (1, 4, 24), (0.45, 0.35, 0.2)), 34)
    d = ImageDraw.Draw(img)
    for x in (0, 128):  # formwork joints
        d.line([x, 0, x, 256], fill=(122, 120, 116), width=2)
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
    # no stray leaf specks floating round the tree: keep the crown itself, minus pinholes
    from scipy import ndimage as ndi
    lab, k = ndi.label(crown)
    if k > 1:
        sizes = ndi.sum(crown, lab, np.arange(1, k + 1))
        crown = np.isin(lab, 1 + np.nonzero(sizes >= 0.02 * sizes.max())[0])
    crown = ndi.binary_opening(crown, np.ones((3, 3)))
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


def conifer_sprite(seed: int = 8) -> Image.Image:
    """RGBA billboard of a conifer: a narrow, tiered, dark blue-green cone on a short trunk."""
    w, h = 256, 512
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top, base = h * 0.03, h * 0.86
    t = np.clip((yy - top) / (base - top), 0, 1)  # 0 at the tip, 1 at the lowest branches
    half = 8 + t * (w * 0.46)
    # drooping tiers of branches: the edge pulses with each whorl
    tiers = 9
    wob = 0.05 * np.sin(xx / 7.0 + rng.uniform(0, 6.3)) + 0.04 * np.sin(xx / 3.1)  # uneven whorls
    phase = (t * tiers + wob) % 1.0
    half = half * (0.74 + 0.26 * phase)
    n = _noise(h, w, seed, (1, 2, 6), (0.45, 0.35, 0.2))
    edge = half * (0.85 + 0.3 * (n - 0.5))
    crown = (np.abs(xx - w / 2) < edge) & (yy >= top) & (yy <= base)
    crown &= rng.random((h, w)) > 0.04  # a little see-through
    trunk = (np.abs(xx - w / 2) < 7) & (yy > base - 6)
    col = np.zeros((h, w, 4), np.uint8)
    shade = np.clip(0.55 + 0.55 * n - 0.3 * phase + 0.2 * (1 - t), 0.25, 1.15)
    col[..., 0] = np.clip(40 * shade, 0, 255)
    col[..., 1] = np.clip(84 * shade, 0, 255)
    col[..., 2] = np.clip(56 * shade, 0, 255)
    col[trunk & ~crown, :3] = (72, 52, 36)
    col[..., 3] = np.where(crown | trunk, 255, 0)
    col[col[..., 3] == 0, :3] = (38, 74, 50)
    return Image.fromarray(col, "RGBA")


def tree_atlas() -> Image.Image:
    """Both tree billboards in one texture (one material): broadleaf on the left half (u 0-0.5),
    conifer on the right (u 0.5-1)."""
    out = Image.new("RGBA", (512, 512))
    out.paste(tree_sprite(), (0, 0))
    out.paste(conifer_sprite(), (256, 0))
    return out


def bark() -> Image.Image:
    """Tree trunk: dark brown with vertical streaks (tiles around the trunk, 3x up it)."""
    w, h = 128, 256
    n = _noise(h, w, 9, (1, 4, 16), (0.3, 0.4, 0.3))
    streak = 0.5 + 0.5 * np.sin(np.linspace(0, 18 * np.pi, w))[None, :] * 0.35
    shade = np.clip(0.75 + 0.5 * (n - 0.5) + 0.25 * (streak - 0.5), 0.35, 1.2)
    col = np.stack([86 * shade, 64 * shade, 44 * shade], -1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(col, "RGB")


def water() -> Image.Image:
    """Dark blue-green water with soft ripples (tiles every 8 m)."""
    n = _noise(256, 256, 31, (1, 4, 16, 64), (0.2, 0.3, 0.3, 0.2))
    img = _rgb((38, 62, 70), n, 26)
    return img.filter(ImageFilter.GaussianBlur(0.8))


def gravel_road() -> Image.Image:
    """Dirt / gravel road across its width (u 0..1), repeating every ROAD_TEX_LENGTH_M: a
    grey-brown packed surface with loose stones and two darker, smoother wheel tracks."""
    w, h = 512, 1024
    n = _noise(h, w, 41, (1, 2, 8, 48), (0.35, 0.3, 0.2, 0.15))
    rng = np.random.default_rng(42)
    speck = (rng.random((h, w)) > 0.985).astype(np.float32) * rng.uniform(-60, 60, (h, w))
    base = np.array([122, 110, 92], np.float32)
    u = np.linspace(0, 1, w)[None, :]
    ruts = np.zeros((1, w), np.float32)
    for c in (0.28, 0.72):  # wheel tracks of a car on a ~4-5 m road
        ruts += np.exp(-((u - c) / 0.07) ** 2)
    img = base[None, None, :] + (n[..., None] - 0.5) * 48 + speck[..., None] - (ruts * 16)[..., None]
    edge = np.clip(1 - np.minimum(u, 1 - u) / 0.06, 0, 1)  # looser, darker material at the edges
    img -= (edge * 10)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
