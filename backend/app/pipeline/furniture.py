"""Street furniture from OSM nodes: traffic signals, stop/give-way signs, street lamps,
zebra crossings and bus stops, plus automatic lamps along roads tagged lit=yes.

Everything is placed relative to the nearest modelled road: poles stand just beyond the
shoulder, signal heads and signs face the traffic they control (right-hand traffic),
zebra stripes lie across the carriageway.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from .geometry import SHOULDER, _quad
from .meshutil import MeshBuilder, tangents
from .network import Network

MAX_AUTO_LAMPS = 1500
LAMP_SPACING = 35.0


# ------------------------------------------------------------------ textures

def tex_metal() -> Image.Image:
    from .textures import _noise, _rgb
    return _rgb((128, 132, 136), _noise(128, 128, 21, (1, 8), (0.7, 0.3)), 24)


def tex_signal_head() -> Image.Image:
    """Front of a 3-aspect signal head (portrait, 128x256)."""
    img = Image.new("RGB", (128, 256), (22, 22, 24))
    d = ImageDraw.Draw(img)
    for i, col in enumerate([(230, 40, 30), (240, 170, 20), (40, 210, 90)]):
        cy = 44 + i * 84
        d.ellipse([22, cy - 34, 106, cy + 34], fill=(10, 10, 10))
        d.ellipse([30, cy - 26, 98, cy + 26], fill=col)
    return img


def tex_signs() -> Image.Image:
    """RGBA atlas: stop | give way | bus stop (each 256x256)."""
    img = Image.new("RGBA", (768, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c, r = (128, 128), 120
    octo = [(c[0] + r * math.cos(math.radians(22.5 + 45 * k)), c[1] + r * math.sin(math.radians(22.5 + 45 * k)))
            for k in range(8)]
    d.polygon(octo, fill=(200, 20, 30, 255), outline=(255, 255, 255, 255), width=10)
    try:
        font = ImageFont.truetype("arialbd.ttf", 70)
    except OSError:
        font = ImageFont.load_default()
    d.text((128, 128), "STOP", fill=(255, 255, 255, 255), font=font, anchor="mm")
    tri = [(256 + 128, 236), (256 + 16, 30), (256 + 240, 30)]  # give way: point down
    d.polygon(tri, fill=(200, 20, 30, 255))
    inner = [(256 + 128, 190), (256 + 60, 60), (256 + 196, 60)]
    d.polygon(inner, fill=(255, 255, 255, 255))
    d.rounded_rectangle([512 + 28, 28, 512 + 228, 228], radius=24, fill=(20, 90, 170, 255))
    d.text((512 + 128, 128), "BUS", fill=(255, 255, 255, 255), font=font, anchor="mm")
    return img


def tex_white() -> Image.Image:
    from .textures import _noise, _rgb
    return _rgb((232, 232, 228), _noise(64, 64, 22, (1, 4), (0.6, 0.4)), 18)


# ------------------------------------------------------------------ geometry helpers

def _box(mb: MeshBuilder, c, along, size, z0, z1):
    """Axis-aligned-to-road box: centre c (2D), `along` unit dir, size=(length, width)."""
    t = np.asarray(along, float)
    n = np.array([-t[1], t[0]])
    hl, hw = size[0] / 2, size[1] / 2
    corners = [c + t * hl + n * hw, c - t * hl + n * hw, c - t * hl - n * hw, c + t * hl - n * hw]
    for q in range(4):
        p0, p1 = corners[q], corners[(q + 1) % 4]
        out = np.append((p0 + p1) / 2 - c, 0)
        _quad(mb, [*p0, z1], [*p1, z1], [*p1, z0], [*p0, z0], out, u_len=1.0, v_len=1.0)
    _quad(mb, [*corners[0], z1], [*corners[1], z1], [*corners[2], z1], [*corners[3], z1], [0, 0, 1])


def _card(mb: MeshBuilder, c, facing, w, h, z0, u0, u1):
    """Double-sided textured plate centred at c, normal = facing (2D), UV columns u0..u1."""
    f = np.asarray(facing, float)
    f = f / max(np.linalg.norm(f), 1e-9)
    r = np.array([f[1], -f[0]]) * (w / 2)  # to the right when looking at the plate
    a, b = c - r, c + r
    pts = np.array([[*a, z0], [*b, z0], [*b, z0 + h], [*a, z0 + h]])
    uv = np.array([[u0, 1], [u1, 1], [u1, 0], [u0, 0]])
    n = np.append(f, 0)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    geo = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if np.dot(geo, n) < 0:
        tris = tris[:, [0, 2, 1]]
    mb.add(pts + np.append(f * 0.01, 0), uv, tris, np.tile(n, (4, 1)))
    back = np.array([[*a, z0], [*b, z0], [*b, z0 + h], [*a, z0 + h]])
    mb.add(back - np.append(f * 0.01, 0), np.full((4, 2), 0.999), tris[:, [0, 2, 1]], np.tile(-n, (4, 1)))


class _RoadIndex:
    """Nearest road point -> (position, tangent, half width, surface height)."""

    def __init__(self, net: Network):
        xy, t, hw, h = [], [], [], []
        for ln in net.lines:
            if ln.struct is not None and (ln.struct == 2).all():
                continue
            xy.append(ln.xy)
            t.append(tangents(ln.xy, ln.closed))
            hw.append(ln.hw)
            h.append(ln.h + ln.lift)
        self.xy, self.t = np.vstack(xy), np.vstack(t)
        self.hw, self.h = np.concatenate(hw), np.concatenate(h)
        self.tree = cKDTree(self.xy)

    def at(self, p):
        d, i = self.tree.query(p)
        return d, self.xy[i], self.t[i], float(self.hw[i]), float(self.h[i])


# ------------------------------------------------------------------ main

def build_furniture(net: Network, model, items, lamps_auto: bool = True) -> tuple[dict, dict]:
    """items: [(x, y, kind, tags)] in ENU. Returns ({material: MeshBuilder}, counts)."""
    meshes = {k: MeshBuilder() for k in ("poles", "heads", "signs", "zebra", "lamps")}
    counts = {"traffic_signals": 0, "signs": 0, "street_lamps": 0, "crossings": 0, "bus_stops": 0}
    if not net.lines:
        return meshes, counts
    roads = _RoadIndex(net)

    def ground(p):
        return float(model.height(np.asarray([p], float))[0])

    def pole(p, height):
        g = ground(p)
        _box(meshes["poles"], p, (1, 0), (0.14, 0.14), g - 0.3, g + height)
        return g

    lamp_pts = []
    for x, y, kind, tags in items:
        p = np.array([x, y])
        d, rp, t, hw, rh = roads.at(p)
        if d > hw + 15:  # not on/near a modelled road
            continue
        nrm = np.array([-t[1], t[0]])
        edge = hw + SHOULDER + 0.6
        if kind == "traffic_signals":
            # one pole per direction, on the right of approaching traffic, head facing it
            for side, face in ((-1, -t), (1, t)):
                q = rp + nrm * side * edge
                g = pole(q, 3.6)
                head_c = q + face * 0.18
                _box(meshes["heads"], head_c, face, (0.3, 0.4), g + 2.4, g + 3.4)
                _card(meshes["heads"], head_c + face * 0.16, face, 0.38, 1.0, g + 2.4, 0.0, 1.0)
            counts["traffic_signals"] += 1
        elif kind in ("stop", "give_way", "bus_stop"):
            fwd = tags.get("direction") == "backward"
            face = t if fwd else -t  # sign faces traffic heading along -face
            side = 1 if fwd else -1
            q = rp + nrm * side * edge
            g = pole(q, 2.6 if kind != "bus_stop" else 2.8)
            u0 = {"stop": 0.0, "give_way": 1 / 3, "bus_stop": 2 / 3}[kind]
            _card(meshes["signs"], q + face * 0.09, face, 0.75, 0.75, g + 1.85, u0, u0 + 1 / 3)
            counts["bus_stops" if kind == "bus_stop" else "signs"] += 1
        elif kind == "street_lamp":
            lamp_pts.append(p if d > hw + 1 else rp + nrm * np.sign(np.dot(p - rp, nrm) or 1) * edge)
        elif kind == "crossing" and tags.get("crossing") not in ("unmarked", "no") and d < hw + 1:
            # zebra: 0.5 m stripes across the carriageway, 3 m deep
            z = rh + 0.012
            for k in np.arange(-hw + 0.5, hw - 0.4, 1.0):
                a = rp + nrm * k
                b = rp + nrm * (k + 0.5)
                _quad(meshes["zebra"], [*(a - t * 1.5), z], [*(b - t * 1.5), z], [*(b + t * 1.5), z],
                      [*(a + t * 1.5), z], [0, 0, 1], u_len=1.0, v_len=1.0)
            counts["crossings"] += 1

    # automatic lamps along lit roads (skip where an OSM lamp already stands)
    if lamps_auto:
        osm_lamps = cKDTree(np.array(lamp_pts)) if lamp_pts else None
        auto = 0
        for ln in net.lines:
            if not ln.lit or auto >= MAX_AUTO_LAMPS:
                continue
            t = tangents(ln.xy, ln.closed)
            nrm = np.column_stack([-t[:, 1], t[:, 0]])
            n_l = int(ln.length // LAMP_SPACING)
            for k in range(n_l):
                i = int(np.searchsorted(ln.s, (k + 0.5) * LAMP_SPACING))
                if i >= len(ln.xy) or (ln.struct is not None and ln.struct[i] == 2):
                    continue
                side = 1 if k % 2 else -1
                q = ln.xy[i] + nrm[i] * side * (ln.hw[i] + SHOULDER + 0.6)
                if osm_lamps is not None and osm_lamps.query(q)[0] < 20:
                    continue
                lamp_pts.append(q)
                auto += 1
    for q in lamp_pts:
        _, rp, t, hw, rh = roads.at(q)
        g = pole(q, 8.0)
        to_road = rp - q
        to_road = to_road / max(np.linalg.norm(to_road), 1e-9)
        arm_c = q + to_road * 0.8
        _box(meshes["lamps"], arm_c, to_road, (1.6, 0.1), g + 7.8, g + 7.92)
        _box(meshes["lamps"], q + to_road * 1.5, to_road, (0.6, 0.25), g + 7.6, g + 7.8)
        counts["street_lamps"] += 1
    return meshes, counts
