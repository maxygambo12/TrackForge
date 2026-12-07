"""Street furniture from OSM nodes: traffic signals, stop/give-way signs, speed limit signs,
street lamps, zebra crossings and bus stops, plus automatic lamps along roads tagged lit=yes.

Speed limit signs come from OSM traffic_sign nodes that carry a speed, and from the roads'
maxspeed: wherever the limit changes along a road, where you turn into a road whose limit
differs from the one you leave, and as a repeater every REPEAT_M along the route.

Everything is placed relative to the nearest modelled road: poles stand just beyond the
shoulder, signal heads and signs face the traffic they control (on the kerb side: right, or left
in left-hand-traffic countries),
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
REPEAT_M = 1500.0  # speed limit repeater spacing along the route
SIGN_IN_M = 15.0  # a sign stands this far into the road it applies to
SLOT = 256  # sign atlas: one 256 px square per sign face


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


def _font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def tex_signs(speeds=(), us_style: bool = False, header=("SPEED", "LIMIT")) -> Image.Image:
    """RGBA atlas, one SLOT square each: stop | give way | bus stop | one per speed in `speeds`.
    US style: give way reads YIELD, speed limits are white rectangles (SPEED LIMIT nn, or the
    header words given, e.g. Canada's MAXIMUM);
    elsewhere speed limits are round with a red ring."""
    img = Image.new("RGBA", (SLOT * (3 + len(speeds)), SLOT), (0, 0, 0, 0))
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
    if us_style:
        d.text((256 + 128, 84), "YIELD", fill=(200, 20, 30, 255), font=_font(26), anchor="mm")
    d.rounded_rectangle([512 + 28, 28, 512 + 228, 228], radius=24, fill=(20, 90, 170, 255))
    d.text((512 + 128, 128), "BUS", fill=(255, 255, 255, 255), font=font, anchor="mm")
    for k, v in enumerate(speeds):
        x0 = SLOT * (3 + k)
        label = str(int(v)) if float(v).is_integer() else str(v)
        if us_style:
            d.rounded_rectangle([x0 + 40, 8, x0 + 216, 248], radius=14, fill=(250, 250, 250, 255),
                                outline=(10, 10, 10, 255), width=8)
            for j, word in enumerate(header):
                y = 72 if len(header) == 1 else 52 + 40 * j
                d.text((x0 + 128, y), word, fill=(10, 10, 10, 255), font=_font(34 if len(word) <= 6 else 28), anchor="mm")
            d.text((x0 + 128, 178), label, fill=(10, 10, 10, 255), font=_font(96), anchor="mm")
        else:
            d.ellipse([x0 + 8, 8, x0 + 248, 248], fill=(200, 20, 30, 255))
            d.ellipse([x0 + 36, 36, x0 + 220, 220], fill=(250, 250, 250, 255))
            d.text((x0 + 128, 130), label, fill=(10, 10, 10, 255),
                   font=_font(96 if len(label) < 3 else 76), anchor="mm")
    return img


SPEED_SIGN_CODES = ("274", "b14", "r2-1", "maxspeed", "c43", "670", "c101", "speed")


def speed_from_sign(tags: dict):
    """(number, unit) of a speed limit traffic_sign node, or None if it isn't one."""
    import re

    from .network import parse_maxspeed

    v = parse_maxspeed(tags.get("maxspeed"))
    if v:
        return v
    code = str(tags.get("traffic_sign", ""))
    m = re.search(r"\[(\d+)\]", code)
    if m and any(k in code.lower() for k in SPEED_SIGN_CODES):
        return float(m.group(1)), ("mph" if code.upper().startswith(("US:", "GB:")) else "km/h")
    return None


def speed_sign_spots(net: Network, left_hand: bool = False):
    """[(xy, facing, value)] speed limit signs implied by the roads' maxspeed: changes along a
    road, turning into a road with a different limit, and repeaters along the route. Signs
    stand on the kerb side: the right, or the left where traffic keeps left."""
    spots = []
    ks = -1.0 if left_hand else 1.0

    def add(ln, i, forward, value):
        if not np.isfinite(value):
            return
        t = tangents(ln.xy, ln.closed)[i]
        travel = t if forward else -t
        kerb = ks * np.array([travel[1], -travel[0]])
        p = ln.xy[i] + kerb * (ln.hw[i] + SHOULDER + 0.6)
        spots.append((p, -travel, float(value)))

    def at_dist(ln, i, d):
        """sample index d metres along the line from sample i (d < 0: backwards)."""
        return int(np.clip(np.searchsorted(ln.s[: len(ln.xy)], ln.s[i] + d), 0, len(ln.xy) - 1))

    ends: dict = {}
    for li, ln in enumerate(net.lines):
        for side, key in enumerate(ln.ends):
            if key is not None and not str(key).startswith("free"):
                ends.setdefault(key, []).append((li, side))
    main = net.main
    mtree = cKDTree(main.xy) if main is not None else None
    for li, ln in enumerate(net.lines):
        sp = ln.speed
        if sp is None or not np.isfinite(sp).any():
            continue
        oneway = bool(ln.oneway[0]) if ln.oneway is not None else False
        # changes along the line (the route follows several OSM ways)
        ch = np.nonzero(np.isfinite(sp[1:]) & np.isfinite(sp[:-1]) & (sp[1:] != sp[:-1]))[0] + 1
        for i in ch:
            add(ln, at_dist(ln, i, SIGN_IN_M), True, sp[i])
            if not oneway:
                add(ln, at_dist(ln, i - 1, -SIGN_IN_M), False, sp[i - 1])
        # turning into this road from one with a different (or unknown) limit
        for side, key in enumerate(ln.ends):
            if key is None or str(key).startswith("free") or (oneway and side == 1):
                continue
            mine = sp[0 if side == 0 else -1]
            if not np.isfinite(mine):
                continue
            if str(key).startswith("main") and mtree is not None and main.speed is not None:
                others = [main.speed[int(mtree.query(ln.xy[0 if side == 0 else -1])[1])]]
            else:
                others = [net.lines[o].speed[0 if os_ == 0 else -1] for o, os_ in ends.get(key, [])
                          if o != li and net.lines[o].speed is not None]
            if not others or any(not np.isfinite(x) or x != mine for x in others):
                i0 = 0 if side == 0 else len(ln.xy) - 1
                add(ln, at_dist(ln, i0, SIGN_IN_M if side == 0 else -SIGN_IN_M), side == 0, mine)
    # repeaters along the route
    if main is not None and main.speed is not None:
        s_ = main.s[: len(main.xy)]
        for d in np.arange(REPEAT_M / 2, s_[-1], REPEAT_M):
            i = int(np.searchsorted(s_, d))
            if i < len(main.xy):
                add(main, i, True, main.speed[i])
                if not (main.oneway is not None and main.oneway[i]):
                    add(main, i, False, main.speed[i])
    return spots


def tex_white() -> Image.Image:
    from .textures import _noise, _rgb
    return _rgb((232, 232, 228), _noise(64, 64, 22, (1, 4), (0.6, 0.4)), 18)


def tex_lamp_glow() -> Image.Image:
    """Warm white street-lamp lens."""
    from .textures import _noise, _rgb
    return _rgb((255, 236, 200), _noise(32, 32, 23, (1, 4), (0.6, 0.4)), 8)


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

def build_furniture(net: Network, model, items, lamps_auto: bool = True, us_style: bool = False, lamps_out=None,
                    left_hand: bool = False, header=("SPEED", "LIMIT")):
    """items: [(x, y, kind, tags)] in ENU. Returns ({material: MeshBuilder}, counts, sign atlas
    image): the atlas holds a face for every speed limit used."""
    meshes = {k: MeshBuilder() for k in ("poles", "heads", "signs", "zebra", "lamps", "lamp_glow")}
    counts = {"traffic_signals": 0, "signs": 0, "street_lamps": 0, "crossings": 0, "bus_stops": 0,
              "speed_signs": 0, "stop_lines": 0}
    if not net.lines:
        return meshes, counts, tex_signs((), us_style, header)
    roads = _RoadIndex(net)
    ks = -1.0 if left_hand else 1.0  # kerb side: +1 right-hand traffic, -1 left-hand

    def ground(p):
        return float(model.height(np.asarray([p], float))[0])

    def pole(p, height):
        g = ground(p)
        _box(meshes["poles"], p, (1, 0), (0.14, 0.14), g - 0.3, g + height)
        return g

    # speed limits: mapped signs first, then the ones the roads' limits imply (not where a
    # mapped one already stands)
    speed_spots = []
    for x, y, kind, tags in items:
        if kind != "traffic_sign":
            continue
        v = speed_from_sign(tags)
        if not v:
            continue
        p = np.array([x, y])
        d, rp, t, hw, rh = roads.at(p)
        if d > hw + 15:
            continue
        if tags.get("direction") in ("forward", "backward"):
            travel = t if tags["direction"] == "forward" else -t
        else:  # the side of the road it stands on tells the direction (signs are on the kerb side)
            on_left = np.dot(p - rp, np.array([-t[1], t[0]])) > 0
            travel = t if on_left == left_hand else -t
        kerb = ks * np.array([travel[1], -travel[0]])
        speed_spots.append((rp + kerb * (hw + SHOULDER + 0.6), -travel, v[0]))
    mapped = cKDTree(np.array([sp[0] for sp in speed_spots])) if speed_spots else None
    for p, face, v in speed_sign_spots(net, left_hand):
        if mapped is None or mapped.query(p)[0] > 60:
            speed_spots.append((p, face, v))
    kept = []  # one sign per spot and direction
    for p, face, v in speed_spots:
        if all(np.linalg.norm(p - q) > 25 or np.dot(face, f) < 0.5 for q, f, _ in kept):
            kept.append((p, face, v))
    values = sorted({v for _, _, v in kept})
    slot = {v: 3 + k for k, v in enumerate(values)}
    n_slots = 3 + len(values)
    for p, face, v in kept:
        g = pole(p, 2.9)
        u0 = slot[v] / n_slots
        w, h = (0.6, 0.75) if us_style else (0.7, 0.7)
        _card(meshes["signs"], p + face * 0.09, face, w, h, g + 1.9, u0, u0 + 1 / n_slots)
        counts["speed_signs"] += 1

    lamp_pts = []
    for x, y, kind, tags in items:
        p = np.array([x, y])
        d, rp, t, hw, rh = roads.at(p)
        if d > hw + 15:  # not on/near a modelled road
            continue
        nrm = np.array([-t[1], t[0]])
        edge = hw + SHOULDER + 0.6
        if kind == "traffic_signals":
            # one pole per direction, on the kerb side of approaching traffic, head facing it
            for side, face in ((-ks, -t), (ks, t)):
                q = rp + nrm * side * edge
                g = pole(q, 3.6)
                head_c = q + face * 0.18
                _box(meshes["heads"], head_c, face, (0.3, 0.4), g + 2.4, g + 3.4)
                _card(meshes["heads"], head_c + face * 0.16, face, 0.38, 1.0, g + 2.4, 0.0, 1.0)
            counts["traffic_signals"] += 1
        elif kind in ("stop", "give_way", "bus_stop"):
            fwd = tags.get("direction") == "backward"
            face = t if fwd else -t  # sign faces traffic heading along -face
            side = (1 if fwd else -1) * ks
            q = rp + nrm * side * edge
            g = pole(q, 2.6 if kind != "bus_stop" else 2.8)
            u0 = {"stop": 0, "give_way": 1, "bus_stop": 2}[kind] / n_slots
            _card(meshes["signs"], q + face * 0.09, face, 0.75, 0.75, g + 1.85, u0, u0 + 1 / n_slots)
            counts["bus_stops" if kind == "bus_stop" else "signs"] += 1
            if kind != "bus_stop" and d < hw + 1:  # the node sits on the road: paint the line
                travel = -face
                right = ks * np.array([travel[1], -travel[0]])  # the approaching lane's side
                z = rh + 0.012
                if kind == "stop":  # solid bar across the approaching lane(s)
                    segs = [(0.15, hw - 0.3)]
                    depth = 0.4
                else:  # give way: a dashed line
                    segs = [(k, min(k + 0.5, hw - 0.3)) for k in np.arange(0.15, hw - 0.5, 1.0)]
                    depth = 0.3
                for a0, a1 in segs:
                    a, b = rp + right * a0, rp + right * a1
                    _quad(meshes["zebra"], [*(a - travel * depth / 2), z], [*(b - travel * depth / 2), z],
                          [*(b + travel * depth / 2), z], [*(a + travel * depth / 2), z], [0, 0, 1],
                          u_len=1.0, v_len=1.0)
                counts["stop_lines"] += 1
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
        _box(meshes["lamps"], q + to_road * 1.5, to_road, (0.6, 0.25), g + 7.7, g + 7.8)
        _box(meshes["lamp_glow"], q + to_road * 1.5, to_road, (0.56, 0.21), g + 7.6, g + 7.7)  # the lens
        if lamps_out is not None:  # light source just under the lens, shining down
            lamps_out.append((float(q[0] + to_road[0] * 1.5), float(q[1] + to_road[1] * 1.5), float(g + 7.55)))
        counts["street_lamps"] += 1
    return meshes, counts, tex_signs(values, us_style, header)
