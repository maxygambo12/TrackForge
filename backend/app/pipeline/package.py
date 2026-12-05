"""Write the Assetto Corsa track folder (everything except the KN5 itself)."""
from __future__ import annotations

import json
import math
import struct
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SURFACES_INI = """\
[SURFACE_0]
KEY=ROAD
FRICTION=0.98
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_1]
KEY=GRASS
FRICTION=0.60
DAMPING=0.05
WAV=grass.wav
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=1
BLACK_FLAG_TIME=0
IS_VALID_TRACK=0
SIN_HEIGHT=0.03
SIN_LENGTH=0.5
IS_PITLANE=0
VIBRATION_GAIN=0.2
VIBRATION_LENGTH=0.6

[SURFACE_2]
KEY=KERB
FRICTION=0.92
DAMPING=0
WAV=kerb.wav
WAV_PITCH=1.3
FF_EFFECT=1
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=1.0
VIBRATION_LENGTH=1.5

[SURFACE_4]
KEY=GRAVEL
FRICTION=0.80
DAMPING=0.01
WAV=grass.wav
WAV_PITCH=0.8
FF_EFFECT=NULL
DIRT_ADDITIVE=1
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0.012
SIN_LENGTH=0.8
IS_PITLANE=0
VIBRATION_GAIN=0.3
VIBRATION_LENGTH=0.8

[SURFACE_3]
KEY=WALL
FRICTION=0.35
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0
"""


# ------------------------------------------------------------------ AI line

def racing_line(xy: np.ndarray, hw: np.ndarray, closed: bool, step: float = 2.0, margin: float = 1.0,
                span: int = 5, hold: float = 0.02):
    """Minimum-curvature line inside the road: lateral offsets o (|o| <= hw - margin) from the
    centreline minimising the bending of the path over `span` points (~10 m), so the line
    cuts corners and runs straight where the road wiggles. Returns (stations s along the
    centreline, offsets o, line points), resampled every `step` m.
    `hold` keeps the line slightly toward the centre where nothing is gained."""
    from scipy.sparse import coo_matrix

    xy = np.asarray(xy, float)
    hw = np.asarray(hw, float)
    if closed:
        xy, hw = np.vstack([xy, xy[:1]]), np.concatenate([hw, hw[:1]])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s0 = np.concatenate([[0.0], np.cumsum(seg)])
    L = s0[-1]
    n = max(3, int(L / step) + 1)
    s = np.linspace(0, L, n, endpoint=not closed) if closed else np.linspace(0, L, n)
    C = np.column_stack([np.interp(s, s0, xy[:, 0]), np.interp(s, s0, xy[:, 1])])
    W = np.interp(s, s0, hw)
    T = np.gradient(C, axis=0)
    if closed:
        T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    N = np.column_stack([-T[:, 1], T[:, 0]])  # left
    if n < 2 * span + 3:
        return s, np.zeros(n), C
    # residuals: bending P[i-k] - 2 P[i] + P[i+k] over ~10 m (the line's shape) and over one
    # step (scaled to the same curvature, so no zigzags between), with P = C + o N
    rows, cols, vals, rhs = [], [], [], []
    r0 = 0
    for k, scale in ((span, 1.0), (1, float(span * span))):
        if closed:
            idx = np.arange(n)
            im, ip = (idx - k) % n, (idx + k) % n
        else:
            idx = np.arange(k, n - k)
            im, ip = idx - k, idx + k
        m = len(idx)
        for comp in (0, 1):
            r = r0 + np.arange(m)
            for j, wgt in ((im, 1.0), (idx, -2.0), (ip, 1.0)):
                rows.append(r); cols.append(j); vals.append(scale * wgt * N[j, comp])
            rhs.append(-scale * (C[im, comp] - 2 * C[idx, comp] + C[ip, comp]))
            r0 += m
    rows.append(r0 + np.arange(n)); cols.append(np.arange(n)); vals.append(np.full(n, hold)); rhs.append(np.zeros(n))
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0 + n, n)).tocsr()
    b = np.concatenate(rhs)
    lim = np.maximum(W - margin, 0.0)
    if not closed:  # start and finish on the centreline (spawn and timing gates sit there)
        taper = np.clip(np.minimum(s, L - s) / 40.0, 0.0, 1.0)
        lim = lim * taper
    o = _box_lsq(A, b, lim)
    return s, o, C + o[:, None] * N


def _box_lsq(A, b, lim, iters=60):
    """min ||A o - b|| with |o| <= lim, by active sets: solve the banded normal equations
    exactly with the bound-hitting offsets pinned at the road edge, pin new violators, free
    pinned ones whose gradient points back inside, repeat until nothing changes."""
    from scipy.sparse.linalg import spsolve

    Q = (A.T @ A).tocsr()
    q = A.T @ b
    n = len(lim)
    pin = np.zeros(n, np.int8)  # -1 at -lim, +1 at +lim
    o = np.zeros(n)
    for _ in range(iters):
        free = pin == 0
        o = np.where(pin != 0, pin * lim, 0.0)
        if free.any():
            rhs = q[free] - Q[free][:, ~free] @ o[~free]
            o[free] = spsolve(Q[free][:, free].tocsc(), rhs)
        g = Q @ o - q  # gradient of the cost / 2
        over = free & (np.abs(o) > lim + 1e-9)
        release = ((pin == 1) & (g > 1e-9)) | ((pin == -1) & (g < -1e-9))
        if not over.any() and not release.any():
            break
        pin[over] = np.sign(o[over]).astype(np.int8)
        pin[release] = 0
    return np.clip(o, -lim, lim)


def write_fast_lane(path: Path, pts_ac: np.ndarray, side_left: np.ndarray, side_right: np.ndarray, closed: bool):
    """ai/fast_lane.ai (version 7).

    header: int32 version=7, int32 count, int32 lap_time=0, int32 sample_count=0
    points: { f32 x, y, z, f32 length, int32 id }
    int32 count, extras: 18 x f32 { speed, gas, brake, obsolete_lat_g, radius, side_left,
        side_right, camber, direction, normal[3], length, forward[3], tag, grade }
    int32 has_grid = 0  (AC builds its spatial grid itself when absent)
    """
    p = np.asarray(pts_ac, dtype=np.float64)
    n = len(p)
    nxt = np.roll(p, -1, 0) if closed else np.vstack([p[1:], p[-1:] + (p[-1:] - p[-2:-1])])
    seg = nxt - p
    seg_len = np.linalg.norm(seg, axis=1)
    fwd = seg / np.maximum(seg_len[:, None], 1e-9)
    s = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    # curvature radius from heading change
    hd = np.unwrap(np.arctan2(fwd[:, 2], fwd[:, 0]))
    dh = np.abs(np.gradient(hd)) / np.maximum(seg_len, 1e-3)
    radius = np.clip(1.0 / np.maximum(dh, 1e-5), 1, 10000)
    # smooth radius, then a simple speed profile: v = sqrt(a*R), with braking limits
    k = 15
    radius = np.convolve(np.pad(radius, k, mode="wrap" if closed else "edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    v = np.minimum(np.sqrt(9.0 * radius), 60.0)
    for _ in range(2):  # accel/brake limits (m/s^2): 4 accel, 8 brake
        for i in range(1, n):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * 4.0 * seg_len[i - 1]))
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * 8.0 * seg_len[i]))
    grade = seg[:, 1] / np.maximum(np.hypot(seg[:, 0], seg[:, 2]), 1e-6)

    with open(path, "wb") as f:
        f.write(struct.pack("<4i", 7, n, 0, 0))
        rec = np.zeros(n, dtype=[("p", "<f4", 3), ("len", "<f4"), ("id", "<i4")])
        rec["p"], rec["len"], rec["id"] = p, s, np.arange(n)
        f.write(rec.tobytes())
        f.write(struct.pack("<i", n))
        ex = np.zeros((n, 18), dtype="<f4")
        ex[:, 0] = v
        ex[:, 1] = 1.0
        ex[:, 4] = radius
        ex[:, 5] = side_left
        ex[:, 6] = side_right
        ex[:, 9:12] = (0.0, 1.0, 0.0)
        ex[:, 12] = seg_len
        ex[:, 13:16] = fwd
        ex[:, 17] = grade
        f.write(ex.tobytes())
        f.write(struct.pack("<i", 0))


def read_fast_lane(path: Path):
    b = Path(path).read_bytes()
    ver, n, _, _ = struct.unpack("<4i", b[:16])
    rec = np.frombuffer(b[16:16 + n * 20], dtype=[("p", "<f4", 3), ("len", "<f4"), ("id", "<i4")])
    return ver, rec


# ------------------------------------------------------------------ cameras

def cameras_ini(cams: list[dict]) -> str:
    out = [f"[HEADER]\nVERSION=3\nCAMERA_COUNT={len(cams)}\nSET_NAME=TrackForge TV\n"]
    for i, c in enumerate(cams):
        out.append(
            f"[CAMERA_{i}]\nNAME=cam_{i}\n"
            f"POSITION={c['pos'][0]:.3f} ,{c['pos'][1]:.3f} ,{c['pos'][2]:.3f}\n"
            f"FORWARD={c['fwd'][0]:.5f} ,{c['fwd'][1]:.5f} ,{c['fwd'][2]:.5f}\n"
            "UP=0 ,1 ,0\nMIN_FOV=12\nMAX_FOV=55\n"
            f"IN_POINT={c['in']:.5f}\nOUT_POINT={c['out']:.5f}\n"
            "SHADOW_SPLIT0=50\nSHADOW_SPLIT1=150\nSHADOW_SPLIT2=400\nNEAR_PLANE=0.5\nFAR_PLANE=8000\n"
            "MIN_EXPOSURE=0.2\nMAX_EXPOSURE=0.45\nDOF_FACTOR=1\nDOF_RANGE=250\nDOF_FOCUS=20\nDOF_MANUAL=0\n"
            "SPLINE=\nSPLINE_ROTATION=0\nFOV_GAMMA=0.5\nSPLINE_ANIMATION_LENGTH=10\nIS_FIXED=0\n"
        )
    return "\n".join(out)


# ------------------------------------------------------------------ maps & images

def write_map(track_dir: Path, lines_ac: list[np.ndarray], margin: int = 20, max_size: int = 1600):
    """map.png + data/map.ini. Pixel = (world + OFFSET) / SCALE_FACTOR on X and Z."""
    allp = np.vstack(lines_ac)
    mn, mx = allp[:, [0, 2]].min(0), allp[:, [0, 2]].max(0)
    span = mx - mn
    scale = max(1.0, float(span.max()) / (max_size - 2 * margin))
    w = int(math.ceil(span[0] / scale + 2 * margin))
    h = int(math.ceil(span[1] / scale + 2 * margin))
    x_off = -mn[0] + margin * scale
    z_off = -mn[1] + margin * scale
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lw = max(3, int(round(8 / scale ** 0.35)))
    for ln in lines_ac:
        px = (ln[:, 0] + x_off) / scale
        pz = (ln[:, 2] + z_off) / scale
        d.line(list(zip(px.tolist(), pz.tolist())), fill=(255, 255, 255, 255), width=lw, joint="curve")
    img.save(track_dir / "map.png")
    (track_dir / "data" / "map.ini").write_text(
        f"[PARAMETERS]\nWIDTH={w}\nHEIGHT={h}\nMARGIN={margin}\nSCALE_FACTOR={scale:.6f}\n"
        f"MAX_SIZE={max_size}\nX_OFFSET={x_off:.4f}\nZ_OFFSET={z_off:.4f}\nDRAWING_SIZE=10\n"
    )
    return img


def outline_png(lines_ac: list[np.ndarray], size: int = 365, stroke: int = 8) -> Image.Image:
    allp = np.vstack(lines_ac)
    mn, mx = allp[:, [0, 2]].min(0), allp[:, [0, 2]].max(0)
    span = max(float((mx - mn).max()), 1.0)
    pad = 24
    sc = (size - 2 * pad) / span
    off = (size - (mx - mn) * sc) / 2
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for ln in lines_ac:
        px = (ln[:, 0] - mn[0]) * sc + off[0]
        pz = (ln[:, 2] - mn[1]) * sc + off[1]
        d.line(list(zip(px.tolist(), pz.tolist())), fill=(255, 255, 255, 255), width=stroke, joint="curve")
    return img


def ui_track_json(name, description, country, city, length_m, width_m, pitboxes, run, lat, lon, tags) -> str:
    def fmt(v, pos, neg):
        return f"{abs(v):.5f} {pos if v >= 0 else neg}"
    return json.dumps({
        "name": name,
        "description": description,
        "tags": tags,
        "geotags": [fmt(lat, "N", "S"), fmt(lon, "E", "W")],
        "country": country or "",
        "city": city or "",
        "length": str(int(round(length_m))),
        "width": str(int(round(width_m))),
        "pitboxes": str(pitboxes),
        "run": run,
        "author": "TrackForge",
        "version": "1.0",
        "year": date.today().year,
    }, indent=2, ensure_ascii=False)


def lights_ini(lamps_ac, glow_material: str | None) -> str:
    """Custom Shaders Patch street lights: a downward spot light under every lamp head and a
    glowing lens. Lights are additive, so in daylight they are invisible against the sun."""
    out = []
    if glow_material:
        out.append("[MATERIAL_ADJUSTMENT_0]\nACTIVE = 1\nDESCRIPTION = street lamp lenses glow\n"
                   f"MATERIALS = {glow_material}\nKEY_0 = ksEmissive\nVALUE_0 = 6, 5.2, 4\n")
    for i, (x, y, z) in enumerate(lamps_ac):
        out.append(f"[LIGHT_{i}]\nPOSITION = {x:.2f}, {y:.2f}, {z:.2f}\nDIRECTION = 0, -1, 0\n"
                   "SPOT = 140\nSPOT_SHARPNESS = 0.25\nRANGE = 28\nRANGE_GRADIENT_OFFSET = 0.15\n"
                   "COLOR = 1, 0.82, 0.62, 9\nFADE_AT = 450\nFADE_SMOOTH = 60\nSPECULAR_MULT = 0.6\n")
    return "\n".join(out)


def ext_config_ini(grass_materials: list[str], occluders: list[str], lamps_ac=(), glow_material=None) -> str:
    return (
        "; Minimal Custom Shaders Patch config generated by TrackForge\n"
        "[ABOUT]\nAUTHOR = TrackForge\nVERSION = 1.0\n"
        f"DATE_RELEASE = {date.today().isoformat()}\n\n"
        "[GRASS_FX]\n"
        f"GRASS_MATERIALS = {', '.join(grass_materials)}\n"
        f"OCCLUDING_MATERIALS = {', '.join(occluders)}\n"
        "ORIGINAL_GRASS_MATERIALS =\n"
        "MASK_MAIN_THRESHOLD = -1\nMASK_RED_THRESHOLD = 0\nMASK_MIN_LUMINANCE = -1\n\n"
        "[LIGHTING]\nLIT_MULT = 1\nSPECULAR_MULT = 0.5\nCAR_LIGHTS_LIT_MULT = 1\n"
        "TRACK_AMBIENT_GROUND_MULT = 0.5\n\n"
        + lights_ini(lamps_ac, glow_material)
    )


def models_ini(files: list[str]) -> str:
    return "\n".join(f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n" for i, f in enumerate(files))
