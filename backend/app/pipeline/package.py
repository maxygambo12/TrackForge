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


def ext_config_ini(grass_materials: list[str], occluders: list[str]) -> str:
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
        "TRACK_AMBIENT_GROUND_MULT = 0.5\n"
    )


def models_ini(files: list[str]) -> str:
    return "\n".join(f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n" for i, f in enumerate(files))
