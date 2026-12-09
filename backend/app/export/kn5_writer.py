"""Assetto Corsa KN5 writer (pure Python + numpy).

Layout is documented in kn5_reader.py. We write version 5 (no extra header int),
which AC and Content Manager load just like the v6 files Kunos ships.
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import BinaryIO

import numpy as np

KN5_VERSION = 5


@dataclass
class KMaterial:
    name: str
    shader: str = "ksPerPixel"
    blend: int = 0
    alpha_tested: bool = False
    depth_mode: int = 0
    props: list[tuple[str, tuple]] = field(default_factory=list)  # (name, (a, b2, c3, d4)) flattened
    maps: list[tuple[str, int, str]] = field(default_factory=list)  # (slot name, slot, texture)


@dataclass
class KNode:
    name: str
    cls: int = 1  # 1 dummy, 2 mesh
    matrix: np.ndarray | None = None
    children: list["KNode"] = field(default_factory=list)
    active: bool = True
    # mesh fields
    positions: np.ndarray | None = None
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    tangents: np.ndarray | None = None
    indices: np.ndarray | None = None
    material: int = 0
    cast_shadows: bool = True
    visible: bool = True
    transparent: bool = False
    lod_out: float = 0.0  # stop drawing beyond this distance (m); 0 = always


class _W:
    def __init__(self, f: BinaryIO):
        self.f = f

    def i32(self, v):
        self.f.write(struct.pack("<i", int(v)))

    def u8(self, v):
        self.f.write(struct.pack("<B", int(v)))

    def f32(self, *v):
        self.f.write(struct.pack(f"<{len(v)}f", *[float(x) for x in v]))

    def s(self, text: str):
        b = text.encode("utf-8")
        self.i32(len(b))
        self.f.write(b)


def prop(name: str, a: float = 0.0, b=(0.0, 0.0), c=(0.0, 0.0, 0.0), d=(0.0, 0.0, 0.0, 0.0)):
    return (name, (float(a), *map(float, b), *map(float, c), *map(float, d)))


def compute_tangents(normals: np.ndarray) -> np.ndarray:
    """Any unit vector perpendicular to the normal (ksPerPixel ignores it; NM shaders would not)."""
    n = normals.astype(np.float64)
    ref = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t = np.cross(ref, n)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return t


def _write_node(w: _W, node: KNode):
    w.i32(node.cls)
    w.s(node.name)
    w.i32(len(node.children))
    w.u8(1 if node.active else 0)
    if node.cls == 1:
        m = np.eye(4) if node.matrix is None else np.asarray(node.matrix, dtype=np.float64)
        w.f32(*m.reshape(-1))
    elif node.cls == 2:
        pos = np.asarray(node.positions, dtype=np.float32)
        n = len(pos)
        if n > 65535:
            raise ValueError(f"mesh {node.name} has {n} vertices (> 65535); split it first")
        idx = np.asarray(node.indices, dtype=np.int64).reshape(-1)
        if len(idx) and (idx.min() < 0 or idx.max() >= n):
            raise ValueError(f"mesh {node.name} has out-of-range indices")
        nrm = np.asarray(node.normals, dtype=np.float32)
        uv = np.asarray(node.uvs, dtype=np.float32)
        tan = np.asarray(node.tangents if node.tangents is not None else compute_tangents(nrm), dtype=np.float32)
        w.u8(node.cast_shadows)
        w.u8(node.visible)
        w.u8(node.transparent)
        w.i32(n)
        vb = np.empty((n, 11), dtype="<f4")
        vb[:, 0:3], vb[:, 3:6], vb[:, 6:8], vb[:, 8:11] = pos, nrm, uv, tan
        w.f.write(vb.tobytes())
        w.i32(len(idx))
        w.f.write(idx.astype("<u2").tobytes())
        w.i32(node.material)
        w.i32(0)  # layer
        w.f32(0.0, float(node.lod_out))  # lod in / out (0 = always)
        if n:
            lo, hi = pos.min(0), pos.max(0)
            c = (lo + hi) / 2
            r = float(np.linalg.norm(pos - c, axis=1).max())
        else:
            c, r = np.zeros(3), 0.0
        w.f32(*c, r)
        w.u8(1)  # renderable
    else:
        raise ValueError(f"unsupported node class {node.cls}")
    for ch in node.children:
        _write_node(w, ch)


def write_kn5(f: BinaryIO, textures: list[tuple[str, bytes]], materials: list[KMaterial], root: KNode):
    w = _W(f)
    f.write(b"sc6969")
    w.i32(KN5_VERSION)
    w.i32(len(textures))
    for name, data in textures:
        w.i32(1)
        w.s(name)
        w.i32(len(data))
        f.write(data)
    w.i32(len(materials))
    for m in materials:
        w.s(m.name)
        w.s(m.shader)
        w.u8(m.blend)
        w.u8(1 if m.alpha_tested else 0)
        w.i32(m.depth_mode)
        w.i32(len(m.props))
        for name, vals in m.props:
            w.s(name)
            w.f32(*vals)
        w.i32(len(m.maps))
        for slot_name, slot, tex in m.maps:
            w.s(slot_name)
            w.i32(slot)
            w.s(tex)
    _write_node(w, root)


def kn5_bytes(textures, materials, root) -> bytes:
    buf = io.BytesIO()
    write_kn5(buf, textures, materials, root)
    return buf.getvalue()
