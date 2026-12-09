"""Minimal KN5 reader, used for round-trip tests and for inspecting reference tracks.

Format (little-endian):
  "sc6969" | int32 version | [int32 extra if version > 5]
  int32 n_textures  { int32 active, str name, int32 size, bytes[size] }
  int32 n_materials { str name, str shader, u8 blend, u8 alpha_tested, int32 depth_mode,
                      int32 n_props { str name, f32 a, f32[2] b, f32[3] c, f32[4] d },
                      int32 n_maps  { str name, int32 slot, str texture } }
  node (recursive):
     int32 class (1 = dummy/transform, 2 = mesh, 3 = skinned mesh), str name,
     int32 n_children, u8 active,
     class 1: f32[16] matrix (row-major, translation in elements 12..14)
     class 2: u8 cast_shadows, u8 visible, u8 transparent,
              int32 n_verts { f32[3] pos, f32[3] normal, f32[2] uv, f32[3] tangent },
              int32 n_indices { u16 }, int32 material, int32 layer, f32 lod_in, f32 lod_out,
              f32[3] bsphere_center, f32 bsphere_radius, u8 renderable
     children...
where str = int32 length + utf-8 bytes.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import BinaryIO

import numpy as np


@dataclass
class RNode:
    cls: int
    name: str
    active: bool
    matrix: np.ndarray | None = None
    positions: np.ndarray | None = None
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    indices: np.ndarray | None = None
    material: int = -1
    flags: tuple = ()
    lod: tuple = (0.0, 0.0)  # lod in / out
    lod_offset: int = -1  # file offset of lod_in (lod_out follows)
    children: list["RNode"] = field(default_factory=list)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass
class RKn5:
    version: int
    textures: dict[str, int]  # name -> byte size
    texture_data: dict[str, bytes]
    materials: list[dict]
    root: RNode


class _R:
    def __init__(self, f: BinaryIO):
        self.f = f

    def i32(self) -> int:
        return struct.unpack("<i", self.f.read(4))[0]

    def u8(self) -> int:
        return self.f.read(1)[0]

    def f32(self, n: int = 1):
        v = struct.unpack(f"<{n}f", self.f.read(4 * n))
        return v[0] if n == 1 else v

    def s(self) -> str:
        n = self.i32()
        return self.f.read(n).decode("utf-8", "replace")


def _node(r: _R, load_geometry: bool) -> RNode:
    cls = r.i32()
    name = r.s()
    n_children = r.i32()
    active = bool(r.u8())
    node = RNode(cls, name, active)
    if cls == 1:
        node.matrix = np.array(r.f32(16), dtype=np.float32).reshape(4, 4)
    elif cls == 2:
        node.flags = (r.u8(), r.u8(), r.u8())
        nv = r.i32()
        if load_geometry:
            raw = r.f.read(nv * 44)
        else:
            r.f.seek(nv * 44, 1)
        nidx = r.i32()
        if load_geometry:
            idx = r.f.read(nidx * 2)
        else:
            r.f.seek(nidx * 2, 1)
        node.material = r.i32()
        r.i32()  # layer
        node.lod_offset = r.f.tell()
        node.lod = r.f32(2)  # lod in/out
        r.f32(4)  # bounding sphere
        r.u8()  # renderable
        if load_geometry:
            v = np.frombuffer(raw, dtype=np.float32).reshape(nv, 11)
            node.positions, node.normals, node.uvs = v[:, 0:3], v[:, 3:6], v[:, 6:8]
            node.indices = np.frombuffer(idx, dtype=np.uint16).reshape(-1, 3)
    elif cls == 3:
        raise NotImplementedError("skinned meshes are not supported by this reader")
    else:
        raise ValueError(f"unknown node class {cls} at {r.f.tell()}")
    for _ in range(n_children):
        node.children.append(_node(r, load_geometry))
    return node


def read_kn5(path, load_geometry: bool = True, load_textures: bool = False) -> RKn5:
    with open(path, "rb") as f:
        r = _R(f)
        if f.read(6) != b"sc6969":
            raise ValueError("not a KN5 file")
        version = r.i32()
        if version > 5:
            r.i32()
        textures, tex_data = {}, {}
        for _ in range(r.i32()):
            r.i32()
            name = r.s()
            size = r.i32()
            textures[name] = size
            if load_textures:
                tex_data[name] = f.read(size)
            else:
                f.seek(size, 1)
        materials = []
        for _ in range(r.i32()):
            m = {"name": r.s(), "shader": r.s(), "blend": r.u8(), "alpha_tested": r.u8(), "depth": r.i32()}
            m["props"] = {}
            for _ in range(r.i32()):
                pname = r.s()
                a = r.f32()
                r.f32(9)
                m["props"][pname] = a
            m["maps"] = {}
            for _ in range(r.i32()):
                mname = r.s()
                r.i32()
                m["maps"][mname] = r.s()
            materials.append(m)
        root = _node(r, load_geometry)
        return RKn5(version, textures, tex_data, materials, root)
