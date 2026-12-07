"""Exporter-agnostic scene description (in AC world coordinates: X east, Y up, Z south)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Texture:
    name: str  # file name inside the KN5, e.g. "terrain_0.dds"
    data: bytes
    preview: object | None = None  # small PIL image for the browser preview


@dataclass
class Material:
    name: str
    shader: str = "ksPerPixel"
    textures: dict[str, str] = field(default_factory=dict)  # slot name -> texture name
    props: dict[str, float | tuple] = field(default_factory=dict)
    alpha_tested: bool = False
    blend: int = 0  # 0 opaque, 1 alpha blend, 2 alpha-to-coverage
    depth_mode: int = 0


@dataclass
class Mesh:
    name: str
    material: str
    positions: np.ndarray  # (N, 3) float
    normals: np.ndarray  # (N, 3)
    uvs: np.ndarray  # (N, 2), DirectX convention (v = 0 at top of image)
    indices: np.ndarray  # (M, 3) int
    cast_shadows: bool = True
    visible: bool = True
    transparent: bool = False
    group: str = "main"  # which KN5 file it lands in
    game: bool = True  # in the KN5 (False: browser preview only)
    preview: bool = True  # in the browser preview GLB (False: game only)


@dataclass
class Dummy:
    name: str
    matrix: np.ndarray  # (4, 4) row-major, rows = X, Y, Z basis, translation


@dataclass
class Scene:
    textures: dict[str, Texture] = field(default_factory=dict)
    materials: dict[str, Material] = field(default_factory=dict)
    meshes: list[Mesh] = field(default_factory=list)
    dummies: list[Dummy] = field(default_factory=list)

    def add_texture(self, t: Texture):
        self.textures[t.name] = t

    def add_material(self, m: Material):
        self.materials[m.name] = m

    def stats(self) -> dict:
        game = [m for m in self.meshes if m.game]  # what ends up in Assetto Corsa
        return {
            "meshes": len(game),
            "vertices": int(sum(len(m.positions) for m in game)),
            "triangles": int(sum(len(m.indices) for m in game)),
            "textures": len(self.textures),
            "materials": len(self.materials),
        }


def dummy_matrix(position, forward=(0.0, 0.0, 1.0)) -> np.ndarray:
    """AC dummy transform: local +Z = forward, +Y = up, X = up x forward."""
    f = np.asarray(forward, dtype=np.float64)
    f = f - np.array([0, 1, 0]) * f[1]  # keep spawns level
    n = np.linalg.norm(f)
    f = f / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(up, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, up, f, position
    return m


def vertex_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    p = positions.astype(np.float64)
    t = indices.astype(np.int64)
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])  # area-weighted
    n = np.zeros_like(p)
    for k in range(3):
        np.add.at(n, t[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return n / ln
