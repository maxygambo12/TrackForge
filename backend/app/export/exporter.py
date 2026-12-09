"""Mesh exporter interface + the default KN5 implementation.

The pipeline only talks to `MeshExporter`. To use Blender instead (e.g. a
headless `blender --background --python` run with a KN5 add-on), implement
`export()` by dumping the Scene to FBX/OBJ and invoking Blender; nothing else
in the pipeline needs to change.
"""
from __future__ import annotations

from .lods import lod_out_for

from pathlib import Path
from typing import Protocol

from ..pipeline.meshutil import MAX_VERTS, split_mesh
from ..pipeline.scene import Scene
from .kn5_writer import KMaterial, KNode, compute_tangents, prop, write_kn5


class MeshExporter(Protocol):
    name: str

    def export(self, scene: Scene, out_dir: Path, base_name: str) -> list[Path]:
        """Write model file(s) for the scene; return the paths written (first = main)."""
        ...


DEFAULT_PROPS = {
    "ksAmbient": 0.45,
    "ksDiffuse": 0.45,
    "ksSpecular": 0.0,
    "ksSpecularEXP": 1.0,
    "ksAlphaRef": 0.0,
}


def _material(m) -> KMaterial:
    props = dict(DEFAULT_PROPS)
    props.update({k: v for k, v in m.props.items() if not isinstance(v, tuple)})
    km = KMaterial(m.name, m.shader, m.blend, m.alpha_tested, m.depth_mode)
    km.props = [prop(k, a=v) for k, v in props.items()]
    km.props.append(prop("ksEmissive", c=m.props.get("ksEmissive", (0.0, 0.0, 0.0))))
    km.maps = [(slot, i, tex) for i, (slot, tex) in enumerate(m.textures.items())]
    return km


class Kn5Exporter:
    name = "kn5-python"

    def export(self, scene: Scene, out_dir: Path, base_name: str) -> list[Path]:
        game = [m for m in scene.meshes if m.game]  # preview-only stand-ins stay out of the KN5
        groups = sorted({m.group for m in game}, key=lambda g: (g != "main", g))
        written = []
        for g in groups:
            meshes = [m for m in game if m.group == g]
            fname = f"{base_name}.kn5" if g == "main" else f"{base_name}_{g}.kn5"
            mats_used = sorted({m.material for m in meshes}, key=list(scene.materials).index)
            mat_index = {n: i for i, n in enumerate(mats_used)}
            tex_used = []
            for n in mats_used:
                for t in scene.materials[n].textures.values():
                    if t not in tex_used:
                        tex_used.append(t)
            root = KNode(base_name if g == "main" else f"{base_name}_{g}", cls=1)
            names: dict[str, int] = {}
            for m in meshes:
                parts = split_mesh(m.positions, m.normals, m.uvs, m.indices, MAX_VERTS)
                for k, (p, n, uv, idx) in enumerate(parts):
                    nm = m.name if len(parts) == 1 else f"{m.name}_{k}"
                    if nm in names:  # names must be unique
                        names[nm] += 1
                        nm = f"{nm}_{names[nm]}"
                    else:
                        names[nm] = 0
                    root.children.append(KNode(
                        nm, cls=2, positions=p, normals=n, uvs=uv, tangents=compute_tangents(n),
                        indices=idx, material=mat_index[m.material], cast_shadows=m.cast_shadows,
                        visible=m.visible, transparent=m.transparent, lod_out=lod_out_for(m.name),
                    ))
            if g == "main":
                for d in scene.dummies:
                    root.children.append(KNode(d.name, cls=1, matrix=d.matrix))
            path = out_dir / fname
            with open(path, "wb") as f:
                write_kn5(
                    f,
                    [(t, scene.textures[t].data) for t in tex_used],
                    [_material(scene.materials[n]) for n in mats_used],
                    root,
                )
            written.append(path)
        return written


def get_exporter(kind: str = "kn5") -> MeshExporter:
    if kind == "kn5":
        return Kn5Exporter()
    raise ValueError(f"unknown exporter {kind!r}")
