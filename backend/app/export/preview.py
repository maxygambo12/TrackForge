"""Browser preview: the Scene as a binary glTF (GLB), loaded by three.js."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from ..pipeline.scene import Scene


def write_glb(scene: Scene, path: Path, skip_groups: tuple = ()) -> int:
    tms = trimesh.Scene()
    by_mat: dict[str, list] = {}
    for m in scene.meshes:
        if m.group in skip_groups or not m.visible or not m.preview:
            continue
        by_mat.setdefault(m.material, []).append(m)
    for mat_name, meshes in by_mat.items():
        mat = scene.materials[mat_name]
        tex_name = mat.textures.get("txDiffuse")
        img = None
        if tex_name and scene.textures[tex_name].preview is not None:
            img = scene.textures[tex_name].preview
        # merge all meshes for this material (keeps draw calls low)
        pos, uv, nrm, idx, off = [], [], [], [], 0
        for m in meshes:
            pos.append(m.positions)
            uv.append(m.uvs)
            nrm.append(m.normals)
            idx.append(m.indices + off)
            off += len(m.positions)
        P, UV, N, I = np.vstack(pos), np.vstack(uv), np.vstack(nrm), np.vstack(idx)
        UV = np.column_stack([UV[:, 0], 1.0 - UV[:, 1]])  # trimesh wants GL-style V
        material = trimesh.visual.material.PBRMaterial(
            name=mat_name,
            baseColorTexture=img if isinstance(img, Image.Image) else None,
            baseColorFactor=[255, 255, 255, 255],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            alphaMode="MASK" if mat.alpha_tested else "OPAQUE",
            alphaCutoff=0.5 if mat.alpha_tested else None,
            doubleSided=False,  # cards already carry both windings
        )
        tm = trimesh.Trimesh(P, I, vertex_normals=N, process=False,
                             visual=trimesh.visual.TextureVisuals(uv=UV, material=material))
        tms.add_geometry(tm, node_name=mat_name, geom_name=mat_name)
    data = tms.export(file_type="glb")
    Path(path).write_bytes(data)
    return len(data)
