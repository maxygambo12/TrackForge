"""Give an already-built track its draw distances, without rebuilding it.

    python -m app.tools.set_lods <track_id> [<track_id> ...]     (run from backend/)
    python -m app.tools.set_lods --all

Tracks built before draw distances existed draw every tree, sign and guardrail at any
distance, which makes long routes run slowly in Assetto Corsa. This writes the same draw
distances new builds get (app/export/lods.py) straight into the KN5 files: in TrackForge's
build folder and in the installed copy under Assetto Corsa. Only the 8 lod bytes of each mesh
change. Close Assetto Corsa first.
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.config import AC_INSTALL_PATH, BUILDS_DIR  # noqa: E402
from app.export.kn5_reader import read_kn5  # noqa: E402
from app.export.lods import lod_out_for  # noqa: E402


def patch_kn5(path: Path) -> tuple[int, int]:
    """(meshes given a draw distance, meshes in the file)."""
    kn = read_kn5(path, load_geometry=False)
    changes = []
    meshes = 0
    for node in kn.root.walk():
        if node.cls != 2:
            continue
        meshes += 1
        want = lod_out_for(node.name)
        if want and abs(node.lod[1] - want) > 1e-3:
            changes.append((node.lod_offset, want))
    if changes:
        with open(path, "r+b") as f:
            for off, want in changes:
                f.seek(off)
                f.write(struct.pack("<ff", 0.0, want))
    return len(changes), meshes


def track_kn5s(track_id: str) -> list[Path]:
    out, seen = [], set()
    for root in (BUILDS_DIR / track_id / "track" / track_id, AC_INSTALL_PATH / "content" / "tracks" / track_id):
        if not root.exists():
            continue
        for p in sorted(root.glob("*.kn5")):
            real = os.path.realpath(p)
            if real not in seen:  # an install may link to the build folder
                seen.add(real)
                out.append(p)
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    ids = sorted(d.name for d in BUILDS_DIR.iterdir() if d.is_dir() and not d.name.startswith("_")) \
        if argv == ["--all"] else argv
    for tid in ids:
        files = track_kn5s(tid)
        if not files:
            print(f"{tid}: no KN5 files found")
            continue
        for p in files:
            try:
                n, m = patch_kn5(p)
                print(f"{tid}: {p}: draw distances set on {n} of {m} meshes")
            except PermissionError:
                print(f"{tid}: {p}: in use - close Assetto Corsa and run this again")
    return 0


if __name__ == "__main__":
    sys.exit(main())
