"""Install a built track into Assetto Corsa, and zip it for sharing."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

MARKER = "trackforge.json"


class InstallError(RuntimeError):
    pass


def install_track(src: Path, track_id: str, ac_root: Path) -> Path:
    tracks = Path(ac_root) / "content" / "tracks"
    if not tracks.is_dir():
        raise InstallError(f"Assetto Corsa tracks folder not found: {tracks}. Set AC_INSTALL_PATH in .env.")
    if not (Path(src) / MARKER).exists():
        raise InstallError("Build output is incomplete; rebuild the track first.")
    dest = tracks / track_id
    if dest.exists():
        if not (dest / MARKER).exists():
            # Never overwrite a track we didn't create.
            raise InstallError(f"A track named '{track_id}' already exists in Assetto Corsa and was not made by "
                               "TrackForge. Rename your track and rebuild.")
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest


def uninstall_track(track_id: str, ac_root: Path) -> bool:
    dest = Path(ac_root) / "content" / "tracks" / track_id
    if dest.exists() and (dest / MARKER).exists():
        shutil.rmtree(dest)
        return True
    return False


def is_installed(track_id: str, ac_root: Path) -> bool:
    return (Path(ac_root) / "content" / "tracks" / track_id / MARKER).exists()


def zip_track(src: Path, track_id: str, zip_path: Path) -> Path:
    """Zip as content/tracks/<id>/... so it can be extracted into the AC root or dropped on Content Manager."""
    tmp = zip_path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(Path(src).rglob("*")):
            if f.is_file():
                z.write(f, Path("content/tracks") / track_id / f.relative_to(src))
    tmp.replace(zip_path)
    return zip_path
