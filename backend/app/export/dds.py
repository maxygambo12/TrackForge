"""Tiny DDS writer: DXT1 (BC1) with full mip chain, and uncompressed BGRA8 with mips.

The DXT1 encoder is a vectorised bounding-box/range-fit encoder: per 4x4 block it
takes the inset min/max colours as endpoints and picks the nearest of the four
palette entries by projection onto the endpoint line. Quality is plenty for
satellite imagery and procedural textures.
"""
from __future__ import annotations

import struct

import numpy as np
from PIL import Image

DDSD_CAPS, DDSD_HEIGHT, DDSD_WIDTH, DDSD_PITCH = 0x1, 0x2, 0x4, 0x8
DDSD_PIXELFORMAT, DDSD_MIPMAPCOUNT, DDSD_LINEARSIZE = 0x1000, 0x20000, 0x80000
DDPF_ALPHAPIXELS, DDPF_FOURCC, DDPF_RGB = 0x1, 0x4, 0x40
DDSCAPS_COMPLEX, DDSCAPS_TEXTURE, DDSCAPS_MIPMAP = 0x8, 0x1000, 0x400000


def _mips(img: Image.Image) -> list[Image.Image]:
    out = [img]
    w, h = img.size
    while w > 1 or h > 1:
        w, h = max(1, w // 2), max(1, h // 2)
        out.append(out[-1].resize((w, h), Image.BOX))
    return out


def _header(w, h, mips, linear_size, pf: bytes, flags_extra: int) -> bytes:
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT | flags_extra
    caps = DDSCAPS_TEXTURE | (DDSCAPS_MIPMAP | DDSCAPS_COMPLEX if mips > 1 else 0)
    hdr = struct.pack("<7I", 124, flags, h, w, linear_size, 0, mips) + b"\0" * 44
    hdr += pf + struct.pack("<5I", caps, 0, 0, 0, 0)
    assert len(hdr) == 124
    return b"DDS " + hdr


def _to565(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.rint(c), 0, 255).astype(np.uint32)
    return ((c[..., 0] >> 3) << 11) | ((c[..., 1] >> 2) << 5) | (c[..., 2] >> 3)


def _from565(v: np.ndarray) -> np.ndarray:
    r = (v >> 11) & 31
    g = (v >> 5) & 63
    b = v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float32)


def encode_bc1(rgb: np.ndarray) -> bytes:
    """(H, W, 3) uint8 -> BC1 block data. Pads to multiples of 4."""
    h, w = rgb.shape[:2]
    ph, pw = (h + 3) // 4 * 4, (w + 3) // 4 * 4
    if (ph, pw) != (h, w):
        rgb = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    by, bx = ph // 4, pw // 4
    out = np.empty((by, bx, 2), dtype=np.uint32)  # [colors(c0|c1<<16), indices]
    strip = max(1, 65536 // max(1, bx))  # block rows per batch (bounded memory)
    for r0 in range(0, by, strip):
        r1 = min(by, r0 + strip)
        blk = rgb[r0 * 4:r1 * 4].reshape(r1 - r0, 4, bx, 4, 3).transpose(0, 2, 1, 3, 4)
        blk = blk.reshape(-1, 16, 3).astype(np.float32)
        # endpoints along each block's principal colour axis (power iteration on the covariance)
        mean = blk.mean(1)
        cen = blk - mean[:, None, :]
        cov = np.einsum("nki,nkj->nij", cen, cen)
        v = np.ones((len(blk), 3), np.float32)
        for _ in range(6):
            v = np.einsum("nij,nj->ni", cov, v)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        proj = np.einsum("nki,ni->nk", cen, v)
        lo, hi = proj.min(1), proj.max(1)
        inset = (hi - lo) / 16.0
        mx = mean + v * (hi - inset)[:, None]
        mn = mean + v * (lo + inset)[:, None]
        c0, c1 = _to565(mx), _to565(mn)
        swap = c0 < c1
        c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
        p0, p1 = _from565(c0), _from565(c1)
        d = p0 - p1
        dd = (d * d).sum(-1)
        t = ((blk - p1[:, None, :]) * d[:, None, :]).sum(-1) / np.maximum(dd, 1e-6)[:, None]
        # t: 1 -> p0 (idx 0), 2/3 -> idx 2, 1/3 -> idx 3, 0 -> p1 (idx 1)
        idx = np.where(t >= 5 / 6, 0, np.where(t >= 0.5, 2, np.where(t >= 1 / 6, 3, 1))).astype(np.uint32)
        idx[c0 == c1] = 0
        shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
        packed = np.bitwise_or.reduce(idx << shifts, axis=1)
        o = out[r0:r1].reshape(-1, 2)
        o[:, 0] = c0 | (c1 << 16)
        o[:, 1] = packed
    return out.astype("<u4").tobytes()


def decode_bc1(data: bytes, w: int, h: int) -> np.ndarray:
    """Reference decoder (used by tests)."""
    bx, by = (w + 3) // 4, (h + 3) // 4
    a = np.frombuffer(data[: bx * by * 8], dtype="<u4").reshape(by * bx, 2)
    c0, c1 = a[:, 0] & 0xFFFF, a[:, 0] >> 16
    p0, p1 = _from565(c0), _from565(c1)
    pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)
    four = (c0 > c1)[:, None]
    pal3 = np.stack([p0, p1, (p0 + p1) / 2, np.zeros_like(p0)], 1)
    pal = np.where(four[..., None], pal, pal3)
    idx = (a[:, 1:2] >> (np.arange(16, dtype=np.uint32) * 2)) & 3
    px = np.take_along_axis(pal, idx[..., None].astype(np.int64).repeat(3, -1), 1)
    img = px.reshape(by, bx, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(by * 4, bx * 4, 3)
    return np.clip(np.rint(img[:h, :w]), 0, 255).astype(np.uint8)


def dds_dxt1(img: Image.Image, mipmaps: bool = True) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    levels = _mips(img) if mipmaps else [img]
    pf = struct.pack("<2I4s5I", 32, DDPF_FOURCC, b"DXT1", 0, 0, 0, 0, 0)
    body = b"".join(encode_bc1(np.asarray(m)) for m in levels)
    return _header(w, h, len(levels), max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8, pf, DDSD_LINEARSIZE) + body


def dds_bgra(img: Image.Image, mipmaps: bool = True) -> bytes:
    img = img.convert("RGBA")
    w, h = img.size
    levels = _mips(img) if mipmaps else [img]
    pf = struct.pack("<2I4s5I", 32, DDPF_RGB | DDPF_ALPHAPIXELS, b"\0\0\0\0", 32,
                     0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    body = b"".join(np.asarray(m)[..., [2, 1, 0, 3]].tobytes() for m in levels)
    return _header(w, h, len(levels), w * 4, pf, DDSD_PITCH) + body
