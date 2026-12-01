"""Zero-dependency deterministic synthetic PNG generator for multimodal vision benchmarks.

Generates valid 8-bit RGB (color type 2) PNG images using only Python's standard
library (`struct`, `zlib`, `base64`, `hashlib`). Each image combines seeded 2D
color gradients, geometric grid lines, colored block regions, and deterministic
pixel texture so vision encoders (ViTs) and PNG decoders perform realistic work
without external image libraries or dataset downloads.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import struct
import threading
import zlib

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Precompute 256 byte-shift lookup tables once (64 KB total) so per-row 2D
# color gradients run at C speed via `bytes.translate`.
_ADD_TABLES: tuple[bytes, ...] = tuple(
    bytes((i + shift) & 0xFF for i in range(256)) for shift in range(256)
)

_DATA_URI_CACHE_MAX = 64
_DATA_URI_CACHE: OrderedDict[tuple[int, int, int], str] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _expand_seeded_bytes(seed_digest: bytes, length: int, tag: bytes) -> bytes:
    """Deterministically expand a seed digest into `length` high-entropy bytes."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(
            hashlib.blake2b(
                seed_digest + tag + counter.to_bytes(4, "little"),
                digest_size=64,
            ).digest()
        )
        counter += 1
    return bytes(out[:length])


def generate_synthetic_png_bytes(seed: int, width: int = 512, height: int = 512) -> bytes:
    """Generate a deterministic 8-bit RGB PNG image with rich visual texture.

    Combines seeded 2D gradients, colored rectangular regions, crisp geometric
    grid lines, and high-frequency seeded pixel variation.
    """
    w = int(width)
    h = int(height)
    if w < 1 or h < 1:
        raise ValueError(f"PNG dimensions must be >= 1, got {w}x{h}")

    seed_int = int(seed)
    digest = hashlib.blake2b(
        f"tokbench-png:{seed_int}:{w}:{h}".encode("utf-8"),
        digest_size=32,
    ).digest()

    # Seeded gradient slopes, phase offsets, and grid parameters
    r0, g0, b0 = digest[0], digest[1], digest[2]
    rx_step = (digest[3] & 0x03) + 1
    gx_step = (digest[4] & 0x03) + 1
    bx_step = (digest[5] & 0x03) + 1
    ry_step = (digest[6] & 0x03) + 1
    gy_step = (digest[7] & 0x03) + 1
    by_step = (digest[8] & 0x03) + 1
    grid_step = max(16, 32 + (digest[9] & 0x1F))

    # High-frequency seeded texture strips (2x width so each row can slice with
    # a unique phase shift without repeating vertical stripes).
    noise_r = _expand_seeded_bytes(digest, w + 128, b"nr")
    noise_g = _expand_seeded_bytes(digest, w + 128, b"ng")
    noise_b = _expand_seeded_bytes(digest, w + 128, b"nb")

    # Build base horizontal gradient + micro-texture strips per channel (only `w` ops).
    r_base = bytes(
        (r0 + ((x * rx_step * 255) // max(1, w)) + (noise_r[x] & 0x1F)) & 0xFF
        for x in range(w)
    )
    g_base = bytes(
        (g0 + ((x * gx_step * 255) // max(1, w)) + (noise_g[x] & 0x1F)) & 0xFF
        for x in range(w)
    )
    b_base = bytes(
        (b0 + (((w - 1 - x) * bx_step * 255) // max(1, w)) + (noise_b[x] & 0x1F)) & 0xFF
        for x in range(w)
    )
    # Doubled strips allow fast O(width) C-level horizontal scrolling per row.
    r_base2 = r_base + r_base
    g_base2 = g_base + g_base
    b_base2 = b_base + b_base

    # Seeded colored geometric block regions (4-6 crisp rectangles with subtle internal texture)
    num_blocks = 4 + (digest[10] % 3)
    blocks: list[tuple[int, int, int, int, bytes]] = []
    block_noise = _expand_seeded_bytes(digest, w * 3 + 64, b"blk")
    for bi in range(num_blocks):
        bd = hashlib.blake2b(digest + bytes((bi, 0x5A)), digest_size=16).digest()
        bw = max(8, min(w, (w // 8) + ((bd[0] * w) // 768)))
        bh = max(8, min(h, (h // 8) + ((bd[1] * h) // 768)))
        x0 = (int.from_bytes(bd[2:4], "little") % max(1, w - bw + 1)) if w > bw else 0
        y0 = (int.from_bytes(bd[4:6], "little") % max(1, h - bh + 1)) if h > bh else 0
        br, bg, bb = bd[6], bd[7], bd[8]
        # Build one textured RGB scanline for this block
        blk_line = bytearray(bw * 3)
        blk_line[0::3] = bytes((br ^ (block_noise[i] & 0x1F)) & 0xFF for i in range(bw))
        blk_line[1::3] = bytes((bg ^ (block_noise[i + 17] & 0x1F)) & 0xFF for i in range(bw))
        blk_line[2::3] = bytes((bb ^ (block_noise[i + 37] & 0x1F)) & 0xFF for i in range(bw))
        blocks.append((y0, y0 + bh, x0 * 3 + 1, (x0 + bw) * 3 + 1, bytes(blk_line)))

    # Crisp horizontal grid line template
    grid_r = (255 - r0) & 0xFF
    grid_g = (255 - g0) & 0xFF
    grid_b = (255 - b0) & 0xFF
    hgrid_row = bytearray(1 + w * 3)
    hgrid_row[0] = 0
    hgrid_row[1::3] = bytes([grid_r]) * w
    hgrid_row[2::3] = bytes([grid_g]) * w
    hgrid_row[3::3] = bytes([grid_b]) * w

    # Vertical grid line strided slice metadata
    vgrid_step_bytes = grid_step * 3
    vgrid_count = (w + grid_step - 1) // grid_step
    vgrid_r_fill = bytes([grid_r]) * vgrid_count
    vgrid_g_fill = bytes([grid_g]) * vgrid_count
    vgrid_b_fill = bytes([grid_b]) * vgrid_count

    stride = 1 + w * 3
    raw = bytearray(stride * h)
    add_tables = _ADD_TABLES
    h_div = max(1, h)
    row_buf = bytearray(stride)
    row_buf[0] = 0

    for y in range(h):
        row_off = y * stride
        if y % grid_step == 0:
            raw[row_off : row_off + stride] = hgrid_row
            continue

        # Smooth 2D channel shift + gentle per-row phase scroll for diagonal texture
        r_shift = ((y * ry_step * 255) // h_div) & 0xFF
        g_shift = ((y * gy_step * 255) // h_div) & 0xFF
        b_shift = ((y * by_step * 255) // h_div) & 0xFF
        x_rot = (y * 3 + (noise_r[y & 0x7F] & 0x07)) % w

        row_buf[1::3] = r_base2[x_rot : x_rot + w].translate(add_tables[r_shift])
        row_buf[2::3] = g_base2[x_rot : x_rot + w].translate(add_tables[g_shift])
        row_buf[3::3] = b_base2[x_rot : x_rot + w].translate(add_tables[b_shift])

        # Overlay colored geometric blocks
        for y0, y1, bx0, bx1, blk_bytes in blocks:
            if y0 <= y < y1:
                row_buf[bx0:bx1] = blk_bytes

        # Overlay crisp vertical grid lines
        row_buf[1::vgrid_step_bytes] = vgrid_r_fill
        row_buf[2::vgrid_step_bytes] = vgrid_g_fill
        row_buf[3::vgrid_step_bytes] = vgrid_b_fill

        raw[row_off : row_off + stride] = row_buf

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(memoryview(raw), level=1)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def generate_synthetic_png_data_uri(seed: int, width: int = 512, height: int = 512) -> str:
    """Return a cached `data:image/png;base64,...` URI for `(seed, width, height)`."""
    key = (int(seed), int(width), int(height))
    with _CACHE_LOCK:
        cached = _DATA_URI_CACHE.get(key)
        if cached is not None:
            _DATA_URI_CACHE.move_to_end(key)
            return cached

    png_bytes = generate_synthetic_png_bytes(key[0], key[1], key[2])
    uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

    with _CACHE_LOCK:
        _DATA_URI_CACHE[key] = uri
        _DATA_URI_CACHE.move_to_end(key)
        while len(_DATA_URI_CACHE) > _DATA_URI_CACHE_MAX:
            _DATA_URI_CACHE.popitem(last=False)
    return uri
