"""Rebuild PNG images from damaged files.

Checksums are ignored, the pixel data is unpacked up to the point of damage,
and a clean file is built from what came out.
"""

import re
import struct
import zlib

import numpy as np
from PIL import Image

from .jpeg import MAX_PIXELS, Picture, open_tolerant
from .layout import MISSING_COLOR

SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_DEPTHS = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
_CHUNK_NAME = re.compile(rb"[A-Za-z]{4}")
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def looks_like_png(data: bytes) -> bool:
    return data[:4] == b"\x89PNG" or b"IHDR" in data[:4096] or b"IDAT" in data[:65536]


def _find_header(data: bytes):
    at = data.find(b"IHDR")
    while at >= 0:
        if at + 17 <= len(data):
            w, h, depth, color, method, filters, interlace = struct.unpack_from(">IIBBBBB", data, at + 4)
            if (
                depth in _DEPTHS.get(color, ())
                and method == 0 and filters == 0 and interlace < 2
                and 0 < w and 0 < h and w * h <= MAX_PIXELS
            ):
                return w, h, depth, color, interlace
        at = data.find(b"IHDR", at + 4)
    return None


def _find_chunk(data: bytes, name: bytes, most: int) -> "bytes | None":
    at = data.find(name)
    if at < 4:
        return None
    (length,) = struct.unpack_from(">I", data, at - 4)
    return data[at + 4 : at + 4 + length] if 0 < length <= most else None


def _pixel_stream(data: bytes) -> bytes:
    """Join all IDAT chunks, also when their length fields are damaged."""
    parts = []
    at = data.find(b"IDAT")
    while at >= 0:
        body = at + 4
        length = struct.unpack_from(">I", data, at - 4)[0] if at >= 4 else len(data)
        end = body + length
        # A sound chunk is followed by its checksum and the next chunk.
        if end + 4 == len(data) or _CHUNK_NAME.fullmatch(data[end + 8 : end + 12]):
            parts.append(data[body:end])
            at = data.find(b"IDAT", end)
            continue
        following = data.find(b"IDAT", body)
        parts.append(data[body : following - 8] if following >= 0 else data[body:])
        at = following
    return b"".join(parts)


def _unpack(stream: bytes, most: "int | None") -> "tuple[bytes, bool]":
    """Inflate until the end or the first error. Returns (bytes, complete)."""
    # Raw mode skips the zlib header and checksum, so neither can get in the way.
    inflater = zlib.decompressobj(-15)
    out = bytearray()
    try:
        for i in range(2, len(stream), 256):
            out += inflater.decompress(stream[i : i + 256])
            if inflater.eof or (most is not None and len(out) >= most):
                break
    except zlib.error:
        return bytes(out), False
    return bytes(out), inflater.eof


def _row_bytes(width: int, depth: int, color: int) -> int:
    return (width * _CHANNELS[color] * depth + 7) // 8 + 1


def _guess_header(raw: bytes, complete: bool, has_palette: bool):
    """Derive the size from the data: every row starts with a filter byte 0 to 4."""
    for stride in range(17, min(len(raw) // 8, 65536 * 4)):
        if complete and len(raw) % stride:
            continue
        if max(raw[: stride * 12 : stride]) > 4 or max(raw[::stride]) > 4:
            continue
        height = -(-len(raw) // stride)
        options = [(3, 1)] if has_palette else [(2, 3), (6, 4), (0, 1)]
        options = [(color, (stride - 1) // n) for color, n in options if (stride - 1) % n == 0]
        if not options:
            continue
        # Several pixel formats can fit. Take the one with the most ordinary shape.
        color, width = min(options, key=lambda o: abs(np.log(o[1] / height)))
        return width, height, 8, color, 0
    return None


def _chunk(name: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))


def _passes(width: int, height: int, interlace: int):
    """(width, height) of every pass that contains pixels."""
    if not interlace:
        return [(width, height)]
    sizes = [(-(-(width - x) // dx), -(-(height - y) // dy)) for x, y, dx, dy in _ADAM7]
    return [(w, h) for w, h in sizes if w > 0 and h > 0]


def salvage_png(data: bytes) -> "Picture | None":
    stream = _pixel_stream(data)
    if len(stream) < 8:
        return None
    notes, guessed = [], False
    palette = _find_chunk(data, b"PLTE", 768)
    header = _find_header(data)
    if header is None:
        raw, complete = _unpack(stream, None)
        header = _guess_header(raw, complete, palette is not None)
        if header is None:
            return None
        guessed = True
        notes.append(f"PNG header lost, size derived from the data: {header[0]} x {header[1]}")
    width, height, depth, color, interlace = header
    passes = [(_row_bytes(w, depth, color), h) for w, h in _passes(width, height, interlace)]
    size = sum(stride * rows for stride, rows in passes)
    if not guessed:
        raw, _ = _unpack(stream, size)
    if not raw:
        return None

    fraction = min(1.0, len(raw) / size)
    pixels = np.zeros(size, np.uint8)
    pixels[: min(size, len(raw))] = np.frombuffer(raw[:size], np.uint8)
    at = 0
    for stride, rows in passes:  # an invalid filter byte would stop the decoder
        filters = pixels[at : at + stride * rows : stride]
        filters[filters > 4] = 0
        at += stride * rows

    clean = SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace))
    if color == 3:
        if palette is None or len(palette) % 3:
            palette = bytes(v for i in range(256) for v in (i, i, i))
            notes.append("Palette lost, shown in grey")
        clean += _chunk(b"PLTE", palette)
    alpha = _find_chunk(data, b"tRNS", 256)
    if alpha and color in (0, 2, 3):
        clean += _chunk(b"tRNS", alpha)
    clean += _chunk(b"IDAT", zlib.compress(pixels.tobytes(), 1)) + _chunk(b"IEND", b"")

    image = open_tolerant(clean)
    if image is None:
        return None
    if image.mode.startswith("I"):  # 16 bit grey
        image = Image.fromarray((np.asarray(image).astype(np.int64) >> 8).astype(np.uint8))
    image = image.convert("RGBA" if "A" in image.mode or "transparency" in image.info else "RGB")
    if fraction < 0.9999:
        notes.append("Data is damaged or stops early, the rest of the image is lost")
        if not interlace:
            rows = len(raw) // passes[0][0]
            fill = MISSING_COLOR + ((255,) if image.mode == "RGBA" else ())
            image.paste(fill, (0, rows, width, height))
    return Picture(image, fraction, len(stream), notes, None, guessed)
