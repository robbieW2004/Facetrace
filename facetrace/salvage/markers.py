"""Damage tolerant JPEG marker parser.

A normal parser walks from segment to segment and gives up at the first bad
length. This one scans the whole file for every segment that validates on its
own, so one destroyed segment does not hide the ones behind it.
"""

import re
import struct
from dataclasses import dataclass, field

import numpy as np

SOF_BASELINE = 0xC0
SOF_EXTENDED = 0xC1
SOF_PROGRESSIVE = 0xC2
SOF_LOSSLESS = 0xC3

_SOI, _EOI, _SOS, _DQT, _DHT, _DRI, _APP1, _APP14 = 0xD8, 0xD9, 0xDA, 0xDB, 0xC4, 0xDD, 0xE1, 0xEE
_SOFS = (SOF_BASELINE, SOF_EXTENDED, SOF_PROGRESSIVE, SOF_LOSSLESS)

_MARKER = re.compile(rb"\xff[\xc0-\xc4\xd8\xd9\xda\xdb\xdd\xe1\xee]")

# Position in the zigzag sequence -> position in the 8x8 block.
ZIGZAG = np.array(
    sorted(range(64), key=lambda n: (n // 8 + n % 8, n // 8 if (n // 8 + n % 8) % 2 else n % 8))
)

# Tables from Annex K of the JPEG standard. Most cameras use these Huffman
# tables unchanged. Quantisation tables are in zigzag order.
STD_QUANT = (
    np.frombuffer(
        bytes.fromhex(
            "100b0c0e0c0a100e0d0e1211101318281a181616183123251d283a333d3c3933"
            "383740485c4e404457453738506d51575f626768673e4d71797064785c656763"
        ),
        np.uint8,
    ).astype(np.int64),
    np.frombuffer(
        bytes.fromhex("1112121815182f1a1a2f634238426363" + "63" * 48), np.uint8
    ).astype(np.int64),
)
STD_DC = (
    bytes.fromhex("00010501010101010100000000000000" "000102030405060708090a0b"),
    bytes.fromhex("00030101010101010101010000000000" "000102030405060708090a0b"),
)
STD_AC = (
    bytes.fromhex(
        "0002010303020403050504040000017d01020300041105122131410613516107"
        "227114328191a1082342b1c11552d1f02433627282090a161718191a25262728"
        "292a3435363738393a434445464748494a535455565758595a63646566676869"
        "6a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7"
        "a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2"
        "e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa"
    ),
    bytes.fromhex(
        "0002010204040304070504040001027700010203110405213106124151076171"
        "1322328108144291a1b1c109233352f0156272d10a162434e125f11718191a26"
        "2728292a35363738393a434445464748494a535455565758595a636465666768"
        "696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5"
        "a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9da"
        "e2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9fa"
    ),
)


@dataclass
class Sof:
    kind: int
    precision: int
    width: int
    height: int
    ids: tuple
    sampling: tuple  # ((h, v), ...) per component
    quant_ids: tuple


@dataclass
class Frame:
    """Everything that belongs to one JPEG image inside a file."""

    start: int
    end: int = 0
    body: int = 0  # first byte after the last header segment
    dqt: dict = field(default_factory=dict)  # id -> 64 values, zigzag order
    dht: dict = field(default_factory=dict)  # (0 for DC or 1 for AC, id) -> counts + symbols
    dri: int = 0
    sof: "Sof | None" = None
    scan_ids: tuple = ()
    scan_tables: tuple = ()  # ((dc id, ac id), ...) in scan order
    scan_start: "int | None" = None
    breaks: list = field(default_factory=list)  # later segments, in progressive files
    eois: list = field(default_factory=list)
    exif: "bytes | None" = None
    adobe: "int | None" = None

    @property
    def area(self) -> int:
        return self.sof.width * self.sof.height if self.sof else 0

    @property
    def has_anything(self) -> bool:
        return bool(self.dqt or self.dht or self.sof or self.exif or self.scan_start is not None)


def _payload(data: bytes, at: int) -> "bytes | None":
    if at + 4 > len(data):
        return None
    (length,) = struct.unpack_from(">H", data, at + 2)
    if length < 2 or at + 2 + length > len(data):
        return None
    return data[at + 4 : at + 2 + length]


def _parse_dqt(seg: bytes) -> "dict | None":
    out, pos = {}, 0
    while pos < len(seg):
        wide, ident = seg[pos] >> 4, seg[pos] & 15
        size = 64 * (wide + 1)
        if wide > 1 or ident > 3 or pos + 1 + size > len(seg):
            return None
        values = np.frombuffer(seg, ">u2" if wide else np.uint8, 64, pos + 1).astype(np.int64)
        if not values.all():
            return None
        out[ident] = values
        pos += 1 + size
    return out or None


def _parse_dht(seg: bytes) -> "dict | None":
    out, pos = {}, 0
    while pos < len(seg):
        kind, ident = seg[pos] >> 4, seg[pos] & 15
        if kind > 1 or ident > 3 or pos + 17 > len(seg):
            return None
        counts = seg[pos + 1 : pos + 17]
        total = sum(counts)
        # The codes must fit in the 16 bit code space.
        space = sum(n << (15 - i) for i, n in enumerate(counts))
        if not 0 < total <= 256 or space > 65536 or pos + 17 + total > len(seg):
            return None
        symbols = seg[pos + 17 : pos + 17 + total]
        if kind == 0 and max(symbols) > 16:
            return None
        out[(kind, ident)] = counts + symbols
        pos += 17 + total
    return out or None


def _parse_sof(kind: int, seg: bytes) -> "Sof | None":
    if len(seg) < 9 or len(seg) != 6 + 3 * seg[5] or not 1 <= seg[5] <= 4:
        return None
    precision, height, width, count = struct.unpack_from(">BHHB", seg)
    ids, sampling, quant_ids = [], [], []
    for i in range(count):
        ident, hv, tq = seg[6 + 3 * i : 9 + 3 * i]
        h, v = hv >> 4, hv & 15
        if not (1 <= h <= 4 and 1 <= v <= 4) or tq > 3 or ident in ids:
            return None
        ids.append(ident)
        sampling.append((h, v))
        quant_ids.append(tq)
    if width == 0 or not 2 <= precision <= 16 or (kind != SOF_LOSSLESS and precision not in (8, 12)):
        return None
    return Sof(kind, precision, width, height, tuple(ids), tuple(sampling), tuple(quant_ids))


def _parse_sos(seg: bytes, sof: "Sof | None") -> "tuple | None":
    if not seg or not 1 <= seg[0] <= 4 or len(seg) != 4 + 2 * seg[0]:
        return None
    ids = tuple(seg[1 + 2 * i] for i in range(seg[0]))
    tables = tuple((seg[2 + 2 * i] >> 4, seg[2 + 2 * i] & 15) for i in range(seg[0]))
    if any(td > 3 or ta > 3 for td, ta in tables) or len(set(ids)) != len(ids):
        return None
    if sof is not None and not set(ids) <= set(sof.ids):
        return None
    if seg[-3] > 63 or seg[-2] > 63 or seg[-3] > seg[-2]:
        # Lossless JPEG uses these two bytes for something else.
        if sof is None or sof.kind != SOF_LOSSLESS:
            return None
    return ids, tables


def _starts_new_image(cur: Frame, code: int) -> bool:
    """True if a table seen after scan data belongs to the next image."""
    if cur.eois or code in _SOFS or cur.sof is None:
        return True
    if cur.sof.kind == SOF_PROGRESSIVE:
        return False
    return len(cur.scan_ids) >= len(cur.sof.ids)


def parse_frames(data: bytes) -> "list[Frame]":
    """Find every JPEG image in *data*, including thumbnails and fragments."""
    frames: list[Frame] = []
    exif = None
    cur = Frame(start=0)
    pos = 0

    def close(at: int) -> None:
        cur.end = at
        if cur.has_anything:
            frames.append(cur)

    while (m := _MARKER.search(data, pos)) is not None:
        at = m.start()
        code = data[at + 1]
        pos = at + 2

        if code == _SOI:
            if data[at + 2 : at + 3] != b"\xff":
                continue
            # A thumbnail inside a header may share the EXIF block. An image
            # that follows scan data is a different picture and must not.
            if cur.scan_start is not None:
                exif = None
            close(at)
            cur = Frame(start=at, exif=exif)
            continue
        if code == _EOI:
            # Not proof of the end: random foreign data contains FF D9 too.
            if cur.scan_start is not None:
                cur.eois.append(at)
            continue

        seg = _payload(data, at)
        if seg is None:
            continue
        end = at + 4 + len(seg)

        if code == _APP1:
            if seg[:6] == b"Exif\0\0":
                exif = seg
                if cur.scan_start is None:
                    cur.exif = seg
                    cur.body = end
            continue  # not skipped, so a thumbnail inside is found as well
        if code == _APP14:
            if seg[:5] == b"Adobe" and len(seg) >= 12 and cur.scan_start is None:
                cur.adobe = seg[11]
            continue

        if code == _SOS:
            parsed = _parse_sos(seg, cur.sof)
            if parsed is None:
                continue
            if cur.scan_start is not None:
                if not _starts_new_image(cur, code):
                    cur.breaks.append(at)
                    pos = end
                    continue
                close(at)
                cur = Frame(start=at, exif=exif)
            cur.scan_ids, cur.scan_tables = parsed
            cur.scan_start = cur.body = pos = end
            continue

        if code == _DQT:
            parsed = _parse_dqt(seg)
        elif code == _DHT:
            parsed = _parse_dht(seg)
        elif code == _DRI:
            parsed = struct.unpack(">H", seg) if len(seg) == 2 else None
        else:
            parsed = _parse_sof(code, seg)
        if parsed is None:
            continue

        if cur.scan_start is not None:
            if _starts_new_image(cur, code):
                close(at)
                cur = Frame(start=at, exif=exif)
            else:
                cur.breaks.append(at)
                pos = end
                continue
        if code == _DQT:
            cur.dqt.update(parsed)
        elif code == _DHT:
            cur.dht.update(parsed)
        elif code == _DRI:
            cur.dri = parsed[0]
        else:
            cur.sof = parsed
        cur.body = pos = end

    close(len(data))
    return frames
