"""Rebuild JPEG images from damaged files.

Order of attack for every file:

1. Images with a usable header are decoded with it. Lost tables come from the
   standard or from a donor, which is another file shot with the same camera.
2. Scan data without a header is decoded by trying known settings. The width
   follows from the content.
3. Embedded previews and thumbnails are recovered as a fallback.
"""

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

from . import bitstream as bs
from . import layout as lay
from .markers import (
    SOF_BASELINE,
    SOF_EXTENDED,
    SOF_LOSSLESS,
    SOF_PROGRESSIVE,
    STD_AC,
    STD_DC,
    Frame,
    parse_frames,
)

MAX_PIXELS = 300_000_000
HEADER_READ = 1 << 20  # enough for the header of any camera file
MIN_ORPHAN = 8192  # bytes; less scan data without a header is not worth a guess
MIN_MCUS = 100
SMALL = 700_000  # pixels; up to this size an embedded image counts as a thumbnail

_YCC = ((1, 1), (1, 1))
COMMON_SAMPLING = (
    ((2, 2), *_YCC),
    ((2, 1), *_YCC),
    ((1, 1), *_YCC),
    ((1, 2), *_YCC),
    ((1, 1),),
)


@dataclass
class Picture:
    image: Image.Image
    fraction: float  # part of the image area that was recovered
    used: int  # bytes of the file that went into it
    notes: list = field(default_factory=list)
    exif: "bytes | None" = None
    guessed: bool = False  # size or decoder settings are a guess
    embedded: bool = False

    @property
    def recovered_pixels(self) -> float:
        return self.image.width * self.image.height * self.fraction


@dataclass(frozen=True)
class Donor:
    """Decoder settings taken from a file with a good header."""

    name: str
    sampling: tuple
    dc: tuple
    ac: tuple
    quant: tuple
    width: int
    height: int
    dri: int
    rgb: bool

    @property
    def key(self):
        return self.sampling, self.dc, self.ac, self.quant, self.width, self.height, self.dri


# ---------------------------------------------------------------------------
# Donors
# ---------------------------------------------------------------------------


def _decodable(f: Frame) -> bool:
    """True if the own decoder can handle this kind of JPEG."""
    s = f.sof
    return (
        s is not None
        and s.kind in (SOF_BASELINE, SOF_EXTENDED)
        and s.precision == 8
        and len(s.ids) in (1, 3)
        and f.scan_ids == s.ids
    )


def _is_rgb(f: Frame) -> bool:
    return f.adobe == 0 or (f.adobe is None and f.sof is not None and f.sof.ids == (82, 71, 66))


def _own_tables(f: Frame):
    """Huffman tables per component, None where the file has none."""
    dc = [f.dht.get((0, td)) for td, _ in f.scan_tables]
    ac = [f.dht.get((1, ta)) for _, ta in f.scan_tables]
    return dc, ac


def _std_tables(count: int):
    return [STD_DC[min(c, 1)] for c in range(count)], [STD_AC[min(c, 1)] for c in range(count)]


def read_donor(path: Path) -> "Donor | None":
    """Read the settings of the largest image in *path*, if its header is good."""
    try:
        with open(path, "rb") as fh:
            data = fh.read(HEADER_READ)
        frames = [f for f in parse_frames(data) if _decodable(f)]
    except OSError:
        return None
    for f in sorted(frames, key=lambda f: -f.area):
        dc, ac = _own_tables(f)
        quant = [f.dqt.get(q) for q in f.sof.quant_ids]
        if None in dc or None in ac or any(q is None for q in quant) or not f.sof.height:
            continue
        if f.area > MAX_PIXELS:
            continue
        return Donor(
            path.name, f.sof.sampling, tuple(dc), tuple(ac),
            tuple(tuple(int(v) for v in q) for q in quant),
            f.sof.width, f.sof.height, f.dri, _is_rgb(f),
        )
    return None


def collect_donors(references, files, most: int = 12) -> "list[Donor]":
    """Donors from explicit references first, then the most common settings."""
    chosen = {}
    for path in references:
        if (donor := read_donor(path)) is not None:
            chosen.setdefault(donor.key, donor)
    found, counts = {}, {}
    for path in files:
        donor = read_donor(path)
        if donor is None or donor.width * donor.height < SMALL:
            continue
        found.setdefault(donor.key, donor)
        counts[donor.key] = counts.get(donor.key, 0) + 1
    for key in sorted(found, key=lambda k: -counts[k]):
        chosen.setdefault(key, found[key])
    return list(chosen.values())[:most]


# ---------------------------------------------------------------------------
# Shared steps
# ---------------------------------------------------------------------------


def _decode_scan(st, spec, dri, cap, start_known, width):
    """Returns (segments, number of foreign fragments removed)."""
    if dri and (st.has_restarts or (start_known and len(st.rst_at))):
        return bs.restart_segments(st, spec, dri, start_known), 0
    segments, _, joins = bs.linear_segments(st, spec, cap, start_known, width)
    return segments, joins


def _draw(segments, spec, quant, width, total):
    """Place segments and render. Returns (image, recovered fraction)."""
    placer = lay.Placer(segments, spec, quant, width, total)
    placer.run()
    end = total or max(s.pos + s.n for s in segments)
    height = -(-end // width)
    grid, filled = lay.assemble(segments, spec, width, height)
    return lay.render(grid, filled, spec, quant, width, height), float(filled.mean())


def _used_bytes(segments) -> int:
    return sum(s.bit_end - s.bit_start for s in segments) // 8


def _measure_width(segments, spec, quant):
    edges = [lay.Edges(s, spec, quant) for s in segments]
    return lay.find_width(segments, edges)


# ---------------------------------------------------------------------------
# Images with a header
# ---------------------------------------------------------------------------


def _choose_spec(f: Frame, st, donors, notes):
    """Fill the gaps in the header. Returns (spec, quant or None)."""
    sof = f.sof
    count = len(sof.ids)
    dc, ac = _own_tables(f)
    std_dc, std_ac = _std_tables(count)
    lost = None in dc or None in ac

    quant = [f.dqt.get(q) for q in sof.quant_ids]
    twins = [d for d in donors if d.sampling == sof.sampling]
    if any(q is None for q in quant):
        same_size = [d for d in twins if {d.width, d.height} == {sof.width, sof.height}]
        if same_size:
            quant = [np.array(q, np.int64) for q in same_size[0].quant]
            notes.append(f"Quantisation tables lost, taken from {same_size[0].name}")
        else:
            quant = None
            notes.append("Quantisation tables lost, contrast is estimated")

    def build(dc_tables, ac_tables):
        return bs.Spec(sof.sampling, dc_tables, ac_tables, quant, _is_rgb(f))

    own = build([a or b for a, b in zip(dc, std_dc)], [a or b for a, b in zip(ac, std_ac)])
    end, enough = st.next_stop(0)[0], own.need
    if f.dri and len(st.rst_at):
        end, enough = min(end, int(st.rst_at[0]) * 8), min(enough, f.dri)
    if not lost and own.count(st.buf, 0, end, enough)[0] >= enough:
        return own, quant

    # Samples from the whole scan decide, because its start may be overwritten.
    best, best_score = own, 1.5 * _score(st, own, True)
    source = "the JPEG standard" if lost else None
    options = [("the JPEG standard", std_dc, std_ac)] + [(d.name, d.dc, d.ac) for d in twins]
    for name, dc_tables, ac_tables in options:
        spec = build(dc_tables, ac_tables)
        score = _score(st, spec, True)
        if score > best_score and score > spec.need * 32:
            best, best_score, source = spec, score, name
    if source:
        notes.append(f"Huffman tables lost or damaged, taken from {source}")
    return best, quant


def decode_frame(data: bytes, f: Frame, donors) -> "Picture | None":
    """Decode one image that still has its frame header."""
    if not _decodable(f):
        return _decode_with_pillow(data, f)
    notes: list[str] = []
    sof = f.sof
    st = bs.Stream.from_file(data, f.scan_start, f.end)
    if st.size < 4:
        return None
    spec, quant = _choose_spec(f, st, donors, notes)
    width = -(-sof.width // (8 * spec.hmax))
    height = -(-sof.height // (8 * spec.vmax))
    total = width * height or None

    dri = f.dri
    if not dri and st.has_restarts:
        dri = bs.guess_restart_interval(st, spec)
        if dri:
            notes.append("Restart interval lost, measured from the data")
    segments, joins = _decode_scan(st, spec, dri, total or bs.UNLIMITED, True, width)
    if not segments:
        return None
    if joins:
        notes.append(f"Removed foreign data in {joins} place(s) and rejoined the image")
    if quant is None:
        quant = lay.estimate_quant(segments, spec)

    size = (sof.width, sof.height)
    guessed = False
    first = segments[0]
    if len(segments) == 1 and first.pos == 0 and first.valid.all():
        fixed = _check_size(st, spec, quant, first, width, total)
        if fixed:
            width, height = fixed
            total = width * height
            size = (width * spec.hmax * 8, height * spec.vmax * 8)
            guessed = True
            notes.append(f"Image size in the header was wrong, corrected to {size[0]} x {size[1]}")
            if first.n < total:
                segments, _ = _decode_scan(st, spec, dri, total, True, width)

    image, fraction = _draw(segments, spec, quant, width, total)
    if total:
        image = image.crop((0, 0, min(size[0], image.width), min(size[1], image.height)))
    elif sof.width < image.width:
        image = image.crop((0, 0, sof.width, image.height))
    if fraction < 0.995:
        if len(segments) > 1:
            notes.append(f"Reassembled from {len(segments)} separate pieces")
        elif first.pos == 0 and first.valid.all():
            notes.append("Data stops early, the rest of the image is not in this file")
    if f.start and not data[:2] == b"\xff\xd8":
        notes.append("Start of the file is damaged, image found further in")
    return Picture(image, fraction, _used_bytes(segments), notes, f.exif, guessed)


def _check_size(st, spec, quant, seg, width, total) -> "tuple[int, int] | None":
    """Return the real size in MCUs if the header contradicts the data."""
    if total is None:
        return None
    if seg.n == total:
        if seg.at_eoi:
            return None
        end, _, is_eoi = st.next_stop(seg.bit_end - 1)
        if is_eoi and end - seg.bit_end < 8:
            return None
        extra, _, _ = spec.count(st.buf, seg.bit_end, end, 4 * width)
        if extra < max(spec.need, 2 * width):
            return None
        n, _, _ = spec.count(st.buf, 0, end)
        seg = bs.extract(st, spec, 0, end, n)
    elif not seg.at_eoi:
        return None
    best, confidence, costs = _measure_width([seg], spec, quant)
    if not best or confidence < 0.4:
        best = width
    elif costs.get(width, float("inf")) <= 1.3 * costs[best]:
        best = width  # no clear reason to distrust the header
    if seg.n < best:
        return None
    return best, -(-seg.n // best)


# ---------------------------------------------------------------------------
# Scan data without a header
# ---------------------------------------------------------------------------


@dataclass
class _Option:
    label: "str | None"
    sampling: tuple
    dc: tuple
    ac: tuple
    donor: "Donor | None" = None


def _options(partial: "Frame | None", donors) -> "list[_Option]":
    out = []
    if partial is not None and partial.sof is not None:
        samplings = [partial.sof.sampling]
    else:
        samplings = list(COMMON_SAMPLING)
        for d in donors:
            if d.sampling not in samplings:
                samplings.append(d.sampling)

    own = None
    if partial is not None and {(0, 0), (1, 0)} <= set(partial.dht):
        dht = partial.dht
        own = (dht[0, 0], dht.get((0, 1), dht[0, 0])), (dht[1, 0], dht.get((1, 1), dht[1, 0]))
    for d in donors:
        if own is None and d.sampling in samplings:
            out.append(_Option(d.name, d.sampling, d.dc, d.ac, d))
    pairs = [own] if own else [((STD_DC[0], STD_DC[1]), (STD_AC[0], STD_AC[1]))]
    for sampling in samplings:
        for dc, ac in pairs:
            count = len(sampling)
            out.append(
                _Option(
                    None, sampling,
                    tuple(dc[min(c, 1)] for c in range(count)),
                    tuple(ac[min(c, 1)] for c in range(count)),
                    next((d for d in donors if d.sampling == sampling), None) if own else None,
                )
            )
    seen, unique = set(), []
    for o in out:
        key = (o.sampling, o.dc, o.ac)
        if key not in seen:
            seen.add(key)
            unique.append(o)
    return unique[:24]


def _score(st, spec, start_known: bool) -> float:
    """How many bits decode without error with these settings, on samples."""
    score = 0.0
    if start_known:
        _, stop, _ = spec.count(st.buf, 0, st.next_stop(0)[0], 4000)
        score += stop
    if st.has_restarts:
        starts, ends, _, _, stops = bs.count_restart_intervals(st, spec, False, 1 << 20)
        clean = ends - stops < 8
        return score + float((ends - starts)[clean].sum())
    for part in (0.15, 0.4, 0.65, 0.85):
        at = int(st.bits * part)
        hole = st.next_hole(at)
        if hole and hole[0] <= at:
            continue
        hit = spec.sync(st, at, min(at + bs.WINDOW, st.bits))
        if hit >= 0:
            _, stop, _ = spec.count(st.buf, hit, st.next_stop(hit)[0], 4000)
            score += stop - hit
    return score


def decode_orphan(data, lo, hi, partial, donors, forced_width) -> "Picture | None":
    """Decode scan data whose header is lost, or too damaged to use."""
    st = bs.Stream.from_file(data, lo, hi)
    if st.size < MIN_ORPHAN // 2:
        return None
    start_known = partial is not None and partial.scan_start == lo

    best, best_spec, best_score = None, None, 0.0
    for option in _options(partial, donors):
        spec = bs.Spec(option.sampling, option.dc, option.ac)
        score = _score(st, spec, start_known)
        if score > best_score:
            best, best_spec, best_score = option, spec, score
    if best is None:
        return None
    spec, donor = best_spec, best.donor

    dri = bs.guess_restart_interval(st, spec) if st.has_restarts else 0
    segments, _ = _decode_scan(st, spec, dri, bs.UNLIMITED, start_known, None)
    if sum(int(s.valid.sum()) for s in segments) < MIN_MCUS:
        return None
    if lay.luma_span(segments, spec) < 4:
        return None  # a repeating byte pattern, not a picture

    notes = ["Header lost, image rebuilt from raw scan data"]
    if best.label:
        notes.append(f"Decoder settings taken from {best.label}")
    quant = None
    if partial is not None and partial.dqt:
        ids = partial.sof.quant_ids if partial.sof else [min(c, 1) for c in range(len(spec.sampling))]
        tables = [partial.dqt.get(q) for q in ids]
        if all(t is not None for t in tables):
            quant = tables
    if quant is None and donor and lay.quant_is_plausible(segments, spec, donor.quant):
        quant = [np.array(q, np.int64) for q in donor.quant]
    if quant is None:
        quant = lay.estimate_quant(segments, spec)
        notes.append("Contrast and colour strength are estimated")

    # Width: given by the user, else what is left of the header, else the donor
    # if the content agrees, else measured.
    mcu_w, mcu_h = 8 * spec.hmax, 8 * spec.vmax
    size, total = None, None
    measured, confidence, costs = _measure_width(segments, spec, quant)
    width = measured
    if forced_width:
        width = -(-forced_width // mcu_w)
        notes.append(f"Width set by hand to {forced_width} pixels")
    elif partial is not None and partial.sof is not None:
        width, size = -(-partial.sof.width // mcu_w), (partial.sof.width, partial.sof.height)
    elif measured:
        # Portrait shots may be stored with width and height swapped.
        same = [d for d in donors if d.sampling == best.sampling]
        sizes = [(d.width, d.height) for d in same] + [(d.height, d.width) for d in same]
        for w, h in sizes:
            columns = -(-w // mcu_w)
            if columns in costs and costs[columns] <= 1.15 * costs[measured]:
                width, size = columns, (w, h)
                break
    if not width:
        return None
    if size and size[1]:
        total = width * -(-size[1] // mcu_h)
        if sum(s.n for s in segments) > total * 1.02:
            size, total = None, None
    if size is None and not forced_width:
        doubt = "" if confidence >= 0.4 else ", which is uncertain"
        notes.append(f"Width measured from the content: {width * mcu_w} pixels{doubt}")
    if not segments[0].absolute:
        notes.append("Overall brightness is estimated")

    image, fraction = _draw(segments, spec, quant, width, total)
    if size and total:
        image = image.crop((0, 0, min(size[0], image.width), min(size[1], image.height)))
    exif = partial.exif if partial is not None else None
    return Picture(image, fraction, _used_bytes(segments), notes, exif, guessed=True)


def _orphans(data: bytes, frames, good) -> "list[tuple]":
    """Byte ranges that may hold scan data without a usable header."""
    spans, taken = [], []
    for f in frames:
        if any(f is g for g in good) or (f.sof and f.sof.kind == SOF_LOSSLESS):
            taken.append((f.start, f.eois[0] + 2 if f.eois else f.end))
            continue
        lo = f.scan_start if f.scan_start is not None else f.body
        spans.append((lo, f.end, f))
        taken.append((f.start, f.end))
    pos = 0
    for a, b in sorted(taken) + [(len(data), len(data))]:
        if a > pos:
            spans.append((pos, a, None))
        pos = max(pos, b)
    spans = [s for s in spans if s[1] - s[0] >= MIN_ORPHAN]
    return sorted(spans, key=lambda s: s[0] - s[1])[:3]


# ---------------------------------------------------------------------------
# Pillow, for the kinds of JPEG that the own decoder does not cover
# ---------------------------------------------------------------------------


def open_tolerant(blob: bytes) -> "Image.Image | None":
    """Decode as much as Pillow can get out of *blob*."""
    before = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        image = Image.open(io.BytesIO(blob))
        if image.width * image.height > MAX_PIXELS:
            return None
        image.load()
        return image
    except Exception:  # Pillow raises many different types on corrupt input
        return None
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = before


def _filled_rows(image: Image.Image) -> float:
    """Fraction of rows above the flat grey area that libjpeg leaves at the end."""
    grey = np.asarray(image.convert("RGB"), np.int16)
    rows = np.flatnonzero((np.abs(grey - 128) > 2).any(axis=(1, 2)))
    return float(rows[-1] + 1) / image.height if len(rows) else 0.0


def _decode_with_pillow(data: bytes, f: Frame) -> "Picture | None":
    start = f.start + 2 if data[f.start : f.start + 2] == b"\xff\xd8" else f.start
    # A segment cut in half breaks the decoder, so retry with it removed.
    for end in [f.end] + f.breaks[:-4:-1]:
        image = open_tolerant(b"\xff\xd8" + data[start:end] + b"\xff\xd9")
        if image is None:
            continue
        fraction = _filled_rows(image)
        if fraction == 0:
            continue
        notes = []
        if not f.eois:
            if f.sof.kind == SOF_PROGRESSIVE:
                notes.append("Data stops early, so fine detail may be missing")
            else:
                notes.append("Data stops early")
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        return Picture(image, fraction, end - f.start, notes, f.exif)
    return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def salvage_jpeg(data: bytes, donors=(), forced_width=None, guess: bool = True):
    """Recover every JPEG image in *data*. Returns (pictures, errors), best first."""
    frames = parse_frames(data)
    good = [
        f for f in frames
        if f.sof is not None
        and f.scan_start is not None
        and f.sof.kind != SOF_LOSSLESS
        and f.area <= MAX_PIXELS
    ]
    pictures: list[Picture] = []
    errors: list[str] = []

    for f in sorted(good, key=lambda f: -f.area)[:8]:
        try:
            picture = decode_frame(data, f, donors)
        except Exception as exc:  # one bad image must not hide the others
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        if picture is None:
            continue
        picture.embedded = f.start > 0 and f.area < SMALL and len(data) > 4 * picture.used
        pictures.append(picture)
        if picture.fraction >= 0.995 and f.area >= SMALL:
            break

    # Large files where only a small image was found may still hold the data of
    # the main image.
    main = max((p for p in pictures if not p.embedded), key=lambda p: p.used, default=None)
    if guess and (main is None or main.used < 0.2 * len(data) and main.fraction < 0.995):
        for lo, hi, partial in _orphans(data, frames, good):
            try:
                picture = decode_orphan(data, lo, hi, partial, donors, forced_width)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            if picture is not None:
                pictures.append(picture)

    pictures.sort(key=lambda p: -p.recovered_pixels)
    return pictures, errors
