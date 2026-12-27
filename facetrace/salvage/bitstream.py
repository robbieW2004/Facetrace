"""Entropy decoding that survives damage.

libjpeg stops being useful once data is missing in the middle or the header is
gone. This decoder can start at any bit, reports the exact point where the data
stops making sense, and searches for the next point where it does again.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # still works, but far slower
    HAVE_NUMBA = False

    def njit(*_args, **_kwargs):
        return lambda func: func


SECTOR = 512  # smallest unit in which card data gets fragmented or overwritten
HOLE = 1024  # this many zero bytes in a row is erased storage, not image data
WINDOW = 12288  # bits; longer than one MCU, so a window always contains an MCU start
SYNC_SPAN = 32768 * 8  # bits between probes once the damage turns out to be large
MAX_SEGMENTS = 64
MAX_JOINS = 8
UNLIMITED = 1 << 40

BAD_CODE, OUT_OF_DATA = 1, 2  # status values of decode_run

_NO_COEFS = np.zeros((0, 64), np.int16)
_NO_MARKS = np.zeros(0, np.int64)


# ---------------------------------------------------------------------------
# Compiled inner loops
# ---------------------------------------------------------------------------


@njit(cache=True)
def _peek(buf, p):
    """Return the 16 bits that start at bit *p*."""
    i = p >> 3
    v = (np.int64(buf[i]) << 16) | (np.int64(buf[i + 1]) << 8) | np.int64(buf[i + 2])
    return (v >> (8 - (p & 7))) & 0xFFFF


@njit(cache=True)
def decode_run(buf, bit, endbit, layout, dc, ac, limit, pred, max_mcu, coefs, marks):
    """Decode MCUs from *bit* until *endbit*, *max_mcu* or the first error.

    Returns (complete MCUs, bit after the last complete MCU, status). *coefs*
    and *marks* may be empty when only the count is of interest.
    """
    nb = layout.shape[0]
    nc = pred.shape[0]
    lo = pred.copy()
    hi = pred.copy()
    save = pred.copy()
    store = coefs.shape[0] > 0
    p = bit
    n = 0
    while n < max_mcu:
        begin = p
        if n < marks.shape[0]:
            marks[n] = p
        for c in range(nc):
            save[c] = pred[c]
        bad = 0
        for b in range(nb):
            c = layout[b]
            e = dc[c, _peek(buf, p)]
            s = e & 255
            if e == 0 or s > 11:
                bad = BAD_CODE
                break
            p += e >> 8
            if s:
                x = _peek(buf, p) >> (16 - s)
                if x < (1 << (s - 1)):
                    x -= (1 << s) - 1
                p += s
                pred[c] += x
                lo[c] = min(lo[c], pred[c])
                hi[c] = max(hi[c], pred[c])
                # A brightness swing beyond black to white cannot be real.
                if hi[c] - lo[c] > limit[c]:
                    bad = BAD_CODE
                    break
            if store:
                coefs[n * nb + b, 0] = pred[c]
            k = 1
            while k < 64:
                if p > endbit:
                    bad = OUT_OF_DATA
                    break
                e = ac[c, _peek(buf, p)]
                if e == 0:
                    bad = BAD_CODE
                    break
                p += e >> 8
                s = e & 15
                r = (e & 255) >> 4
                if s == 0:
                    if r == 15:
                        k += 16
                        if k > 63:
                            bad = BAD_CODE
                            break
                        continue
                    if r > 0:
                        bad = BAD_CODE
                    break
                k += r
                if k > 63 or s > 10:
                    bad = BAD_CODE
                    break
                if store:
                    x = _peek(buf, p) >> (16 - s)
                    if x < (1 << (s - 1)):
                        x -= (1 << s) - 1
                    coefs[n * nb + b, k] = x
                p += s
                k += 1
            if bad == 0 and p > endbit:
                bad = OUT_OF_DATA
            if bad:
                break
        if bad:
            for c in range(nc):
                pred[c] = save[c]
            if store:
                for b in range(nb):
                    for k in range(64):
                        coefs[n * nb + b, k] = 0
            # An invalid code in the last bits is the padding, not damage.
            if p + 16 > endbit:
                bad = OUT_OF_DATA
            return n, begin, bad
        n += 1
    return n, p, 0


@njit(cache=True)
def find_sync(buf, first, last, endbit, layout, dc, ac, limit, need):
    """First bit in [first, last) from which *need* MCUs decode cleanly, or -1."""
    coefs = np.zeros((0, 64), np.int16)
    marks = np.zeros(0, np.int64)
    pred = np.zeros(dc.shape[0], np.int64)
    for start in range(first, last):
        pred[:] = 0
        n, _, _ = decode_run(buf, start, endbit, layout, dc, ac, limit, pred, need, coefs, marks)
        if n >= need:
            return start
    return -1


@njit(cache=True)
def try_joins(buf, bit, cut, resumes, size, layout, dc, ac, limit):
    """Find the first offset in *resumes* that continues the data before *cut*.

    *bit* is the start of the last complete MCU before the cut. Returns an index
    into *resumes*, or -1.
    """
    head = 2048
    first = bit >> 3
    tail = cut - first
    tmp = np.zeros(tail + head + 32, np.uint8)
    tmp[:tail] = buf[first:cut]
    coefs = np.zeros((0, 64), np.int16)
    marks = np.zeros(0, np.int64)
    pred = np.zeros(dc.shape[0], np.int64)
    for j in range(resumes.shape[0]):
        at = resumes[j]
        length = min(head, size - at)
        if length < head // 4:
            break
        zeros = 0
        for i in range(length):
            tmp[tail + i] = buf[at + i]
            if buf[at + i] == 0:
                zeros += 1
        if zeros * 4 > length:
            continue
        pred[:] = 0
        _, _, status = decode_run(
            tmp, bit & 7, (tail + length) * 8, layout, dc, ac, limit, pred, 1 << 40, coefs, marks
        )
        if status == OUT_OF_DATA:
            return j
    return -1


@njit(cache=True)
def count_intervals(buf, starts, ends, most, layout, dc, ac, limit, counts, stops):
    """Decode every restart interval on its own, only counting MCUs."""
    coefs = np.zeros((0, 64), np.int16)
    marks = np.zeros(0, np.int64)
    pred = np.zeros(dc.shape[0], np.int64)
    for i in range(starts.shape[0]):
        pred[:] = 0
        n, p, _ = decode_run(
            buf, starts[i], ends[i], layout, dc, ac, limit, pred, most, coefs, marks
        )
        counts[i] = n
        stops[i] = p


@njit(cache=True)
def decode_intervals(buf, starts, ends, slots, dri, layout, dc, ac, limit, coefs, valid):
    """Decode restart intervals into *coefs*, interval i at MCU slots[i]."""
    marks = np.zeros(0, np.int64)
    pred = np.zeros(dc.shape[0], np.int64)
    nb = layout.shape[0]
    for i in range(starts.shape[0]):
        pred[:] = 0
        a = slots[i]
        n, _, _ = decode_run(
            buf, starts[i], ends[i], layout, dc, ac, limit, pred, dri,
            coefs[a * nb : (a + dri) * nb], marks,
        )
        valid[a : a + n] = True


# ---------------------------------------------------------------------------
# Decoder settings
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def huffman_lut(table: bytes) -> np.ndarray:
    """Map every 16 bit prefix to (code length << 8 | symbol), 0 if invalid."""
    lut = np.zeros(65536, np.int32)
    pos, symbol = 0, 16
    for length in range(1, 17):
        span = 1 << (16 - length)
        for _ in range(table[length - 1]):
            lut[pos : pos + span] = (length << 8) | table[symbol]
            pos += span
            symbol += 1
    return lut


class Spec:
    """Sampling and tables needed to decode a scan."""

    def __init__(self, sampling, dc_tables, ac_tables, quant=None, rgb=False):
        # A scan with one component is never interleaved, whatever its factors.
        self.sampling = ((1, 1),) if len(sampling) == 1 else tuple(sampling)
        self.dc_tables = tuple(dc_tables)
        self.ac_tables = tuple(ac_tables)
        self.quant = quant
        self.rgb = rgb
        self.hmax = max(h for h, _ in self.sampling)
        self.vmax = max(v for _, v in self.sampling)
        self.layout = np.array(
            [c for c, (h, v) in enumerate(self.sampling) for _ in range(h * v)], np.int64
        )
        self.blocks = len(self.layout)
        self.dc = np.stack([huffman_lut(t) for t in self.dc_tables])
        self.ac = np.stack([huffman_lut(t) for t in self.ac_tables])
        steps = [1] * len(self.sampling) if quant is None else [int(q[0]) for q in quant]
        self.limit = np.array([int(2048 / q * 1.1) + 16 for q in steps], np.int64)
        # Random bits survive a luma block about four times out of five, so this
        # many MCUs in a row cannot be luck.
        luma = self.sampling[0][0] * self.sampling[0][1]
        self.need = max(40, 160 // luma)

    @property
    def tables(self):
        return self.layout, self.dc, self.ac, self.limit

    def count(self, buf, start, end, most=UNLIMITED):
        pred = np.zeros(len(self.sampling), np.int64)
        return decode_run(
            buf, int(start), int(end), *self.tables, pred, int(most), _NO_COEFS, _NO_MARKS
        )

    def sync(self, st, first, last):
        return find_sync(st.buf, int(first), int(last), st.bits, *self.tables, self.need)


# ---------------------------------------------------------------------------
# Scan data
# ---------------------------------------------------------------------------


class Stream:
    """Scan data with byte stuffing removed and suspicious places recorded."""

    def __init__(self, raw: np.ndarray, offsets: np.ndarray):
        self.raw = raw
        self.offsets = offsets  # position of every raw byte in the original file
        keep = np.ones(len(raw), bool)
        ff = np.flatnonzero(raw[:-1] == 0xFF)
        follow = raw[ff + 1]
        rst = (follow >= 0xD0) & (follow <= 0xD7)
        keep[ff[follow == 0] + 1] = False
        keep[ff[follow == 0xFF]] = False
        keep[ff[rst]] = False
        keep[ff[rst] + 1] = False
        odd = ff[(follow != 0) & (follow != 0xFF) & ~rst]

        kept = np.cumsum(keep)
        clean = raw[keep]
        self.size = len(clean)
        self.bits = self.size * 8
        self.buf = np.concatenate([clean, np.zeros(64, np.uint8)])
        self.orig = offsets[keep]
        self.rst_at = kept[ff[rst]].astype(np.int64)
        self.rst_no = raw[ff[rst] + 1].astype(np.int64) - 0xD0

        # Places valid data never runs across: foreign markers and erased areas.
        odd_at = (kept[odd] - 1).astype(np.int64)
        zero = np.concatenate([[0], (clean == 0).astype(np.int8), [0]])
        step = np.diff(zero)
        a, b = np.flatnonzero(step == 1), np.flatnonzero(step == -1)
        long = b - a >= HOLE
        self.holes = np.stack([a[long], b[long]], 1).astype(np.int64) * 8

        starts = np.concatenate([odd_at * 8, self.holes[:, 0]])
        ends = np.concatenate([(odd_at + 2) * 8, self.holes[:, 1]])
        is_eoi = np.concatenate([raw[odd + 1] == 0xD9, np.zeros(len(self.holes), bool)])
        order = np.argsort(starts, kind="stable")
        self.stop_at, self.stop_end, self.stop_eoi = starts[order], ends[order], is_eoi[order]

    @classmethod
    def from_file(cls, data: bytes, lo: int, hi: int) -> "Stream":
        raw = np.frombuffer(data, np.uint8)[lo:hi]
        kind = np.int32 if len(data) < 2**31 else np.int64
        return cls(raw, np.arange(lo, hi, dtype=kind))

    def without(self, a: int, b: int) -> "Stream":
        """A copy with file offsets [a, b) removed."""
        i, j = np.searchsorted(self.offsets, [a, b])
        return Stream(
            np.concatenate([self.raw[:i], self.raw[j:]]),
            np.concatenate([self.offsets[:i], self.offsets[j:]]),
        )

    def next_stop(self, bit: int):
        """(start, end, is EOI) of the first stop behind *bit*."""
        i = int(np.searchsorted(self.stop_at, bit, "right"))
        if i < len(self.stop_at):
            return int(self.stop_at[i]), int(self.stop_end[i]), bool(self.stop_eoi[i])
        return self.bits, self.bits, False

    def next_hole(self, bit: int):
        i = int(np.searchsorted(self.holes[:, 1], bit, "right"))
        return (int(self.holes[i, 0]), int(self.holes[i, 1])) if i < len(self.holes) else None

    @property
    def has_restarts(self) -> bool:
        """True if the restart markers count up, as they only do in real data."""
        if len(self.rst_no) < 3:
            return False
        return float(np.mean(np.diff(self.rst_no) % 8 == 1)) >= 0.7


@dataclass
class Segment:
    """A run of MCUs that decoded without error."""

    n: int
    bit_start: int
    bit_end: int
    coefs: np.ndarray  # [n * blocks per MCU, 64], zigzag order
    valid: np.ndarray  # [n]
    marks: np.ndarray = field(default_factory=lambda: _NO_MARKS)
    at_eoi: bool = False  # ended exactly at the end of image marker
    absolute: bool = False  # brightness is known, not relative to an unknown start
    pos: "int | None" = None  # MCU index in the image, if known
    step: int = 1  # position is known modulo this many MCUs ...
    residue: int = 0  # ... and leaves this remainder
    shift: "np.ndarray | None" = None  # brightness correction per component


# ---------------------------------------------------------------------------
# Scans without restart markers
# ---------------------------------------------------------------------------


def _resync(st: Stream, spec: Spec, bit: int) -> int:
    """Find the next position from which the data decodes again, or -1.

    The first stretch is searched bit by bit. After that only a window every
    SYNC_SPAN is tried, and a hit is then traced back to the earliest start.
    """
    previous, coarse = None, False
    while bit < st.bits - 64:
        hole = st.next_hole(bit)
        if hole and hole[0] <= bit:
            bit, previous = hole[1], None
            continue
        limit = min(bit + SYNC_SPAN, st.bits, hole[0] if hole else st.bits)
        if coarse and limit - bit > WINDOW:
            hit = spec.sync(st, bit, bit + WINDOW)
            if hit < 0:
                previous, bit = bit, limit
                continue
            if previous is not None:
                early = spec.sync(st, previous + WINDOW, bit)
                hit = early if early >= 0 else hit
            return int(hit)
        hit = spec.sync(st, bit, limit)
        if hit >= 0:
            return int(hit)
        bit, previous, coarse = limit, None, True
    return -1


def extract(st: Stream, spec: Spec, start: int, end: int, n: int) -> Segment:
    coefs = np.zeros((n * spec.blocks, 64), np.int16)
    marks = np.zeros(n + 1, np.int64)
    pred = np.zeros(len(spec.sampling), np.int64)
    _, stop, _ = decode_run(st.buf, int(start), int(end), *spec.tables, pred, n, coefs, marks)
    marks[n] = stop
    return Segment(n, int(start), int(stop), coefs, np.ones(n, bool), marks)


def _row_gap(seg: Segment, spec: Spec, first: int, last: int, width: int) -> float:
    """Mean brightness step between MCUs [first, last) and the row above them."""
    first = max(first, width)
    if last - first < 8:
        return float("nan")
    luma = spec.sampling[0][0] * spec.sampling[0][1]
    step = 16.0 if spec.quant is None else float(spec.quant[0][0])
    dc = seg.coefs[:, 0].reshape(seg.n, spec.blocks)[:, :luma].mean(1) * step / 8
    return float(np.minimum(np.abs(dc[first:last] - dc[first - width : last - width]), 60).mean())


def _try_join(st: Stream, spec: Spec, seg: Segment, stop: int, width: int) -> "Stream | None":
    """Undo fragmentation: cut out foreign sectors that interrupt the image.

    A fragmented file is recovered with another file's sectors in the middle.
    If the data before the interruption continues at a later sector boundary,
    dropping everything in between restores the original file exactly.
    """
    where = int(st.orig[min(stop >> 3, st.size - 1)])
    last = int(st.offsets[-1])
    # The damage starts at the sector boundary inside the MCU that failed, or a
    # little earlier if the foreign data happened to decode for a moment.
    for back in (-1, 0, 1, 2):
        cut = (where // SECTOR - back) * SECTOR
        at = int(np.searchsorted(st.orig, cut))
        k = int(np.searchsorted(seg.marks, at * 8, "right")) - 1
        if k < width:  # without a full row above, the result cannot be verified
            return None
        resumes = np.arange(cut + SECTOR, last, SECTOR)
        if not len(resumes):
            continue
        places = np.searchsorted(st.orig, resumes).astype(np.int64)
        hit = try_joins(st.buf, int(seg.marks[k]), at, places, st.size, *spec.tables)
        if hit < 0:
            continue
        joined = st.without(cut, int(resumes[hit]))
        n, _, _ = spec.count(joined.buf, seg.bit_start, joined.next_stop(seg.bit_start)[0], k + width + 8)
        if n < k + min(width, spec.need):
            continue
        # The picture has to run on too. Decoding can recover by chance at a
        # wrong place, but then the next row does not match the one above it.
        trial = extract(joined, spec, seg.bit_start, joined.bits, n)
        before = _row_gap(trial, spec, k - 2 * width, k, width)
        after = _row_gap(trial, spec, k + 1, n, width)
        if after <= 2 * (before if before == before else 4.0) + 3:
            return joined
    return None


def linear_segments(st: Stream, spec: Spec, cap: int, start_known: bool, width: "int | None"):
    """Decode a scan that has no restart markers. Returns (segments, stream, joins)."""
    segments: list[Segment] = []
    total = joins = bit = 0
    resume = 0 if start_known else None
    while total < cap and len(segments) < MAX_SEGMENTS:
        if resume is None:
            resume = _resync(st, spec, bit)
            if resume < 0:
                break
        start, resume = resume, None
        end, after, is_eoi = st.next_stop(start)
        n, stop, status = spec.count(st.buf, start, end, cap - total)
        from_header = start_known and start == 0
        bit = max(after if status == OUT_OF_DATA else stop + 1, start + 1)
        if n < spec.need and not (from_header and n):
            continue

        seg = extract(st, spec, start, end, n)
        seg.at_eoi = status == OUT_OF_DATA and is_eoi and end - stop < 8
        seg.absolute = from_header
        done = total + n >= cap or seg.at_eoi
        truncated = status == OUT_OF_DATA and end == st.bits
        if not done and not truncated and width and joins < MAX_JOINS:
            joined = _try_join(st, spec, seg, stop, width)
            if joined is not None:
                st, joins, resume = joined, joins + 1, start
                continue
        if from_header:
            seg.pos = 0
        if status == BAD_CODE and n > 4:
            seg.valid[-2:] = False  # garbage often decodes for a moment before it fails
        segments.append(seg)
        total += n
        if done:
            break
    return segments, st, joins


# ---------------------------------------------------------------------------
# Scans with restart markers
# ---------------------------------------------------------------------------


def _interval_bounds(st: Stream, start_known: bool):
    starts = st.rst_at * 8
    residues = (st.rst_no + 1) % 8
    if start_known:
        starts = np.concatenate([np.zeros(1, np.int64), starts])
        residues = np.concatenate([np.zeros(1, np.int64), residues])
    ends = np.append(starts[1:], st.bits)
    stops = np.append(st.stop_at, st.bits)
    ends = np.minimum(ends, stops[np.searchsorted(st.stop_at, starts, "right")])
    return starts.astype(np.int64), ends.astype(np.int64), residues.astype(np.int64)


def count_restart_intervals(st: Stream, spec: Spec, start_known: bool, most: int):
    starts, ends, residues = _interval_bounds(st, start_known)
    counts, stops = np.zeros(len(starts), np.int64), np.zeros(len(starts), np.int64)
    count_intervals(st.buf, starts, ends, int(most), *spec.tables, counts, stops)
    return starts, ends, residues, counts, stops


def guess_restart_interval(st: Stream, spec: Spec) -> int:
    """MCUs per restart interval, measured from the data. 0 if unclear."""
    _, ends, _, counts, stops = count_restart_intervals(st, spec, False, 1 << 20)
    clean = counts[(counts > 0) & (ends - stops < 8)]
    if len(clean) < 2:
        return 0
    values, freq = np.unique(clean, return_counts=True)
    return int(values[np.argmax(freq)])


def restart_segments(st: Stream, spec: Spec, dri: int, start_known: bool):
    """Decode a scan with restart markers.

    Every interval stands on its own, so damage costs only the intervals it
    touches. The marker numbers tell how many intervals are missing, modulo 8.
    """
    starts, ends, residues, counts, stops = count_restart_intervals(st, spec, start_known, dri)
    full = counts == dri
    if not full.any() and not (start_known and len(counts) and counts[0]):
        return []
    size = float(np.median((ends - starts)[full])) if full.any() else float(ends[0] - starts[0])

    chains: list[list] = []
    chain: list = []  # (interval index, k)
    for k in range(len(starts)):
        if not chain:
            if full[k] or (k == 0 and start_known and counts[0]):
                chain.append((int(residues[k]), k))
            continue
        index, last = chain[-1]
        delta = int((residues[k] - index) % 8)
        if delta == 1 and k == last + 1 and counts[k]:
            chain.append((index + 1, k))
            continue
        if not full[k]:
            continue
        passed = float(starts[k] - starts[last]) / max(size, 1.0)
        if delta and passed < 6:
            chain.append((index + delta, k))
        else:
            chains.append(chain)
            chain = [(int(residues[k]), k)]
    if chain:
        chains.append(chain)

    segments = []
    for chain in chains:
        from_header = start_known and chain[0][1] == 0
        if len(chain) < 3 and not from_header and len(chains) > 1:
            continue
        base = chain[0][0]
        picks = np.array([k for _, k in chain])
        slots = np.array([(i - base) * dri for i, _ in chain], np.int64)
        n = int(slots[-1]) + dri
        coefs = np.zeros((n * spec.blocks, 64), np.int16)
        valid = np.zeros(n, bool)
        decode_intervals(st.buf, starts[picks], ends[picks], slots, dri, *spec.tables, coefs, valid)
        segments.append(
            Segment(
                n, int(starts[picks[0]]), int(stops[picks[-1]]), coefs, valid,
                absolute=True, pos=0 if from_header else None,
                step=8 * dri, residue=(base % 8) * dri,
            )
        )
    return segments


def warm_up() -> None:
    """Compile the inner loops once, before worker processes need them."""
    if not HAVE_NUMBA:
        return
    buf = np.zeros(128, np.uint8)
    layout = np.zeros(1, np.int64)
    lut = np.zeros((1, 65536), np.int32)
    one = np.ones(1, np.int64)
    tables = (layout, lut, lut, one)
    pred = np.zeros(1, np.int64)
    decode_run(buf, 0, 64, *tables, pred, 1, _NO_COEFS, _NO_MARKS)
    find_sync(buf, 0, 1, 64, *tables, 1)
    try_joins(buf, 0, 1, one, 64, *tables)
    zero = np.zeros(1, np.int64)
    count_intervals(buf, zero, one * 64, 1, *tables, zero.copy(), zero.copy())
    decode_intervals(
        buf, zero, one * 64, zero, 1, *tables, np.zeros((1, 64), np.int16), np.zeros(1, bool)
    )
