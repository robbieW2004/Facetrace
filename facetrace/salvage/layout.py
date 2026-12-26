"""Turn decoded segments into a picture.

Segments behind damage have no known position and only relative brightness.
Both are derived from the content: rows of a photo resemble the row above.
"""

import math

import numpy as np
from PIL import Image

from .bitstream import Segment, Spec
from .markers import STD_QUANT, ZIGZAG

MISSING_COLOR = (58, 60, 66)  # painted where nothing was recovered


# ---------------------------------------------------------------------------
# Quantisation
# ---------------------------------------------------------------------------


def estimate_quant(segments: "list[Segment]", spec: Spec) -> "list[np.ndarray]":
    """Scale the standard tables until the brightness range looks like a photo."""
    span = luma_span(segments, spec)
    scale = np.clip(8 * 225 / max(span, 1.0), 1, 60) / STD_QUANT[0][0]
    tables = [STD_QUANT[0]] + [STD_QUANT[1]] * (len(spec.sampling) - 1)
    return [np.clip(np.round(t * scale), 1, 255).astype(np.int64) for t in tables]


def quant_is_plausible(segments, spec: Spec, quant) -> bool:
    return luma_span(segments, spec) * float(quant[0][0]) / 8 < 300


def luma_span(segments, spec: Spec) -> float:
    luma = spec.sampling[0][0] * spec.sampling[0][1]
    span = 0.0
    for s in segments:
        dc = s.coefs[:, 0].reshape(s.n, spec.blocks)[s.valid, :luma]
        if dc.size:
            lo, hi = np.percentile(dc, [0.5, 99.5])
            span = max(span, float(hi - lo))
    return span


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


class Edges:
    """Block averages along the borders of every MCU, in pixel levels."""

    def __init__(self, seg: Segment, spec: Spec, quant):
        h, v = spec.sampling[0]
        scale = np.array([float(quant[c][0]) / 8 for c in spec.layout], np.float32)
        dc = seg.coefs[:, 0].reshape(seg.n, spec.blocks).astype(np.float32) * scale
        y = dc[:, : h * v].reshape(seg.n, v, h)
        chroma = dc[:, h * v :]
        self.top = np.concatenate([y[:, 0, :], chroma], 1)
        self.bottom = np.concatenate([y[:, -1, :], chroma], 1)
        self.left = np.concatenate([y[:, :, 0], chroma], 1)
        self.right = np.concatenate([y[:, :, -1], chroma], 1)
        # Component that every column of top and bottom belongs to.
        self.columns = np.concatenate([np.zeros(h, np.int64), spec.layout[h * v :]])


def find_width(segments, edges, most: int = 1200) -> "tuple[int, float, dict]":
    """Image width in MCUs, judged by how well each row matches the next.

    Returns (width, confidence from 0 to 1, cost per width). Width 0 if there
    is too little data.
    """
    order = sorted(range(len(segments)), key=lambda i: -segments[i].n)[:4]
    costs: dict[int, float] = {}
    for w in range(4, most + 1):
        total, count = 0.0, 0
        for i in order:
            m = min(segments[i].n - w, 40000)
            if m < max(w, 48):
                continue
            step = np.abs(edges[i].top[w : w + m] - edges[i].bottom[:m])
            total += float(np.minimum(step, 40).sum()) / step.shape[1]
            count += m
        if count:
            costs[w] = total / count
    if not costs:
        return 0, 0.0, costs
    best = min(costs, key=costs.get)
    typical = float(np.median(list(costs.values())))
    return best, max(0.0, 1 - costs[best] / max(typical, 1e-6)), costs


def _seam(edge: Edges, n: int, width: int) -> int:
    """Column of the first MCU, found through the jump at every row end."""
    step = np.minimum(np.abs(edge.left[1:] - edge.right[:-1]), 60).mean(1)
    rows = len(step) // width
    last_column = int(np.argmax(np.median(step[: rows * width].reshape(rows, width), axis=0)))
    return (width - 1 - last_column) % width


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


class Placer:
    """Assign an image position and brightness to every segment."""

    def __init__(self, segments, spec: Spec, quant, width: int, total: "int | None"):
        self.segments, self.spec, self.quant = segments, spec, quant
        self.width, self.total = width, total
        self.edges = [Edges(s, spec, quant) for s in segments]
        mcus = sum(s.n for s in segments)
        self.bits_per_mcu = max(1.0, sum(s.bit_end - s.bit_start for s in segments) / mcus)
        gaps = self._gaps()
        self.size = total or int(mcus + 1.5 * sum(gaps) + (len(segments) + 4) * width)
        self.bottom = np.zeros((self.size, self.edges[0].bottom.shape[1]), np.float32)
        self.filled = np.zeros(self.size, bool)

    def _gaps(self) -> "list[float]":
        """Estimated number of MCUs lost before every segment."""
        out, previous = [], 0
        for s in self.segments:
            out.append(max(0.0, (s.bit_start - previous) / self.bits_per_mcu))
            previous = s.bit_end
        return out

    def run(self) -> None:
        end = 0
        for s, edge, gap in zip(self.segments, self.edges, self._gaps()):
            shift = None
            if s.pos is None:
                if s.at_eoi and self.total and self.total - s.n >= end:
                    s.pos = self.total - s.n  # the last MCU of the file is the last of the image
                elif s.at_eoi and not self.total and len(self.segments) == 1:
                    s.pos = -s.n % self.width
                else:
                    s.pos = self._locate(s, edge, end, gap)
            if s.absolute:
                shift = np.zeros(len(self.spec.sampling))
            else:
                _, shift = self._compare(s, edge, s.pos)
                if shift is None:
                    shift = self._level(edge)
            s.shift = np.round(
                shift * 8 / np.array([float(q[0]) for q in self.quant])
            ).astype(np.int64)
            n = min(s.n, self.size - s.pos)
            if n > 0:
                at = np.flatnonzero(s.valid[:n])
                self.bottom[at + s.pos] = edge.bottom[at] + shift[edge.columns]
                self.filled[at + s.pos] = True
            end = max(end, s.pos + s.n)

    def _compare(self, s: Segment, edge: Edges, pos: int, need: int = 12):
        """Fit against the row above at *pos*: (cost, brightness shift)."""
        k = min(s.n, self.width)
        above = np.arange(k) + pos - self.width
        usable = (above >= 0) & (above < self.size) & s.valid[:k]
        usable[usable] = self.filled[above[usable]]
        if usable.sum() < need:
            return math.inf, None
        step = self.bottom[above[usable]] - edge.top[:k][usable]
        if s.absolute:
            shift = np.zeros(len(self.spec.sampling))
        else:
            per_column = np.median(step, axis=0)
            shift = np.array(
                [per_column[edge.columns == c].mean() for c in range(len(self.spec.sampling))]
            )
        cost = float(np.minimum(np.abs(step - shift[edge.columns]), 40).mean())
        return cost, shift

    def _locate(self, s: Segment, edge: Edges, end: int, gap: float) -> int:
        width = self.width
        first = (s.residue - end) % s.step
        limit = self.total - s.n if self.total else self.size
        if end > 0:
            # Little was lost if the first row still touches known content.
            reach = int(min(width * 3 // 4, 2 * gap + width // 4 + 8))
            need = max(12, min(width // 5, s.n // 2))
            fits = {}
            for offset in range(first, reach, s.step):
                cost, _ = self._compare(s, edge, end + offset, need)
                if cost < math.inf:
                    fits[end + offset] = cost
            if fits:
                best = min(fits, key=fits.get)
                strict = 0.6 if gap < 1.5 * width else 0.4
                if len(fits) >= 6 and fits[best] <= strict * float(np.median(list(fits.values()))):
                    return best
                if len(fits) < 6 and fits[best] < 8 and gap < 1.5 * width:
                    return best

        # Otherwise estimate the row from the number of lost bytes and take the
        # column from the picture itself.
        want = end + gap
        if self.total:
            want = min(want, max(end, limit))
        column = _seam(edge, s.n, width) if s.n >= 3 * width else None
        if s.step > 1:
            options = range(end + first, int(want) + 8 * s.step + width * 8, s.step)
            return min(
                options,
                key=lambda p: abs(p - want)
                + (0 if column is None or p % width == column else 6 * width),
            )
        if column is None:
            return int(want)
        pos = end + (column - end) % width
        pos += max(0, round((want - pos) / width)) * width
        while self.total and pos > limit and pos - width >= end:
            pos -= width
        return pos

    def _level(self, edge: Edges) -> np.ndarray:
        """Brightness shift for a segment without usable neighbours."""
        shift = np.zeros(len(self.spec.sampling))
        for c in range(len(shift)):
            values = edge.top[:, edge.columns == c]
            known = self.bottom[self.filled][:, edge.columns == c]
            target = float(np.median(known)) if known.size else 0.0
            lo, mid, hi = np.percentile(values, [1, 50, 99])
            move = target - mid
            if hi - lo > 255:
                move = -(lo + hi) / 2
            elif lo + move < -128:
                move = -128 - lo
            elif hi + move > 127:
                move = 127 - hi
            shift[c] = move
        return shift


# ---------------------------------------------------------------------------
# Pixels
# ---------------------------------------------------------------------------


def assemble(segments, spec: Spec, width: int, height: int):
    """Copy all segments onto one grid. Returns (coefficients, filled mask)."""
    total = width * height
    if len(segments) == 1:
        s = segments[0]
        if s.pos == 0 and s.n == total and s.valid.all() and not s.shift.any():
            return s.coefs, np.ones(total, bool)
    grid = np.zeros((total * spec.blocks, 64), np.int16)
    filled = np.zeros(total, bool)
    for s in segments:
        n = min(s.n, total - s.pos)
        if n <= 0:
            continue
        rows = np.flatnonzero(np.repeat(s.valid[:n], spec.blocks))
        target = rows + s.pos * spec.blocks
        grid[target] = s.coefs[rows]
        grid[target, 0] += s.shift[spec.layout[rows % spec.blocks]].astype(np.int16)
        filled[np.flatnonzero(s.valid[:n]) + s.pos] = True
    return grid, filled


def _idct_matrix() -> np.ndarray:
    """64x64 matrix that maps zigzag coefficients to the pixels of a block."""
    x, u = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    basis = np.cos((2 * x + 1) * u * np.pi / 16) / 2
    basis[:, 0] /= math.sqrt(2)
    full = np.einsum("yv,xu->vuyx", basis, basis).reshape(64, 64)
    return full[ZIGZAG].astype(np.float32)


_IDCT = _idct_matrix()


def _plane(grid, spec: Spec, quant, comp: int, width: int, height: int) -> np.ndarray:
    h, v = spec.sampling[comp]
    first = int(np.flatnonzero(spec.layout == comp)[0])
    scaled = _IDCT * quant[comp].astype(np.float32)[:, None]
    blocks = grid.reshape(height * width, spec.blocks, 64)[:, first : first + h * v]
    out = np.empty((height * v * 8, width * h * 8), np.uint8)
    for row in range(0, height, 16):  # in strips, to limit memory
        part = blocks[row * width : (row + 16) * width]
        rows = len(part) // width
        pixels = part.reshape(-1, 64).astype(np.float32) @ scaled
        pixels = np.clip(np.rint(pixels + 128), 0, 255).astype(np.uint8)
        pixels = pixels.reshape(rows, width, v, h, 8, 8).transpose(0, 2, 4, 1, 3, 5)
        out[row * v * 8 : (row + rows) * v * 8] = pixels.reshape(rows * v * 8, width * h * 8)
    return out


def render(grid, filled, spec: Spec, quant, width: int, height: int) -> Image.Image:
    """Draw a grid of *width* x *height* MCUs."""
    size = (width * spec.hmax * 8, height * spec.vmax * 8)
    planes = []
    for comp in range(len(spec.sampling)):
        plane = Image.fromarray(_plane(grid, spec, quant, comp, width, height))
        planes.append(plane if plane.size == size else plane.resize(size, Image.Resampling.BILINEAR))
    if len(planes) == 1:
        image = planes[0].convert("RGB")
    else:
        image = Image.merge("RGB" if spec.rgb else "YCbCr", planes).convert("RGB")
    if not filled.all():
        missing = Image.fromarray(np.where(filled, 0, 255).astype(np.uint8).reshape(height, width))
        image.paste(MISSING_COLOR, (0, 0, *size), missing.resize(size, Image.Resampling.NEAREST))
    return image
