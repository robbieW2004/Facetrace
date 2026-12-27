"""Recover viewable pictures from damaged image files.

Works on carved files from Autopsy, PhotoRec and similar tools. Input files are
only ever read.
"""

import hashlib
import io
import struct
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .bitstream import HAVE_NUMBA
from .jpeg import MAX_PIXELS, Picture, open_tolerant, salvage_jpeg
from .png import looks_like_png, salvage_png

INTACT = "intact"  # opens normally, nothing to repair
REPAIRED = "repaired"  # complete picture after repair
PARTIAL = "partial"  # part of the picture is gone
PREVIEW = "preview"  # only an embedded preview or thumbnail survived
FAILED = "failed"

RAW_EXTENSIONS = {
    ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".dng", ".orf", ".rw2", ".raf",
    ".pef", ".srw", ".x3f", ".raw", ".heic", ".heif", ".avif",
}
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".mpo", ".thm", ".png", ".gif", ".bmp", ".tif", ".tiff",
    ".webp",
} | RAW_EXTENSIONS
_SIGNATURES = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"BM", b"II*\0", b"MM\0*")


@dataclass
class Result:
    source: Path
    status: str
    sha256: str = ""
    size: int = 0
    pictures: "list[Picture]" = field(default_factory=list)
    notes: "list[str]" = field(default_factory=list)


def looks_like_image(path: Path) -> bool:
    """Decide by extension, or by content for files with an unknown extension."""
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    if head.startswith(_SIGNATURES[0]) or head.startswith(_SIGNATURES[1]):
        return True
    return not path.suffix and (
        head.startswith(_SIGNATURES) or head[8:12] == b"WEBP" or b"JFIF" in head or b"Exif\0\0" in head
    )


def _open_normally(data: bytes) -> "Image.Image | None":
    """Open like any viewer would, without tolerance for damage."""
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            return None
        image.load()
        return image
    except Exception:  # Pillow raises many different types on corrupt input
        return None


def _open_padded(data: bytes) -> "Image.Image | None":
    """Tolerant opening, with the missing end replaced by zeros."""
    image = open_tolerant(data)
    if image is not None:
        return image
    declared = 0
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        declared = struct.unpack_from("<I", data, 4)[0] + 8
    elif data[:2] == b"BM" and len(data) >= 6:
        declared = struct.unpack_from("<I", data, 2)[0]
    if len(data) < declared <= 1 << 28:
        return open_tolerant(data + bytes(declared - len(data)))
    return None


def salvage_bytes(
    data: bytes, suffix: str = "", donors=(), forced_width: "int | None" = None
) -> "tuple[str, list[Picture], list[str]]":
    """Recover the pictures in *data*. Returns (status, pictures best first, notes)."""
    if not data:
        return FAILED, [], ["File is empty"]
    if data.count(data[:1]) == len(data):
        return FAILED, [], [f"File contains only the byte {data[0]:02x}, the image was erased"]

    normal = _open_normally(data)
    is_raw = suffix in RAW_EXTENSIONS or data[:4] in (b"II*\0", b"MM\0*")
    if normal is not None and normal.format not in ("JPEG", "MPO") and not is_raw:
        return INTACT, [Picture(normal, 1.0, len(data))], []
    if normal is not None and not is_raw and not HAVE_NUMBA:
        # The check for hidden damage takes minutes per photo without numba.
        return INTACT, [Picture(normal, 1.0, len(data), exif=normal.info.get("exif"))], []

    notes: list[str] = []
    if looks_like_png(data):
        picture = salvage_png(data)
        if picture is not None:
            return (REPAIRED if picture.fraction >= 0.995 else PARTIAL), [picture], picture.notes

    # Guessing on data without any header only makes sense if it may be a JPEG.
    guess = not is_raw and suffix not in (".png", ".gif", ".bmp", ".webp", ".tif", ".tiff")
    pictures, errors = salvage_jpeg(data, donors, forced_width, guess and normal is None)
    best = pictures[0] if pictures else None

    if normal is not None:
        pixels = normal.width * normal.height
        if is_raw:
            if best is None or best.recovered_pixels <= pixels:
                return INTACT, [Picture(normal, 1.0, len(data))], []
            return PREVIEW, pictures, ["Raw photo, showing the largest embedded preview"]
        whole = best is None or best.fraction >= 0.995 or best.recovered_pixels < 0.5 * pixels
        if whole or best.guessed:
            exif = best.exif if best else normal.info.get("exif")
            return INTACT, [Picture(normal, 1.0, len(data), exif=exif)], []
        return PARTIAL, pictures, ["Opens normally, but part of the image data is damaged"] + best.notes

    if best is None:
        image = _open_padded(data)
        low, high = image.convert("L").getextrema() if image is not None else (0, 0)
        if low != high:
            return PARTIAL, [Picture(image, 1.0, len(data))], ["Damaged, amount of loss unknown"]
        if errors:
            notes.append("Internal error: " + "; ".join(errors))
        if suffix in (".heic", ".heif", ".avif"):
            notes.append("HEIC and AVIF image data is not supported, and no JPEG preview was found")
        return FAILED, [], notes + ["No image data found"]

    if is_raw:
        status = PREVIEW
        notes.append("Raw photo, showing the largest embedded preview")
    elif best.embedded:
        status = PREVIEW
        notes.append("The main image is lost, only an embedded thumbnail survived")
    else:
        status = REPAIRED if best.fraction >= 0.995 else PARTIAL
    return status, pictures, notes + best.notes


def salvage_file(path: Path, donors=(), forced_width: "int | None" = None) -> Result:
    data = path.read_bytes()
    status, pictures, notes = salvage_bytes(data, path.suffix.lower(), donors, forced_width)
    return Result(path, status, hashlib.sha256(data).hexdigest(), len(data), pictures, notes)


_ORIENTATION = 274
_TURN = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def upright(picture: Picture) -> "tuple[Image.Image, bytes | None]":
    """Rotate as the camera recorded it. Returns the image and its EXIF block."""
    image, block = picture.image, None
    if not picture.exif:
        return image, block
    exif = Image.Exif()
    try:  # damaged EXIF is common and must not cost the picture
        exif.load(picture.exif)
        turn = _TURN.get(exif.get(_ORIENTATION))
        if turn is not None:
            image = image.transpose(turn)
        if _ORIENTATION in exif:
            del exif[_ORIENTATION]
        block = exif.tobytes()
    except Exception:
        pass
    return image, block
