"""Face detection and encoding using face_recognition / dlib."""

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def find_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_EXT)


def _load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def detect_faces(path: Path, model: str = "hog") -> list[dict]:
    """Return a list of face dicts with 'encoding' and 'box' keys."""
    try:
        import face_recognition
    except ImportError:
        raise SystemExit(
            "face_recognition is not installed.\n"
            "Install it with:\n"
            "  pip install cmake dlib face-recognition\n"
            "(dlib requires cmake and a C++ compiler)"
        )

    try:
        img = _load_rgb(path)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Cannot open image: {exc}") from exc

    locations = face_recognition.face_locations(img, model=model)
    if not locations:
        return []

    encodings = face_recognition.face_encodings(img, locations)
    return [
        {
            "encoding": enc.tolist(),
            "box": dict(zip(["top", "right", "bottom", "left"], loc)),
        }
        for loc, enc in zip(locations, encodings)
    ]
