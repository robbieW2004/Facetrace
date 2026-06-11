"""Persistent face index stored as a JSON file alongside the image directory."""

import json
from pathlib import Path

INDEX_FILENAME = ".facetrace_index.json"


def index_path(directory: Path) -> Path:
    return directory / INDEX_FILENAME


def load_index(directory: Path) -> dict:
    p = index_path(directory)
    if p.exists():
        return json.loads(p.read_text())
    return {"version": 1, "images": {}}


def save_index(directory: Path, index: dict) -> None:
    index_path(directory).write_text(json.dumps(index, indent=2))


def upsert_image(index: dict, image_path: str, faces: list[dict]) -> None:
    index["images"][image_path] = faces


def all_face_records(index: dict) -> list[dict]:
    """Flatten index into a list of dicts, each representing one detected face."""
    records = []
    for img_path, faces in index["images"].items():
        for i, face in enumerate(faces):
            records.append({"image": img_path, "face_idx": i, **face})
    return records
