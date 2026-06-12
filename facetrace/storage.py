"""Persistent face index stored as a JSON file alongside the image directory."""

import json
import os
import tempfile
from pathlib import Path

INDEX_FILENAME = ".facetrace_index.json"


def index_path(directory: Path) -> Path:
    return directory / INDEX_FILENAME


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def _migrate(data: dict) -> dict:
    """Upgrade a v1 index (images → list of faces) to v2 (images → dict)."""
    if data.get("version", 1) >= 2:
        return data
    new_images: dict = {}
    for path, faces in data.get("images", {}).items():
        if isinstance(faces, list):
            new_images[path] = {
                "faces": [{**f, "cluster_id": None} for f in faces],
                "date": None,
                "mtime": None,
            }
        else:
            new_images[path] = faces
    return {"version": 2, "labels": {}, "images": new_images}


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------

def load_index(directory: Path) -> dict:
    p = index_path(directory)
    if p.exists():
        return _migrate(json.loads(p.read_text()))
    return {"version": 2, "labels": {}, "images": {}}


def save_index(directory: Path, index: dict) -> None:
    """Atomically write the index so a crash never leaves a corrupt file."""
    target = index_path(directory)
    # Write to a sibling temp file then rename — rename() is atomic on POSIX.
    fd, tmp_str = tempfile.mkstemp(dir=directory, prefix=".facetrace_", suffix=".tmp")
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(index, fh, indent=2)
        tmp.replace(target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Image records
# ---------------------------------------------------------------------------

def image_faces(img_data: "dict | list") -> list[dict]:
    """Return the faces list from either a v1 (list) or v2 (dict) image record."""
    if isinstance(img_data, dict):
        return img_data.get("faces", [])
    return img_data  # v1 legacy


def upsert_image(
    index: dict,
    image_path: str,
    faces: list[dict],
    date: "str | None" = None,
    mtime: "float | None" = None,
) -> None:
    # Default cluster_id=None but preserve it when the caller has already set one.
    index["images"][image_path] = {
        "faces": [{**{"cluster_id": None}, **f} for f in faces],
        "date": date,
        "mtime": mtime,
    }


def needs_rescan(index: dict, path: Path) -> bool:
    """Return True if path is absent from the index or the file has been modified."""
    img_data = index["images"].get(str(path))
    if not img_data:
        return True
    if not isinstance(img_data, dict):
        return True  # v1 record has no mtime
    stored_mtime = img_data.get("mtime")
    if stored_mtime is None:
        return True
    try:
        return path.stat().st_mtime > stored_mtime + 1.0
    except OSError:
        return True


def all_face_records(index: dict) -> list[dict]:
    records = []
    for img_path, img_data in index["images"].items():
        date = img_data.get("date") if isinstance(img_data, dict) else None
        for i, face in enumerate(image_faces(img_data)):
            records.append({"image": img_path, "face_idx": i, "date": date, **face})
    return records


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def get_label(index: dict, cluster_id: int) -> "str | None":
    return index.get("labels", {}).get(str(cluster_id))


def set_label(index: dict, cluster_id: int, name: str) -> None:
    if "labels" not in index:
        index["labels"] = {}
    if name:
        index["labels"][str(cluster_id)] = name
    else:
        index["labels"].pop(str(cluster_id), None)


def person_name(index: dict, cluster_id: "int | None") -> str:
    """Human-readable name for a cluster: user label if set, else 'Person N'."""
    if cluster_id is None or cluster_id == -1:
        return "Unclustered"
    label = get_label(index, cluster_id)
    return label if label else f"Person {cluster_id + 1}"


# ---------------------------------------------------------------------------
# Cluster assignments
# ---------------------------------------------------------------------------

def save_cluster_assignments(index: dict, clusters: dict) -> None:
    """Write each face's cluster_id back into the index image records."""
    for img_data in index["images"].values():
        for face in image_faces(img_data):
            face["cluster_id"] = None

    for cluster_id, records in clusters.items():
        resolved = None if cluster_id == -1 else cluster_id
        for record in records:
            img_data = index["images"].get(record["image"])
            if img_data:
                faces = image_faces(img_data)
                if record["face_idx"] < len(faces):
                    faces[record["face_idx"]]["cluster_id"] = resolved
