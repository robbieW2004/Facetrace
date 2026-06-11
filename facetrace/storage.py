"""Persistent face index stored as a JSON file alongside the image directory."""

import json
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
    index_path(directory).write_text(json.dumps(index, indent=2))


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
    # Merge default cluster_id=None but let callers override by including it in the face dict.
    index["images"][image_path] = {
        "faces": [{**{"cluster_id": None}, **f} for f in faces],
        "date": date,
        "mtime": mtime,
    }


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
