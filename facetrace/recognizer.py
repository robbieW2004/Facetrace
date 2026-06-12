"""Face matching, identity clustering, stable ID remapping, and classification."""

from pathlib import Path

import numpy as np

from .storage import image_faces


# ---------------------------------------------------------------------------
# Match
# ---------------------------------------------------------------------------

def find_matches(
    query_encodings: list[list[float]],
    index: dict,
    tolerance: float = 0.55,
    exclude_path: "Path | None" = None,
) -> list[dict]:
    """
    For each query encoding find indexed faces within `tolerance` distance.
    Returns one entry per matched image, using the closest face found there.
    """
    best: dict[str, dict] = {}

    for img_path, img_data in index["images"].items():
        if exclude_path and Path(img_path) == exclude_path:
            continue
        date = img_data.get("date") if isinstance(img_data, dict) else None
        for face in image_faces(img_data):
            known = np.array(face["encoding"])
            for q in query_encodings:
                dist = float(np.linalg.norm(np.array(q) - known))
                if dist <= tolerance:
                    if img_path not in best or dist < best[img_path]["distance"]:
                        best[img_path] = {
                            "image": img_path,
                            "distance": round(dist, 4),
                            "box": face["box"],
                            "date": date,
                            "cluster_id": face.get("cluster_id"),
                        }

    return sorted(best.values(), key=lambda x: x["distance"])


# ---------------------------------------------------------------------------
# Cluster
# ---------------------------------------------------------------------------

def cluster_faces(index: dict, eps: float = 0.5, min_samples: int = 1) -> dict[int, list[dict]]:
    """
    Cluster all indexed faces with DBSCAN.
    Returns {cluster_label: [face_record, ...]}; label -1 = noise/unmatched.
    """
    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        raise SystemExit("scikit-learn is required: pip install scikit-learn")

    records = []
    for img_path, img_data in index["images"].items():
        date = img_data.get("date") if isinstance(img_data, dict) else None
        for i, face in enumerate(image_faces(img_data)):
            records.append({
                "image": img_path,
                "face_idx": i,
                "box": face["box"],
                "encoding": face["encoding"],
                "date": date,
            })

    if not records:
        return {}

    if len(records) == 1:
        return {0: [records[0]]}

    encodings = np.array([r["encoding"] for r in records])
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit_predict(encodings)

    clusters: dict[int, list[dict]] = {}
    for label, record in zip(labels.tolist(), records):
        clusters.setdefault(label, []).append(record)

    return clusters


# ---------------------------------------------------------------------------
# Stable ID remapping (fix cluster IDs reshuffling across re-runs)
# ---------------------------------------------------------------------------

def _cluster_centroids(clusters: dict) -> dict[int, np.ndarray]:
    """Compute the mean encoding vector for each non-noise cluster."""
    return {
        cid: np.array([f["encoding"] for f in faces], dtype=np.float64).mean(axis=0)
        for cid, faces in clusters.items()
        if cid != -1 and faces
    }


def remap_to_stable_ids(clusters: dict, index: dict) -> dict:
    """
    Map DBSCAN's arbitrary integer IDs to stable IDs across re-runs.

    Named clusters (those with a stored centroid + label in the index) keep
    their existing ID if the closest new cluster centroid is within 0.6.
    New unmatched clusters receive IDs above the current maximum so they
    never collide with existing named ones.
    """
    stored = index.get("centroids", {})
    if not stored:
        return clusters  # first run — nothing to remap yet

    new_cents = _cluster_centroids(clusters)
    noise = clusters.get(-1, [])
    labels = index.get("labels", {})

    max_stable = max((int(k) for k in stored), default=-1)
    remap: dict[int, int] = {}  # new_id → stable_id
    used: set[int] = set()

    for old_str, old_centroid in stored.items():
        if old_str not in labels:
            continue  # only remap clusters the user has named
        old_id = int(old_str)
        old_cent = np.array(old_centroid, dtype=np.float64)

        best_dist, best_new = float("inf"), None
        for new_id, cent in new_cents.items():
            d = float(np.linalg.norm(old_cent - cent))
            if d < best_dist:
                best_dist, best_new = d, new_id

        if best_new is not None and best_dist < 0.6 and best_new not in remap:
            remap[best_new] = old_id
            used.add(old_id)

    next_id = max_stable + 1
    result: dict[int, list] = {}
    if noise:
        result[-1] = noise

    for new_id, faces in clusters.items():
        if new_id == -1:
            continue
        if new_id in remap:
            result[remap[new_id]] = faces
        else:
            while next_id in used:
                next_id += 1
            result[next_id] = faces
            next_id += 1

    return result


def update_centroids(index: dict, clusters: dict) -> None:
    """Persist cluster centroids in the index for future stable-ID remapping."""
    index["centroids"] = {
        str(cid): enc.tolist()
        for cid, enc in _cluster_centroids(clusters).items()
    }


# ---------------------------------------------------------------------------
# Fast classification
# ---------------------------------------------------------------------------

def build_anchor_matrix(index: dict) -> "tuple[np.ndarray, list[int]]":
    """
    Build a (N×128) matrix of all classified face encodings.

    Returns (matrix, cluster_id_list). Pre-build once and pass to classify_face
    when processing many faces to avoid redundant iteration of the index.
    """
    encs: list[list[float]] = []
    ids: list[int] = []
    for img_data in index["images"].values():
        for face in image_faces(img_data):
            cid = face.get("cluster_id")
            if cid is not None and cid != -1:
                encs.append(face["encoding"])
                ids.append(cid)
    if not encs:
        return np.empty((0, 128), dtype=np.float64), []
    return np.array(encs, dtype=np.float64), ids


def classify_face(
    encoding: list[float],
    index: dict,
    tolerance: float = 0.55,
    *,
    anchors: "np.ndarray | None" = None,
    anchor_ids: "list[int] | None" = None,
) -> "int | None":
    """
    Find the best matching cluster for a single face encoding.

    Pass pre-built `anchors` / `anchor_ids` (from build_anchor_matrix) when
    classifying many faces to avoid rebuilding the matrix on every call.
    """
    if anchors is None or anchor_ids is None:
        anchors, anchor_ids = build_anchor_matrix(index)
    if anchors.shape[0] == 0:
        return None
    dists = np.linalg.norm(anchors - np.array(encoding, dtype=np.float64), axis=1)
    idx = int(np.argmin(dists))
    return anchor_ids[idx] if dists[idx] <= tolerance else None
