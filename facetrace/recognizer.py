"""Face matching, identity clustering, and real-time classification."""

from pathlib import Path

import numpy as np

from .storage import image_faces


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


def classify_face(
    encoding: list[float],
    index: dict,
    tolerance: float = 0.55,
) -> "int | None":
    """
    Find the best matching cluster for a single face encoding.

    Compares against every face that already has a cluster_id assigned.
    Returns the cluster_id of the nearest neighbour if it is within
    `tolerance`, otherwise None (unrecognised).
    """
    query = np.array(encoding)
    best_dist = float("inf")
    best_cluster: "int | None" = None

    for img_data in index["images"].values():
        for face in image_faces(img_data):
            cid = face.get("cluster_id")
            if cid is None or cid == -1:
                continue
            dist = float(np.linalg.norm(query - np.array(face["encoding"])))
            if dist < best_dist:
                best_dist = dist
                best_cluster = cid

    return best_cluster if best_dist <= tolerance else None
