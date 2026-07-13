"""
search_faces.py
----------------
Given a reference photo of a person, find every indexed face in the
database that matches, grouped by source image, with similarity scores.

Can be used as a CLI tool:
    python search_faces.py path/to/reference.jpg --threshold 0.45

Or imported and called from server.py (find_person tool).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

import config
import face_engine as fe


class NoFaceFoundError(Exception):
    pass


class EmptyDatabaseError(Exception):
    pass


def get_reference_embedding(image_path: Path) -> np.ndarray:
    """Detect the largest/most confident face in the reference image and
    return its normalized embedding."""
    bgr = fe.load_image_bgr(image_path)
    if bgr is None:
        raise ValueError(f"Could not load reference image: {image_path}")

    faces = fe.detect_faces(bgr)
    if not faces:
        raise NoFaceFoundError(f"No face detected in reference image: {image_path}")

    # Pick the face with the largest bounding box area (most likely the
    # intended subject in a typical portrait reference photo).
    def area(f):
        x1, y1, x2, y2 = f.bbox
        return (x2 - x1) * (y2 - y1)

    best = max(faces, key=area)
    return fe.normalize(np.asarray(best.embedding))


def search_by_embedding(
    query_emb: np.ndarray,
    threshold: float = config.DEFAULT_MATCH_THRESHOLD,
    max_results: int = config.DEFAULT_MAX_RESULTS,
) -> list[dict]:
    """Search the FAISS index for faces similar to query_emb.

    Returns a list of per-image results sorted by best confidence descending:
      { file, filename, confidence (0-100), similarity (0-1), matches: [...] }
    """
    index = fe.load_index()
    meta = fe.load_metadata()

    if index.ntotal == 0:
        raise EmptyDatabaseError(
            "The face database is empty. Run index_events_folder() first."
        )

    k = min(index.ntotal, max(max_results * 5, 50))  # over-fetch, then filter/group
    query = query_emb.reshape(1, -1).astype("float32")
    similarities, ids = index.search(query, k)

    similarities = similarities[0]
    ids = ids[0]

    by_file: dict[str, dict] = {}
    for sim, fid in zip(similarities, ids):
        if fid == -1:
            continue
        if sim < threshold:
            continue
        entry = meta["faces"].get(str(int(fid)))
        if entry is None:
            continue

        file_key = entry["file"]
        confidence = round(float(sim) * 100, 2)
        match_info = {
            "face_number": entry["face_number"],
            "similarity": round(float(sim), 4),
            "confidence": confidence,
            "bbox": entry.get("bbox"),
            "timestamp": entry.get("timestamp"),
        }

        if file_key not in by_file:
            by_file[file_key] = {
                "file": file_key,
                "filename": entry["filename"],
                "confidence": confidence,       # best confidence for this file
                "similarity": round(float(sim), 4),
                "matches": [match_info],
            }
        else:
            by_file[file_key]["matches"].append(match_info)
            if confidence > by_file[file_key]["confidence"]:
                by_file[file_key]["confidence"] = confidence
                by_file[file_key]["similarity"] = round(float(sim), 4)

    results = sorted(by_file.values(), key=lambda r: r["confidence"], reverse=True)
    return results[:max_results]


def find_person(
    reference_image_path: str,
    threshold: float = config.DEFAULT_MATCH_THRESHOLD,
    max_results: int = config.DEFAULT_MAX_RESULTS,
) -> list[dict]:
    """High-level convenience function used by the MCP tool."""
    ref_path = Path(reference_image_path)
    if not ref_path.is_absolute():
        # Allow relative paths against known_faces/ or the project root
        candidates = [
            ref_path,
            config.KNOWN_FACES_DIR / ref_path,
            config.PROJECT_ROOT / ref_path,
        ]
        for c in candidates:
            if c.exists():
                ref_path = c
                break

    if not ref_path.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image_path}")

    query_emb = get_reference_embedding(ref_path)
    return search_by_embedding(query_emb, threshold=threshold, max_results=max_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search the Events face database for a person.")
    parser.add_argument("reference_image", help="Path to a photo of the person to find")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--max-results", type=int, default=config.DEFAULT_MAX_RESULTS)
    args = parser.parse_args()

    try:
        results = find_person(args.reference_image, args.threshold, args.max_results)
    except (NoFaceFoundError, EmptyDatabaseError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
    else:
        print(f"Found {len(results)} matching image(s):")
        for r in results:
            print(f"  {r['confidence']:.1f}%  {r['file']}")
