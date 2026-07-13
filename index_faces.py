"""
index_faces.py
---------------
Scans config.EVENTS_FOLDER recursively, detects faces in every supported
image, generates normalized InsightFace embeddings, and stores them in a
FAISS index with accompanying metadata.

Supports incremental indexing: files whose mtime hasn't changed since the
last run are skipped. Pass --full to force a complete rebuild.

Usage:
    python index_faces.py            # incremental
    python index_faces.py --full     # full rebuild
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

import config
import face_engine as fe


def remove_faces_for_file(meta: dict, index, file_str: str) -> None:
    """Remove existing metadata + FAISS entries for a file that changed, so
    stale faces don't linger after a re-index."""
    ids_to_remove = [
        int(fid) for fid, entry in meta["faces"].items()
        if entry["file"] == file_str
    ]
    if not ids_to_remove:
        return
    import faiss
    id_arr = np.array(ids_to_remove, dtype="int64")
    index.remove_ids(id_arr)
    for fid in ids_to_remove:
        meta["faces"].pop(str(fid), None)


def index_events_folder(full_rebuild: bool = False, progress_cb=None) -> dict:
    """Main entry point. Returns a summary dict.

    progress_cb(current, total, message) is called periodically if provided,
    useful for MCP tool progress reporting.
    """
    start = time.time()
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    if full_rebuild:
        index = fe.new_empty_index()
        meta = {"next_id": 0, "faces": {}}
        file_cache = {}
        fe.log("Full rebuild requested: starting from an empty database.")
    else:
        index = fe.load_index()
        meta = fe.load_metadata()
        file_cache = fe.load_file_cache()

    all_images = fe.find_all_images()
    total = len(all_images)
    fe.log(f"Found {total} image(s) under {config.EVENTS_FOLDER}")

    images_processed = 0
    images_skipped_unchanged = 0
    faces_added = 0
    errors = 0

    for i, path in enumerate(tqdm(all_images, desc="Indexing", unit="img")):
        file_str = str(path.resolve())
        mtime = fe.get_file_mtime(path)

        if not full_rebuild and file_cache.get(file_str) == mtime:
            images_skipped_unchanged += 1
            if progress_cb and i % config.PROGRESS_LOG_EVERY == 0:
                progress_cb(i, total, f"Skipping unchanged: {path.name}")
            continue

        # File is new or changed -> remove any stale entries first
        remove_faces_for_file(meta, index, file_str)

        bgr = fe.load_image_bgr(path)
        if bgr is None:
            errors += 1
            continue

        try:
            faces = fe.detect_faces(bgr)
        except Exception as e:
            fe.log(f"Detection failed on {path}: {e}")
            errors += 1
            continue

        timestamp = fe.get_exif_timestamp(path)

        embeddings = []
        ids = []
        for face_number, face in enumerate(faces):
            emb = fe.normalize(np.asarray(face.embedding))
            new_id = meta["next_id"]
            meta["next_id"] += 1

            meta["faces"][str(new_id)] = {
                "file": file_str,
                "filename": path.name,
                "face_number": face_number,
                "timestamp": timestamp,
                "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "bbox": [float(x) for x in face.bbox],
                "det_score": float(face.det_score),
            }
            embeddings.append(emb)
            ids.append(new_id)
            faces_added += 1

        if embeddings:
            emb_matrix = np.vstack(embeddings).astype("float32")
            id_arr = np.array(ids, dtype="int64")
            index.add_with_ids(emb_matrix, id_arr)

        file_cache[file_str] = mtime
        images_processed += 1

        if progress_cb and i % config.PROGRESS_LOG_EVERY == 0:
            progress_cb(i, total, f"Processed {path.name} ({len(faces)} face(s))")

    fe.save_index(index)
    fe.save_metadata(meta)
    fe.save_file_cache(file_cache)

    elapsed = time.time() - start
    summary = {
        "images_found": total,
        "images_processed": images_processed,
        "images_skipped_unchanged": images_skipped_unchanged,
        "images_failed": errors,
        "faces_added_this_run": faces_added,
        "total_faces_in_database": index.ntotal,
        "elapsed_seconds": round(elapsed, 2),
    }
    fe.log(f"Indexing complete: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index faces in the Events folder.")
    parser.add_argument("--full", action="store_true", help="Force a full rebuild")
    args = parser.parse_args()
    result = index_events_folder(full_rebuild=args.full)
    print(result)
