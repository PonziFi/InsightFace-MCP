"""
server.py
---------
MCP server exposing local, offline facial-recognition search over an
"Events" photo folder to LM Studio (or any MCP-compatible client).

Tools exposed:
  - find_person(reference_image_path, threshold, max_results)
  - index_events_folder(full_rebuild)
  - database_status()
  - list_clusters(threshold, min_cluster_size)   [optional/exploratory]

Everything runs 100% locally: InsightFace for detection/embeddings, FAISS
for vector search, no network calls, no cloud APIs.

Run directly for stdio MCP transport (what LM Studio expects):
    python server.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP

import config
import face_engine as fe
import index_faces
import search_faces
import cluster_faces as cf

mcp = FastMCP("insightface-events-search")


@mcp.tool()
def find_person(
    reference_image_path: str,
    threshold: float = config.DEFAULT_MATCH_THRESHOLD,
    max_results: int = config.DEFAULT_MAX_RESULTS,
) -> dict:
    """Find every photo in the Events folder (and all nested subfolders)
    containing the same person shown in a reference photo.

    Args:
        reference_image_path: Absolute or relative path to a clear photo of
            the person's face to search for. Relative paths are also checked
            against the known_faces/ folder.
        threshold: Minimum cosine similarity (0.0-1.0) to count as a match.
            Default is tuned for typical use; raise it (e.g. 0.55-0.6) for
            stricter matching, lower it (e.g. 0.35) if you're missing matches.
        max_results: Maximum number of matching images to return.

    Returns:
        A dict with:
          - query: the reference image used
          - threshold: the threshold applied
          - total_matches: number of distinct images matched
          - results: list of {file, filename, confidence, similarity, matches}
            sorted by confidence descending. `confidence` is a 0-100 percentage;
            `matches` lists every individual face in that image that matched
            (an image can contain more than one match, e.g. photo booth shots).
    """
    try:
        results = search_faces.find_person(
            reference_image_path, threshold=threshold, max_results=max_results
        )
    except search_faces.EmptyDatabaseError as e:
        return {"error": str(e), "hint": "Call index_events_folder() first."}
    except search_faces.NoFaceFoundError as e:
        return {"error": str(e), "hint": "Use a clearer, front-facing photo of the person."}
    except FileNotFoundError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": f"Unexpected error during search: {e}"}

    return {
        "query": reference_image_path,
        "threshold": threshold,
        "total_matches": len(results),
        "results": results,
    }


@mcp.tool()
def index_events_folder(full_rebuild: bool = False) -> dict:
    """Scan (or re-scan) the Events folder recursively, detect all faces,
    generate embeddings, and store/update them in the local FAISS database.

    By default this is INCREMENTAL: files that haven't changed since the last
    run are skipped, so it's safe and fast to call repeatedly (e.g. after
    adding new photos). Pass full_rebuild=True to wipe the database and
    reprocess every image from scratch (useful if the model version changed
    or the database seems corrupted).

    This can take a while for large libraries (10,000+ photos) on the first
    run. Subsequent calls only process new or modified files.

    Returns:
        A dict summarizing images found/processed/skipped/failed and the
        resulting total number of faces in the database.
    """
    try:
        summary = index_faces.index_events_folder(full_rebuild=full_rebuild)
    except Exception as e:
        return {"error": f"Indexing failed: {e}"}
    summary["events_folder"] = str(config.EVENTS_FOLDER)
    return summary


@mcp.tool()
def database_status() -> dict:
    """Report the current health and size of the local face database:
    number of images that have been scanned, number of faces indexed, where
    the Events folder and database files live, and whether the database
    appears healthy (index size matches metadata size).

    Call this first if you're unsure whether index_events_folder() needs to
    be run before searching.
    """
    try:
        index = fe.load_index()
        meta = fe.load_metadata()
    except Exception as e:
        return {"error": f"Could not read database: {e}"}

    num_faces_indexed = index.ntotal
    num_faces_metadata = len(meta.get("faces", {}))
    unique_images = len({entry["file"] for entry in meta.get("faces", {}).values()})

    healthy = num_faces_indexed == num_faces_metadata
    events_exists = config.EVENTS_FOLDER.exists()

    return {
        "events_folder": str(config.EVENTS_FOLDER),
        "events_folder_exists": events_exists,
        "images_scanned": unique_images,
        "faces_indexed": num_faces_indexed,
        "metadata_entries": num_faces_metadata,
        "database_healthy": healthy,
        "database_path": str(config.FAISS_INDEX_PATH),
        "metadata_path": str(config.METADATA_PATH),
        "match_threshold_default": config.DEFAULT_MATCH_THRESHOLD,
    }


@mcp.tool()
def list_clusters(threshold: float = 0.5, min_cluster_size: int = 2) -> dict:
    """(Optional/exploratory) Group all indexed faces into clusters of "the
    same person" WITHOUT needing a reference photo for anyone. Useful to get
    a sense of who appears repeatedly across the Events folder before you
    have reference photos for each person.

    Args:
        threshold: Cosine similarity threshold for grouping faces together.
        min_cluster_size: Only return clusters with at least this many faces.

    Returns:
        A dict with total cluster count and, for each cluster, its size and
        a sample of file paths where that person appears.
    """
    try:
        clusters = cf.cluster_faces(threshold=threshold, min_cluster_size=min_cluster_size)
    except Exception as e:
        return {"error": f"Clustering failed: {e}"}
    return {"total_clusters": len(clusters), "clusters": clusters}


if __name__ == "__main__":
    fe.log(f"Starting InsightFace-MCP server. Events folder: {config.EVENTS_FOLDER}")
    mcp.run(transport="stdio")
