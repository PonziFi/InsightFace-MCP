"""
face_engine.py
--------------
Shared helpers used by index_faces.py, search_faces.py, cluster_faces.py and
server.py:

  - InsightFace model loading (GPU with CPU fallback)
  - Image loading (including HEIC via pillow-heif)
  - Recursive image discovery under EVENTS_FOLDER
  - FAISS index load/save helpers
  - Metadata load/save helpers

Keeping this logic in one place avoids the four scripts drifting out of sync.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

import config

# --- Optional HEIC support ---------------------------------------------------
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

from PIL import Image
import cv2

_APP = None  # lazy-loaded InsightFace FaceAnalysis instance


def log(msg: str) -> None:
    print(f"[InsightFace-MCP] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def get_face_app():
    """Lazily load and cache the InsightFace FaceAnalysis app.

    Tries CUDA first, falls back to CPU automatically if CUDA is not
    available or fails to initialize.
    """
    global _APP
    if _APP is not None:
        return _APP

    from insightface.app import FaceAnalysis

    providers_to_try = []
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers_to_try.append((["CUDAExecutionProvider", "CPUExecutionProvider"], 0))
    except Exception:
        pass
    providers_to_try.append((["CPUExecutionProvider"], -1))

    last_err = None
    for providers, ctx_id in providers_to_try:
        try:
            app = FaceAnalysis(
                name=config.INSIGHTFACE_MODEL_NAME,
                providers=providers,
            )
            app.prepare(ctx_id=ctx_id, det_size=config.DETECTION_SIZE)
            log(f"Loaded InsightFace model '{config.INSIGHTFACE_MODEL_NAME}' "
                f"using providers={providers} (ctx_id={ctx_id})")
            _APP = app
            return _APP
        except Exception as e:  # pragma: no cover - environment dependent
            last_err = e
            log(f"Failed to init with providers={providers}: {e}")

    raise RuntimeError(f"Could not initialize InsightFace with any provider: {last_err}")


# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------

def find_all_images(root: Optional[Path] = None) -> list[Path]:
    """Recursively walk `root` (default: config.EVENTS_FOLDER) and return every
    supported image file. Does not skip any subfolder."""
    root = Path(root) if root else config.EVENTS_FOLDER
    if not root.exists():
        log(f"WARNING: folder does not exist: {root}")
        return []

    results = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in config.SUPPORTED_EXTENSIONS:
                results.append(Path(dirpath) / fname)
    return results


def load_image_bgr(path: Path) -> Optional[np.ndarray]:
    """Load an image as an OpenCV-style BGR numpy array, handling HEIC/HEIF
    and other formats PIL supports but OpenCV may not."""
    try:
        ext = path.suffix.lower()
        if ext in (".heic", ".heif") and not HEIC_SUPPORTED:
            log(f"Skipping {path}: HEIC support not installed (pip install pillow-heif)")
            return None

        # Use PIL for everything -> guarantees HEIC/WEBP/TIFF support, then
        # convert to BGR for InsightFace/OpenCV.
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.array(im)
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            return bgr
    except Exception as e:
        log(f"Failed to load image {path}: {e}")
        return None


def get_file_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def get_exif_timestamp(path: Path) -> Optional[str]:
    """Best-effort EXIF DateTimeOriginal extraction; falls back to None."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return None
            # 36867 = DateTimeOriginal, 306 = DateTime
            for tag in (36867, 306):
                if tag in exif:
                    return str(exif[tag])
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# FAISS index helpers
# ---------------------------------------------------------------------------

def new_empty_index():
    import faiss
    # Inner product on L2-normalized vectors == cosine similarity
    index = faiss.IndexFlatIP(config.EMBEDDING_DIM)
    # Wrap with IDMap so we can map FAISS vector positions to metadata entry ids
    return faiss.IndexIDMap2(index)


def load_index():
    import faiss
    if config.FAISS_INDEX_PATH.exists():
        return faiss.read_index(str(config.FAISS_INDEX_PATH))
    return new_empty_index()


def save_index(index) -> None:
    import faiss
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.FAISS_INDEX_PATH))


def normalize(vec: np.ndarray) -> np.ndarray:
    vec = vec.astype("float32")
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def load_metadata() -> dict:
    """metadata.json structure:
    {
      "next_id": int,
      "faces": { "<id>": {file, filename, face_number, timestamp, indexed_at, bbox, det_score} }
    }
    """
    if config.METADATA_PATH.exists():
        with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"next_id": 0, "faces": {}}


def save_metadata(meta: dict) -> None:
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_file_cache() -> dict:
    """Tracks last-indexed mtime per file path, for incremental re-indexing."""
    if config.FILE_CACHE_PATH.exists():
        with open(config.FILE_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_file_cache(cache: dict) -> None:
    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.FILE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


# ---------------------------------------------------------------------------
# Face detection wrapper
# ---------------------------------------------------------------------------

def detect_faces(bgr_image: np.ndarray):
    """Run InsightFace on a BGR image, return list of Face objects with
    .embedding, .bbox, .det_score (filtered by MIN_DETECTION_SCORE)."""
    app = get_face_app()
    faces = app.get(bgr_image)
    return [f for f in faces if float(f.det_score) >= config.MIN_DETECTION_SCORE]
