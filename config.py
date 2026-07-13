"""
config.py
---------
Central configuration for the InsightFace-MCP server.
Edit the values below to match your setup.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Root of the project (folder this file lives in)
PROJECT_ROOT = Path(__file__).resolve().parent

# Folder that will be recursively scanned for photos.
# Change this to an absolute path if "Events" does not live next to this file,
# e.g. r"C:\Users\you\Pictures\Events"
EVENTS_FOLDER = Path(r"C:\Users\Ficti\Downloads\Events\Events")

# Database folder (FAISS index + metadata)
DATABASE_DIR = PROJECT_ROOT / "database"
FAISS_INDEX_PATH = DATABASE_DIR / "faces.index"
METADATA_PATH = DATABASE_DIR / "metadata.json"
FILE_CACHE_PATH = DATABASE_DIR / "file_cache.json"  # tracks mtimes for incremental re-index

# Folder where reference photos of known people can optionally be stored
KNOWN_FACES_DIR = PROJECT_ROOT / "known_faces"

# ---------------------------------------------------------------------------
# Image handling
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"
}

# ---------------------------------------------------------------------------
# InsightFace settings
# ---------------------------------------------------------------------------

# Model pack. "buffalo_l" is the standard high-accuracy pack InsightFace ships.
INSIGHTFACE_MODEL_NAME = "buffalo_l"

# Detection size (larger = more accurate but slower). Must be multiple of 32.
DETECTION_SIZE = (640, 640)

# ctx_id: 0 = first GPU (CUDA), -1 = CPU only.
# The server auto-detects CUDA availability at runtime; this is just the
# preferred default if detection is inconclusive.
PREFERRED_CTX_ID = 0

# Minimum detection confidence to accept a face
MIN_DETECTION_SCORE = 0.5

# ---------------------------------------------------------------------------
# FAISS / matching settings
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 512  # buffalo_l ArcFace embedding size

# Cosine-similarity threshold (0-1) above which a face is considered a match.
# Embeddings are L2-normalized and FAISS uses inner product, so this is
# equivalent to cosine similarity.
DEFAULT_MATCH_THRESHOLD = 0.45

# Max results returned per search
DEFAULT_MAX_RESULTS = 200

# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------

# Number of worker threads for image I/O (face detection itself is done
# single-threaded per process to keep GPU usage safe/serial).
IO_WORKERS = 4

# Batch size hint for progress reporting during indexing
PROGRESS_LOG_EVERY = 25
