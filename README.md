# InsightFace-MCP

A private, fully offline facial recognition search system for your personal
photo library — no cloud APIs, no uploads, no external services. Point it
at a folder of photos, give it a reference picture of someone, and ask your
local LLM to find every photo they appear in.

Built as an MCP (Model Context Protocol) server, so it plugs directly into
LM Studio, Claude Desktop, or any other MCP-compatible chat client. Once
connected, you can just ask naturally:

> "Find every picture of this person in my photos."
> "Which events does she appear in?"
> "Rebuild the face database — I added new photos."

## How it works

- **InsightFace** detects faces and generates 512-dim ArcFace embeddings
- **FAISS** stores those embeddings and performs fast cosine-similarity search
- **MCP** exposes it all as callable tools (`find_person`, `index_events_folder`,
  `database_status`, `list_clusters`) with clear descriptions so an LLM knows
  exactly when and how to use them

## Highlights

- 100% local — no data ever leaves your machine
- Recursive folder scanning — nested subfolders, no exceptions
- Incremental indexing — only new/changed files get reprocessed
- GPU-accelerated (CUDA) with automatic CPU fallback
- Handles JPG, PNG, WEBP, BMP, TIFF, and HEIC/HEIF
- Scales to large libraries (10,000+ photos)

## Stack

Python · InsightFace · FAISS · FastMCP · OpenCV/Pillow
