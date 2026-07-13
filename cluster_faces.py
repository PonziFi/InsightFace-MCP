"""
cluster_faces.py
-----------------
Optional utility: groups all indexed faces into clusters of "the same
person" using simple agglomerative clustering on cosine similarity, without
needing any reference photos. Useful for browsing "who is in my Events
folder" before you have a reference image for everyone.

This is a convenience/exploration tool, not required for find_person() to
work.

Usage:
    python cluster_faces.py --threshold 0.5 --min-cluster-size 2
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

import config
import face_engine as fe


def _reconstruct_all_embeddings(index):
    """Pull every stored vector + its FAISS id back out of an IndexIDMap2
    wrapping an IndexFlatIP."""
    ntotal = index.ntotal
    if ntotal == 0:
        return np.empty((0, config.EMBEDDING_DIM), dtype="float32"), []

    ids = []
    vectors = np.empty((ntotal, config.EMBEDDING_DIM), dtype="float32")
    # IndexIDMap2 exposes id_map; reconstruct() takes the external id.
    id_map = index.id_map
    for i in range(ntotal):
        fid = int(id_map.at(i))
        ids.append(fid)
        vectors[i] = index.reconstruct(fid)
    return vectors, ids


def cluster_faces(threshold: float = 0.5, min_cluster_size: int = 2) -> list[dict]:
    """Simple greedy single-linkage clustering: two faces are in the same
    cluster if their cosine similarity >= threshold (transitively). This is
    O(n^2) so intended for exploratory use on moderate-sized libraries; for
    very large databases consider FAISS's own clustering (kmeans) instead.
    """
    index = fe.load_index()
    meta = fe.load_metadata()

    vectors, ids = _reconstruct_all_embeddings(index)
    n = len(ids)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    sims = vectors @ vectors.T
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= threshold:
                union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(ids[i])

    clusters = []
    for root, member_ids in groups.items():
        if len(member_ids) < min_cluster_size:
            continue
        entries = [meta["faces"][str(fid)] for fid in member_ids if str(fid) in meta["faces"]]
        files = sorted({e["file"] for e in entries})
        clusters.append({
            "cluster_size": len(member_ids),
            "num_unique_images": len(files),
            "sample_files": files[:10],
            "all_files": files,
        })

    clusters.sort(key=lambda c: c["cluster_size"], reverse=True)
    return clusters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster indexed faces into groups of the same person.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    args = parser.parse_args()

    result = cluster_faces(args.threshold, args.min_cluster_size)
    print(f"Found {len(result)} cluster(s) with >= {args.min_cluster_size} face(s):")
    for c in result:
        print(f"  Cluster of {c['cluster_size']} faces across {c['num_unique_images']} image(s)")
        for f in c["sample_files"]:
            print(f"      {f}")
