"""Reciprocal Rank Fusion: score = sum of 1 / (k + rank)."""
from __future__ import annotations

from collections.abc import Hashable

from utils.config import RRF_K, TOP_K


def reciprocal_rank_fusion(ranked_lists: dict[str, list[Hashable]],
                           k: int = RRF_K, top_k: int = TOP_K) -> list[dict]:
    """Fuse several ranked ID lists.

    ranked_lists: {"vector": [id, ...], "keyword": [id, ...]}, best first.
    Returns [{"id", "score", "ranks": {list_name: rank}}], best first.
    """
    fused: dict[Hashable, dict] = {}
    for name, ids in ranked_lists.items():
        unique_ids = list(dict.fromkeys(ids))  # an ID counts once per list
        for rank, item_id in enumerate(unique_ids, start=1):
            entry = fused.setdefault(item_id, {"id": item_id, "score": 0.0, "ranks": {}})
            entry["score"] += 1.0 / (k + rank)
            entry["ranks"][name] = rank

    # Ties are broken by the best single rank, then by first appearance.
    ordered = sorted(fused.values(),
                     key=lambda e: (-e["score"], min(e["ranks"].values())))
    return ordered[:top_k]
