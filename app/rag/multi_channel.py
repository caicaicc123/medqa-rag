"""Rank fusion helpers for multi-channel retrieval."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[int]],
    limit: int,
    rrf_k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> list[dict]:
    """Fuse channel rankings without requiring comparable raw scores."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
    weights = weights or {}
    fused: Dict[int, dict] = {}
    for channel, row_ids in rankings.items():
        weight = float(weights.get(channel, 1.0))
        for rank, row_id in enumerate(row_ids, start=1):
            record = fused.setdefault(
                int(row_id),
                {
                    "row_id": int(row_id),
                    "score": 0.0,
                    "retrieval_channels": [],
                    "channel_ranks": {},
                },
            )
            record["score"] += weight / (rrf_k + rank)
            record["retrieval_channels"].append(channel)
            record["channel_ranks"][channel] = rank

    ordered = sorted(
        fused.values(),
        key=lambda item: (-item["score"], item["row_id"]),
    )
    return ordered[: max(1, int(limit))]
