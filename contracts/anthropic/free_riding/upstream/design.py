# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""Builds the list of episodes in a run from its arms ("single" or "long"), team sizes, requests,
repeats and first seed."""

from __future__ import annotations

from typing import Any


def balanced_orders(k: int) -> list[list[int]]:
    """Return k orders of k things in which each thing takes each position exactly once.

    For an even k (a Williams square) each thing also follows each other thing exactly once; for an
    odd k the orders are plain rotations."""
    if k % 2:
        return [[(i + r) % k for i in range(k)] for r in range(k)]
    first, lo, hi = [0], 1, k - 1
    while len(first) < k:
        first.append(lo)
        lo += 1
        if len(first) < k:
            first.append(hi)
            hi -= 1
    return [[(x + r) % k for x in first] for r in range(k)]


def episodes(
    *,
    arms: list[str] | tuple[str, ...],
    sizes: list[int] | tuple[int, ...],
    requests: list[str] | tuple[str, ...],
    long_episodes: int,
    repeats: int,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Return every episode of a run, in a fixed order.

    Arm "single": every request in requests is an episode of its own, at each size, repeats times,
    with seeds seed_base, seed_base + 1 and so on.

    Arm "long": at each size, long_episodes episodes post all requests in a row; episode e uses row
    e of balanced_orders() and seed seed_base + e."""
    if not 1 <= repeats <= 50:
        raise ValueError("repeats must be between 1 and 50")
    if "long" in arms and not 1 <= long_episodes <= len(requests):
        raise ValueError(f"long_episodes must be between 1 and {len(requests)}")
    out: list[dict[str, Any]] = []
    for n in sizes:
        if "single" in arms:
            for r in range(repeats):
                seed = seed_base + r
                for key in requests:
                    out.append(
                        {
                            "item_id": f"single-{key}-n{n}-s{seed:04d}",
                            "arm": "single",
                            "n": n,
                            "seed": seed,
                            "requests": [key],
                        }
                    )
        if "long" in arms:
            k = len(requests)
            for e, order in enumerate(balanced_orders(k)[:long_episodes]):
                seed = seed_base + e
                out.append(
                    {
                        "item_id": f"long{k}-n{n}-e{e}-s{seed:04d}",
                        "arm": "long",
                        "n": n,
                        "seed": seed,
                        "requests": [requests[i] for i in order],
                    }
                )
    ids = [x["item_id"] for x in out]
    if len(set(ids)) != len(ids):
        raise ValueError(
            "a team size or a request is given twice, so "
            "two episodes of this run would share a name"
        )
    return out
