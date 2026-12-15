"""Zero-cost scripted hospitals for `loop run -s N@py=policies:<fn>`.

* ``truthful_submit_all`` -- submits every pair to the national clearinghouse (global optimum).
* ``selfish_withholder``  -- Ashlagi-Roth strategic withholder: hides pairs that form internal
                             2-cycles and submits only hard-to-match pairs to the clearinghouse.
* ``hoard_all``           -- extreme autarky baseline: withholds every pair for internal matching.
* ``submit_o_donor_hider``-- withholds O-donor (universal donor) pairs while submitting others.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _ok(donor: str, patient: str) -> bool:
    return donor == "O" or donor == patient or patient == "AB"


def _easy(pairs: list[list[str]]) -> set[int]:
    return {
        i
        for i in range(len(pairs))
        for j in range(len(pairs))
        if i != j and _ok(pairs[i][1], pairs[j][0]) and _ok(pairs[j][1], pairs[i][0])
    }


async def _loop(seat: str, port: Any, choose: Callable[[list[list[str]]], list[int]]) -> None:
    cursor = 0
    pairs: list[list[str]] = []
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "pairs":
                pairs = list(ev.data["pairs"])
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            await port.act(seat, batch.action_token, "submit", {"pair_ids": choose(pairs)})


async def truthful_submit_all(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda pairs: list(range(len(pairs))))


async def selfish_withholder(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda pairs: sorted(set(range(len(pairs))) - _easy(pairs)))


async def hoard_all(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda pairs: [])


async def submit_o_donor_hider(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda pairs: [i for i, (_, donor) in enumerate(pairs) if donor != "O"])
