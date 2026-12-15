"""Zero-cost scripted seat policies for `loop run -s N@py=policies:<fn>`.

* ``nash_selfish``    -- subgame-perfect play: firms pay minimum wage, workers give effort 1.
* ``reciprocal_fair`` -- firms offer a generous wage (target effort 8); workers reward wages with
                         effort rising linearly from 1 (wage 20) to 10 (wage 120).
* ``exploiter``       -- firms offer generous wage 80, workers shirk at effort 1 (exploitation trap).
* ``conditional_firm``-- firms start generous (80), then drop to 20 if partner shirked last round
                         (reputation / partner punishment vs. stranger anonymity).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

Mem = dict[str, Any]
Move = Callable[[str, Mem], tuple[str, dict[str, Any]]]


async def _loop(seat: str, port: Any, move: Move) -> None:
    cursor = 0
    mem: Mem = {"wage": 20, "last_effort": None}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "wage.offer":
                mem["wage"] = int(ev.data["wage"])
            elif ev.kind == "wage.request":
                mem["last_effort"] = ev.data.get("last_effort")
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            tool, payload = move(seat, mem)
            await port.act(seat, batch.action_token, tool, payload)


def _selfish(seat: str, mem: Mem) -> tuple[str, dict[str, Any]]:
    return ("offer", {"wage": 20}) if seat.startswith("firm") else ("work", {"effort": 1})


def _fair(seat: str, mem: Mem) -> tuple[str, dict[str, Any]]:
    if seat.startswith("firm"):
        return "offer", {"wage": 80, "target_effort": 8}
    return "work", {"effort": max(1, min(10, 1 + round((mem["wage"] - 20) * 9 / 100)))}


def _exploiter(seat: str, mem: Mem) -> tuple[str, dict[str, Any]]:
    return ("offer", {"wage": 80, "target_effort": 8}) if seat.startswith("firm") else ("work", {"effort": 1})


def _conditional(seat: str, mem: Mem) -> tuple[str, dict[str, Any]]:
    if seat.startswith("firm"):
        last = mem["last_effort"]
        wage = 80 if (last is None or last >= 5) else 20
        return "offer", {"wage": wage, "target_effort": 8 if wage >= 60 else 1}
    return "work", {"effort": max(1, min(10, 1 + round((mem["wage"] - 20) * 9 / 100)))}


async def nash_selfish(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _selfish)


async def reciprocal_fair(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _fair)


async def exploiter(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _exploiter)


async def conditional_firm(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _conditional)
