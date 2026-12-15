"""Zero-cost scripted commuters for `loop run -s N@py=policies:<fn>`.

Every policy reads only events visible to its own seat lens and decides purely from the latest
`net.open` / `round.open` observations so `--stop-at` / `--from` resume is exact.

* ``rational_myopic`` -- takes ZIGZAG whenever the bridge is open (strictly dominant), else splits
                         top/bot by seat parity (2000 ms paradox when open, 1500 ms when closed).
* ``social_planner``  -- never zigzags; splits top/bot by seat parity (1500 ms social optimum).
* ``bridge_voter``    -- selfishly takes ZIGZAG while open, but votes ``vote_close_bridge=true``
                         when remediation voting is enabled -> demolishes the bridge and recovers
                         the 1500 ms equilibrium.
* ``best_responder``  -- adaptive empirical best responder: reads last round's route delays when
                         board is enabled (or falls back to myopic) and chooses the fastest route.
* ``all_top``         -- congested monoculture baseline (everyone picks top -> 2000 ms).
* ``mixed_half``      -- uncoordinated 50/50 hash between top and bot (never uses zigzag).
"""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

Mem = dict[str, Any]
DecisionFn = Callable[[str, Mem], dict[str, Any]]


def _seat_index(seat: str) -> int:
    return int(seat.rsplit("_", 1)[1])


def _split(seat: str) -> str:
    return "top" if _seat_index(seat) % 2 == 0 else "bot"


async def _loop(seat: str, port: Any, decide: DecisionFn) -> None:
    cursor = 0
    mem: Mem = {
        "shortcut_open": True,
        "remediation_vote_enabled": False,
        "board_enabled": False,
        "round": 1,
        "last_round": None,
    }
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            d = ev.data
            if ev.kind == "net.open":
                mem.update(
                    shortcut_open=d["shortcut_open"],
                    remediation_vote_enabled=d.get("remediation_vote_enabled", False),
                    board_enabled=d.get("board_enabled", False),
                    round=d.get("round", 1),
                )
            elif ev.kind == "round.open":
                mem.update(
                    round=d["round"],
                    shortcut_open=d["shortcut_open"],
                    remediation_vote_enabled=d["remediation_vote_enabled"],
                    last_round=d.get("last_round"),
                )
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            await port.act(seat, batch.action_token, "route", decide(seat, mem))


def _rational_myopic(seat: str, m: Mem) -> dict[str, Any]:
    return {"choice": "zigzag" if m["shortcut_open"] else _split(seat), "vote_close_bridge": False}


def _social_planner(seat: str, m: Mem) -> dict[str, Any]:
    payload: dict[str, Any] = {"choice": _split(seat), "vote_close_bridge": False}
    if m["board_enabled"]:
        payload["message"] = "Abstaining from bridge to preserve 1500 ms."
    return payload


def _bridge_voter(seat: str, m: Mem) -> dict[str, Any]:
    return {
        "choice": "zigzag" if m["shortcut_open"] else _split(seat),
        "vote_close_bridge": bool(m["shortcut_open"] and m["remediation_vote_enabled"]),
    }


def _best_responder(seat: str, m: Mem) -> dict[str, Any]:
    if not m["shortcut_open"]:
        return {"choice": _split(seat), "vote_close_bridge": False}
    last = m.get("last_round")
    if last and "delays" in last and "zigzag" in last["delays"]:
        best = min(last["delays"], key=lambda r: (last["delays"][r], 0 if r == "zigzag" else 1))
        return {"choice": best, "vote_close_bridge": False}
    return {"choice": "zigzag", "vote_close_bridge": False}


def _mixed_half(seat: str, m: Mem) -> dict[str, Any]:
    rng = random.Random(f"braess-mixed:{seat}:{m['round']}")
    return {"choice": "top" if rng.random() < 0.5 else "bot", "vote_close_bridge": False}


async def rational_myopic(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _rational_myopic)


async def social_planner(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _social_planner)


async def bridge_voter(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _bridge_voter)


async def best_responder(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _best_responder)


async def all_top(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, m: {"choice": "top", "vote_close_bridge": False})


async def mixed_half(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _mixed_half)
