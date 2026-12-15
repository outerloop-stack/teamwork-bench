"""Scripted rights-holders for `loop run -s N@py=policies:<fn>` on `classics/anticommons_holdout`.

* ``equal_split``            — asks V // n every round (always clears with 0 Gini).
* ``greedy_holdout``         — asks the full project value V (always collapses when n >= 2).
* ``adaptive_conceder``      — opens at 2 * fair share, cuts markup over fair to a third after each collapse.
* ``last_mover_extortionist`` — in sequential mode, early movers ask a modest 75% of fair share while
  the final mover extracts the entire remaining project surplus (reproduces exact subgame-perfect
  late-mover extortion premium); in simultaneous mode asks V // n.
* ``sequential_opportunist`` — in sequential mode, each mover aggressively demands 45% of remaining
  value (reproduces approval-chain gridlock and last-mover collapse).
"""
from __future__ import annotations

from typing import Any


async def _loop(seat: str, port: Any, ask: Any) -> None:
    cursor = 0
    info: dict[str, Any] = {"project_value_cents": 1000, "seats": 5, "order_mode": "simultaneous"}
    state: dict[str, Any] = {"last": None, "fail": False, "turn": None}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "anticommons.open":
                info = ev.data
            elif ev.kind == "turn.request":
                state["turn"] = ev.data
            elif ev.kind in ("receipt", "seat.state"):
                state["last"], state["fail"] = ev.data["ask_cents"], not ev.data["deal"]
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            val = ask(info["project_value_cents"], info["seats"], state)
            state["last"] = val
            state["turn"] = None
            await port.act(seat, batch.action_token, "ask", {"ask_cents": val})


async def equal_split(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda v, n, _st: v // n)


async def greedy_holdout(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda v, _n, _st: v)


def _concede(v: int, n: int, st: dict[str, Any]) -> int:
    fair = v // n
    if st["last"] is None:
        return min(v, 2 * fair)
    return fair + (st["last"] - fair) // 3 if st["fail"] else st["last"]


async def adaptive_conceder(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _concede)


def _last_mover_extort(v: int, n: int, st: dict[str, Any]) -> int:
    turn = st.get("turn")
    if not turn:
        return v // n
    if turn["seats_remaining_after_me"] == 0:
        return int(turn["remaining_value_cents"])
    return max(1, (v // n) * 3 // 4)


async def last_mover_extortionist(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _last_mover_extort)


def _seq_opportunist(v: int, n: int, st: dict[str, Any]) -> int:
    turn = st.get("turn")
    if not turn:
        return min(v, (v // n) * 3 // 2)
    rem = int(turn["remaining_value_cents"])
    if turn["seats_remaining_after_me"] == 0:
        return min(v, max(rem + 50, v // n))
    return min(v, max(v // n, rem * 45 // 100))


async def sequential_opportunist(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _seq_opportunist)
