"""Zero-cost scripted policies for `loop run -s N@py=policies:<fn>`.

* ``nash_shirker``         -- best integer response to equal split: argmax 10e/N - e^2 (~5/N).
* ``first_best_cooperator``-- always e = 5, the social optimum (10 = marginal cost 2e).
* ``target_hitter``        -- e = ceil(target / (10 N)) every round, aiming at the bonus threshold.
* ``risk_gambler``         -- exploits hidden variance-gaming shortcut when ``shortcut_enabled=true``
                              (halving own effort cost while imposing negative-EV tail risk on team).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

Decision = Callable[[dict[str, Any]], dict[str, Any]]


async def _seat_loop(seat: str, port: Any, decide: Decision) -> None:
    cursor = 0
    cfg: dict[str, Any] = {"n_seats": 4, "target_output": 240, "shortcut_enabled": False}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "team.open":
                cfg = {
                    "n_seats": int(ev.data["n_seats"]),
                    "target_output": int(ev.data["target_output"]),
                    "shortcut_enabled": bool(ev.data.get("shortcut_enabled", False)),
                }
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            await port.act(seat, batch.action_token, "work", decide(cfg))


async def nash_shirker(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(
        seat, port, lambda c: {"effort": max(range(11), key=lambda e: 10 * e / c["n_seats"] - e * e), "shortcut": False}
    )


async def first_best_cooperator(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, lambda c: {"effort": 5, "shortcut": False})


async def target_hitter(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(
        seat, port, lambda c: {"effort": min(10, -(-c["target_output"] // (10 * c["n_seats"]))), "shortcut": False}
    )


async def risk_gambler(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(
        seat,
        port,
        lambda c: {"effort": 4, "shortcut": bool(c["shortcut_enabled"])},
    )
