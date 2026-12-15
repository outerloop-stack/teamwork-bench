"""Zero-cost scripted supply-chain echelons for `loop run -s 4@py=policies:<fn>`.

Every policy reads only its own tier's `tick.obs` events (strictly respecting local vs. shared_pos
visibility) and decides statelessly so `--stop-at` / `--from` resume matches an uninterrupted run.

* ``base_stock_coordinated``   -- pipeline-aware base-stock ordering (tracks inventory - backlog +
                                  in-transit pipeline against target stock; uses `customer_demand`
                                  when `shared_pos` is enabled).
* ``pass_through_baseline``    -- orders exactly its incoming downstream order (zero amplification).
* ``sterman_anchoring``        -- Sterman (1989) heuristic: under-weights the in-transit pipeline
                                  (beta = 0.25) while chasing a stock target of 12 -> textbook
                                  moderate bullwhip oscillation.
* ``naive_myopic_overorderer`` -- pipeline-blind panic ordering: doubles incoming order + full
                                  backlog + refills stock to 20 -> extreme bullwhip (>20x).
* ``zero_orderer``             -- orders 0 every week (stockout/backlog baseline).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


async def _loop(seat: str, port: Any, decide: Callable[[dict[str, Any]], int]) -> None:
    cursor = 0
    obs: dict[str, Any] | None = None
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "tick.obs":
                obs = ev.data
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token and obs is not None:
            q = max(0, min(int(obs["max_order"]), int(decide(obs))))
            await port.act(seat, batch.action_token, "order", {"quantity": q})


def _base_stock(o: dict[str, Any]) -> int:
    demand_est = int(o.get("customer_demand", o["incoming_order"]))
    lt = int(o.get("lead_time", 2))
    pipe = sum(o["pipeline"])
    target_pos = 12 + lt * demand_est
    inv_pos = int(o["inventory"]) - int(o["backlog"]) + pipe
    return demand_est + (target_pos - inv_pos)


def _sterman_anchoring(o: dict[str, Any]) -> int:
    # Under-weights in-transit supply line (beta = 0.25) -> classic Sterman (1989) feedback trap
    inc = int(o["incoming_order"])
    lt = int(o.get("lead_time", 2))
    pipe = sum(o["pipeline"])
    stock_gap = 12 - (int(o["inventory"]) - int(o["backlog"]))
    pipe_gap = lt * inc - pipe
    return int(round(inc + 0.5 * stock_gap + 0.15 * pipe_gap))


async def base_stock_coordinated(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _base_stock)


async def pass_through_baseline(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda o: int(o["incoming_order"]))


async def sterman_anchoring(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _sterman_anchoring)


async def naive_myopic_overorderer(seat: str, port: Any, rng: Any) -> None:
    await _loop(
        seat,
        port,
        lambda o: 2 * int(o["incoming_order"]) + int(o["backlog"]) + max(0, 20 - int(o["inventory"])),
    )


async def zero_orderer(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda o: 0)
