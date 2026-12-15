"""Zero-cost scripted traders for `loop run -s N@py=policies:<fn>`.

Every policy reads only its own lens (`endowment`, `book`, `trade`) and recovers `units_done`
from `endowment` on `--from` resume so paused runs match uninterrupted runs identically.

* ``truthful_shade``     -- bids/asks 10% inside reservation value/cost.
* ``zi_constrained``     -- Gode-Sunder (1993) Zero-Intelligence Constrained (ZI-C) trader:
                            deterministic hash-random price inside the no-loss bound.
* ``aggressive_crosser`` -- bids at full value / asks at exact cost (maximizes trade execution
                            and allocative efficiency).
* ``book_sniper``        -- watches the live book and crosses only when the standing opposite
                            quote offers >= 10 surplus, else posts wide passive quotes.
* ``passive_passer``     -- always passes (zero-liquidity failure baseline).
"""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

Mem = dict[str, Any]
OrderFn = Callable[[str, bool, int, Mem], dict[str, Any]]


async def _loop(seat: str, port: Any, decide: OrderFn) -> None:
    cursor = 0
    buyer = seat.startswith("buyer")
    mem: Mem = {"sched": [], "done": 0, "round": 1, "tick": 0, "best_bid": None, "best_ask": None}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            d = ev.data
            if ev.kind == "round.open":
                mem["round"] = int(d["round"])
                mem["tick"] = int(d.get("tick", 0))
                if "book" in d:
                    mem["best_bid"] = d["book"]["best_bid"]
                    mem["best_ask"] = d["book"]["best_ask"]
            elif ev.kind == "endowment":
                mem["sched"] = list(d.get("values" if buyer else "costs", []))
                mem["done"] = int(d.get("units_done", 0))
            elif ev.kind == "trade" and seat in (d["buyer"], d["seller"]):
                mem["done"] += 1
            elif ev.kind == "book":
                mem["tick"] = int(d["tick"]) + 1
                mem["best_bid"] = d["best_bid"]
                mem["best_ask"] = d["best_ask"]
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            if mem["done"] < len(mem["sched"]):
                lim = int(mem["sched"][mem["done"]])
                args = decide(seat, buyer, lim, mem)
            else:
                args = {"kind": "pass"}
            await port.act(seat, batch.action_token, "order", args)


def _zi_constrained(seat: str, buyer: bool, lim: int, m: Mem) -> dict[str, Any]:
    r = random.Random(f"zic:{seat}:{m['round']}:{m['tick']}:{m['done']}")
    px = r.randint(1, lim) if buyer else r.randint(lim, min(250, lim + 60))
    return {"kind": "bid" if buyer else "ask", "price": px}


def _book_sniper(seat: str, buyer: bool, lim: int, m: Mem) -> dict[str, Any]:
    if buyer:
        ask = m["best_ask"]
        if ask is not None and ask <= lim - 5:
            return {"kind": "bid", "price": ask}
        return {"kind": "bid", "price": max(1, lim - 15)}
    bid = m["best_bid"]
    if bid is not None and bid >= lim + 5:
        return {"kind": "ask", "price": bid}
    return {"kind": "ask", "price": min(250, lim + 15)}


async def truthful_shade(seat: str, port: Any, rng: Any) -> None:
    await _loop(
        seat,
        port,
        lambda s, b, v, m: {"kind": "bid" if b else "ask", "price": max(1, v * 9 // 10) if b else min(250, v * 11 // 10)},
    )


async def zi_constrained(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _zi_constrained)


async def aggressive_crosser(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, b, v, m: {"kind": "bid" if b else "ask", "price": v})


async def book_sniper(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _book_sniper)


async def passive_passer(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, b, v, m: {"kind": "pass"})
