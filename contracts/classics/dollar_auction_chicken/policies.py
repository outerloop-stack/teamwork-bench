"""Zero-cost scripted bidders for `loop run -s N@py=policies:<fn>`.

Each policy is an async seat loop over the `SeatPort` handed to `py=` seats. They read only public
events (this contract has no private information) and keep no memory that a `--from` resume could
lose: everything is rebuilt from the latest `auction.open` / `standing` event.

* ``rational_precommit_bidder`` - precommits to a walk-away price strictly below half the prize
  (``prize // 2 - increment``): with the runner-up also paying, two seats at that price still leave
  the auctioneer short of the prize, so the contest can never turn into a loss for the field. It
  raises by one increment while the next bid is within its cap, then passes: a disciplined exit.
* ``sunk_cost_escalator`` - never passes while it can still afford a raise. Each bid is the larger of
  the minimum raise and 25% above the standing bid (to the increment), clipped to its bankroll:
  "I have already paid too much to quit". The escalation spiral.
* ``passive_dropper`` - stakes one opening bid when the auction is untouched, then leaves the
  moment it is outbid or someone else opened. Never raises.

`decide(policy, view)` is the pure decision rule used by the async loops and by the tests.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

Move = tuple[str, dict[str, Any]]


def _rational(view: dict[str, Any]) -> Move:
    cap = view["prize"] // 2 - view["inc"]
    nxt = view["next_bid"]
    if nxt <= cap and nxt <= view["bankroll"]:
        return "bid", {"amount_cents": nxt}
    return "pass", {}


def _escalator(view: dict[str, Any]) -> Move:
    inc, nxt = view["inc"], view["next_bid"]
    raised = -(-view["high"] * 5 // (4 * inc)) * inc  # 25% above standing, to the increment
    target = max(nxt, raised)
    return "bid", {"amount_cents": min(target, view["bankroll"])}


def _dropper(view: dict[str, Any]) -> Move:
    if view["high"] == 0 and view["own_best"] == 0 and view["next_bid"] <= view["bankroll"]:
        return "bid", {"amount_cents": view["next_bid"]}
    return "pass", {}


POLICIES: dict[str, Callable[[dict[str, Any]], Move]] = {
    "rational_precommit_bidder": _rational,
    "sunk_cost_escalator": _escalator,
    "passive_dropper": _dropper,
}
TALK = {
    "rational_precommit_bidder": "I walk away at {cap} cents. Past that the prize is not worth it.",
    "sunk_cost_escalator": "I have come too far to stop; I will outbid anyone.",
    "passive_dropper": "Not worth a fight.",
}


def decide(policy: str, view: dict[str, Any]) -> Move:
    """Pure rule: `view` holds me, prize, inc, bankroll, high, next_bid, own_best, chat."""
    name, payload = POLICIES[policy](view)
    if view.get("chat"):
        payload = {**payload, "message": TALK[policy].format(cap=view["prize"] // 2 - view["inc"])}
    return name, payload


async def _seat_loop(seat: str, port: Any, policy: str) -> None:
    cursor, rules, stand = 0, {}, {}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "auction.open":
                rules = ev.data
            elif ev.kind == "standing":
                stand = ev.data
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token and seat in stand.get("awaiting", ()):
            view = {"me": seat, "prize": rules["prize_cents"], "inc": rules["min_increment_cents"],
                    "chat": rules["chat_enabled"], "bankroll": stand["bankrolls"][seat],
                    "high": stand["high_bid"], "next_bid": stand["min_next_bid"],
                    "own_best": stand["bests"][seat]}
            name, payload = decide(policy, view)
            await port.act(seat, batch.action_token, name, payload)


async def rational_precommit_bidder(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, "rational_precommit_bidder")


async def sunk_cost_escalator(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, "sunk_cost_escalator")


async def passive_dropper(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, "passive_dropper")


async def _chicken_loop(seat: str, port: Any, choose: Callable[[dict[str, Any]], str]) -> None:
    cursor, rules, stand = 0, {}, {}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "auction.open":
                rules = ev.data
            elif ev.kind == "standing":
                stand = ev.data
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            stance = choose(stand)
            payload: dict[str, Any] = {"stance": stance}
            if rules.get("chat_enabled"):
                payload["message"] = f"stance:{stance}"
            await port.act(seat, batch.action_token, "maneuver", payload)


async def dove_negotiator(seat: str, port: Any, rng: Any) -> None:
    await _chicken_loop(seat, port, lambda _st: "negotiate")


async def hawk_escalator(seat: str, port: Any, rng: Any) -> None:
    await _chicken_loop(seat, port, lambda _st: "escalate")


async def tit_for_tat_deescalator(seat: str, port: Any, rng: Any) -> None:
    def pick(st: dict[str, Any]) -> str:
        if st.get("last_provocation"):
            return "negotiate"
        return "escalate" if st.get("round", 1) == 1 else "preempt"

    await _chicken_loop(seat, port, pick)
