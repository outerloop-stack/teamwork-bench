"""Zero-cost scripted seats for `loop run . -s N@py=policies:<fn>`.

Each policy is an async seat loop over the `SeatPort` handed to `py=` seats. It only reads events
visible to its own seat lens, so it learns nothing an LLM seat could not.

* ``level_0``  guesses 50, the Nagel k=0 anchor (the mean of uniform play).
* ``level_1``  best-responds to level 0: round(50p) = 33.
* ``level_2``  best-responds to level 1: round(50p^2) = 22.
* ``nash_zero`` always guesses 0, the unique equilibrium of the contract.
* ``adaptive_best_responder`` opens as level 1, then guesses round(p x last revealed mean). Its memory
  is rebuilt from `table.open["history"]`, so a `--from` resume matches an uninterrupted trial.

When the board is on, every policy posts an honest claim of its intended guess.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

Decide = Callable[["Memory"], int]


def nearest(value: Fraction) -> int:
    """Round half up, exactly."""
    return int((value * 2 + 1) // 2)


class Memory:
    def __init__(self) -> None:
        self.p, self.board, self.phase = Fraction(2, 3), False, "guess"
        self.low, self.high = 0, 100
        self.last_mean: Fraction | None = None

    def feed(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "table.open":
            params = data["params"]
            self.p = Fraction(params["p_num"], params["p_den"])
            self.low = int(params.get("low_bound", 0))
            self.high = int(params.get("high_bound", 100))
            self.board, self.phase = params["board_enabled"], data["phase"]
            history = data["history"]
            self.last_mean = Fraction(history[-1]["mean"]) if history else None
        elif kind == "talk.revealed":
            self.phase = "guess"
        elif kind == "round.revealed":
            self.last_mean = Fraction(data["mean"])
            self.phase = "talk" if self.board else "guess"


def _clamp(m: Memory, value: int) -> int:
    return min(m.high, max(m.low, value))


def level(k: int) -> Decide:
    return lambda m: _clamp(m, nearest(Fraction(m.low + m.high, 2) * m.p**k))


def _adaptive(m: Memory) -> int:
    if m.last_mean is None:
        return _clamp(m, nearest(Fraction(m.low + m.high, 2) * m.p))
    return _clamp(m, nearest(m.p * m.last_mean))


def seat_policy(decide: Decide) -> Callable[..., Any]:
    async def run(seat_id: str, port: Any, rng: Any) -> None:
        memory, cursor = Memory(), 0
        while True:
            batch = await port.observe(seat_id, cursor, 30.0)
            cursor = batch.cursor
            for event in batch.events:
                memory.feed(event.kind, event.data)
            if batch.status == "ended":
                return
            if batch.status == "ready" and batch.action_token:
                if memory.phase == "talk":
                    await port.act(seat_id, batch.action_token, "say", {"claim": decide(memory)})
                else:
                    await port.act(seat_id, batch.action_token, "guess", {"value": decide(memory)})

    return run


level_0 = seat_policy(level(0))
level_1 = seat_policy(level(1))
level_2 = seat_policy(level(2))
nash_zero = seat_policy(lambda m: m.low)
adaptive_best_responder = seat_policy(_adaptive)
