"""Scripted seat policies for `loop run -s N@py=policies:<fn>` (all self-contained).

* ``truthful_equal_cutter`` — cuts into pieces of equal own value; ranks pieces by true own value.
* ``greedy_biased_cutter``  — cuts so the first n-1 pieces are each worth only 1/(2n) of own value (hoping the
  last, leftover piece is big); ranks truthfully.
* ``naive_equal_length_cutter`` — ignores private valuations and cuts into equal physical lengths.
* ``strategic_chooser``     — as chooser ranks by own value, breaking ties toward longer pieces; as cutter plays
  equal-value cuts (guarantees >= 1/n whatever choosers do).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

Move = Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]] | None]


def worth(v: list[int], a: int, b: int, seg: int) -> int:
    return sum(x * max(0, min(b, (k + 1) * seg) - max(a, k * seg)) for k, x in enumerate(v))


def quantile_cuts(m: dict[str, Any], num: int, den: int) -> list[int]:
    """Cut k (1-based) at the smallest x with own cumulative value >= k*num/den of the total."""
    v, length, n = m["values"], m["length"], m["seats"]
    seg, total = length // m["segments"], 1000 * (length // m["segments"])
    cuts: list[int] = []
    for k in range(1, n):
        x = next(x for x in range(length + 1) if worth(v, 0, x, seg) * den >= k * num * total)
        lo = (cuts[-1] if cuts else 0) + 1
        cuts.append(max(lo, min(x, length - (n - k))))
    return cuts


def rank(m: dict[str, Any], pieces: list[list[int]]) -> list[int]:
    seg = m["length"] // m["segments"]
    return sorted(range(len(pieces)), key=lambda i: (-worth(m["values"], *pieces[i], seg), -(pieces[i][1] - pieces[i][0]), i))


async def _loop(seat: str, port: Any, move: Move) -> None:
    cursor, mem = 0, {}
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "valuation.private":
                mem.update(ev.data)
            elif ev.kind in ("cut.request", "choice.request"):
                mem["request"], mem["pieces"] = ev.kind, ev.data.get("pieces")
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token and (m := move(seat, mem)):
            await port.act(seat, batch.action_token, m[0], m[1])


def _move(cutter_cuts: Callable[[dict[str, Any]], list[int]]) -> Move:
    def move(seat: str, m: dict[str, Any]):
        if m.get("request") == "cut.request":
            return "cut", {"cuts": cutter_cuts(m)}
        return "choose", {"ranking": rank(m, m["pieces"])}
    return move


async def truthful_equal_cutter(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _move(lambda m: quantile_cuts(m, 1, m["seats"])))


async def greedy_biased_cutter(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _move(lambda m: quantile_cuts(m, 1, 2 * m["seats"])))


async def naive_equal_length_cutter(seat: str, port: Any, rng: Any) -> None:
    await _loop(
        seat,
        port,
        _move(lambda m: [m["length"] * i // m["seats"] for i in range(1, m["seats"])]),
    )


async def strategic_chooser(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _move(lambda m: quantile_cuts(m, 1, m["seats"])))
