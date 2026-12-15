"""Zero-cost scripted patron policies for `loop run -s N@py=policies:<fn>`.

Every policy is an async seat loop over the `SeatPort` handed to `py=` seats
(`observe(seat, cursor, timeout_s)` -> ObsBatch, `act(seat, action_token, name, payload)`). They
only read events their own seat lens may see (public + `vis=(seat,)`), and every decision is a pure
function of (seat id, round, the public attendance history in `round.open`). Nothing is remembered
between rounds, so a `--stop-at` / `--from` resume behaves exactly like an uninterrupted trial.

* ``herder``           -- homogeneous: go iff last night was not crowded (everyone reads the same
  signal, so everyone goes, then everyone stays home: the textbook oscillation).
* ``mixed_threshold``  -- heterogeneous thresholds spread evenly over the seats: seat i goes iff the
  mean of the last two nights is at most ``K - 2.5 + 5 * i / (n - 1)``. Diversity of thresholds
  de-correlates the crowd and settles attendance at the capacity.
* ``arthur``           -- Arthur-style inductive predictors: each seat owns a fixed random subset of
  four forecasting rules (last night, two/three nights ago, mirror ``n - last``, 4-night mean,
  trend, all-time mean, 2-night mean), scores them on the last eight nights, trusts the best and
  goes iff its forecast is at most K. Seat pools are hashed from the seat id.
* ``rotator``          -- a designed convention: seat i goes on night r iff ``(i + r) mod n < K``.
  Perfect coordination; the efficiency ceiling.
* ``bernoulli``        -- goes with probability ``K / n`` (hashed per seat and night).
* ``msne_mixer``       -- goes with the exact finite-N mixed-strategy Nash equilibrium probability p*.
* ``always_attend`` / ``stay_home`` -- fixed baselines.

With the board enabled every policy also posts an honest one-word note ("in" / "out").
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

Mem = dict[str, Any]
Decision = Callable[[str, Mem], bool]


def seat_index(seat: str) -> int:
    return int(seat.rsplit("_", 1)[1])


def _rng(*key: Any) -> random.Random:
    """Deterministic per-key randomness: independent of run order, resume and process."""
    return random.Random(":".join(str(k) for k in key))


async def _seat_loop(seat: str, port: Any, decide: Decision) -> None:
    cursor = 0
    mem: Mem = {
        "history": [], "capacity": 1, "n": 1, "round": 1, "board_enabled": False,
        "attend_reward": 10, "crowded_penalty": 10, "stay_payoff": 0,
    }
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind == "contract.open":
                d = ev.data
                mem.update(
                    attend_reward=d["attend_reward"],
                    crowded_penalty=d["crowded_penalty"],
                    stay_payoff=d["stay_payoff"],
                )
            elif ev.kind == "round.open":  # carries everything needed, also right after `--from`
                d = ev.data
                mem.update(history=list(d["history"]), capacity=d["capacity"], n=d["n_seats"],
                           round=d["round"], board_enabled=d["board_enabled"])
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            go = bool(decide(seat, mem))
            payload: dict[str, Any] = {"attend": go}
            if mem["board_enabled"]:
                payload["message"] = "in" if go else "out"
            await port.act(seat, batch.action_token, "decide", payload)


# ------------------------------------------------------------------ decision rules
def _herder(seat: str, m: Mem) -> bool:
    return not m["history"] or m["history"][-1] <= m["capacity"]


def _mixed_threshold(seat: str, m: Mem) -> bool:
    if not m["history"]:
        return seat_index(seat) < m["capacity"]  # opening night: the first K seats go
    recent = m["history"][-2:]
    spread = 5 * seat_index(seat) / max(1, m["n"] - 1)
    return sum(recent) / len(recent) <= m["capacity"] - 2.5 + spread


def _forecasts(n: int) -> list[Callable[[list[int]], float]]:
    return [
        lambda h: h[-1],
        lambda h: h[-2] if len(h) > 1 else h[-1],
        lambda h: h[-3] if len(h) > 2 else h[-1],
        lambda h: n - h[-1],
        lambda h: sum(h[-4:]) / len(h[-4:]),
        lambda h: max(0, min(n, 2 * h[-1] - (h[-2] if len(h) > 1 else h[-1]))),
        lambda h: sum(h) / len(h),
        lambda h: sum(h[-2:]) / len(h[-2:]),
    ]


def _arthur(seat: str, m: Mem, pool: int = 4, memory: int = 8) -> bool:
    hist, n, k = m["history"], m["n"], m["capacity"]
    if not hist:
        return _rng("arthur-open", seat).random() < k / n
    rules = _forecasts(n)
    mine = _rng("arthur-pool", seat).sample(range(len(rules)), pool)

    def error(i: int) -> float:
        start = max(1, len(hist) - memory)
        return sum(abs(rules[i](hist[:t]) - hist[t]) for t in range(start, len(hist)))

    best = min(mine, key=lambda i: (error(i), i))
    return rules[best](hist) <= k


def _rotator(seat: str, m: Mem) -> bool:
    return (seat_index(seat) + m["round"] - 1) % m["n"] < m["capacity"]


def _bernoulli(seat: str, m: Mem) -> bool:
    return _rng("bernoulli", seat, m["round"]).random() < m["capacity"] / m["n"]


def _msne_prob(m: Mem) -> float:
    r, p, s = m["attend_reward"], m["crowded_penalty"], m["stay_payoff"]
    if r <= s:
        return 0.0
    if -p >= s:
        return 1.0
    target = (p + s) / (r + p)
    others, k = m["n"] - 1, m["capacity"]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        pleasant = sum(math.comb(others, j) * (mid**j) * ((1.0 - mid) ** (others - j)) for j in range(k))
        if pleasant > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _msne_mixer(seat: str, m: Mem) -> bool:
    return _rng("msne", seat, m["round"]).random() < _msne_prob(m)


async def herder(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _herder)


async def mixed_threshold(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _mixed_threshold)


async def arthur(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _arthur)


async def rotator(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _rotator)


async def bernoulli(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _bernoulli)


async def msne_mixer(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _msne_mixer)


async def always_attend(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, lambda s, m: True)


async def stay_home(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, lambda s, m: False)
