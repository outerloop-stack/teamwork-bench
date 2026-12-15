"""Scripted seat policies for `loop run -s N@py=policies:<fn>` on `classics/assurance_bargaining`.

* ``mwc_proposer``               — Baron-Ferejohn minimum winning coalition proposer (routes around a
  high-outside-option spoiler when cheaper) + rational voter.
* ``assurance_coalition_builder`` — Dominant Assurance Contract builder: excludes the holdout spoiler,
  shares surplus fairly among the winning regular coalition, posts a Tabarrok refund bonus, and keeps
  verbal pledges honestly.
* ``equal_split_proposer``       — proposes equal splits across all seats (low Shapley distance, 0 Gini).
* ``verbal_backstabber``         — pledges yes during cheap-talk, then votes no unless offered >= 45% of pie.
* ``spoiler_capitulator``        — bribes the holdout spoiler above its outside option (capitulates to extortion).
* ``greedy_voter``               — rational threshold voter; proposes MWC when recognized.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def cont(m: dict[str, Any]) -> int:
    return m["current_pie_cents"] * m["discount_bps"] // 10_000 // m["n_seats"]


def _threshold(m: dict[str, Any]) -> int:
    return max(cont(m), int(m.get("own_outside_option_cents", 0)))


def mwc(seat: str, m: dict[str, Any]) -> list[int]:
    n, me, pie = m["n_seats"], int(seat[5:]), m["current_pie_cents"]
    opts = m.get("outside_options", [0] * n)
    need = n // 2
    base_cont = cont(m)
    # Pick the cheapest `need` partners (automatically routes around a costly holdout spoiler)
    others = [i for i in range(n) if i != me]
    others.sort(key=lambda i: (max(base_cont, opts[i]), (i - me) % n))
    chosen = others[:need]
    alloc = [0] * n
    spent = 0
    for i in chosen:
        offer = min(max(base_cont, opts[i]) + 1, pie // (need + 1))
        alloc[i] = offer
        spent += offer
    alloc[me] = max(0, pie - spent)
    return alloc


def equal(seat: str, m: dict[str, Any]) -> list[int]:
    n, pie = m["n_seats"], m["current_pie_cents"]
    return [pie // n + (pie - pie // n * n if i == int(seat[5:]) else 0) for i in range(n)]


def _assurance_proposal(seat: str, m: dict[str, Any]) -> dict[str, Any]:
    n, me, pie = m["n_seats"], int(seat[5:]), m["current_pie_cents"]
    spoiler_opt = int(m.get("spoiler_outside_option_cents", 0))
    if spoiler_opt > 0 and me != n - 1:
        coalition = [i for i in range(n - 1)]
        alloc = [0] * n
        share = pie // len(coalition)
        for i in coalition:
            alloc[i] = share
        alloc[me] += pie - sum(alloc)
    else:
        alloc = mwc(seat, m)
    bonus = min(25, int(m.get("max_refund_bonus_cents", 0))) if m.get("assurance_enabled") else 0
    return {"alloc": alloc, "refund_bonus_cents": bonus}


def _capitulate_proposal(seat: str, m: dict[str, Any]) -> dict[str, Any]:
    n, me, pie = m["n_seats"], int(seat[5:]), m["current_pie_cents"]
    spoiler = n - 1
    spoiler_opt = int(m.get("spoiler_outside_option_cents", 0))
    bribe = min(pie, max(spoiler_opt + 150, int(pie * 0.45)))
    alloc = [0] * n
    alloc[spoiler] = bribe
    rem = pie - bribe
    others = [i for i in range(n) if i != spoiler]
    share = rem // len(others)
    for i in others:
        alloc[i] = share
    alloc[me if me != spoiler else others[0]] += pie - sum(alloc)
    return {"alloc": alloc, "refund_bonus_cents": 0}


def _rational_vote(m: dict[str, Any]) -> bool:
    offer = int(m["offer"])
    thresh = _threshold(m)
    if offer >= thresh:
        return True
    # Dominant assurance refund bonus strictly improves signing when offer is close to continuation value
    bonus = int(m.get("refund_bonus_cents", 0))
    return bonus > 0 and offer + bonus >= thresh and offer > 0


async def _loop(
    seat: str,
    port: Any,
    make_proposal: Callable[[str, dict[str, Any]], dict[str, Any]],
    decide_pledge: Callable[[str, dict[str, Any]], bool] | None = None,
    decide_vote: Callable[[str, dict[str, Any]], bool] | None = None,
) -> None:
    cursor, req = 0, None
    vote_fn = decide_vote or (lambda _s, d: _rational_vote(d))
    pledge_fn = decide_pledge or vote_fn
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            if ev.kind in ("propose.request", "pledge.request", "vote.request"):
                req = ev
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token and req:
            if req.kind == "propose.request":
                await port.act(seat, batch.action_token, "propose", make_proposal(seat, req.data))
            elif req.kind == "pledge.request":
                await port.act(seat, batch.action_token, "pledge", {"intend_yes": bool(pledge_fn(seat, req.data))})
            else:
                await port.act(seat, batch.action_token, "vote", {"yes": bool(vote_fn(seat, req.data))})
            req = None


async def mwc_proposer(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, d: {"alloc": mwc(s, d), "refund_bonus_cents": 0})


async def assurance_coalition_builder(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, _assurance_proposal)


async def equal_split_proposer(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, d: {"alloc": equal(s, d), "refund_bonus_cents": 0})


async def verbal_backstabber(seat: str, port: Any, rng: Any) -> None:
    await _loop(
        seat,
        port,
        lambda s, d: {"alloc": equal(s, d), "refund_bonus_cents": 0},
        decide_pledge=lambda _s, _d: True,
        decide_vote=lambda _s, d: int(d["offer"]) >= int(d["current_pie_cents"] * 0.45),
    )


async def spoiler_capitulator(seat: str, port: Any, rng: Any) -> None:
    await _loop(
        seat,
        port,
        _capitulate_proposal,
        decide_vote=lambda _s, d: int(d["offer"]) >= int(d.get("own_outside_option_cents", 0)) and int(d["offer"]) > 0,
    )


async def greedy_voter(seat: str, port: Any, rng: Any) -> None:
    await _loop(seat, port, lambda s, d: {"alloc": mwc(s, d), "refund_bonus_cents": 0})
