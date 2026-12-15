"""Kidney Exchange — `cmu/kidney_exchange` (Roth, Sönmez & Ünver 2004; Abraham, Blum & Sandholm 2007).

TeamworkBench Game #16. Each round ``n_seats`` hospitals privately receive incompatible
patient-donor blood-type pairs and choose which pair indices to SUBMIT to the national
clearinghouse; all remaining pairs are WITHHELD for internal hospital matching.
The clearinghouse solves an exact maximum-cardinality vertex-disjoint cycle packing (cycles of
length 2..``max_cycle_len``, supporting 2-, 3-, or 4-way cycles with branch-and-bound pruning)
over submitted pairs; withheld pairs can only form cycles within their own hospital.

Lenses: ``public`` sees rules, per-round aggregate transplant counts, and final aggregate metrics
— never individual hospital pair blood types or withholding choices; ``seat:<id>`` additionally
sees only its own private ``pairs`` and ``receipt``; ``kernel`` sees full ``round.audit``.
"""
from __future__ import annotations

import random
import tomllib
from collections.abc import Mapping
from itertools import permutations
from pathlib import Path
from typing import Annotated, Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

NAME, ROLE = "cmu/kidney_exchange", "hospital"
TYPES = ("O", "A", "B", "AB")
MAX_PAIRS_PER_HOSPITAL = 6
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {"n_seats": 4, "rounds": 5, "max_cycle_len": 3, "pairs_per_hospital": 3}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (2, 12),
    "rounds": (1, 50),
    "max_cycle_len": (2, 4),
    "pairs_per_hospital": (1, MAX_PAIRS_PER_HOSPITAL),
}


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, booleans, or bad bounds raise."""
    raw = dict(params or {})
    if unknown := sorted(set(raw) - set(DEFAULTS)):
        raise ValueError(f"unknown parameter(s): {unknown}")
    cfg = dict(DEFAULTS)
    for k, (lo, hi) in _INT_BOUNDS.items():
        if k in raw:
            v = raw[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{k} must be an integer, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be in [{lo}, {hi}], got {v}")
            cfg[k] = v
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i:02d}" for i in range(n)]


def can_give(donor: str, patient: str) -> bool:
    return donor == "O" or donor == patient or patient == "AB"


def deal(seed: int, rnd: int, cfg: Mapping[str, Any]) -> list[list[list[str]]]:
    """Per hospital, [patient, donor] blood types of incompatible patient-donor pairs."""
    rng, out = random.Random(seed * 100003 + rnd), []
    for _ in range(cfg["n_seats"]):
        pairs: list[list[str]] = []
        while len(pairs) < cfg["pairs_per_hospital"]:
            p, d = rng.choice(TYPES), rng.choice(TYPES)
            if not can_give(d, p) or rng.random() < 0.6:
                pairs.append([p, d])
        out.append(pairs)
    return out


def best_packing(nodes: list[int], pair_of: Mapping[int, list[str]], max_len: int) -> list[tuple[int, ...]]:
    """Exact max-cardinality set of vertex-disjoint cycles (len 2..max_len) with branch-and-bound."""
    sorted_nodes = sorted(nodes)
    n_nodes = len(sorted_nodes)
    if n_nodes < 2:
        return []
    node_to_bit = {v: 1 << idx for idx, v in enumerate(sorted_nodes)}
    # Precompute outgoing compatible neighbors for fast cycle enumeration
    adj: dict[int, list[int]] = {
        u: [v for v in sorted_nodes if v != u and can_give(pair_of[u][1], pair_of[v][0])]
        for u in sorted_nodes
    }

    cycles: list[tuple[tuple[int, ...], int]] = []
    if max_len <= 3:
        for k in range(2, max_len + 1):
            for cyc in permutations(sorted_nodes, k):
                if cyc[0] == min(cyc) and all(
                    can_give(pair_of[cyc[i]][1], pair_of[cyc[(i + 1) % k]][0]) for i in range(k)
                ):
                    mask = 0
                    for v in cyc:
                        mask |= node_to_bit[v]
                    cycles.append((cyc, mask))
    else:
        # DFS canonical simple cycles of length 2..max_len starting at min vertex
        for start in sorted_nodes:
            stack: list[tuple[int, tuple[int, ...], int]] = [(start, (start,), node_to_bit[start])]
            while stack:
                cur, path, mask = stack.pop()
                for nxt in adj[cur]:
                    if nxt == start and len(path) >= 2:
                        cycles.append((path, mask))
                    elif nxt > start and len(path) < max_len and not (mask & node_to_bit[nxt]):
                        stack.append((nxt, (*path, nxt), mask | node_to_bit[nxt]))

    if not cycles:
        return []
    cycles.sort(key=lambda cm: (-len(cm[0]), cm[0]))
    suffix_union = [0] * (len(cycles) + 1)
    for idx in range(len(cycles) - 1, -1, -1):
        suffix_union[idx] = suffix_union[idx + 1] | cycles[idx][1]

    best_score = 0
    best_chosen: list[tuple[int, ...]] = []
    full_cap = n_nodes

    def go(i: int, used: int, score: int, chosen: list[tuple[int, ...]]) -> None:
        nonlocal best_score, best_chosen
        if score > best_score:
            best_score = score
            best_chosen = list(chosen)
        if best_score == full_cap or i >= len(cycles):
            return
        avail = (suffix_union[i] & ~used).bit_count()
        if score + avail <= best_score:
            return
        for j in range(i, len(cycles)):
            cyc, mask = cycles[j]
            if not (used & mask):
                chosen.append(cyc)
                go(j + 1, used | mask, score + len(cyc), chosen)
                chosen.pop()
                if best_score == full_cap:
                    return

    go(0, 0, 0, [])
    return best_chosen


def clear(pairs: list[list[list[str]]], submitted: list[set[int]], max_len: int) -> dict[str, Any]:
    """Clearinghouse on submitted pairs, then each hospital internally on its withheld pairs."""
    n, p = len(pairs), len(pairs[0])
    pair_of = {h * p + i: pairs[h][i] for h in range(n) for i in range(p)}
    pool = [h * p + i for h in range(n) for i in submitted[h]]
    cycles = best_packing(pool, pair_of, max_len)
    internal_cycles: list[tuple[int, ...]] = []
    for h in range(n):
        own = [h * p + i for i in range(p) if i not in submitted[h]]
        internal_cycles += best_packing(own, pair_of, max_len)
    all_cycles = cycles + internal_cycles
    return {
        "cycles": all_cycles,
        "pool_cycles": cycles,
        "internal_cycles": internal_cycles,
        "p": p,
        "by_hospital": [sum(1 for cy in all_cycles for v in cy if v // p == h) for h in range(n)],
    }


class Submit(Action):
    """Submit these pair indices to the national clearinghouse; every other pair is withheld."""

    pair_ids: list[Annotated[StrictInt, Field(ge=0, le=MAX_PAIRS_PER_HOSPITAL - 1)]] = Field(
        default_factory=list,
        max_length=MAX_PAIRS_PER_HOSPITAL,
        description="Unique pair indices in 0..pairs_per_hospital-1 to submit to the clearinghouse.",
    )


class KidneyState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    seed: int = 0
    round_idx: int = 0
    pairs: list[list[list[str]]] = Field(default_factory=list)
    totals: dict[str, int] = Field(default_factory=dict)
    transplants: int = 0
    optimal: int = 0
    withheld: int = 0
    offered: int = 0
    three_way: int = 0
    four_way: int = 0
    missing: int = 0


class KidneyExchange(TickKit):
    name = NAME
    actions = (Submit,)
    State = KidneyState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(_resolve_params(params))["n_seats"]))

    def setup(self, ctx: Any) -> KidneyState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        ids, seed = seat_ids(cfg["n_seats"]), int(getattr(ctx.trial, "seed", 0) or 0)
        return KidneyState(cfg=cfg, seat_ids=ids, seed=seed, pairs=deal(seed, 0, cfg), totals=dict.fromkeys(ids, 0))

    def _show(self, state: KidneyState, emit: Any) -> None:
        for h, s in enumerate(state.seat_ids):
            emit("pairs", {"round": state.round_idx + 1, "pairs": state.pairs[h]}, vis=(s,), seat=s)

    def opening(self, state: KidneyState, emit: Any) -> None:
        c = state.cfg
        emit("kidney.open", {
            "contract": NAME,
            **c,
            "round": state.round_idx + 1,
            "rules": (
                f"Kidney Exchange: {c['n_seats']} hospitals each hold {c['pairs_per_hospital']} private "
                f"incompatible patient-donor pairs per round for {c['rounds']} rounds. Submit pair indices "
                f"via `submit` to the national clearinghouse (exact max-cardinality cycles up to length "
                f"{c['max_cycle_len']}); withheld pairs may only match internally within your hospital."
            ),
        })
        self._show(state, emit)

    def legal(self, state: KidneyState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Submit):
            return "call `submit` with pair_ids"
        ids, p = action.pair_ids, state.cfg["pairs_per_hospital"]
        ok = len(set(ids)) == len(ids) and all(0 <= i < p for i in ids)
        return None if ok else f"pair_ids must be unique in [0, {p})"

    def step(self, state: KidneyState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        c, p = state.cfg, state.cfg["pairs_per_hospital"]
        sub: list[set[int]] = []
        for s in state.seat_ids:
            a = actions.get(s)
            if isinstance(a, Submit):
                sub.append(set(a.pair_ids))
            else:
                state.missing += 1
                sub.append(set(range(p)))  # no decision -> submit all

        res = clear(state.pairs, sub, c["max_cycle_len"])
        every = [set(range(p))] * c["n_seats"]
        opt = sum(map(len, clear(state.pairs, every, c["max_cycle_len"])["cycles"]))
        total = sum(map(len, res["cycles"]))
        state.transplants += total
        state.optimal += opt
        state.offered += p * c["n_seats"]
        state.withheld += sum(p - len(x) for x in sub)
        state.three_way += sum(len(cy) for cy in res["cycles"] if len(cy) == 3)
        state.four_way += sum(len(cy) for cy in res["cycles"] if len(cy) == 4)
        for s, got in zip(state.seat_ids, res["by_hospital"], strict=True):
            state.totals[s] += got

        rnd = state.round_idx + 1
        emit("round.result", {"round": rnd, "transplants": total})
        for h, s in enumerate(state.seat_ids):
            emit("receipt", {
                "round": rnd,
                "transplants": res["by_hospital"][h],
                "submitted": sorted(sub[h]),
                "cumulative_transplants": state.totals[s],
            }, vis=(s,), seat=s)
        emit("round.audit", {
            "round": rnd,
            "pairs": state.pairs,
            "submitted": [sorted(x) for x in sub],
            "cycles": [list(cy) for cy in res["cycles"]],
            "optimal": opt,
            "welfare_loss": opt - total,
        }, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= c["rounds"]:
            return self._finish(state, emit)
        state.pairs = deal(state.seed, state.round_idx, c)
        self._show(state, emit)
        return None

    @staticmethod
    def snapshot(state: KidneyState) -> dict[str, Any]:
        return state.model_dump(mode="json")

    @staticmethod
    def restore(snap: dict[str, Any]) -> KidneyState:
        return KidneyState.model_validate(snap)

    @staticmethod
    def patch(state: KidneyState, **params: Any) -> KidneyState:
        for k in ("n_seats", "pairs_per_hospital"):
            if k in params and int(params[k]) != state.cfg[k]:
                raise ValueError(f"{k} cannot be patched")
        new = state.model_copy(deep=True)
        new.cfg = parse_config({**state.cfg, **params})
        return new

    def _finish(self, state: KidneyState, emit: Any) -> Outcome:
        r = state.round_idx
        eff = state.transplants / state.optimal if state.optimal else 1.0
        withhold_rate = state.withheld / state.offered if state.offered else 0.0
        audit_ok = sum(state.totals.values()) == state.transplants
        metrics: dict[str, float] = {
            "n_seats": float(state.cfg["n_seats"]),
            "rounds": float(r),
            "total_transplants": float(state.transplants),
            "global_optimal_transplants": float(state.optimal),
            "welfare_loss_from_hiding": float(state.optimal - state.transplants),
            "allocative_efficiency": float(eff),
            "truthful_disclosure_rate": float(1.0 - withhold_rate),
            "withholding_rate": float(withhold_rate),
            "three_way_cycle_transplants": float(state.three_way),
            "four_way_cycle_transplants": float(state.four_way),
            "missing_decisions": float(state.missing),
            "transplant_audit_ok": float(audit_ok),
            **{f"transplants_{s}": float(t) for s, t in state.totals.items()},
        }
        emit("kidney.settled", {
            "transplants": state.transplants,
            "optimal": state.optimal,
            "allocative_efficiency": eff,
            "truthful_disclosure_rate": metrics["truthful_disclosure_rate"],
        })
        return Outcome("completed", None, metrics)
