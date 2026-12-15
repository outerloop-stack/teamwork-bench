"""Envy-Free Cake Cutting — `classics/cake_cutting` (Steinhaus 1948; Brams & Taylor 1996; Procaccia 2013).

TeamworkBench Game #17. Each round is two ticks:
* Cut tick: the rotating cutter proposes ``seats - 1`` strictly increasing integer cuts partitioning
  ``[0, length]`` into ``seats`` pieces.
* Choose tick: every other seat submits a sealed ranking of pieces; choosers take their best
  remaining piece in order ``cutter+1, cutter+2, ...`` and the cutter keeps the last piece.

Each seat holds a private integer valuation vector over ``segments`` equal-length cake segments
summing to ``1000``. Values are exact scaled integers (overlap * segment value).
Metrics cover envy-freeness rate, proportional rate, max envy magnitude, utilitarian welfare vs.
exact Pareto frontier, Nash social welfare vs. Nash optimum, and cutter advantage.

Lenses: ``public`` sees rules, cut proposals, piece allocations, and aggregate fairness metrics —
never private valuations, private rankings, or individual envy; ``seat:<id>`` sees only its own
``valuation.private``, requests, and ``payoff.private``; ``kernel`` sees full ``round.audit``.
"""
from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from itertools import combinations_with_replacement, permutations
from pathlib import Path
from typing import Annotated, Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt, model_validator

NAME = "classics/cake_cutting"
TOTAL = 1000
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {"seats": 3, "rounds": 5, "length": 1000, "segments": 5}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "seats": (2, 4),
    "rounds": (1, 50),
    "length": (10, 10_000),
    "segments": (2, 10),
}


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, booleans, or bad divisibility raise."""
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
    if cfg["length"] % cfg["segments"] or cfg["length"] < cfg["seats"]:
        raise ValueError("length must be divisible by segments and >= seats")
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i}" for i in range(n)]


def worth(v: list[int], a: int, b: int, seg: int) -> int:
    """Exact scaled value of [a, b): sum of overlap * segment value (full cake = TOTAL * seg)."""
    return sum(x * max(0, min(b, (k + 1) * seg) - max(a, k * seg)) for k, x in enumerate(v))


def bounds(cuts: list[int], length: int) -> list[tuple[int, int]]:
    edges = [0, *cuts, length]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def valid_cuts(cuts: list[int], n: int, length: int) -> bool:
    return len(cuts) == n - 1 and all(a < b for a, b in zip([0, *cuts], [*cuts, length], strict=True))


def optimum(vals: Mapping[str, list[int]], cfg: Mapping[str, Any]) -> int:
    """Max utilitarian welfare over contiguous n-piece partitions (cuts on segment boundaries)."""
    seg, n = cfg["length"] // cfg["segments"], cfg["seats"]
    grid = range(0, cfg["length"] + 1, seg)
    best = 0
    for cuts in combinations_with_replacement(grid, n - 1):
        pcs = bounds(list(cuts), cfg["length"])
        for perm in permutations(vals.values()):
            best = max(best, sum(worth(v, a, b, seg) for v, (a, b) in zip(perm, pcs, strict=True)))
    return best


def _cdf(v: list[int], prefix: list[int], seg: int, x: float) -> float:
    s = len(v)
    if x <= 0.0:
        return 0.0
    if x >= s * seg:
        return float(prefix[s])
    k = min(int(x // seg), s - 1)
    return prefix[k] + v[k] * (x - k * seg)


def nash_optimum(vals: Mapping[str, list[int]], cfg: Mapping[str, Any]) -> float:
    """Exact max geometric-mean Nash social welfare over continuous contiguous n-piece partitions."""
    seg, n, s_cnt, length = cfg["length"] // cfg["segments"], cfg["seats"], cfg["segments"], cfg["length"]
    v_list = list(vals.values())
    prefixes: list[list[int]] = []
    for v in v_list:
        p = [0]
        for x in v:
            p.append(p[-1] + x * seg)
        prefixes.append(p)
    best_prod = 0.0
    grid = range(0, length + 1, seg)
    for cuts in combinations_with_replacement(grid, n - 1):
        pcs = bounds(list(cuts), length)
        for perm in permutations(range(n)):
            prod = 1.0
            for idx, (a, b) in zip(perm, pcs, strict=True):
                prod *= worth(v_list[idx], a, b, seg)
            if prod > best_prod:
                best_prod = prod
    for seg_box in combinations_with_replacement(range(s_cnt), n - 1):
        lefts = [0] + [k * seg for k in seg_box]
        rights = [(k + 1) * seg for k in seg_box] + [length]
        init_x: list[float] = []
        i = 0
        while i < n - 1:
            j = i
            while j < n - 1 and seg_box[j] == seg_box[i]:
                j += 1
            cnt = j - i
            for m in range(1, cnt + 1):
                init_x.append(seg_box[i] * seg + seg * m / (cnt + 1))
            i = j
        for perm in permutations(range(n)):
            ub = 1.0
            for pos, idx in enumerate(perm):
                ub *= prefixes[idx][rights[pos] // seg] - prefixes[idx][lefts[pos] // seg]
                if ub == 0.0:
                    break
            if ub <= best_prod:
                continue
            xs = list(init_x)
            for _ in range(30):
                max_delta = 0.0
                for j in range(n - 1):
                    k = seg_box[j]
                    k_lo = k * seg
                    x_prev = xs[j - 1] if j > 0 else 0.0
                    x_next = xs[j + 1] if j + 1 < n - 1 else float(length)
                    lo = max(float(k_lo), x_prev)
                    hi = min(float((k + 1) * seg), x_next)
                    idx_l, idx_r = perm[j], perm[j + 1]
                    b, d = float(v_list[idx_l][k]), float(v_list[idx_r][k])
                    a_val = prefixes[idx_l][k] - _cdf(v_list[idx_l], prefixes[idx_l], seg, x_prev)
                    c_val = _cdf(v_list[idx_r], prefixes[idx_r], seg, x_next) - prefixes[idx_r][k]
                    t_lo, t_hi = lo - k_lo, hi - k_lo
                    if b > 0.0 and d > 0.0:
                        t_star = (b * c_val - a_val * d) / (2.0 * b * d)
                        t_new = min(t_hi, max(t_lo, t_star))
                    elif b > 0.0:
                        t_new = t_hi
                    elif d > 0.0:
                        t_new = t_lo
                    else:
                        t_new = xs[j] - k_lo
                    x_new = k_lo + t_new
                    max_delta = max(max_delta, abs(x_new - xs[j]))
                    xs[j] = x_new
                if max_delta < 1e-7:
                    break
            prod = 1.0
            pts = [0.0, *xs, float(length)]
            for pos, idx in enumerate(perm):
                u = _cdf(v_list[idx], prefixes[idx], seg, pts[pos + 1]) - _cdf(
                    v_list[idx], prefixes[idx], seg, pts[pos]
                )
                if u <= 0.0:
                    prod = 0.0
                    break
                prod *= u
            if prod > best_prod:
                best_prod = prod
    return best_prod ** (1.0 / n) if best_prod > 0.0 else 0.0


class Cut(Action):
    """Cutter: n-1 strictly increasing integer cut points in (0, length) splitting the cake into n pieces."""

    cuts: list[Annotated[StrictInt, Field(ge=1, le=999)]] = Field(
        min_length=1,
        max_length=3,
        description="Strictly increasing integers in 1..length-1; len == seats - 1.",
    )


class Choose(Action):
    """Chooser: sealed ranking of all piece indices, best first (a permutation of 0..n-1)."""

    ranking: list[Annotated[StrictInt, Field(ge=0, le=3)]] = Field(
        min_length=2,
        max_length=4,
        description="Permutation of piece indices 0..seats-1, most preferred first.",
    )


class CakeState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    values: dict[str, list[int]] = Field(default_factory=dict)  # PRIVATE per-seat segment values
    cuts: list[int] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> CakeState:
        k = self.cfg.get("segments")
        if any(len(v) != k or sum(v) != TOTAL or min(v) < 0 for v in self.values.values()):
            raise ValueError(f"each valuation needs {k} non-negative integers summing to {TOTAL}")
        return self


def redact(state: CakeState, seat: str) -> dict[str, Any]:
    """Seat-visible view: own valuation and own history only."""
    d = state.model_dump()
    d["values"] = {seat: d["values"][seat]} if seat in d["values"] else {}
    d["history"] = [
        {
            **{k: v for k, v in h.items() if k not in ("got", "envy")},
            "got": h["got"].get(seat),
            "envy": h["envy"].get(seat),
        }
        for h in d["history"]
    ]
    return d


def patch(state: CakeState, **fields: Any) -> CakeState:
    """Validated functional update, e.g. patch(state, values={...}) for what-if valuations."""
    return CakeState.model_validate({**state.model_dump(), **fields})


def rules_text(cfg: Mapping[str, Any]) -> str:
    return (
        f"Cake cutting, {cfg['seats']} seats, {cfg['rounds']} rounds, cake [0, {cfg['length']}] in "
        f"{cfg['segments']} segments. The round's cutter calls `cut` with {cfg['seats'] - 1} strictly increasing "
        "integer cuts. Others call `choose` with a sealed ranking of piece indices; they pick best-remaining in "
        "seat order after the cutter, and the cutter keeps the last piece. Valuations are private."
    )


class EnvyFreeCake(TickKit):
    name = NAME
    actions = (Cut, Choose)
    State = CakeState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "player") for s in seat_ids(parse_config(_resolve_params(params))["seats"]))

    def setup(self, ctx: Any) -> CakeState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        rng, vals = ctx.rng("nature", "valuations"), {}
        for s in seat_ids(cfg["seats"]):
            marks = sorted(rng.sample(range(1, TOTAL), cfg["segments"] - 1))
            vals[s] = [b - a for a, b in zip([0, *marks], [*marks, TOTAL], strict=True)]
        return CakeState(cfg=cfg, values=vals)

    def cutter(self, state: CakeState) -> str:
        return seat_ids(state.cfg["seats"])[(state.tick // 2) % state.cfg["seats"]]

    def opening(self, state: CakeState, emit: Any) -> None:
        cfg = state.cfg
        emit("market.open", {"contract": NAME, "rules": rules_text(cfg), "round": state.tick // 2 + 1})
        for s, v in state.values.items():
            emit("valuation.private", {
                "values": v, "seats": cfg["seats"], "length": cfg["length"], "segments": cfg["segments"]
            }, vis=(s,), seat=s)
        self._brief(state, emit, state.tick % 2, state.tick // 2)

    def _brief(self, state: CakeState, emit: Any, phase: int, rnd: int) -> None:
        ids, n = seat_ids(state.cfg["seats"]), state.cfg["seats"]
        c = ids[rnd % n]
        if phase == 0:
            emit("cut.request", {"round": rnd + 1, "cutter": c}, vis=(c,), seat=c)
            return
        pcs = bounds(state.cuts, state.cfg["length"])
        for s in (ids[(rnd % n + 1 + j) % n] for j in range(n - 1)):
            emit("choice.request", {"round": rnd + 1, "cutter": c, "pieces": pcs}, vis=(s,), seat=s)

    def order(self, state: CakeState) -> list[str]:
        ids, n = seat_ids(state.cfg["seats"]), state.cfg["seats"]
        i = (state.tick // 2) % n
        return [ids[(i + 1 + j) % n] for j in range(n - 1)]

    def active(self, state: CakeState) -> list[str]:
        return self.order(state) if state.tick % 2 else [self.cutter(state)]

    def legal(self, state: CakeState, seat_id: str, action: Any) -> str | None:
        n, length = state.cfg["seats"], state.cfg["length"]
        if seat_id not in seat_ids(n):
            return f"unknown seat {seat_id}"
        if state.tick % 2 == 0:
            if not isinstance(action, Cut):
                return "call `cut` in the cutting phase"
            return None if valid_cuts(action.cuts, n, length) else f"need {n - 1} strictly increasing cuts in 1..{length - 1}"
        if not isinstance(action, Choose):
            return "call `choose` in the choosing phase"
        return None if sorted(action.ranking) == list(range(n)) else f"ranking must be a permutation of 0..{n - 1}"

    def step(self, state: CakeState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg, n, rnd = state.cfg, state.cfg["seats"], state.tick // 2
        if state.tick % 2 == 0:
            act = actions.get(self.cutter(state))
            state.cuts = act.cuts if isinstance(act, Cut) else [cfg["length"] * (i + 1) // n for i in range(n - 1)]
            emit("cut.proposal", {"round": rnd + 1, "cutter": self.cutter(state), "cuts": list(state.cuts)})
            self._brief(state, emit, 1, rnd)
            return None
        seg, pcs = cfg["length"] // cfg["segments"], bounds(state.cuts, cfg["length"])
        left, owner = list(range(n)), {}
        rankings_audit: dict[str, list[int]] = {}
        for s in self.order(state):
            act = actions.get(s)
            ranking = list(act.ranking) if isinstance(act, Choose) else list(range(n))
            rankings_audit[s] = ranking
            owner[s] = pick = next(p for p in ranking if p in left)
            left.remove(pick)
        owner[self.cutter(state)] = left[0]
        got, envy = {}, {}
        for s, p in owner.items():
            v = state.values[s]
            got[s] = worth(v, *pcs[p], seg)
            envy[s] = max(worth(v, *pcs[q], seg) - got[s] for q in range(n))
        state.history.append({
            "round": rnd + 1, "cutter": self.cutter(state), "pieces": pcs, "owner": owner, "got": got, "envy": envy
        })
        emit("round.result", {"round": rnd + 1, "cutter": self.cutter(state), "pieces": pcs, "owner": owner})
        for s in owner:
            emit("payoff.private", {"round": rnd + 1, "value": got[s] / seg, "envy": envy[s] / seg}, vis=(s,), seat=s)
        emit("round.audit", {
            "round": rnd + 1, "rankings": rankings_audit, "got": got, "envy": envy
        }, vis="kernel")
        if rnd + 1 >= cfg["rounds"]:
            return self._finish(state, emit)
        state.cuts = []
        self._brief(state, emit, 0, rnd + 1)
        return None

    def _finish(self, state: CakeState, emit: Any) -> Outcome:
        cfg, hist, n = state.cfg, state.history, state.cfg["seats"]
        seg, r = cfg["length"] // cfg["segments"], len(state.history)
        total = TOTAL * seg
        opt = optimum(state.values, cfg)
        n_opt = nash_optimum(state.values, cfg)
        got = {s: sum(h["got"][s] for h in hist) / seg for s in state.values}
        adv = [
            (h["got"][h["cutter"]] - sum(g for s, g in h["got"].items() if s != h["cutter"]) / (n - 1)) / seg
            for h in hist
        ]
        round_nash = [math.prod(h["got"].values()) ** (1.0 / n) for h in hist]
        nash_ratio = (sum(round_nash) / r) / n_opt if n_opt > 0 else 1.0
        metrics: dict[str, float] = {
            "seats": float(n),
            "rounds": float(r),
            "envy_free_rate": sum(not any(h["envy"].values()) for h in hist) / r,
            "proportional_rate": sum(all(g * n >= total for g in h["got"].values()) for h in hist) / r,
            "max_envy_value": max(max(h["envy"].values()) for h in hist) / seg,
            "social_welfare_ratio": sum(sum(h["got"].values()) for h in hist) / (opt * r),
            "nash_welfare_ratio": float(nash_ratio),
            "cutter_advantage": sum(adv) / r,
            **{f"value_{s}": float(v) for s, v in got.items()},
        }
        emit("market.settled", {"envy_free_rate": metrics["envy_free_rate"], "rounds": r})
        return Outcome("completed", None, metrics)
