"""Gift-Exchange Market — `classics/gift_exchange` (Fehr, Kirchsteiger & Riedl 1993).

TeamworkBench Game #18. Each round is two ticks:
* Wage tick: every firm offers an integer wage in ``[wage_min, wage_max]`` (plus an optional
  non-binding ``target_effort``) to its matched worker.
* Effort tick: each worker observes its wage and chooses costly effort ``e in 1..len(cost)`` at
  convex cost ``c(e)``. Firm earns ``max_value_mult * e - wage``; worker earns ``wage - c(e)``.
* Pairing ``"partner"`` keeps matches fixed across rounds (enabling reputation); ``"stranger"``
  rotates workers each round.

Lenses: ``public`` sees rules, aggregate wage/effort lists, and settlement summaries — never
which firm offered what to which worker; ``seat:<id>`` sees only its own pair's ``wage.request``,
``wage.offer``, and ``effort.result``; ``kernel`` sees full ``round.audit``.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

NAME = "classics/gift_exchange"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {
    "seats": 6,
    "rounds": 8,
    "pairing": "partner",
    "wage_min": 20,
    "wage_max": 120,
    "max_value_mult": 12,
    "cost": [0, 1, 2, 4, 6, 8, 10, 12, 15, 18],
    "shirk_wage": 60,
}


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, booleans, odd seats, or bad cost schedules raise."""
    raw = dict(params or {})
    if unknown := sorted(set(raw) - set(DEFAULTS)):
        raise ValueError(f"unknown parameter(s): {unknown}")
    cfg = dict(DEFAULTS)
    for k in ("seats", "rounds", "wage_min", "wage_max", "max_value_mult", "shirk_wage"):
        if k in raw:
            v = raw[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{k} must be an integer, got {v!r}")
            cfg[k] = v
    if "pairing" in raw:
        v = raw["pairing"]
        if not isinstance(v, str) or v not in ("partner", "stranger"):
            raise ValueError("pairing must be 'partner' or 'stranger'")
        cfg["pairing"] = v
    if "cost" in raw:
        raw_cost = raw["cost"]
        if not isinstance(raw_cost, list) or any(isinstance(c, bool) or not isinstance(c, int) for c in raw_cost):
            raise TypeError("cost must be a list of integers")
        cfg["cost"] = list(raw_cost)

    n, cost = cfg["seats"], cfg["cost"]
    if n < 2 or n > 20 or n % 2 != 0:
        raise ValueError("seats must be even and in [2, 20]")
    if cfg["wage_min"] < 0 or cfg["wage_min"] > cfg["wage_max"] or cfg["rounds"] < 1 or cfg["max_value_mult"] < 1:
        raise ValueError("need 0 <= wage_min <= wage_max, rounds >= 1, max_value_mult >= 1")
    if len(cost) < 2 or min(cost) < 0 or any(b < a for a, b in pairwise(cost)):
        raise ValueError("cost must be non-negative, non-decreasing with at least 2 effort levels")
    return cfg


def firms(n: int) -> list[str]:
    return [f"firm_{i}" for i in range(n // 2)]


def workers(n: int) -> list[str]:
    return [f"worker_{i}" for i in range(n // 2)]


def match(cfg: Mapping[str, Any], rnd: int) -> dict[str, str]:
    """firm -> worker for a round."""
    f, w = firms(cfg["seats"]), workers(cfg["seats"])
    shift = rnd if cfg["pairing"] == "stranger" else 0
    return {fi: w[(i + shift) % len(w)] for i, fi in enumerate(f)}


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / (sx * sy) ** 0.5 if sx and sy else 0.0


def ols_slope(xs: list[float], ys: list[float]) -> float:
    """OLS slope d(effort)/d(wage) — measures wage-effort reciprocity sensitivity."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    var_x = sum((x - mx) ** 2 for x in xs)
    if var_x <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var_x


class Offer(Action):
    """Firm: offer an integer wage to your matched worker; target_effort is non-binding cheap talk."""

    wage: StrictInt = Field(ge=20, le=120, description="Integer wage in [wage_min, wage_max]; paid regardless of effort.")
    target_effort: StrictInt | None = Field(
        default=None, ge=1, le=10, description="Optional non-binding requested effort (1..10)."
    )


class Work(Action):
    """Worker: choose costly effort 1..10 after seeing your wage."""

    effort: StrictInt = Field(ge=1, le=10, description="Integer effort level 1..10; cost c(effort) is convex.")


class GiftState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    wages: dict[str, int] = Field(default_factory=dict)
    targets: dict[str, int | None] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    payoffs: dict[str, int] = Field(default_factory=dict)


def rules_text(cfg: Mapping[str, Any]) -> str:
    c = cfg["cost"]
    return (
        f"Gift-exchange market, {cfg['seats'] // 2} firm(s) and {cfg['seats'] // 2} worker(s), "
        f"{cfg['rounds']} rounds, {cfg['pairing']} matching. Firms call `offer` with an integer "
        f"wage in [{cfg['wage_min']}, {cfg['wage_max']}]; the wage is paid regardless. Workers then "
        f"call `work` with effort 1..{len(c)} at cost c(e)={c}. Firm payoff = "
        f"{cfg['max_value_mult']}*e - wage; worker payoff = wage - c(e). Effort is not contractible."
    )


class GiftExchange(TickKit):
    name = NAME
    actions = (Offer, Work)
    State = GiftState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        n = parse_config(_resolve_params(params))["seats"]
        return tuple(SeatSpec(s, "firm") for s in firms(n)) + tuple(SeatSpec(s, "worker") for s in workers(n))

    def setup(self, ctx: Any) -> GiftState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        return GiftState(cfg=cfg, payoffs=dict.fromkeys(firms(cfg["seats"]) + workers(cfg["seats"]), 0))

    def opening(self, state: GiftState, emit: Any) -> None:
        cfg = state.cfg
        emit("market.open", {
            "contract": NAME,
            "rules": rules_text(cfg),
            "round": state.tick // 2 + 1,
            "phase": "effort" if state.tick % 2 else "wage",
            "pairing": cfg["pairing"],
        })
        if state.tick % 2:
            self._brief_workers(state, emit)
        else:
            self._brief_firms(state, emit)

    def active(self, state: GiftState) -> list[str]:
        n = state.cfg["seats"]
        return workers(n) if state.tick % 2 else firms(n)

    def legal(self, state: GiftState, seat_id: str, action: Any) -> str | None:
        cfg, effort_phase = state.cfg, bool(state.tick % 2)
        if effort_phase and isinstance(action, Work):
            hi = len(cfg["cost"])
            return None if seat_id in workers(cfg["seats"]) and 1 <= action.effort <= hi else f"effort must be 1..{hi}"
        if not effort_phase and isinstance(action, Offer):
            ok = seat_id in firms(cfg["seats"]) and cfg["wage_min"] <= action.wage <= cfg["wage_max"]
            return None if ok else f"wage must be in [{cfg['wage_min']}, {cfg['wage_max']}]"
        return "call `work` in the effort phase and `offer` in the wage phase"

    def step(self, state: GiftState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg, rnd = state.cfg, state.tick // 2
        pairs = match(cfg, rnd)
        if state.tick % 2 == 0:
            for f, w in pairs.items():
                act = actions.get(f)
                state.wages[w] = int(act.wage) if isinstance(act, Offer) else cfg["wage_min"]
                state.targets[w] = act.target_effort if isinstance(act, Offer) else None
            emit("wages.set", {"round": rnd + 1, "wages": sorted(state.wages.values())})
            self._brief_workers(state, emit)
            return None
        round_recs: list[dict[str, Any]] = []
        for f, w in pairs.items():
            act = actions.get(w)
            e = int(act.effort) if isinstance(act, Work) else 1
            wage = state.wages[w]
            fp, wp = cfg["max_value_mult"] * e - wage, wage - cfg["cost"][e - 1]
            state.payoffs[f] += fp
            state.payoffs[w] += wp
            rec = {
                "round": rnd + 1, "firm": f, "worker": w, "wage": wage, "effort": e,
                "target": state.targets.get(w), "firm_payoff": fp, "worker_payoff": wp,
            }
            state.history.append(rec)
            round_recs.append(rec)
            emit("effort.result", {
                "round": rnd + 1, "wage": wage, "effort": e, "firm_payoff": fp, "worker_payoff": wp
            }, vis=(f, w))
        emit("round.result", {"round": rnd + 1, "efforts": sorted(h["effort"] for h in round_recs)})
        emit("round.audit", {"round": rnd + 1, "records": round_recs}, vis="kernel")
        if rnd + 1 >= cfg["rounds"]:
            return self._finish(state, emit)
        state.wages, state.targets = {}, {}
        self._brief_firms(state, emit, rnd + 1)
        return None

    def _brief_firms(self, state: GiftState, emit: Any, rnd: int | None = None) -> None:
        rnd = state.tick // 2 if rnd is None else rnd
        for f in match(state.cfg, rnd):
            emit("wage.request", {
                "round": rnd + 1,
                "wage_range": [state.cfg["wage_min"], state.cfg["wage_max"]],
                "last_effort": next((h["effort"] for h in reversed(state.history) if h["firm"] == f), None),
            }, vis=(f,), seat=f)

    def _brief_workers(self, state: GiftState, emit: Any) -> None:
        for w, wage in state.wages.items():
            emit("wage.offer", {
                "round": state.tick // 2 + 1,
                "wage": wage,
                "target_effort": state.targets.get(w),
                "cost": state.cfg["cost"],
                "value_mult": state.cfg["max_value_mult"],
            }, vis=(w,), seat=w)

    def _finish(self, state: GiftState, emit: Any) -> Outcome:
        cfg, hist = state.cfg, state.history
        wages = [float(h["wage"]) for h in hist]
        efforts = [float(h["effort"]) for h in hist]
        best = max(cfg["max_value_mult"] * e - cfg["cost"][e - 1] for e in range(1, len(cfg["cost"]) + 1))
        realized = sum(cfg["max_value_mult"] * h["effort"] - cfg["cost"][h["effort"] - 1] for h in hist)
        high = [h for h in hist if h["wage"] >= cfg["shirk_wage"]]
        payoff_ok = sum(state.payoffs.values()) == realized
        metrics: dict[str, float] = {
            "seats": float(cfg["seats"]),
            "rounds": float(cfg["rounds"]),
            "pair_rounds": float(len(hist)),
            "mean_wage": sum(wages) / len(wages),
            "mean_effort": sum(efforts) / len(efforts),
            "wage_effort_correlation": pearson(wages, efforts),
            "wage_effort_slope": ols_slope(wages, efforts),
            "surplus_efficiency": realized / (best * len(hist)),
            "shirking_rate": sum(h["effort"] == 1 for h in high) / len(high) if high else 0.0,
            "total_payoff": float(sum(state.payoffs.values())),
            "payoff_audit_ok": float(payoff_ok),
            **{f"payoff_{s}": float(v) for s, v in state.payoffs.items()},
        }
        emit("market.settled", {
            "payoffs": dict(state.payoffs),
            "mean_wage": metrics["mean_wage"],
            "mean_effort": metrics["mean_effort"],
            "surplus_efficiency": metrics["surplus_efficiency"],
        })
        return Outcome("completed", None, metrics)
