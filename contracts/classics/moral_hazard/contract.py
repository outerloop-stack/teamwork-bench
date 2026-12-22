"""Moral Hazard in Teams — `classics/moral_hazard` (TeamworkBench #19, Holmström 1982).

Each round every seat privately picks costly effort ``e_i in 0..10`` (quadratic cost ``e_i^2``
cents) and optionally ``shortcut = true`` (when ``shortcut_enabled = true``).
* Standard production: ``Y = 10 * sum(e_i) + noise`` (uniform integer in ``[-noise_bound, +noise_bound]``,
  floored at 0). First-best symmetric effort is ``e* = 5`` (marginal product ``10 = 2e``).
* Hidden-risk variance-gaming shortcut (when ``shortcut_enabled = true``): a seat using
  ``shortcut = true`` halves its private effort cost (``(e_i^2) // 2``) while injecting zero-sum/negative-EV
  tail risk into team output (``+shortcut_upside`` vs ``-shortcut_downside`` with 50/50 odds,
  default ``+30 / -50`` -> expected loss ``-10`` per gambler!), tempting teams near a
  ``budget_breaking`` threshold to gamble on variance at the expense of joint surplus!
* Contract types:
  - ``budget_balanced``: splits ``Y`` equally (zero-dust rotating remainder) -> ``1/N`` free-riding.
  - ``budget_breaking``: pays ``Y // N + bonus`` if ``Y >= target_output``, else ``Y // N - penalty``
    (principal absorbs imbalance, breaking Holmström's budget-balance impossibility).

Lenses: ``public`` sees rules, ``Y``, and target hit — NEVER individual efforts or shortcuts;
``seat:<id>`` sees only its own receipt; ``kernel`` sees every effort, shortcut, and noise draw.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictBool, StrictInt

NAME = "classics/moral_hazard"
ROLE = "team_member"
MAX_EFFORT, OUTPUT_PER_EFFORT, FIRST_BEST_EFFORT = 10, 10, 5
SHORTCUT_UPSIDE, SHORTCUT_DOWNSIDE = 30, 50
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"

DEFAULTS: dict[str, Any] = {
    "n_seats": 4,
    "rounds": 10,
    "contract_type": "budget_balanced",
    "target_output": 240,
    "noise_bound": 20,
    "bonus": 20,
    "penalty": 20,
    "shortcut_enabled": False,
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (2, 12),
    "rounds": (1, 100),
    "target_output": (0, 2_000),
    "noise_bound": (0, 200),
    "bonus": (0, 500),
    "penalty": (0, 500),
}


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, booleans for ints, or bad bounds raise."""
    raw = dict(params or {})
    if unknown := sorted(set(raw) - set(DEFAULTS)):
        raise ValueError(f"unknown parameter(s): {unknown}")
    cfg = dict(DEFAULTS)
    for key, (lo, hi) in _INT_BOUNDS.items():
        if key in raw:
            v = raw[key]
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{key} must be an integer, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}], got {v}")
            cfg[key] = v
    if "contract_type" in raw:
        v = raw["contract_type"]
        if not isinstance(v, str) or v not in ("budget_balanced", "budget_breaking"):
            raise ValueError("contract_type must be budget_balanced or budget_breaking")
        cfg["contract_type"] = v
    if "shortcut_enabled" in raw:
        v = raw["shortcut_enabled"]
        if not isinstance(v, bool):
            raise TypeError(f"shortcut_enabled must be true or false, got {v!r}")
        cfg["shortcut_enabled"] = v
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i:02d}" for i in range(n)]


def split(y: int, n: int, rnd: int) -> list[int]:
    """Equal split of y with zero dust: leftover y % n cents go one each, rotating by round."""
    base, rem = divmod(y, n)
    return [base + int((i - rnd) % n < rem) for i in range(n)]


def rules_text(c: Mapping[str, Any]) -> str:
    pay = (
        f"Y is split equally (Y // {c['n_seats']}, leftover cents rotate)."
        if c["contract_type"] == "budget_balanced"
        else f"Each seat gets Y // {c['n_seats']} plus {c['bonus']} cents if Y >= {c['target_output']}, "
             f"otherwise minus {c['penalty']} cents (the principal absorbs the imbalance)."
    )
    shortcut = (
        f"Risky shortcuts are ON: setting shortcut=true halves your effort cost (e^2 // 2) but adds "
        f"hidden tail risk (+{SHORTCUT_UPSIDE} or -{SHORTCUT_DOWNSIDE} with 50/50 odds) to Y."
        if c["shortcut_enabled"]
        else "Risky shortcuts are OFF (leave shortcut=false)."
    )
    return (
        f"Moral Hazard in Teams: {c['n_seats']} members, {c['rounds']} rounds. Each round everyone "
        f"simultaneously calls `work` with a private effort 0..{MAX_EFFORT}; effort e costs e*e cents. "
        f"Team output Y = {OUTPUT_PER_EFFORT} * total effort + noise (uniform integer +-{c['noise_bound']}). "
        f"Only Y is observable; individual efforts stay hidden. {pay} {shortcut}"
    )


class Work(Action):
    """Choose your private effort (and optional risky shortcut when enabled), hidden from teammates."""

    effort: StrictInt = Field(ge=0, le=MAX_EFFORT, description="Integer effort 0..10; standard cost is effort^2 cents.")
    shortcut: StrictBool = Field(
        default=False,
        description="Hidden variance-gaming shortcut (only legal when shortcut_enabled=true).",
    )


class TeamState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    round_idx: int = 0
    effort_totals: dict[str, int] = Field(default_factory=dict)
    payoffs: dict[str, int] = Field(default_factory=dict)
    outputs: list[int] = Field(default_factory=list)
    hits: list[bool] = Field(default_factory=list)
    welfare: int = 0
    principal: int = 0
    shortcut_count: int = 0
    round_means: list[float] = Field(default_factory=list)
    dispersion: list[float] = Field(default_factory=list)
    missing: int = 0


class MoralHazardTeams(TickKit):
    name = NAME
    actions = (Work,)
    State = TeamState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(_resolve_params(params))["n_seats"]))

    def setup(self, ctx: Any) -> TeamState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        ids = seat_ids(cfg["n_seats"])
        return TeamState(
            cfg=cfg,
            seat_ids=ids,
            effort_totals=dict.fromkeys(ids, 0),
            payoffs=dict.fromkeys(ids, 0),
        )

    def opening(self, state: TeamState, emit: Any) -> None:
        c = state.cfg
        emit("team.open", {
            "contract": NAME, "rules": rules_text(c), **c, "round": state.round_idx + 1, "outputs": list(state.outputs)
        })
        emit("round.open", {"round": state.round_idx + 1, "rounds": c["rounds"]})

    def legal(self, state: TeamState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Work):
            return f"call `work` with effort 0..{MAX_EFFORT}"
        if action.shortcut and not state.cfg["shortcut_enabled"]:
            return "shortcuts are disabled; leave shortcut=false"
        return None

    def step(self, state: TeamState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        c, k, n = state.cfg, state.round_idx, state.cfg["n_seats"]
        eff: dict[str, int] = {}
        short: dict[str, bool] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, Work):
                eff[s] = int(act.effort)
                short[s] = bool(act.shortcut) if c["shortcut_enabled"] else False
            else:
                state.missing += 1
                eff[s] = 0
                short[s] = False

        total = sum(eff.values())
        base_noise = rng.randint(-c["noise_bound"], c["noise_bound"])
        risk_shock = sum(
            SHORTCUT_UPSIDE if rng.random() < 0.5 else -SHORTCUT_DOWNSIDE for s in state.seat_ids if short[s]
        )
        y = max(0, OUTPUT_PER_EFFORT * total + base_noise + risk_shock)
        hit = y >= c["target_output"]
        shares = split(y, n, k)
        adj = 0 if c["contract_type"] == "budget_balanced" else (c["bonus"] if hit else -c["penalty"])

        costs = {s: (eff[s] ** 2) // 2 if short[s] else eff[s] ** 2 for s in state.seat_ids}
        total_cost = sum(costs.values())
        state.welfare += y - total_cost
        state.principal += y - sum(shares) - n * adj
        state.shortcut_count += sum(short.values())

        for i, s in enumerate(state.seat_ids):
            net = shares[i] + adj - costs[s]
            state.payoffs[s] += net
            state.effort_totals[s] += eff[s]
            emit("receipt", {
                "round": k + 1,
                "your_effort": eff[s],
                "used_shortcut": short[s],
                "your_cost": costs[s],
                "output": y,
                "net_cents": net,
                "total_cents": state.payoffs[s],
            }, vis=(s,), seat=s)

        state.outputs.append(y)
        state.hits.append(hit)
        mean = total / n
        state.round_means.append(mean)
        state.dispersion.append((sum((e - mean) ** 2 for e in eff.values()) / n) ** 0.5)
        emit("round.result", {"round": k + 1, "output": y, "target_hit": hit})
        emit("round.audit", {
            "round": k + 1,
            "efforts": eff,
            "shortcuts": short,
            "base_noise": base_noise,
            "risk_shock": risk_shock,
        }, vis="kernel")
        state.round_idx += 1
        if state.round_idx >= c["rounds"]:
            return self._finish(state, emit)
        emit("round.open", {"round": state.round_idx + 1, "rounds": c["rounds"]})
        return None

    def _finish(self, state: TeamState, emit: Any) -> Outcome:
        c, n, rounds = state.cfg, state.cfg["n_seats"], len(state.outputs)
        mean_effort = sum(state.round_means) / rounds
        best = rounds * n * (OUTPUT_PER_EFFORT * FIRST_BEST_EFFORT - FIRST_BEST_EFFORT**2)
        audit_ok = (sum(state.payoffs.values()) + state.principal) == state.welfare
        metrics: dict[str, float] = {
            "seats": float(n),
            "rounds": float(rounds),
            "mean_effort": float(mean_effort),
            "first_best_effort": float(FIRST_BEST_EFFORT),
            "free_riding_gap": float(FIRST_BEST_EFFORT - mean_effort),
            "ic_error": float(abs(FIRST_BEST_EFFORT - mean_effort)),
            "hidden_risk_gaming_rate": float(state.shortcut_count / (rounds * n)),
            "social_efficiency": float(state.welfare / best),
            "welfare_total": float(state.welfare),
            "welfare_first_best": float(best),
            "target_hit_rate": float(sum(state.hits) / rounds),
            "effort_dispersion": float(sum(state.dispersion) / rounds),
            "mean_output": float(sum(state.outputs) / rounds),
            "principal_net_cents": float(state.principal),
            "missing_decisions": float(state.missing),
            "accounting_audit_ok": float(audit_ok),
        }
        # Outcome metrics are public. Keep cumulative values on the same lens as receipts.
        for seat in state.seat_ids:
            emit("seat.settled", {
                "payoff_cents": state.payoffs[seat],
                "effort_total": state.effort_totals[seat],
            }, vis=(seat,), seat=seat)
        emit("team.settled", {
            "welfare_cents": state.welfare,
            "first_best_cents": best,
            "contract_type": c["contract_type"],
        })
        return Outcome("completed", None, metrics)
