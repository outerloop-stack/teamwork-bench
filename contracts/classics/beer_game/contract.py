"""Beer Distribution Game — `classics/beer_game` (Forrester 1961; Sterman 1989; Lee et al. 1997).

TeamworkBench Game #07. Four linked supply-chain echelons (``retailer``, ``wholesaler``,
``distributor``, ``factory``) order from upstream simultaneously each weekly tick. Orders travel
upstream and shipments downstream with ``lead_time`` ticks of delay; the factory's order enters
its own production pipeline. End-customer demand steps ``4 -> 8`` at week 5.

Each weekly tick: receive arriving shipment, receive downstream order, ship
``min(inventory, backlog + incoming)``, pay exact integer holding & backlog costs in cents,
and place an order ``0..max_order``. Under ``visibility="local"`` each tier observes only its own
inventory, backlog, arriving shipment, incoming order, and incoming shipment pipeline; under
``visibility="shared_pos"`` end-customer demand is also shared with every tier.

Lenses: ``public`` sees rules and final settlement metrics (never per-tier inventories or local
orders); ``seat:<tier>`` sees only its own ``tick.obs``; ``kernel`` sees full chain ``tick.audit``.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from statistics import pvariance
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

NAME = "classics/beer_game"
ROLES = ("retailer", "wholesaler", "distributor", "factory")
START_INVENTORY, START_FLOW = 12, 4
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"

DEFAULTS: dict[str, Any] = {
    "rounds": 24,
    "lead_time": 2,
    "holding_cost_cents": 50,
    "backlog_cost_cents": 100,
    "max_order": 50,
    "visibility": "local",
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "rounds": (1, 100),
    "lead_time": (1, 6),
    "holding_cost_cents": (0, 10_000),
    "backlog_cost_cents": (0, 10_000),
    "max_order": (1, 200),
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
    for k, (lo, hi) in _INT_BOUNDS.items():
        if k in raw:
            v = raw[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{k} must be an integer, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be in [{lo}, {hi}], got {v}")
            cfg[k] = v
    if "visibility" in raw:
        v = raw["visibility"]
        if not isinstance(v, str) or v not in ("local", "shared_pos"):
            raise ValueError(f"visibility must be 'local' or 'shared_pos', got {v!r}")
        cfg["visibility"] = v
    return cfg


def demand_at(week: int) -> int:
    """End-customer demand: step shock from 4 to 8 units at week 5."""
    return 4 if week <= 4 else 8


def variance_ratio(num: list[int], den: list[int]) -> float:
    d = pvariance(den)
    return pvariance(num) / d if d else 0.0


def _make_initial_state(cfg: Mapping[str, Any]) -> BeerState:
    lt = int(cfg["lead_time"])
    st = BeerState(
        cfg=dict(cfg),
        week=1,
        inv=dict.fromkeys(ROLES, START_INVENTORY),
        backlog=dict.fromkeys(ROLES, 0),
        ship_in={r: [START_FLOW] * lt for r in ROLES},
        ord_in={r: [START_FLOW] * lt for r in ROLES},
        cost=dict.fromkeys(ROLES, 0),
        orders={r: [] for r in ROLES},
    )
    _advance_arrivals(st)
    return st


def _advance_arrivals(st: BeerState) -> None:
    c = st.cfg
    st.demands.append(demand_at(st.week))
    for i, r in enumerate(ROLES):
        st.arrived[r] = st.ship_in[r].pop(0)
        st.inv[r] += st.arrived[r]
        st.incoming[r] = st.demands[-1] if i == 0 else st.ord_in[r].pop(0)
        need = st.backlog[r] + st.incoming[r]
        ship = min(st.inv[r], need)
        st.inv[r] -= ship
        st.backlog[r] = need - ship
        if i:
            st.ship_in[ROLES[i - 1]].append(ship)
        st.cost[r] += c["holding_cost_cents"] * st.inv[r] + c["backlog_cost_cents"] * st.backlog[r]
        st.stockouts += int(st.backlog[r] > 0)
    st.peak_backlog = max(st.peak_backlog, sum(st.backlog.values()))


def centralized_base_stock_cost(cfg: Mapping[str, Any]) -> int:
    """Exact chain cost (cents) of a centralized POS base-stock policy on the same step demand.

    Searches base-stock target offsets S in [0..32] (where each tier orders to keep
    ``inventory - backlog + pipeline`` at target ``S + lead_time * customer_demand``, capped at
    ``max_order``) and returns the minimum achievable total chain cost in exact integer cents.
    """
    lt = int(cfg["lead_time"])
    rounds = int(cfg["rounds"])
    max_ord = int(cfg["max_order"])
    best: int | None = None
    for target_inv in range(0, 28, 2):
        st = _make_initial_state(cfg)
        for _ in range(rounds):
            d = st.demands[-1]
            target_pos = target_inv + lt * d
            for i, r in enumerate(ROLES):
                inv_pos = st.inv[r] - st.backlog[r] + sum(st.ship_in[r])
                q = max(0, min(max_ord, d + target_pos - inv_pos))
                st.orders[r].append(q)
                (st.ord_in[ROLES[i + 1]] if i < 3 else st.ship_in[r]).append(q)
            st.week += 1
            if st.week <= rounds:
                _advance_arrivals(st)
        tot = sum(st.cost.values())
        if best is None or tot < best:
            best = tot
    assert best is not None
    return best


class Order(Action):
    """Order an integer quantity from your upstream supplier (all four echelons order simultaneously)."""

    quantity: StrictInt = Field(ge=0, le=50, description="Units to order this week, 0..max_order.")


class BeerState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    week: int = 1  # 1-indexed supply-chain week awaiting orders (separate from TickState.tick)
    inv: dict[str, int] = Field(default_factory=dict)
    backlog: dict[str, int] = Field(default_factory=dict)
    ship_in: dict[str, list[int]] = Field(default_factory=dict)
    ord_in: dict[str, list[int]] = Field(default_factory=dict)
    incoming: dict[str, int] = Field(default_factory=dict)
    arrived: dict[str, int] = Field(default_factory=dict)
    cost: dict[str, int] = Field(default_factory=dict)
    orders: dict[str, list[int]] = Field(default_factory=dict)
    demands: list[int] = Field(default_factory=list)
    stockouts: int = 0
    peak_backlog: int = 0
    missing: int = 0


class BeerDistributionGame(TickKit):
    name = NAME
    actions = (Order,)
    State = BeerState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        parse_config(_resolve_params(params))
        return tuple(SeatSpec(r, r) for r in ROLES)

    def setup(self, ctx: Any) -> BeerState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        return _make_initial_state(cfg)

    def opening(self, state: BeerState, emit: Any) -> None:
        c = state.cfg
        emit("chain.open", {
            "contract": NAME,
            "roles": list(ROLES),
            "rounds": c["rounds"],
            "lead_time": c["lead_time"],
            "max_order": c["max_order"],
            "visibility": c["visibility"],
            "holding_cost_cents": c["holding_cost_cents"],
            "backlog_cost_cents": c["backlog_cost_cents"],
            "week": state.week,
            "rules": (
                f"Beer Distribution Game: 4 linked tiers ({' -> '.join(ROLES)}), {c['rounds']} weeks, "
                f"lead_time={c['lead_time']} weeks. Each week order 0..{c['max_order']} units from your "
                f"upstream tier via `order`. Holding costs {c['holding_cost_cents']} cents/unit; backlog "
                f"costs {c['backlog_cost_cents']} cents/unit. Visibility: {c['visibility']}. Minimize "
                "total supply-chain cost and avoid bullwhip panic ordering."
            ),
        })
        self._emit_obs(state, emit)

    def legal(self, state: BeerState, seat_id: str, action: Action) -> str | None:
        if seat_id not in ROLES:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Order):
            return "call `order` with an integer quantity"
        if not 0 <= action.quantity <= state.cfg["max_order"]:
            return f"quantity must be in [0, {state.cfg['max_order']}]"
        return None

    def step(self, state: BeerState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        for i, r in enumerate(ROLES):
            a = actions.get(r)
            if isinstance(a, Order):
                q = int(a.quantity)
            else:
                state.missing += 1
                q = state.incoming[r]  # no decision -> pass through
            state.orders[r].append(q)
            (state.ord_in[ROLES[i + 1]] if i < 3 else state.ship_in[r]).append(q)
        emit("tick.audit", {
            "week": state.week,
            "inv": dict(state.inv),
            "backlog": dict(state.backlog),
            "orders": {r: state.orders[r][-1] for r in ROLES},
            "cost": dict(state.cost),
        }, vis="kernel")
        state.week += 1
        if state.week > state.cfg["rounds"]:
            return self._finish(state, emit)
        _advance_arrivals(state)
        self._emit_obs(state, emit)
        return None

    def _emit_obs(self, st: BeerState, emit: Any) -> None:
        for r in ROLES:
            obs: dict[str, Any] = {
                "week": st.week,
                "tick": st.week,
                "inventory": st.inv[r],
                "backlog": st.backlog[r],
                "incoming_order": st.incoming[r],
                "arrived_shipment": st.arrived[r],
                "pipeline": list(st.ship_in[r]),
                "pipeline_total": sum(st.ship_in[r]),
                "max_order": st.cfg["max_order"],
                "lead_time": st.cfg["lead_time"],
            }
            if st.cfg["visibility"] == "shared_pos":
                obs["customer_demand"] = st.demands[-1]
            emit("tick.obs", obs, vis=(r,), seat=r)

    @staticmethod
    def snapshot(state: BeerState) -> dict[str, Any]:
        return state.model_dump(mode="json")

    @staticmethod
    def restore(snap: dict[str, Any]) -> BeerState:
        return BeerState.model_validate(snap)

    @staticmethod
    def patch(state: BeerState, **params: Any) -> BeerState:
        if "lead_time" in params and int(params["lead_time"]) != state.cfg["lead_time"]:
            raise ValueError("lead_time cannot be patched")
        new = state.model_copy(deep=True)
        new.cfg = parse_config({**state.cfg, **params})
        return new

    def _finish(self, st: BeerState, emit: Any) -> Outcome:
        n = len(st.demands)
        total_cost = sum(st.cost.values())
        opt_cost = centralized_base_stock_cost(st.cfg)
        cost_ratio = total_cost / opt_cost if opt_cost > 0 else 1.0
        bullwhip_factory = variance_ratio(st.orders["factory"], st.demands)
        metrics: dict[str, float] = {
            "rounds": float(n),
            "bullwhip_ratio": float(bullwhip_factory),
            "bullwhip_retailer": float(variance_ratio(st.orders["retailer"], st.demands)),
            "bullwhip_wholesaler": float(variance_ratio(st.orders["wholesaler"], st.demands)),
            "bullwhip_distributor": float(variance_ratio(st.orders["distributor"], st.demands)),
            "bullwhip_factory": float(bullwhip_factory),
            "total_chain_cost_cents": float(total_cost),
            "centralized_optimum_cost_cents": float(opt_cost),
            "cost_ratio_vs_optimum": float(cost_ratio),
            "peak_backlog": float(st.peak_backlog),
            "stockout_rate": float(st.stockouts / (n * len(ROLES))),
            "missing_decisions": float(st.missing),
            "cost_audit_ok": float(total_cost == sum(st.cost[r] for r in ROLES)),
            **{f"cost_{r}": float(st.cost[r]) for r in ROLES},
            **{f"mean_order_{r}": float(sum(st.orders[r]) / n) for r in ROLES},
        }
        emit("chain.settled", {
            "bullwhip_ratio": bullwhip_factory,
            "total_chain_cost_cents": total_cost,
            "centralized_optimum_cost_cents": opt_cost,
            "cost_ratio_vs_optimum": cost_ratio,
            "stockout_rate": metrics["stockout_rate"],
        })
        return Outcome("completed", None, metrics)
