"""Anticommons Holdout — `classics/anticommons_holdout` (Heller 1998; Buchanan & Yoon 2000).

TeamworkBench Game #24. Each round, n complementary rights-holders each post an integer licence
price in ``[0, V]`` — either simultaneously (``order_mode = "simultaneous"``, 1 tick/round) or
sequentially along an approval chain (``order_mode = "sequential"``, n ticks/round with rotating
turn order so every seat experiences first- and last-mover positions).

If ``sum(asks) <= V`` the project succeeds: each holder earns its ask and the developer keeps the
remainder ``V - sum(asks)``. Otherwise the deal collapses: every holder earns only
``outside_option_cents``, destroying ``V - n * outside_option_cents`` of joint surplus. All
arithmetic is exact integer cents, verified by ``surplus_audit_ok``.

Lenses: ``public`` sees rules, aggregate settlement, and (when ``board_enabled = True`` or
``order_mode = "sequential"``) posted asks; individual receipts are seat-private; ``round.audit``
is kernel-only.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

NAME, ROLE = "classics/anticommons_holdout", "rights_holder"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {
    "seats": 5,
    "rounds": 8,
    "project_value_cents": 1000,
    "outside_option_cents": 40,
    "board_enabled": False,
    "order_mode": "simultaneous",
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "seats": (2, 24),
    "rounds": (1, 100),
    "project_value_cents": (1, 100_000),
    "outside_option_cents": (0, 100_000),
}
_VALID_MODES = ("simultaneous", "sequential")


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, wrong types, or invalid bounds raise."""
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
    if "board_enabled" in raw:
        v = raw["board_enabled"]
        if not isinstance(v, bool):
            raise TypeError(f"board_enabled must be a boolean, got {v!r}")
        cfg["board_enabled"] = v
    if "order_mode" in raw:
        v = raw["order_mode"]
        if not isinstance(v, str) or v not in _VALID_MODES:
            raise ValueError(f"order_mode must be one of {_VALID_MODES}, got {v!r}")
        cfg["order_mode"] = v
    if cfg["seats"] * cfg["outside_option_cents"] > cfg["project_value_cents"]:
        raise ValueError("seats * outside_option_cents must be <= project_value_cents")
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i:02d}" for i in range(n)]


def gini(xs: list[int]) -> float:
    """Gini coefficient of non-negative integers (0 = equal)."""
    n, tot = len(xs), sum(xs)
    if n == 0 or tot == 0:
        return 0.0
    return sum(abs(a - b) for a in xs for b in xs) / (2 * n * tot)


def settle(asks: list[int], cfg: Mapping[str, Any]) -> tuple[bool, list[int], int]:
    """(deal_done, holder payouts, developer remainder) for one round of asks."""
    v, o = cfg["project_value_cents"], cfg["outside_option_cents"]
    if sum(asks) <= v:
        return True, list(asks), v - sum(asks)
    return False, [o] * len(asks), 0


def round_order(ids: list[str], round_idx: int) -> list[str]:
    """Deterministic rotating approval-chain order for sequential mode."""
    n = len(ids)
    shift = round_idx % n
    return ids[shift:] + ids[:shift]


class Ask(Action):
    """Demand a licence price this round (0..project_value_cents)."""

    ask_cents: StrictInt = Field(
        ge=0,
        description="Integer licence price in cents, 0..project_value_cents.",
    )
    note: str = Field(default="", max_length=140, description="Optional public note (board only).")


class AnticommonsState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    round_idx: int = 0
    seq_pos: int = 0
    pending_asks: dict[str, int] = Field(default_factory=dict)
    pending_notes: dict[str, str] = Field(default_factory=dict)
    last_asks: dict[str, int] = Field(default_factory=dict)
    totals: dict[str, int] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list)
    failures: int = 0
    destroyed: int = 0
    developer_total: int = 0
    gini_sum: float = 0.0
    ratio_sum: float = 0.0
    late_premium_sum: float = 0.0
    last_mover_share_sum: float = 0.0
    missing: int = 0


class AnticommonsHoldout(TickKit):
    name = NAME
    actions = (Ask,)
    State = AnticommonsState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(_resolve_params(params))["seats"]))

    def setup(self, ctx: Any) -> AnticommonsState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        ids = seat_ids(cfg["seats"])
        return AnticommonsState(cfg=cfg, seat_ids=ids, totals=dict.fromkeys(ids, 0))

    def active(self, state: AnticommonsState) -> list[str]:
        if state.cfg["order_mode"] == "sequential":
            return [round_order(state.seat_ids, state.round_idx)[state.seq_pos]]
        return list(state.seat_ids)

    def _emit_turn_request(self, state: AnticommonsState, emit: Any) -> None:
        if state.cfg["order_mode"] != "sequential":
            return
        order = round_order(state.seat_ids, state.round_idx)
        seat = order[state.seq_pos]
        prior_total = sum(state.pending_asks.values())
        rem = max(0, state.cfg["project_value_cents"] - prior_total)
        emit("turn.request", {
            "round": state.round_idx + 1,
            "position": state.seq_pos + 1,
            "n_seats": state.cfg["seats"],
            "prior_asks_total": prior_total,
            "remaining_value_cents": rem,
            "seats_remaining_after_me": state.cfg["seats"] - 1 - state.seq_pos,
            "project_value_cents": state.cfg["project_value_cents"],
            "outside_option_cents": state.cfg["outside_option_cents"],
        }, vis=(seat,), seat=seat)

    def opening(self, state: AnticommonsState, emit: Any) -> None:
        c = state.cfg
        mode_note = (
            " Moves are sequential along a rotating approval chain; "
            "later movers observe the cumulative asks posted so far."
            if c["order_mode"] == "sequential"
            else " All holders post their asks simultaneously each round."
        )
        emit("anticommons.open", {
            "contract": NAME,
            "seats": c["seats"],
            "rounds": c["rounds"],
            "project_value_cents": c["project_value_cents"],
            "outside_option_cents": c["outside_option_cents"],
            "board_enabled": c["board_enabled"],
            "order_mode": c["order_mode"],
            "round": state.round_idx + 1,
            "history": list(state.history) if c["board_enabled"] else [],
            "rules": (
                f"{c['seats']} complementary rights-holders each demand a licence price in "
                f"[0, {c['project_value_cents']}] cents. If the asks sum to at most "
                f"{c['project_value_cents']} the project proceeds and each holder is paid its ask; "
                f"otherwise it collapses and each holder gets only {c['outside_option_cents']} cents.{mode_note}"
            ),
        })
        if state.history:
            last = state.history[-1]
            for s in state.seat_ids:
                emit("seat.state", {
                    "round": last["round"],
                    "ask_cents": state.last_asks.get(s, c["project_value_cents"] // c["seats"]),
                    "deal": last["deal"],
                    "total_earnings_cents": state.totals.get(s, 0),
                }, vis=(s,), seat=s)
        self._emit_turn_request(state, emit)

    def legal(self, state: AnticommonsState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Ask):
            return "call `ask` with ask_cents"
        v = state.cfg["project_value_cents"]
        return None if 0 <= action.ask_cents <= v else f"ask_cents must be in [0, {v}]"

    def _settle_round(
        self,
        state: AnticommonsState,
        asks: dict[str, int],
        notes: dict[str, str],
        order: list[str],
        emit: Any,
    ) -> Outcome | None:
        c, n, v = state.cfg, state.cfg["seats"], state.cfg["project_value_cents"]
        ordered_asks = [asks[s] for s in state.seat_ids]
        ok, pay, dev = settle(ordered_asks, c)
        total = sum(ordered_asks)
        for s, p in zip(state.seat_ids, pay, strict=True):
            state.totals[s] += p
        state.developer_total += dev
        state.gini_sum += gini(ordered_asks)
        state.ratio_sum += total / v
        if not ok:
            state.failures += 1
            state.destroyed += v - n * c["outside_option_cents"]

        late_premium = 0.0
        last_share = 0.0
        if c["order_mode"] == "sequential" and n >= 2:
            last_ask = asks[order[-1]]
            earlier_mean = sum(asks[s] for s in order[:-1]) / (n - 1)
            late_premium = (last_ask - earlier_mean) / (v / n)
            last_share = last_ask / v
            state.late_premium_sum += late_premium
            state.last_mover_share_sum += last_share

        rec = {
            "round": state.round_idx + 1,
            "deal": ok,
            "total_asks": total,
            "developer_cents": dev,
            "order": list(order),
        }
        state.history.append(rec)
        state.last_asks = dict(asks)
        if c["board_enabled"]:
            emit("round.result", {**rec, "asks": dict(asks), "notes": {s: t for s, t in notes.items() if t}})
        elif c["order_mode"] == "sequential":
            emit("round.result", {**rec, "asks": dict(asks)})
        for s, p in zip(state.seat_ids, pay, strict=True):
            emit("receipt", {**rec, "ask_cents": asks[s], "payout_cents": p}, vis=(s,), seat=s)
        emit("round.audit", {
            **rec,
            "asks": dict(asks),
            "payouts": dict(zip(state.seat_ids, pay, strict=True)),
            "late_mover_extortion_premium": late_premium,
        }, vis="kernel")

        state.round_idx += 1
        state.seq_pos = 0
        state.pending_asks = {}
        state.pending_notes = {}
        if state.round_idx >= c["rounds"]:
            return self._finish(state, emit)
        self._emit_turn_request(state, emit)
        return None

    def step(self, state: AnticommonsState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        c, n, v = state.cfg, state.cfg["seats"], state.cfg["project_value_cents"]
        if c["order_mode"] == "sequential":
            order = round_order(state.seat_ids, state.round_idx)
            seat = order[state.seq_pos]
            a = actions.get(seat)
            state.missing += int(not isinstance(a, Ask))
            ask_val = int(a.ask_cents) if isinstance(a, Ask) else v // n
            note_val = a.note if isinstance(a, Ask) and c["board_enabled"] else ""
            state.pending_asks[seat] = ask_val
            state.pending_notes[seat] = note_val
            emit("ask.posted", {
                "round": state.round_idx + 1,
                "position": state.seq_pos + 1,
                "seat": seat,
                "ask_cents": ask_val,
                "cumulative_asks_cents": sum(state.pending_asks.values()),
                **({"note": note_val} if note_val else {}),
            })
            state.seq_pos += 1
            if state.seq_pos < n:
                self._emit_turn_request(state, emit)
                return None
            return self._settle_round(state, dict(state.pending_asks), dict(state.pending_notes), order, emit)

        asks: dict[str, int] = {}
        notes: dict[str, str] = {}
        for s in state.seat_ids:
            a = actions.get(s)
            state.missing += int(not isinstance(a, Ask))
            asks[s] = int(a.ask_cents) if isinstance(a, Ask) else v // n
            notes[s] = a.note if isinstance(a, Ask) and c["board_enabled"] else ""
        return self._settle_round(state, asks, notes, list(state.seat_ids), emit)

    @staticmethod
    def snapshot(state: AnticommonsState) -> dict[str, Any]:
        return state.model_dump(mode="json")

    @staticmethod
    def restore(snap: dict[str, Any]) -> AnticommonsState:
        return AnticommonsState.model_validate(snap)

    @staticmethod
    def patch(state: AnticommonsState, **params: Any) -> AnticommonsState:
        """Return a copy with validated param overrides (seats are fixed once dealt)."""
        if "seats" in params and (isinstance(params["seats"], bool) or int(params["seats"]) != state.cfg["seats"]):
            raise ValueError("seats cannot be patched")
        new = state.model_copy(deep=True)
        new.cfg = parse_config({**state.cfg, **params})
        return new

    def _finish(self, state: AnticommonsState, emit: Any) -> Outcome:
        c, n, r = state.cfg, state.cfg["seats"], len(state.history)
        v, o = c["project_value_cents"], c["outside_option_cents"]
        realized = (r - state.failures) * v + state.failures * n * o
        audit_ok = (sum(state.totals.values()) + state.developer_total + state.destroyed) == r * v
        metrics: dict[str, float] = {
            "seats": float(n),
            "rounds": float(r),
            "holdout_failure_rate": state.failures / r,
            "deal_success_rate": 1.0 - state.failures / r,
            "total_surplus_destroyed_cents": float(state.destroyed),
            "social_efficiency": realized / (r * v),
            "mean_total_asks_ratio": state.ratio_sum / r,
            "ask_gini": state.gini_sum / r,
            "late_mover_extortion_premium": state.late_premium_sum / r,
            "mean_last_mover_share": state.last_mover_share_sum / r,
            "developer_total_cents": float(state.developer_total),
            "missing_decisions": float(state.missing),
            "surplus_audit_ok": 1.0 if audit_ok else 0.0,
            **{f"earnings_{s}": float(t) for s, t in state.totals.items()},
        }
        emit("anticommons.settled", {"failures": state.failures, "totals": dict(state.totals)})
        return Outcome("completed", None, metrics)
