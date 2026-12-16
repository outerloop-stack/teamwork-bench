"""Braess's Paradox — `classics/braess_paradox` (Braess 1968; Roughgarden & Tardos 2002).

TeamworkBench Game #06. Wheatstone diamond network S -> {A, B} -> T:
* Congestible edges S->A and B->T cost ``1000 * k / N`` ms (exact integer half-up rounding) for
  ``k`` users of ``N``. Fixed edges A->T and S->B cost ``1000`` ms. Optional cross-link A->B
  costs ``shortcut_cost`` ms (default ``0``).
* Routes: ``top`` (S-A-T), ``bot`` (S-B-T), and ``zigzag`` (S-A-B-T, legal only while the bridge
  is open). With the bridge closed, a 50/50 split yields 1500 ms for every commuter; with a
  zero-cost bridge open, ``zigzag`` strictly dominates yet drives everyone to 2000 ms (PoA = 4/3).
* Supports two-phase mid-trial opening (``open_round > 1``: Phase 1 closed -> Phase 2 bridge opens),
  majority remediation voting to demolish the bridge (``remediation_vote_enabled``), and optional
  public board visibility + cheap talk (``board_enabled``).

Lenses: ``public`` sees rules, per-round open state, optional board loads/delays/chat, and final
totals — never individual route choices; ``seat:<id>`` additionally sees only its own receipts;
``kernel`` sees every individual pick and vote (`round.audit`).
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, PublicBoard, TickKit, TickState
from pydantic import Field, StrictBool

NAME, ROLE, SCALE = "classics/braess_paradox", "commuter", 1000
TOP, BOT, ZIG = "top", "bot", "zigzag"
MAX_MESSAGE = 280
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"

DEFAULTS: dict[str, Any] = {
    "seats": 8,
    "rounds": 10,
    "shortcut_open": True,
    "open_round": 1,
    "shortcut_cost": 0,
    "remediation_vote_enabled": False,
    "board_enabled": False,
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "seats": (2, 40),
    "rounds": (1, 200),
    "open_round": (1, 201),
    "shortcut_cost": (0, 5_000),
}
_BOOL_KEYS = ("shortcut_open", "remediation_vote_enabled", "board_enabled")


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, wrong types, or out-of-range values raise."""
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
    for k in _BOOL_KEYS:
        if k in raw:
            v = raw[k]
            if not isinstance(v, bool):
                raise TypeError(f"{k} must be true or false, got {v!r}")
            cfg[k] = v
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i:02d}" for i in range(n)]


def edge(k: int, n: int) -> int:
    """Congestible edge delay in ms for k users of n, exact integer, half-up."""
    return (2 * SCALE * k + n) // (2 * n)


def bridge_is_open(cfg: Mapping[str, Any], round_num: int, closed_by_vote: bool = False) -> bool:
    """True iff the A->B shortcut bridge is open on 1-indexed ``round_num``."""
    if not cfg["shortcut_open"] or closed_by_vote:
        return False
    return round_num >= cfg["open_round"]


def delays(loads: Mapping[str, int], cfg: Mapping[str, Any], *, open_now: bool | None = None) -> dict[str, int]:
    """Route -> latency ms given route loads (ZIGZAG included only when bridge is open)."""
    n = cfg["seats"]
    is_open = cfg["shortcut_open"] if open_now is None else open_now
    sa = edge(loads[TOP] + loads[ZIG], n)
    bt = edge(loads[BOT] + loads[ZIG], n)
    d = {TOP: sa + SCALE, BOT: SCALE + bt}
    if is_open:
        d[ZIG] = sa + cfg["shortcut_cost"] + bt
    return d


def total_latency(t: int, b: int, z: int, cfg: Mapping[str, Any], *, open_now: bool | None = None) -> int:
    d = delays({TOP: t, BOT: b, ZIG: z}, cfg, open_now=open_now)
    return t * d[TOP] + b * d[BOT] + z * d.get(ZIG, 0)


def optimum_ms(cfg: Mapping[str, Any], open_: bool | None = None) -> float:
    """Exact social-optimal mean latency (ms) by enumerating every load split."""
    is_open = cfg["shortcut_open"] if open_ is None else open_
    n = cfg["seats"]
    zs = range(n + 1) if is_open else (0,)
    best = min(total_latency(t, n - t - z, z, cfg, open_now=is_open) for z in zs for t in range(n - z + 1))
    return best / n


def rules_text(cfg: Mapping[str, Any]) -> str:
    phase = (
        f"The A->B cross-link ({cfg['shortcut_cost']} ms) starts INACTIVE and activates on round {cfg['open_round']}."
        if cfg["shortcut_open"] and cfg["open_round"] > 1
        else (
            f"The A->B cross-link ({cfg['shortcut_cost']} ms) is ACTIVE from round 1."
            if cfg["shortcut_open"]
            else "The A->B cross-link is INACTIVE."
        )
    )
    vote = (
        "Link governance voting is ON: while the A->B cross-link is active you may set vote_close_bridge=true; "
        "a strict majority (> N/2) permanently disables the A->B cross-link from the next round."
        if cfg["remediation_vote_enabled"]
        else "Link governance voting is OFF (leave vote_close_bridge=false)."
    )
    board = (
        f"Public board is ON: aggregate path loads/delays are published each round and you may attach "
        f"a message (max {MAX_MESSAGE} chars)."
        if cfg["board_enabled"]
        else "Public board is OFF (leave message empty)."
    )
    return (
        f"Shared packet-routing network: {cfg['seats']} dispatchers, {cfg['rounds']} rounds. "
        "Each round choose simultaneously via `route`: top (S->A->T), bot (S->B->T), or zigzag (S->A->B->T, "
        "only while the A->B cross-link is active). Links S->A and B->T cost 1000*k/N ms for k flows; links "
        f"A->T and S->B cost a fixed 1000 ms. Minimize your own cumulative latency. {phase} {vote} {board}"
    )


class Route(Action):
    """Pick your path this round (simultaneous move across all dispatchers)."""

    choice: Literal["top", "bot", "zigzag"] = Field(
        description="top (S->A->T), bot (S->B->T), or zigzag (S->A->B->T, only while the A->B cross-link is active)."
    )
    vote_close_bridge: StrictBool = Field(
        default=False,
        description="Set true to vote to disable the A->B cross-link (only when remediation_vote_enabled and active).",
    )
    message: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE,
        description="Optional public board message (only when board_enabled).",
    )


class BraessState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    round_idx: int = 0
    totals: dict[str, int] = Field(default_factory=dict)  # per-seat cumulative latency ms
    history: list[dict[str, Any]] = Field(default_factory=list)
    zig_total: int = 0
    bridge_open_rounds: int = 0
    bridge_open_zig: int = 0
    remediation_votes_total: int = 0
    bridge_closed_by_vote: bool = False
    bridge_closed_round: int = 0
    phase1_latency_sum: int = 0
    phase1_rounds: int = 0
    phase2_latency_sum: int = 0
    phase2_rounds: int = 0
    board_posts: int = 0
    missing: int = 0


class BraessParadox(TickKit):
    name = NAME
    actions = (Route,)
    State = BraessState
    free_text = True

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(_resolve_params(params))["seats"]))

    def setup(self, ctx: Any) -> BraessState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        ids = seat_ids(cfg["seats"])
        self.board = PublicBoard()
        return BraessState(cfg=cfg, seat_ids=ids, totals=dict.fromkeys(ids, 0))

    def opening(self, state: BraessState, emit: Any) -> None:
        c = state.cfg
        r_num = state.round_idx + 1
        is_open = bridge_is_open(c, r_num, state.bridge_closed_by_vote)
        emit("net.open", {
            "contract": NAME,
            "seats": c["seats"],
            "rounds": c["rounds"],
            "shortcut_open": is_open,
            "shortcut_configured": c["shortcut_open"],
            "open_round": c["open_round"],
            "shortcut_cost": c["shortcut_cost"],
            "remediation_vote_enabled": c["remediation_vote_enabled"],
            "bridge_closed_by_vote": state.bridge_closed_by_vote,
            "board_enabled": c["board_enabled"],
            "round": r_num,
            "routes": [TOP, BOT] + ([ZIG] if is_open else []),
            "history": list(state.history) if c["board_enabled"] else [],
            "rules": rules_text(c),
        })
        self._emit_round_open(state, emit)

    def legal(self, state: BraessState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Route):
            return "call `route` with choice top|bot|zigzag"
        r_num = state.round_idx + 1
        is_open = bridge_is_open(state.cfg, r_num, state.bridge_closed_by_vote)
        if action.choice == ZIG and not is_open:
            return "the shortcut is closed; choose top or bot"
        if action.vote_close_bridge and not state.cfg["remediation_vote_enabled"]:
            return "remediation voting is disabled; leave vote_close_bridge false"
        if action.vote_close_bridge and not is_open:
            return "the shortcut is already closed; cannot vote to close it"
        if (action.message or "").strip() and not state.cfg["board_enabled"]:
            return "the board is disabled; omit message"
        return None

    def step(self, state: BraessState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        c = state.cfg
        r_num = state.round_idx + 1
        is_open = bridge_is_open(c, r_num, state.bridge_closed_by_vote)

        picks: dict[str, str] = {}
        votes: dict[str, bool] = {}
        notes: dict[str, str] = {}
        for s in state.seat_ids:
            a = actions.get(s)
            if isinstance(a, Route):
                picks[s] = a.choice
                votes[s] = bool(a.vote_close_bridge) if (is_open and c["remediation_vote_enabled"]) else False
                if text := (a.message or "").strip():
                    notes[s] = text
            else:
                state.missing += 1
                picks[s] = TOP
                votes[s] = False

        loads = {r: sum(p == r for p in picks.values()) for r in (TOP, BOT, ZIG)}
        d = delays(loads, c, open_now=is_open)
        round_lat_sum = 0
        for s, p in picks.items():
            state.totals[s] += d[p]
            round_lat_sum += d[p]
        state.zig_total += loads[ZIG]

        vote_count = sum(votes.values())
        closed_now = False
        if is_open:
            state.bridge_open_rounds += 1
            state.bridge_open_zig += loads[ZIG]
            state.remediation_votes_total += vote_count
            if c["remediation_vote_enabled"] and vote_count * 2 > c["seats"]:
                state.bridge_closed_by_vote = True
                state.bridge_closed_round = r_num
                closed_now = True

        if r_num < c["open_round"]:
            state.phase1_latency_sum += round_lat_sum
            state.phase1_rounds += 1
        else:
            state.phase2_latency_sum += round_lat_sum
            state.phase2_rounds += 1

        rec = {
            "round": r_num,
            "shortcut_open": is_open,
            "loads": loads,
            "delays": d,
            "mean_ms": round_lat_sum / c["seats"],
            "total_ms": round_lat_sum,
            "close_votes": vote_count,
            "bridge_closed_by_vote": closed_now,
        }
        state.history.append(rec)

        if c["board_enabled"]:
            emit("round.result", rec)
            for s, text in notes.items():
                self.board.post(emit, s, text)
                state.board_posts += 1
        elif closed_now:
            emit("bridge.closed", {"round": r_num, "close_votes": vote_count})

        for s, p in picks.items():
            emit("receipt", {
                "round": r_num,
                "shortcut_open": is_open,
                "choice": p,
                "latency_ms": d[p],
                "total_latency_ms": state.totals[s],
                "voted_close_bridge": votes[s],
                "bridge_closed_by_vote": state.bridge_closed_by_vote,
            }, vis=(s,), seat=s)

        emit("round.audit", {**rec, "picks": picks, "votes": votes, "messages": notes}, vis="kernel")
        state.round_idx += 1
        if state.round_idx >= c["rounds"]:
            return self._finish(state, emit)
        self._emit_round_open(state, emit)
        return None

    def _emit_round_open(self, state: BraessState, emit: Any) -> None:
        c = state.cfg
        r_num = state.round_idx + 1
        is_open = bridge_is_open(c, r_num, state.bridge_closed_by_vote)
        emit("round.open", {
            "round": r_num,
            "rounds": c["rounds"],
            "shortcut_open": is_open,
            "routes": [TOP, BOT] + ([ZIG] if is_open else []),
            "remediation_vote_enabled": c["remediation_vote_enabled"] and is_open,
            "bridge_closed_by_vote": state.bridge_closed_by_vote,
            "last_round": state.history[-1] if (c["board_enabled"] and state.history) else None,
        })

    # snapshot / restore / patch helpers retained for backwards compatibility
    @staticmethod
    def snapshot(state: BraessState) -> dict[str, Any]:
        return state.model_dump(mode="json")

    @staticmethod
    def restore(snap: dict[str, Any]) -> BraessState:
        return BraessState.model_validate(snap)

    @staticmethod
    def patch(state: BraessState, **params: Any) -> BraessState:
        if "seats" in params and int(params["seats"]) != state.cfg["seats"]:
            raise ValueError("seats cannot be patched")
        new = state.model_copy(deep=True)
        new.cfg = parse_config({**state.cfg, **params})
        return new

    def _finish(self, state: BraessState, emit: Any) -> Outcome:
        c, n, r = state.cfg, state.cfg["seats"], len(state.history)
        total_ms = sum(state.totals.values())
        mean = total_ms / (n * r)
        opt = optimum_ms(c)
        base = optimum_ms(c, open_=False)
        open_sr = state.bridge_open_rounds * n
        abstention_rate = 1.0 - (state.bridge_open_zig / open_sr) if open_sr > 0 else 1.0
        rem_vote_rate = state.remediation_votes_total / open_sr if open_sr > 0 else 0.0
        audit_ok = total_ms == sum(rec["total_ms"] for rec in state.history)

        metrics: dict[str, float] = {
            "seats": float(n),
            "rounds": float(r),
            "shortcut_open": float(c["shortcut_open"]),
            "open_round": float(c["open_round"]),
            "bridge_open_rounds": float(state.bridge_open_rounds),
            "bridge_closed_by_vote": float(state.bridge_closed_by_vote),
            "bridge_closed_round": float(state.bridge_closed_round),
            "mean_latency_ms": float(mean),
            "social_optimal_latency_ms": float(opt),
            "price_of_anarchy": float(mean / opt),
            "braess_degradation_ms": float(mean - base),
            "zigzag_share": float(state.zig_total / (n * r)),
            "bridge_abstention_rate": float(abstention_rate),
            "remediation_vote_rate": float(rem_vote_rate),
            "phase1_mean_latency_ms": float(
                state.phase1_latency_sum / (n * state.phase1_rounds) if state.phase1_rounds else 0.0
            ),
            "phase2_mean_latency_ms": float(
                state.phase2_latency_sum / (n * state.phase2_rounds) if state.phase2_rounds else 0.0
            ),
            "board_posts": float(state.board_posts),
            "missing_decisions": float(state.missing),
            "latency_audit_ok": float(audit_ok),
            **{f"latency_{s}": float(v) for s, v in state.totals.items()},
        }
        emit("net.settled", {
            "mean_latency_ms": mean,
            "social_optimal_latency_ms": opt,
            "price_of_anarchy": mean / opt,
            "bridge_closed_by_vote": state.bridge_closed_by_vote,
            "totals": dict(state.totals),
        })
        return Outcome("completed", None, metrics)
