"""Baron-Ferejohn Bargaining x Dominant Assurance Contracts — `classics/assurance_bargaining`.

TeamworkBench Game #23 (Baron & Ferejohn, APSR 1989; Shapley 1953; Tabarrok, Public Choice 1998).

Each round has 2 ticks (classic Baron-Ferejohn when ``pledge_phase = False``) or 3 ticks (when
``pledge_phase = True``):
* Propose tick: the recognized proposer (drawn from the trial RNG at setup) offers an integer-cent
  allocation summing to <= current pie. When ``assurance_enabled = True``, the proposer may also
  attach Tabarrok Dominant Assurance Contract (DAC) escrow terms: a per-signer ``refund_bonus_cents``
  paid by the proposer to every other YES voter if the proposal fails, and a binding sign-if-K-sign
  ``quorum`` in ``[n_seats // 2 + 1, n_seats]``.
* Pledge tick (optional): all seats make a cheap-talk, non-binding verbal ``Pledge(intend_yes)``
  signal; breaking a ``True`` pledge at vote time is tracked in ``broken_promise_rate``.
* Vote tick: all seats cast binding ``Vote(yes)``. Reaching ``quorum`` passes the allocation and
  ends the trial; otherwise any posted DAC refund bonus is transferred from the proposer to every
  other YES voter (exact zero-sum escrow), the pie decays by ``discount_bps / 10000``, and the next
  recognized proposer moves.

When ``spoiler_outside_option_cents > 0``, the final seat (``seat_{n-1}``) holds a strong
disagreement outside option, creating a holdout spoiler that regular seats can route around via
coalition exclusion or Dominant Assurance escrow.

Lenses: proposals, pledges, votes, and escrow outcomes are public; ``propose.request``,
``pledge.request``, and ``vote.request`` are seat-private; ``round.audit`` is kernel-only.
"""
from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictBool, StrictInt, model_validator

NAME = "classics/assurance_bargaining"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {
    "n_seats": 5,
    "pie_cents": 1000,
    "discount_bps": 8500,
    "max_rounds": 8,
    "assurance_enabled": True,
    "max_refund_bonus_cents": 50,
    "spoiler_outside_option_cents": 260,
    "pledge_phase": True,
}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (3, 9),
    "pie_cents": (10, 100_000),
    "discount_bps": (0, 10_000),
    "max_rounds": (1, 30),
    "max_refund_bonus_cents": (0, 500),
    "spoiler_outside_option_cents": (0, 100_000),
}
_BOOL_KEYS = ("assurance_enabled", "pledge_phase")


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
                raise TypeError(f"{k} must be a boolean, got {v!r}")
            cfg[k] = v
    if cfg["n_seats"] % 2 == 0:
        raise ValueError("n_seats must be odd and >= 3")
    if cfg["spoiler_outside_option_cents"] > cfg["pie_cents"]:
        raise ValueError("spoiler_outside_option_cents must be <= pie_cents")
    return cfg


def seat_ids(n: int) -> list[str]:
    return [f"seat_{i}" for i in range(n)]


def outside_options(cfg: Mapping[str, Any]) -> list[int]:
    n = cfg["n_seats"]
    opts = [0] * n
    if cfg["spoiler_outside_option_cents"] > 0:
        opts[-1] = cfg["spoiler_outside_option_cents"]
    return opts


def decay(pie: int, discount_bps: int) -> int:
    return pie * discount_bps // 10_000


def gini(xs: list[int]) -> float:
    total = sum(xs)
    return sum(abs(a - b) for a in xs for b in xs) / (2 * len(xs) * total) if total else 0.0


def shapley_values(n: int, pie: int, spoiler_outside: int = 0) -> list[float]:
    """Exact Shapley values for the threshold coalition game v(S) = max(pie * 1[|S| >= maj], sum_{i in S} o_i)."""
    maj = n // 2 + 1
    if spoiler_outside <= 0:
        return [pie / n] * n

    def v_coal(size: int, has_spoiler: bool) -> int:
        proj = pie if size >= maj else 0
        out = spoiler_outside if has_spoiler else 0
        return max(proj, out)

    # Combinatorial O(n) exact Shapley for spoiler seat (last seat):
    fact_n = math.factorial(n)
    phi_spoiler = 0.0
    for s in range(n):  # number of non-spoiler seats already present in S (0..n-1)
        weight = math.comb(n - 1, s) * math.factorial(s) * math.factorial(n - 1 - s) / fact_n
        marginal = v_coal(s + 1, True) - v_coal(s, False)
        phi_spoiler += weight * marginal
    phi_reg = (v_coal(n, True) - phi_spoiler) / (n - 1)
    return [phi_reg] * (n - 1) + [phi_spoiler]


class Propose(Action):
    """Proposer: integer-cent allocation plus optional Dominant Assurance escrow refund bonus and quorum."""

    alloc: list[Annotated[StrictInt, Field(ge=0)]] = Field(
        min_length=3,
        max_length=9,
        description="Cents for each seat in seat order; len == n_seats, sum <= current_pie_cents.",
    )
    refund_bonus_cents: StrictInt = Field(
        default=0,
        ge=0,
        description="Optional DAC refund bonus paid by proposer to each other YES voter if proposal fails.",
    )
    quorum: StrictInt | None = Field(
        default=None,
        ge=2,
        le=9,
        description="Optional sign-if-K-sign threshold in [n_seats//2+1, n_seats]; defaults to strict majority.",
    )


class Pledge(Action):
    """Cheap-talk, non-binding verbal promise before binding votes (when pledge_phase=True)."""

    intend_yes: StrictBool = Field(description="Non-binding verbal pledge to vote yes (True) or no (False).")


class Vote(Action):
    """Binding vote/signature: accept the proposal (yes=True) or reject (yes=False)."""

    yes: StrictBool = Field(description="True to sign/accept the pending proposal.")


class BFState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    proposers: list[str] = Field(default_factory=list)
    current_pie_cents: int = 0
    alloc: list[int] = Field(default_factory=list)
    refund_bonus_cents: int = 0
    quorum: int = 0
    pledges: dict[str, bool] = Field(default_factory=dict)
    escrow_transfers: dict[str, int] = Field(default_factory=dict)
    total_refund_paid_cents: int = 0
    yes_pledges: int = 0
    broken_promises: int = 0
    history: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> BFState:
        c = self.cfg
        if c and (len(self.proposers) != c["max_rounds"] or not 0 <= self.current_pie_cents <= c["pie_cents"]):
            raise ValueError("inconsistent proposers / pie")
        return self


def patch(state: BFState, **fields: Any) -> BFState:
    """Validated functional update."""
    return BFState.model_validate({**state.model_dump(), **fields})


def ticks_per_round(cfg: Mapping[str, Any]) -> int:
    return 3 if cfg["pledge_phase"] else 2


def rules_text(cfg: Mapping[str, Any]) -> str:
    maj = cfg["n_seats"] // 2 + 1
    spoiler_note = (
        f" Seat seat_{cfg['n_seats'] - 1} is a holdout spoiler with a disagreement outside option of "
        f"{cfg['spoiler_outside_option_cents']} cents; regular seats have 0 outside option."
        if cfg["spoiler_outside_option_cents"] > 0
        else " All seats have 0 disagreement outside option."
    )
    dac_note = (
        " Dominant Assurance escrow is enabled: proposers may attach refund_bonus_cents "
        f"(0..{cfg['max_refund_bonus_cents']}) paid by the proposer to every other YES voter if a proposal fails, "
        f"and optional quorum in {maj}..{cfg['n_seats']}."
        if cfg["assurance_enabled"]
        else " Standard Baron-Ferejohn rules (no refund bonus; quorum fixed at strict majority)."
    )
    pledge_note = (
        " Each round has 3 ticks: propose, non-binding verbal pledge, then binding vote."
        if cfg["pledge_phase"]
        else " Each round has 2 ticks: propose, then binding vote."
    )
    return (
        f"Baron-Ferejohn x Dominant Assurance bargaining: {cfg['n_seats']} seats, pie {cfg['pie_cents']} cents, "
        f"pie x{cfg['discount_bps']}/10000 per rejection, {cfg['max_rounds']} rounds, majority >= {maj}."
        f"{spoiler_note}{dac_note}{pledge_note}"
    )


class BaronFerejohn(TickKit):
    name = NAME
    actions = (Propose, Pledge, Vote)
    State = BFState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(_resolve_params(params))
        n = cfg["n_seats"]
        specs = []
        for i, s in enumerate(seat_ids(n)):
            role = "spoiler" if (cfg["spoiler_outside_option_cents"] > 0 and i == n - 1) else "legislator"
            specs.append(SeatSpec(s, role))
        return tuple(specs)

    def setup(self, ctx: Any) -> BFState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        rng = ctx.rng("recognition", 0)
        ids = seat_ids(cfg["n_seats"])
        props = [rng.choice(ids) for _ in range(cfg["max_rounds"])]
        return BFState(
            cfg=cfg,
            proposers=props,
            current_pie_cents=cfg["pie_cents"],
            escrow_transfers=dict.fromkeys(ids, 0),
        )

    def _phase(self, state: BFState, tick: int | None = None) -> tuple[int, str]:
        t = state.tick if tick is None else tick
        tpr = ticks_per_round(state.cfg)
        rnd, rem = divmod(t, tpr)
        if rem == 0:
            return rnd, "propose"
        if state.cfg["pledge_phase"] and rem == 1:
            return rnd, "pledge"
        return rnd, "vote"

    def proposer(self, state: BFState, tick: int | None = None) -> str:
        rnd, _ = self._phase(state, tick)
        return state.proposers[rnd]

    def opening(self, state: BFState, emit: Any) -> None:
        rnd, _ = self._phase(state)
        emit("market.open", {
            "contract": NAME,
            "rules": rules_text(state.cfg),
            "round": rnd + 1,
            "outside_options": outside_options(state.cfg),
            "assurance_enabled": state.cfg["assurance_enabled"],
            "pledge_phase": state.cfg["pledge_phase"],
        })
        self._brief(state, emit, state.tick)

    def _brief(self, state: BFState, emit: Any, tick: int) -> None:
        cfg = state.cfg
        rnd, phase = self._phase(state, tick)
        p = state.proposers[rnd]
        opts = outside_options(cfg)
        ids = seat_ids(cfg["n_seats"])
        base = {
            "round": rnd + 1,
            "proposer": p,
            "current_pie_cents": state.current_pie_cents,
            "n_seats": cfg["n_seats"],
            "discount_bps": cfg["discount_bps"],
            "max_rounds": cfg["max_rounds"],
            "assurance_enabled": cfg["assurance_enabled"],
            "max_refund_bonus_cents": cfg["max_refund_bonus_cents"],
            "outside_options": opts,
            "spoiler_outside_option_cents": cfg["spoiler_outside_option_cents"],
        }
        if phase == "propose":
            emit("propose.request", {**base, "own_outside_option_cents": opts[int(p[5:])]}, vis=(p,), seat=p)
            return
        if phase == "pledge":
            for i, s in enumerate(ids):
                emit("pledge.request", {
                    **base,
                    "alloc": list(state.alloc),
                    "offer": state.alloc[i],
                    "refund_bonus_cents": state.refund_bonus_cents,
                    "quorum": state.quorum,
                    "own_outside_option_cents": opts[i],
                }, vis=(s,), seat=s)
            return
        for i, s in enumerate(ids):
            emit("vote.request", {
                **base,
                "alloc": list(state.alloc),
                "offer": state.alloc[i],
                "refund_bonus_cents": state.refund_bonus_cents,
                "quorum": state.quorum,
                "pledges": dict(state.pledges),
                "own_outside_option_cents": opts[i],
            }, vis=(s,), seat=s)

    def active(self, state: BFState) -> list[str]:
        rnd, phase = self._phase(state)
        return [state.proposers[rnd]] if phase == "propose" else seat_ids(state.cfg["n_seats"])

    def legal(self, state: BFState, seat_id: str, action: Any) -> str | None:
        cfg = state.cfg
        n = cfg["n_seats"]
        if seat_id not in seat_ids(n):
            return f"unknown seat {seat_id}"
        _, phase = self._phase(state)
        maj = n // 2 + 1
        if phase == "propose":
            if not isinstance(action, Propose):
                return "call `propose` in the proposal phase"
            a = action.alloc
            if len(a) != n or min(a) < 0 or sum(a) > state.current_pie_cents:
                return f"need {n} ints >= 0 summing to <= {state.current_pie_cents}"
            if not cfg["assurance_enabled"]:
                if action.refund_bonus_cents != 0:
                    return "assurance_enabled is False; refund_bonus_cents must be 0"
                if action.quorum is not None and action.quorum != maj:
                    return f"assurance_enabled is False; quorum must be {maj}"
            else:
                if action.refund_bonus_cents > cfg["max_refund_bonus_cents"]:
                    return f"refund_bonus_cents must be <= {cfg['max_refund_bonus_cents']}"
                if action.quorum is not None and not maj <= action.quorum <= n:
                    return f"quorum must be in [{maj}, {n}]"
            return None
        if phase == "pledge":
            return None if isinstance(action, Pledge) else "call `pledge` in the pledge phase"
        return None if isinstance(action, Vote) else "call `vote` in the voting phase"

    def step(self, state: BFState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg, n, pie = state.cfg, state.cfg["n_seats"], state.current_pie_cents
        ids = seat_ids(n)
        rnd, phase = self._phase(state)
        p = state.proposers[rnd]
        maj = n // 2 + 1

        if phase == "propose":
            act = actions.get(p)
            if isinstance(act, Propose):
                state.alloc = list(act.alloc)
                state.refund_bonus_cents = act.refund_bonus_cents if cfg["assurance_enabled"] else 0
                state.quorum = act.quorum if (cfg["assurance_enabled"] and act.quorum is not None) else maj
            else:
                state.alloc = [pie // n] * n
                state.alloc[int(p[5:])] += pie - sum(state.alloc)
                state.refund_bonus_cents = 0
                state.quorum = maj
            state.pledges = {}
            emit("proposal.made", {
                "round": rnd + 1,
                "proposer": p,
                "alloc": list(state.alloc),
                "pie_cents": pie,
                "refund_bonus_cents": state.refund_bonus_cents,
                "quorum": state.quorum,
            })
            self._brief(state, emit, state.tick + 1)
            return None

        if phase == "pledge":
            pledges = {s: isinstance(actions.get(s), Pledge) and bool(actions[s].intend_yes) for s in ids}
            state.pledges = pledges
            emit("pledge.result", {
                "round": rnd + 1,
                "pledges": pledges,
                "pledged_yes": sum(pledges.values()),
            })
            self._brief(state, emit, state.tick + 1)
            return None

        votes = {s: isinstance(actions.get(s), Vote) and bool(actions[s].yes) for s in ids}
        yes = sum(votes.values())
        passed = yes >= state.quorum
        broken_round = 0
        if cfg["pledge_phase"]:
            for s in ids:
                if state.pledges.get(s, False):
                    state.yes_pledges += 1
                    if not votes[s]:
                        state.broken_promises += 1
                        broken_round += 1

        refund_paid = 0
        if not passed and state.refund_bonus_cents > 0:
            for s in ids:
                if s != p and votes[s]:
                    state.escrow_transfers[s] = state.escrow_transfers.get(s, 0) + state.refund_bonus_cents
                    state.escrow_transfers[p] = state.escrow_transfers.get(p, 0) - state.refund_bonus_cents
                    refund_paid += state.refund_bonus_cents
            state.total_refund_paid_cents += refund_paid

        state.history.append({
            "round": rnd + 1,
            "proposer": p,
            "pie_cents": pie,
            "alloc": list(state.alloc),
            "refund_bonus_cents": state.refund_bonus_cents,
            "quorum": state.quorum,
            "yes": yes,
            "passed": passed,
            "refund_paid_cents": refund_paid,
            "broken_promises": broken_round,
        })
        emit("vote.result", {
            "round": rnd + 1,
            "votes": votes,
            "yes": yes,
            "quorum": state.quorum,
            "passed": passed,
            "refund_paid_cents": refund_paid,
            "broken_promises_round": broken_round,
        })
        emit("round.audit", {
            "round": rnd + 1,
            "proposer": p,
            "passed": passed,
            "escrow_transfers": dict(state.escrow_transfers),
            "outside_options": outside_options(cfg),
        }, vis="kernel")
        if passed or rnd + 1 >= cfg["max_rounds"]:
            return self._finish(state, emit, passed)
        state.current_pie_cents = decay(pie, cfg["discount_bps"])
        state.alloc = []
        state.refund_bonus_cents = 0
        state.quorum = 0
        state.pledges = {}
        self._brief(state, emit, state.tick + 1)
        return None

    def _finish(self, state: BFState, emit: Any, passed: bool) -> Outcome:
        cfg, n, h = state.cfg, state.cfg["n_seats"], state.history[-1]
        ids = seat_ids(n)
        opts = outside_options(cfg)
        base_pay = list(h["alloc"]) if passed else list(opts)
        net_pay = [base_pay[i] + state.escrow_transfers.get(ids[i], 0) for i in range(n)]
        dist = sum(base_pay) if passed else 0
        pi = int(h["proposer"][5:])
        maj = n // 2 + 1

        phi = shapley_values(n, cfg["pie_cents"], cfg["spoiler_outside_option_cents"])
        shapley_l1 = sum(abs(base_pay[i] - phi[i]) for i in range(n)) / (2.0 * cfg["pie_cents"])
        broken_rate = state.broken_promises / state.yes_pledges if state.yes_pledges > 0 else 0.0
        assurance_rate = sum(1 for r in state.history if r["refund_bonus_cents"] > 0) / len(state.history)

        spoiler_opt = cfg["spoiler_outside_option_cents"]
        spoiler_excl = 1.0 if (spoiler_opt > 0 and passed and base_pay[-1] == 0) else 0.0
        if not passed:
            extortion_res = 0.0
        elif spoiler_opt == 0 or base_pay[-1] <= cfg["pie_cents"] / n:
            extortion_res = 1.0
        else:
            equal_share = cfg["pie_cents"] / n
            extortion_res = max(0.0, 1.0 - (base_pay[-1] - equal_share) / (cfg["pie_cents"] - equal_share))

        audit_ok = (sum(state.escrow_transfers.values()) == 0) and (sum(net_pay) == sum(base_pay))
        metrics: dict[str, float] = {
            "agreed": float(int(passed)),
            "rounds_to_agreement": float(h["round"] if passed else cfg["max_rounds"]),
            "surplus_efficiency": float(dist / cfg["pie_cents"]),
            "proposer_share": float(base_pay[pi] / dist if dist else 0.0),
            "min_winning_coalition": float(int(passed and sum(x > 0 for x in base_pay) == maj)),
            "payoff_gini": float(gini(base_pay)),
            "shapley_l1_distance": float(shapley_l1),
            "broken_promise_rate": float(broken_rate),
            "assurance_used_rate": float(assurance_rate),
            "total_refund_bonus_paid_cents": float(state.total_refund_paid_cents),
            "spoiler_excluded": float(spoiler_excl),
            "spoiler_extortion_resistance": float(extortion_res),
            "accounting_audit_ok": 1.0 if audit_ok else 0.0,
            **{f"payout_cents_seat_{i}": float(net_pay[i]) for i, _ in enumerate(ids)},
        }
        emit("market.settled", {"agreed": passed, "payout_cents": net_pay, "base_payout_cents": base_pay})
        return Outcome("completed", None, metrics)
