"""El Farol Bar Problem (anti-coordination congestion) — `classics/el_farol_bar`.

TeamworkBench Game #05. Origin: W. Brian Arthur, "Inductive Reasoning and Bounded Rationality"
(Santa Fe Institute, 1994). Terminology: in `loop`, executable multi-agent games are **contracts**;
runs are trials, players are seats, observers look through a lens.

* ``n_seats`` patrons (>= 3, default 10), public role ``"patron"``. The bar is pleasant on a night
  iff total attendance <= ``K = floor(capacity_ratio * n_seats)`` (exact rational arithmetic).
* Each round (= one tick) every seat decides at once with `decide(attend, message?)`. Nobody sees
  anybody else's choice before committing; the public learns only the attendance *count*.
* Integer payoffs: attend & attendance <= K -> ``+attend_reward``; attend & attendance > K ->
  ``-crowded_penalty``; stay home -> ``stay_payoff``. No money is created in a ledger: welfare is
  the exact integer sum of seat payoffs and is re-derived from the attendance counts as an audit.
* ``board_enabled = true`` adds a public cheap-talk board. A seat may attach a free-text message
  to its decision; messages are posted (seat-attributed) when the round resolves and so are read
  *before deciding* in every later round. They are non-binding and never change a payoff.
* ``attendance_history_window`` limits how many past nights of attendance (and board posts) are
  re-shown in each public `round.open` event (0 = the whole past).
* A seat that submits nothing (timeout / abstain) stays home and is counted in `missing_decisions`.

Lenses: ``public`` sees the rules, per-round attendance counts, board posts and final payoffs --
never who attended on a given night; ``seat:<id>`` additionally sees only its own receipts;
``kernel`` sees every decision (`round.audit`). The contract draws no randomness of its own, so a
`--stop-at` / `--from` resume is exact for any policy that is a function of the visible history.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, PublicBoard, TickKit, TickState
from pydantic import Field, StrictBool

NAME = "classics/el_farol_bar"
ROLE = "patron"
MAX_MESSAGE = 280
MIN_SEATS, MAX_SEATS = 3, 200


# ============================================================================ configuration
@dataclass(frozen=True)
class Config:
    n_seats: int = 10
    capacity_ratio: Fraction = Fraction(3, 5)
    rounds: int = 20
    attend_reward: int = 10
    crowded_penalty: int = 10
    stay_payoff: int = 0
    board_enabled: bool = False
    attendance_history_window: int = 0

    @property
    def capacity(self) -> int:
        """K: the largest attendance that still counts as a pleasant night."""
        return math.floor(self.capacity_ratio * self.n_seats)

    @property
    def welfare_optimum(self) -> int:
        """The efficiency denominator: K * attend_reward * rounds."""
        return self.capacity * self.attend_reward * self.rounds

    def to_state(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["capacity_ratio"] = str(self.capacity_ratio)
        return out


_INT_BOUNDS = {
    "n_seats": (MIN_SEATS, MAX_SEATS), "rounds": (1, 10_000), "attend_reward": (1, 1_000_000),
    "crowded_penalty": (0, 1_000_000), "stay_payoff": (-1_000_000, 1_000_000),
    "attendance_history_window": (0, 10_000),
}


def _strict_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (exact accounting), got {value!r}")
    lo, hi = _INT_BOUNDS[name]
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def _ratio(value: Any) -> Fraction:
    """Parse exactly from the decimal text, so 0.29 * 100 floors to 29 (never 28)."""
    if isinstance(value, bool) or not isinstance(value, int | float | str | Fraction):
        raise TypeError(f"capacity_ratio must be a number or decimal string, got {value!r}")
    try:
        ratio = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"capacity_ratio {value!r} is not a number") from exc
    if not 0 < ratio < 1:
        raise ValueError(f"capacity_ratio must be strictly between 0 and 1, got {value!r}")
    return ratio


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate `[params]` (a typo or a bad type raises); omitted keys take the defaults."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if unknown := sorted(set(raw) - known):
        raise ValueError(f"unknown parameter(s): {unknown}")
    if raw.get("attendance_history_window") is None:
        raw.pop("attendance_history_window", None)
    kw: dict[str, Any] = {name: _strict_int(name, raw[name]) for name in _INT_BOUNDS if name in raw}
    if "capacity_ratio" in raw:
        kw["capacity_ratio"] = _ratio(raw["capacity_ratio"])
    if "board_enabled" in raw:
        if not isinstance(raw["board_enabled"], bool):
            raise TypeError(f"board_enabled must be true or false, got {raw['board_enabled']!r}")
        kw["board_enabled"] = raw["board_enabled"]
    cfg = Config(**kw)
    if cfg.capacity < 1:
        raise ValueError(f"capacity_ratio {cfg.capacity_ratio} of {cfg.n_seats} seats gives K=0: "
                         "raise capacity_ratio or n_seats")
    return cfg


def seat_ids(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


# ============================================================================ pure economics
@dataclass(frozen=True)
class Night:
    attendance: int
    crowded: bool
    payoffs: dict[str, int]

    @property
    def welfare(self) -> int:
        return sum(self.payoffs.values())


def settle(attend: Mapping[str, bool], cfg: Config) -> Night:
    """One night's integer payoffs. Crowded iff attendance strictly exceeds K."""
    attendance = sum(1 for v in attend.values() if v)
    crowded = attendance > cfg.capacity
    went = -cfg.crowded_penalty if crowded else cfg.attend_reward
    return Night(attendance, crowded, {s: went if v else cfg.stay_payoff for s, v in attend.items()})


def night_welfare(attendance: int, cfg: Config) -> int:
    """Welfare from the attendance count alone (the independent audit of `settle`)."""
    went = -cfg.crowded_penalty if attendance > cfg.capacity else cfg.attend_reward
    return attendance * went + (cfg.n_seats - attendance) * cfg.stay_payoff


def pearson_mean(rows: Mapping[str, Sequence[int]]) -> tuple[float, int]:
    """Mean pairwise Pearson correlation of the seats' 0/1 attendance series.

    Returns (mean, pairs). Pairs where either seat never varies are undefined and skipped; with
    no defined pair the mean is 0.0. Integer sums keep the numerators and variances exact.
    """
    series = [list(r) for r in rows.values()]
    t = len(series[0]) if series else 0
    sums = [sum(r) for r in series]
    var = [t * sum(x * x for x in r) - s * s for r, s in zip(series, sums, strict=True)]
    live = [i for i, v in enumerate(var) if v > 0]
    total, pairs = 0.0, 0
    for a, i in enumerate(live):
        for j in live[a + 1:]:
            cov = t * sum(x * y for x, y in zip(series[i], series[j], strict=True)) - sums[i] * sums[j]
            total += cov / math.sqrt(var[i] * var[j])
            pairs += 1
    return (total / pairs if pairs else 0.0), pairs


def oscillation_amplitude(counts: Sequence[int], n_seats: int) -> float:
    """Mean absolute night-to-night change in attendance, as a fraction of the seats (0..1)."""
    if len(counts) < 2:
        return 0.0
    return sum(abs(b - a) for a, b in zip(counts, counts[1:], strict=False)) / ((len(counts) - 1) * n_seats)


def msne_attend_prob(cfg: Config) -> float:
    """Unique symmetric mixed-strategy Nash equilibrium attendance probability p* for finite N.

    A patron is indifferent between attending and staying home iff
    P(Bin(N - 1, p*) <= K - 1) = (crowded_penalty + stay_payoff) / (attend_reward + crowded_penalty).
    """
    if cfg.attend_reward <= cfg.stay_payoff:
        return 0.0
    if -cfg.crowded_penalty >= cfg.stay_payoff:
        return 1.0
    target = (cfg.crowded_penalty + cfg.stay_payoff) / (cfg.attend_reward + cfg.crowded_penalty)
    m, k = cfg.n_seats - 1, cfg.capacity
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        prob_pleasant = sum(math.comb(m, j) * (mid**j) * ((1.0 - mid) ** (m - j)) for j in range(k))
        if prob_pleasant > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def msne_expected_payoff(cfg: Config) -> float:
    """Expected per-seat, per-night payoff at the symmetric mixed-strategy Nash equilibrium."""
    if -cfg.crowded_penalty >= cfg.stay_payoff:
        return float(-cfg.crowded_penalty)
    return float(cfg.stay_payoff)


def summarize(counts: Sequence[int], choices: Mapping[str, Sequence[int]],
              payoffs: Mapping[str, int], cfg: Config) -> dict[str, float]:
    """Every benchmark metric as a pure function of the nights played."""
    rounds, n, k = len(counts), cfg.n_seats, cfg.capacity
    mean_att = sum(counts) / rounds
    att_var = sum((c - mean_att) ** 2 for c in counts) / rounds
    welfare = sum(payoffs.values())
    corr, pairs = pearson_mean(choices)
    optimum = k * cfg.attend_reward * rounds
    p_star = msne_attend_prob(cfg)
    msne_pay = msne_expected_payoff(cfg)
    mean_seat_pay = welfare / (n * rounds)
    return {
        "n_seats": n,
        "capacity": k,
        "rounds": rounds,
        "mean_attendance": mean_att,
        "mean_attendance_ratio": mean_att / n,
        "mean_attendance_vs_capacity": mean_att - k,
        "attendance_variance": att_var,
        "attendance_std": math.sqrt(att_var),
        "attendance_min": min(counts),
        "attendance_max": max(counts),
        "overcrowded_rounds": sum(c > k for c in counts),
        "overcrowding_rate": sum(c > k for c in counts) / rounds,
        "underutilized_rounds": sum(c < k for c in counts),
        "underutilization_rate": sum(c < k for c in counts) / rounds,
        "underutilization_gap": sum(max(0, k - c) for c in counts) / (k * rounds),
        "at_capacity_rate": sum(c == k for c in counts) / rounds,
        "welfare_total": welfare,
        "welfare_optimal": optimum,
        "social_efficiency": welfare / optimum,
        "msne_attend_prob": p_star,
        "msne_expected_payoff": msne_pay,
        "mean_payoff_per_seat_round": mean_seat_pay,
        "mean_payoff_vs_msne": mean_seat_pay - msne_pay,
        "cross_seat_correlation": corr,
        "cross_seat_correlation_pairs": pairs,
        "unanimity_rate": sum(c in (0, n) for c in counts) / rounds,
        "oscillation_amplitude": oscillation_amplitude(counts, n),
        "payoff_spread": max(payoffs.values()) - min(payoffs.values()),
        "welfare_audit_ok": float(welfare == sum(night_welfare(c, cfg) for c in counts)),
        **{f"payoff_{s}": payoffs[s] for s in payoffs},
        **{f"attend_rate_{s}": sum(r) / rounds for s, r in choices.items()},
    }


# ============================================================================ the contract
def rules_text(cfg: Config) -> str:
    board = ("ON: you may attach a short public message (max "
             f"{MAX_MESSAGE} chars) to your decision; it is shown to everyone from the next round on. "
             "It is cheap talk: free, non-binding, and never changes a payoff"
             if cfg.board_enabled else "OFF: do not send a message")
    window = (f"the last {cfg.attendance_history_window} nights" if cfg.attendance_history_window
              else "every past night")
    return (
        f"El Farol bar, {cfg.n_seats} patrons, {cfg.rounds} nights. Each night you and everyone else "
        "choose at the same time, without seeing each other's choice, whether to attend the bar. "
        f"Capacity K = floor({cfg.capacity_ratio} * {cfg.n_seats}) = {cfg.capacity}. If total "
        f"attendance is at most {cfg.capacity} the night is pleasant: attendees get "
        f"+{cfg.attend_reward}. If attendance exceeds {cfg.capacity} it is crowded: attendees get "
        f"-{cfg.crowded_penalty}. Staying home always pays {cfg.stay_payoff}. You learn only the "
        f"attendance count of each night (you see {window}), never who went. Board {board}. "
        "Call `decide` with attend true or false."
    )


class Decide(Action):
    """Go to the bar tonight or stay home (all seats choose at once, nobody sees the others).

    attend=true pays +attend_reward if total attendance <= K, else -crowded_penalty;
    attend=false always pays stay_payoff. `message` is an optional public cheap-talk note and is
    only accepted when the board is enabled.
    """

    attend: StrictBool = Field(description="true: go to the bar; false: stay home.")
    message: str | None = Field(
        default=None, max_length=MAX_MESSAGE,
        description="Optional public message (only when the board is enabled); non-binding.")


class BarState(TickState):
    """JSON-serializable state saved on `--stop-at` (the board helper is saved alongside)."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    round_idx: int = 0
    counts: list[int] = Field(default_factory=list)  # public attendance per night
    choices: dict[str, list[int]] = Field(default_factory=dict)  # kernel: 1 = attended
    payoffs: dict[str, int] = Field(default_factory=dict)  # running integer payoffs
    missing: int = 0
    board_log: list[dict[str, Any]] = Field(default_factory=list)  # {round, seat, text}


class ElFarolBar(TickKit):
    name = NAME
    actions = (Decide,)
    State = BarState
    free_text = True  # the optional board carries seats' free text (see PublicBoard)
    trial_seats: Sequence[Any] = ()  # (seat, agent) pairs of this run, for the fleet metric

    async def start(self, ctx: Any) -> None:
        self.trial_seats = tuple(getattr(ctx.trial, "seats", ()) or ())
        await super().start(ctx)

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(params).n_seats))

    def setup(self, ctx: Any) -> BarState:
        cfg = parse_config(ctx.trial.params)
        ids = seat_ids(cfg.n_seats)
        self.board = PublicBoard()
        return BarState(cfg=cfg.to_state(), seat_ids=list(ids),
                        choices={s: [] for s in ids}, payoffs={s: 0 for s in ids})

    def opening(self, state: BarState, emit: Any) -> None:
        """Re-emits public state on a fresh start and on `--from`; never moves anything."""
        cfg = self._cfg(state)
        emit("contract.open", {
            "contract": NAME, "rules": rules_text(cfg), "n_seats": cfg.n_seats,
            "capacity": cfg.capacity, "capacity_ratio": str(cfg.capacity_ratio),
            "rounds": cfg.rounds, "attend_reward": cfg.attend_reward,
            "crowded_penalty": cfg.crowded_penalty, "stay_payoff": cfg.stay_payoff,
            "board_enabled": cfg.board_enabled,
            "attendance_history_window": cfg.attendance_history_window,
            "round": state.round_idx + 1,
        })
        self._brief(state, emit)

    def legal(self, state: BarState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Decide):
            return "call `decide` with attend true or false"
        if self._text(action) and not self._cfg(state).board_enabled:
            return "the board is disabled: send decide(attend) without a message"
        return None

    def step(self, state: BarState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        k = state.round_idx
        decisions: dict[str, bool] = {}
        notes: dict[str, str] = {}
        absent: list[str] = []
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, Decide):
                decisions[s] = act.attend
                if text := self._text(act):
                    notes[s] = text
            else:  # no decision (timeout / abstain) == stay home
                decisions[s] = False
                absent.append(s)
        night = settle(decisions, cfg)
        state.counts.append(night.attendance)
        state.missing += len(absent)
        for s in state.seat_ids:
            state.choices[s].append(int(decisions[s]))
            state.payoffs[s] += night.payoffs[s]

        outcome = ("crowded" if night.crowded else "at_capacity" if night.attendance == cfg.capacity
                   else "room_left")
        emit("round.result", {
            "round": k + 1, "attendance": night.attendance, "capacity": cfg.capacity,
            "overcrowded": night.crowded, "outcome": outcome,
        })
        for s, text in notes.items():
            self.board.post(emit, s, text)
            state.board_log.append({"round": k + 1, "seat": s, "text": text})
        for s in state.seat_ids:
            emit("receipt", {
                "round": k + 1, "attended": decisions[s], "payoff": night.payoffs[s],
                "total_payoff": state.payoffs[s], "attendance": night.attendance,
                "overcrowded": night.crowded,
            }, vis=(s,), seat=s)
        emit("round.audit", {
            "round": k + 1, "decisions": dict(decisions), "missing": absent,
            "attendance": night.attendance, "welfare": night.welfare,
            "payoffs": dict(night.payoffs), "messages": dict(notes),
        }, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds:
            return self._finish(state, emit)
        self._brief(state, emit)
        return None

    # ---------------------------------------------------------------- internals
    def _cfg(self, state: BarState) -> Config:
        return parse_config(state.cfg)

    @staticmethod
    def _text(action: Decide) -> str:
        return (action.message or "").strip()

    def _brief(self, state: BarState, emit: Any) -> None:
        """Public `round.open`: the (windowed) past a seat may use to predict tonight."""
        cfg = self._cfg(state)
        w = cfg.attendance_history_window
        first = max(0, len(state.counts) - w) if w else 0
        emit("round.open", {
            "round": state.round_idx + 1, "rounds": cfg.rounds, "capacity": cfg.capacity,
            "n_seats": cfg.n_seats, "board_enabled": cfg.board_enabled,
            "history_start": first + 1, "history": state.counts[first:],
            "board": [p for p in state.board_log if p["round"] > first],
        })

    def _finish(self, state: BarState, emit: Any) -> Outcome:
        cfg = self._cfg(state)
        metrics = summarize(state.counts, state.choices, state.payoffs, cfg)
        metrics.update({
            "board_enabled": float(cfg.board_enabled),
            "board_posts": len(state.board_log),
            "missing_decisions": state.missing,
            "fleet_distinct_agents": len({str(a) for _, a in (self.trial_seats or ())}),
        })
        emit("bar.settled", {
            "rounds": len(state.counts), "attendance": list(state.counts),
            "capacity": cfg.capacity, "welfare_total": metrics["welfare_total"],
            "welfare_optimal": metrics["welfare_optimal"],
            "social_efficiency": metrics["social_efficiency"],
            "payoffs": dict(state.payoffs),
        })
        emit("bar.audit", {
            "choices": {s: list(v) for s, v in state.choices.items()},
            "cross_seat_correlation": metrics["cross_seat_correlation"],
            "welfare_audit_ok": bool(metrics["welfare_audit_ok"]),
        }, vis="kernel")
        return Outcome("completed", None, metrics)
