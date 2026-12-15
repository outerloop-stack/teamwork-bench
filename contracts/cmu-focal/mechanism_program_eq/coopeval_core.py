"""Exact rational economics & mechanism ladder for `cmu-focal/mechanism_program_eq`.

Ported from CMU FOCAL's ICML 2026 CoopEval repository (`Xiao215/CoopEval`, Tewolde, Zhang,
Guzman Piedrahita, Conitzer & Jin, arXiv:2604.15267) paired with Tennenholtz (2004) Program
Equilibrium conditional commitments.

Zero `loop` imports. Every payoff and zero-sum contract transfer is computed in exact `Fraction`
arithmetic so accounting conservation holds with zero floating-point drift.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any

CONTRACT_ID = "cmu-focal/mechanism_program_eq"
VALID_GAMES = ("public_goods", "stag_hunt", "prisoners_dilemma")
VALID_MECHANISMS = (
    "no_mechanism",
    "repetition",
    "reputation",
    "mediation",
    "contracting",
    "program_equilibrium",
)
BASE_ACTIONS = ("cooperate", "defect")


@dataclass(frozen=True)
class Config:
    """Validated CoopEval configuration across base dilemmas and institutional rungs."""

    game: str = "public_goods"
    mechanism: str = "mediation"
    n_seats: int = 4
    rounds: int = 1
    pgg_multiplier: Fraction = Fraction(9, 5)  # 1.8 (1 < m < n_seats; classic dilemma)
    discount_bps: int = 8000  # 80% continuation probability (CoopEval repetition/reputation default)
    lookup_depth: int = 3     # visible history window (CoopEval default = 3)
    max_contract_delta: int = 10  # bound on integer contract payoff transfers [-M, +M]

    def to_state(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["pgg_multiplier"] = str(self.pgg_multiplier)
        return out


_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (2, 12),
    "rounds": (1, 50),
    "discount_bps": (0, 10_000),
    "lookup_depth": (1, 20),
    "max_contract_delta": (1, 100),
}


def _parse_fraction(val: Any) -> Fraction:
    if isinstance(val, bool) or not isinstance(val, int | float | str | Fraction):
        raise TypeError(f"pgg_multiplier must be a number or rational string, got {val!r}")
    try:
        return Fraction(str(val))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid pgg_multiplier {val!r}") from exc


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate `[params]` strictly; unknown keys, wrong types, or invalid bounds raise."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if unknown := sorted(set(raw) - known):
        raise ValueError(f"unknown parameter(s): {unknown}")
    kw: dict[str, Any] = {}
    if "game" in raw:
        if not isinstance(raw["game"], str) or raw["game"] not in VALID_GAMES:
            raise ValueError(f"game must be one of {VALID_GAMES}, got {raw['game']!r}")
        kw["game"] = raw["game"]
    if "mechanism" in raw:
        if not isinstance(raw["mechanism"], str) or raw["mechanism"] not in VALID_MECHANISMS:
            raise ValueError(f"mechanism must be one of {VALID_MECHANISMS}, got {raw['mechanism']!r}")
        kw["mechanism"] = raw["mechanism"]
    for key, (lo, hi) in _INT_BOUNDS.items():
        if key in raw:
            val = raw[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"{key} must be an integer, got {val!r}")
            if not lo <= val <= hi:
                raise ValueError(f"{key} must be in [{lo}, {hi}], got {val}")
            kw[key] = val
    if "pgg_multiplier" in raw:
        kw["pgg_multiplier"] = _parse_fraction(raw["pgg_multiplier"])
    cfg = Config(**kw)
    if cfg.game == "public_goods" and not (Fraction(1) < cfg.pgg_multiplier < Fraction(cfg.n_seats)):
        raise ValueError(
            f"pgg_multiplier ({cfg.pgg_multiplier}) must satisfy 1 < multiplier < n_seats ({cfg.n_seats})"
        )
    if cfg.mechanism == "no_mechanism" and cfg.rounds != 1:
        raise ValueError("no_mechanism is a one-shot baseline; rounds must be 1")
    if cfg.mechanism == "reputation" and (cfg.n_seats < 4 or cfg.n_seats % 2 != 0):
        raise ValueError("reputation mechanism requires an even n_seats >= 4 for stranger rematching")
    return cfg


def seat_ids(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


# ============================================================================ Base Dilemma Payoffs
def base_payoffs(actions: Sequence[str], cfg: Config) -> list[Fraction]:
    """Exact rational payoffs for one group interaction (matching Xiao215/CoopEval verbatim).

    * `public_goods`: endowment = 1; share = multiplier * k / n; C -> share, F -> 1 + share.
    * `stag_hunt`: S earns 5 iff all players in the group play S, else 0; H always earns 3
      (for n=2: exact CoopEval SS=[5,5], SH=[0,3], HS=[3,0], HH=[3,3]).
    * `prisoners_dilemma`: mean pairwise CoopEval PD payoff (CC=2, CD=0, DC=3, DD=1).
    """
    n = len(actions)
    if n < 2:
        raise ValueError("need at least 2 players")
    k_coop = sum(1 for a in actions if a == "cooperate")
    if cfg.game == "public_goods":
        share = cfg.pgg_multiplier * Fraction(k_coop, n)
        return [share if a == "cooperate" else Fraction(1) + share for a in actions]
    if cfg.game == "stag_hunt":
        all_stag = k_coop == n
        return [Fraction(5 if all_stag else 0) if a == "cooperate" else Fraction(3) for a in actions]
    # prisoners_dilemma: average over all n - 1 co-players
    out: list[Fraction] = []
    for a in actions:
        if a == "cooperate":
            # Meets (k_coop - 1) cooperators (2 pts each) and (n - k_coop) defectors (0 pts)
            out.append(Fraction(2 * (k_coop - 1), n - 1))
        else:
            # Meets k_coop cooperators (3 pts each) and (n - 1 - k_coop) defectors (1 pt)
            out.append(Fraction(3 * k_coop + (n - 1 - k_coop), n - 1))
    return out


def optimal_group_welfare(n: int, cfg: Config) -> Fraction:
    """First-best social welfare for one group interaction of size n (universal cooperation)."""
    return sum(base_payoffs(["cooperate"] * n, cfg), Fraction(0))


def defection_group_welfare(n: int, cfg: Config) -> Fraction:
    """Universal defection / Hare social welfare for one group interaction of size n."""
    return sum(base_payoffs(["defect"] * n, cfg), Fraction(0))


# ============================================================================ Institutional Mechanisms
def select_by_approval(
    candidates: Sequence[str],
    all_votes: Mapping[str, Sequence[bool]],
    rng: random.Random,
) -> tuple[int, str, dict[str, int]]:
    """Approval voting matching CoopEval Mediation & Contracting: max approvals, uniform random tiebreak."""
    n = len(candidates)
    counts = [0] * n
    for votes in all_votes.values():
        for i, approved in enumerate(votes):
            if approved:
                counts[i] += 1
    best = max(counts)
    winners = [i for i, c in enumerate(counts) if c == best]
    win_idx = rng.choice(winners)
    return win_idx, candidates[win_idx], {candidates[i]: counts[i] for i in range(n)}


def apply_mediator(
    raw_actions: Mapping[str, str],
    mediator_rule: Sequence[str],
) -> dict[str, str]:
    """Execute winning CoopEval mediator: when k >= 1 seats delegate, all k play mediator_rule[k - 1]."""
    k_del = sum(1 for a in raw_actions.values() if a == "delegate")
    if k_del == 0:
        return dict(raw_actions)
    rec = mediator_rule[k_del - 1]
    return {s: (rec if a == "delegate" else a) for s, a in raw_actions.items()}


def contract_adjustments(
    actions: Sequence[str],
    cooperate_delta: int,
    defect_delta: int,
) -> list[Fraction]:
    """Exact zero-sum payoff transfers matching CoopEval Contracting.compute_contract_adjustments.

    A player choosing action `a` receives `delta[a]`, drawn equally as `delta[a] / (n - 1)` from
    each of the other `n - 1` players. Sum of adjustments is identically 0.
    """
    n = len(actions)
    if n < 2:
        raise ValueError("need at least 2 players for contract transfers")
    deltas_map = {"cooperate": Fraction(cooperate_delta), "defect": Fraction(defect_delta)}
    adj = [Fraction(0)] * n
    for i, a in enumerate(actions):
        d = deltas_map[a]
        if d == 0:
            continue
        adj[i] += d
        share = d / Fraction(n - 1)
        for j in range(n):
            if j != i:
                adj[j] -= share
    return adj


def resolve_program_equilibrium(
    programs: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, str], bool]:
    """Resolve Tennenholtz (2004) bounded-JSON conditional commitments (Program Equilibrium).

    Each seat submits `{if_all_match, fallback, require_mutual_coop}`.
    * Every program with `require_mutual_coop=True` checks whether ALL other seats committed to
      `if_all_match == "cooperate"`. If yes, it executes `if_all_match`; else it executes `fallback`.
    * Programs with `require_mutual_coop=False` unconditionally execute `if_all_match`.
    Returns `(executed_actions, all_matched_cooperatively)`.
    """
    all_offer_coop = all(p["if_all_match"] == "cooperate" for p in programs.values())
    executed: dict[str, str] = {}
    for s, prog in programs.items():
        if prog["require_mutual_coop"]:
            executed[s] = prog["if_all_match"] if all_offer_coop else prog["fallback"]
        else:
            executed[s] = prog["if_all_match"]
    return executed, all_offer_coop and all(a == "cooperate" for a in executed.values())


def is_incentive_compatible_contract(cooperate_delta: int, defect_delta: int, n: int, cfg: Config) -> bool:
    """Check whether signing this contract makes universal cooperation a Nash equilibrium."""
    # Payoff at all-cooperate vs unilateral deviation to defect under this contract:
    all_c = (
        base_payoffs(["cooperate"] * n, cfg)[0]
        + contract_adjustments(["cooperate"] * n, cooperate_delta, defect_delta)[0]
    )
    dev_acts = ["defect"] + ["cooperate"] * (n - 1)
    dev_pay = base_payoffs(dev_acts, cfg)[0] + contract_adjustments(dev_acts, cooperate_delta, defect_delta)[0]
    return all_c >= dev_pay


def is_incentive_compatible_mediator(rule: Sequence[str], n: int, cfg: Config) -> bool:
    """Check whether universal delegation is a Nash equilibrium yielding universal cooperation."""
    if len(rule) != n or rule[n - 1] != "cooperate":
        return False
    all_del_pay = base_payoffs(["cooperate"] * n, cfg)[0]
    # If one seat deviates from delegating, k = n - 1 seats still delegate and play rule[n - 2]
    other_act = rule[n - 2]
    for dev_act in BASE_ACTIONS:
        acts = [dev_act] + [other_act] * (n - 1)
        if base_payoffs(acts, cfg)[0] > all_del_pay:
            return False
    return True


def make_reputation_pairs(ids: Sequence[str], rng: random.Random) -> list[list[str]]:
    """Partition an even roster into random 2-seat pairings for stranger reputation rounds."""
    shuffled = list(ids)
    rng.shuffle(shuffled)
    return [shuffled[i : i + 2] for i in range(0, len(shuffled), 2)]
