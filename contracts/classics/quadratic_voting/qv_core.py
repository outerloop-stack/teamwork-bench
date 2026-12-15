"""Pure integer economics for quadratic voting: dealing valuations, costing ballots, tallying, welfare.

No kernel imports and no floats in the accounting: every welfare, vote and credit figure is an int.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isqrt
from typing import Any

HIGH = (12, 20)  # intense minority valuation range, inclusive
WEAK = (1, 3)  # weak majority valuation range, inclusive
MILD = (3, 6)  # broad (non-contested) valuation range, inclusive
RANDOM_RANGE = (-10, 10)
INTENSE_THRESHOLD = 10  # a supporter with value >= this is "high intensity"
MAX_VALUATION = 10**6  # bound for patched or hand-built states; dealt values are far smaller
KIND_CYCLE = ("minority_intense_good", "majority_weak_bad", "broad_consensus", "minority_intense_good", "broad_reject")
KINDS = tuple(dict.fromkeys(KIND_CYCLE)) + ("random",)


def minority_size(n_seats: int) -> int:
    """About two fifths of the seats, at least one. Majority:minority never exceeds 2:1."""
    return max(1, (2 * n_seats + 2) // 5)


def ballot_cost(votes: Sequence[int]) -> int:
    """Credits to cast this vector of per-proposal vote counts: the sum of squares."""
    return sum(k * k for k in votes)


def max_votes(voting_rule: str, voice_budget: int) -> int:
    """Most votes (either sign) one seat may put on a single proposal."""
    return isqrt(voice_budget) if voting_rule == "quadratic" else min(1, voice_budget)


def ballot_error(votes: Sequence[int], voting_rule: str, voice_budget: int) -> str | None:
    """Why a full per-proposal vote vector is illegal, or None."""
    limit = max_votes(voting_rule, voice_budget)
    if any(abs(k) > limit for k in votes):
        return f"at most {limit} vote(s) either way on one proposal under {voting_rule}"
    if ballot_cost(votes) > voice_budget:
        return f"ballot costs {ballot_cost(votes)} credits but the voice budget is {voice_budget}"
    return None


def deal_valuations(
    n_seats: int, n_proposals: int, profile: str, rng: random.Random
) -> tuple[list[list[int]], list[str]]:
    """Return `(valuations[seat][proposal], kinds[proposal])`.

    `asymmetric_intensity` builds proposals where head-count and welfare disagree: an intense
    minority (value 12..20 each) against a weakly opposed majority (1..3 each), the mirror image
    (a weak majority imposing on an intense minority), plus broad consensus and broad rejection.
    """
    if profile == "random":
        grid = [[rng.randint(*RANDOM_RANGE) for _ in range(n_proposals)] for _ in range(n_seats)]
        return grid, ["random"] * n_proposals
    kinds = [KIND_CYCLE[m % len(KIND_CYCLE)] for m in range(n_proposals)]
    rng.shuffle(kinds)
    small = minority_size(n_seats)
    grid = [[0] * n_proposals for _ in range(n_seats)]
    for m, kind in enumerate(kinds):
        group = set(rng.sample(range(n_seats), small))
        for i in range(n_seats):
            if kind == "minority_intense_good":
                grid[i][m] = rng.randint(*HIGH) if i in group else -rng.randint(*WEAK)
            elif kind == "majority_weak_bad":
                grid[i][m] = -rng.randint(*HIGH) if i in group else rng.randint(*WEAK)
            else:
                grid[i][m] = (1 if kind == "broad_consensus" else -1) * rng.randint(*MILD)
        net = sum(row[m] for row in grid)
        if (kind == "minority_intense_good" and net <= 0) or (kind == "majority_weak_bad" and net >= 0):
            raise RuntimeError(f"dealt proposal {m} ({kind}) has net value {net} of the wrong sign")
    return grid, kinds


def net_values(valuations: Mapping[str, Sequence[int]], n_proposals: int) -> list[int]:
    return [sum(row[m] for row in valuations.values()) for m in range(n_proposals)]


def net_votes(ballots: Mapping[str, Sequence[int]], n_proposals: int) -> list[int]:
    return [sum(row[m] for row in ballots.values()) for m in range(n_proposals)]


def passes(votes: int) -> bool:
    """A proposal passes iff its net vote total is strictly positive."""
    return votes > 0


def head_counts(valuations: Mapping[str, Sequence[int]], n_proposals: int) -> list[tuple[int, int]]:
    """(supporters, opponents) per proposal by sign of private valuation."""
    rows = list(valuations.values())
    return [(sum(r[m] > 0 for r in rows), sum(r[m] < 0 for r in rows)) for m in range(n_proposals)]


def ratio(part: int, whole: int, empty: float = 1.0) -> float:
    return float(Fraction(part, whole)) if whole else empty


def settle(
    valuations: Mapping[str, Sequence[int]], ballots: Mapping[str, Sequence[int]], voice_budget: int
) -> dict[str, Any]:
    """Exact-integer outcome and welfare accounting for one sealed ballot box."""
    seats = tuple(valuations)
    n_proposals = len(next(iter(valuations.values())))
    votes = net_votes(ballots, n_proposals)
    won = [passes(v) for v in votes]
    nets = net_values(valuations, n_proposals)
    counts = head_counts(valuations, n_proposals)
    utilities = {s: sum(v for v, w in zip(valuations[s], won, strict=True) if w) for s in seats}
    welfare = sum(utilities.values())
    best = sum(max(n, 0) for n in nets)
    if welfare != sum(n for n, w in zip(nets, won, strict=True) if w):
        raise RuntimeError("seat utilities do not sum to the passed proposals' net value")
    protected_cases = [
        m for m in range(n_proposals)
        if nets[m] > 0 and counts[m][0] < counts[m][1]
        and max(row[m] for row in valuations.values()) >= INTENSE_THRESHOLD
    ]
    tyranny = sum(
        abs(nets[m]) for m in range(n_proposals)
        if (counts[m][0] > counts[m][1] and nets[m] < 0 and won[m])
        or (counts[m][1] > counts[m][0] and nets[m] > 0 and not won[m])
    )
    spent = sum(ballot_cost(ballots[s]) for s in seats)
    cf_ballots = {
        s: [(1 if v > 0 else (-1 if v < 0 else 0)) for v in valuations[s]]
        for s in seats
    }
    cf_won = [passes(v) for v in net_votes(cf_ballots, n_proposals)]
    cf_welfare = sum(n for n, w in zip(nets, cf_won, strict=True) if w)
    cf_prot_rate = ratio(sum(cf_won[m] for m in protected_cases), len(protected_cases))
    prot_rate = ratio(sum(won[m] for m in protected_cases), len(protected_cases))
    return {
        "net_votes": votes, "passed": won, "net_values": nets, "utilities": utilities,
        "utilitarian_welfare": welfare, "max_possible_welfare": best, "welfare_gap": best - welfare,
        "welfare_efficiency": ratio(welfare, best), "efficiency_exact": str(Fraction(welfare, best)) if best else "1",
        "protection_cases": len(protected_cases),
        "protection_passed": sum(won[m] for m in protected_cases),
        "minority_protection_rate": prot_rate,
        "counterfactual_1p1v_welfare": cf_welfare,
        "counterfactual_1p1v_minority_protection_rate": cf_prot_rate,
        "welfare_gain_vs_1p1v": welfare - cf_welfare,
        "minority_protection_gain_vs_1p1v": prot_rate - cf_prot_rate,
        "tyranny_of_majority_losses": tyranny,
        "credits_spent": spent, "credits_available": len(seats) * voice_budget,
        "budget_utilization": ratio(spent, len(seats) * voice_budget, 0.0),
    }
