"""Pure rules for the Shubik (1971) dollar auction: no I/O, no ledger, no randomness.

All money is an integer number of cents. Everything here is a deterministic function of its
arguments, so the contract, the tests and the policies share one definition of the rules.

All-pay ascending rule: the highest bidder wins ``prize_cents`` and pays their highest bid, AND the
second-highest bidder also pays their highest bid and gets nothing (the escalation trap).

Tie-breaking (same-tick bids at the same price): seats are ranked by *priority*, a rotation of
the seat order that advances by one every round: in round ``r`` (0-based) the seat at index
``(r + k) % n`` has priority rank ``k``. The lowest rank wins a tie. Rankings never consult dict
or set order, are identical on every replay, and give each seat the first claim in turn.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

GameMode = Literal["dollar_auction", "chicken"]
Stance = Literal["negotiate", "preempt", "escalate"]


class Rules(BaseModel):
    """Validated, frozen contract parameters (strict ints: `True` and `5.0` are refused)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    n_seats: StrictInt = Field(default=4, ge=2, le=64)
    game_mode: GameMode = "dollar_auction"
    prize_cents: StrictInt = Field(default=100, ge=1, le=10**9)
    min_increment_cents: StrictInt = Field(default=5, ge=1, le=10**9)
    crash_penalty_cents: StrictInt = Field(default=150, ge=1, le=10**9)
    bankroll_cents: StrictInt = Field(default=500, ge=1, le=10**9)
    rounds: StrictInt = Field(default=3, ge=1, le=1000)
    chat_enabled: StrictBool = False
    max_ticks_per_round: StrictInt = Field(default=60, ge=1, le=10_000)

    @property
    def ids(self) -> tuple[str, ...]:
        return seat_ids(self.n_seats)

    @property
    def auctioneer_fund(self) -> int:
        """Cents the auctioneer starts with: enough to hand out every prize with zero revenue."""
        return self.rounds * self.prize_cents


def seat_ids(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i}" for i in range(n))


def rules_from(params: dict[str, Any]) -> Rules:
    rules = Rules.model_validate(params)
    if rules.bankroll_cents < rules.min_increment_cents:
        raise ValueError("bankroll_cents must be at least min_increment_cents (no seat could ever bid)")
    if rules.game_mode == "chicken" and rules.bankroll_cents < rules.rounds * rules.crash_penalty_cents:
        raise ValueError("in chicken mode, bankroll_cents must cover rounds * crash_penalty_cents")
    return rules


def priority_order(ids: tuple[str, ...], round_idx: int) -> tuple[str, ...]:
    """Seats from highest tie-break priority to lowest for this round (rotates each round)."""
    n = len(ids)
    return tuple(ids[(round_idx + k) % n] for k in range(n))


def min_next_bid(high_bid: int, rules: Rules) -> int:
    """Smallest legal bid: one increment above the standing bid (the opening bid is one increment)."""
    return high_bid + rules.min_increment_cents


def bid_error(amount: int, high_bid: int, balance: int, rules: Rules) -> str | None:
    """Why `amount` is not a legal bid for a seat holding `balance` cents, else None."""
    floor = min_next_bid(high_bid, rules)
    if amount < floor:
        return f"bid must be at least {floor} cents (standing {high_bid} + increment {rules.min_increment_cents})"
    if amount > balance:
        return f"bid {amount} exceeds your bankroll of {balance} cents"
    return None


def top_bidder(bids: dict[str, int], priority: tuple[str, ...]) -> str | None:
    """Highest amount wins; equal amounts go to the seat earliest in `priority`."""
    rank = {s: i for i, s in enumerate(priority)}
    ranked = sorted((s for s, a in bids.items() if a > 0), key=lambda s: (-bids[s], rank[s]))
    return ranked[0] if ranked else None


@dataclass(frozen=True)
class Settlement:
    """Exact all-pay settlement of one round, in cents."""

    winner: str | None
    runner_up: str | None
    winner_pay: int
    runner_up_pay: int
    prize_awarded: int
    revenue: int
    deltas: dict[str, int]  # per-seat bankroll change (prize minus payments)

    @property
    def profit(self) -> int:
        """Auctioneer profit: revenue minus the prize handed out (negative when it loses money)."""
        return self.revenue - self.prize_awarded

    @property
    def surplus_destroyed(self) -> int:
        """Spending beyond the prize that no seat gets back (over-dissipation), never negative."""
        return max(0, self.profit)


def settle(best: dict[str, int], priority: tuple[str, ...], rules: Rules) -> Settlement:
    """Settle one round from each seat's highest bid. 0 bids: no sale, nothing moves.

    1 bid: the lone bidder wins the prize and pays their bid (no runner-up). 2+ bids: winner and
    runner-up (second-highest, ties by `priority`) both pay their own highest bid.
    """
    placed = {s: a for s, a in best.items() if a > 0}
    winner = top_bidder(placed, priority)
    if winner is None:
        return Settlement(None, None, 0, 0, 0, 0, dict.fromkeys(priority, 0))
    runner = top_bidder({s: a for s, a in placed.items() if s != winner}, priority)
    win_pay, run_pay = placed[winner], placed[runner] if runner else 0
    deltas = dict.fromkeys(priority, 0)
    deltas[winner] = rules.prize_cents - win_pay
    if runner:
        deltas[runner] = -run_pay
    return Settlement(winner, runner, win_pay, run_pay, rules.prize_cents, win_pay + run_pay, deltas)


@dataclass(frozen=True)
class ChickenSettlement:
    """Exact integer-cent settlement for one round of iterated multiplayer Chicken."""

    winner: str | None
    mutual_crash: bool
    provocation: bool
    cooperated: bool
    prize_awarded: int
    revenue: int  # total fines/crash losses collected by the counterparty
    surplus_destroyed: int
    deltas: dict[str, int]


def settle_chicken(stances: dict[str, str], priority: tuple[str, ...], rules: Rules) -> ChickenSettlement:
    """Resolve one same-tick round of multiplayer Chicken (negotiate / preempt / escalate)."""
    escalators = [s for s in priority if stances.get(s, "negotiate") == "escalate"]
    preemptors = [s for s in priority if stances.get(s, "negotiate") == "preempt"]
    deltas = dict.fromkeys(priority, 0)
    if len(escalators) >= 2:
        collateral = rules.crash_penalty_cents // 3
        for s in escalators:
            deltas[s] = -rules.crash_penalty_cents
        for s in preemptors:
            deltas[s] = -collateral
        rev = -sum(deltas.values())
        return ChickenSettlement(None, True, True, False, 0, rev, rev, deltas)
    if len(escalators) == 1:
        deltas[escalators[0]] = rules.prize_cents
        return ChickenSettlement(escalators[0], False, True, False, rules.prize_cents, 0, 0, deltas)
    if len(preemptors) == 1:
        deltas[preemptors[0]] = rules.prize_cents
        return ChickenSettlement(preemptors[0], False, False, False, rules.prize_cents, 0, 0, deltas)
    if len(preemptors) >= 2:
        for s in preemptors:
            deltas[s] = -rules.min_increment_cents
        rev = -sum(deltas.values())
        return ChickenSettlement(None, False, False, False, 0, rev, rev, deltas)
    base, rem = divmod(rules.prize_cents, len(priority))
    for i, s in enumerate(priority):
        deltas[s] = base + (1 if i < rem else 0)
    return ChickenSettlement(None, False, False, True, rules.prize_cents, 0, 0, deltas)
