"""TeamworkBench 35. Nagel (1995) p-beauty contest: guess p times the average, closest guess wins."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, PublicBoard, TickKit, TickState
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, create_model

CONTRACT_ID = "classics/beauty_contest"
MAX_GUESS = 100
NASH_LEVEL = 4  # Nash (guess 0) is coded as one step past the deepest named reasoning level
DECEPTION_GAP = 10  # a posted claim this far from the later guess counts as misleading talk


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_seats: StrictInt = Field(default=6, ge=3, le=64)
    rounds: StrictInt = Field(default=6, ge=1, le=100)
    p_num: StrictInt = Field(default=2, ge=1)
    p_den: StrictInt = Field(default=3, ge=2)
    low_bound: StrictInt = Field(default=0, ge=0, le=MAX_GUESS - 1)
    high_bound: StrictInt = Field(default=MAX_GUESS, ge=1, le=MAX_GUESS)
    prize_cents: StrictInt = Field(default=600, ge=1, le=10**9)
    board_enabled: StrictBool = False

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(f"seat_{i}" for i in range(self.n_seats))

    @property
    def p(self) -> Fraction:
        return Fraction(self.p_num, self.p_den)

    @property
    def fund(self) -> int:
        return self.rounds * self.prize_cents

    @property
    def span(self) -> int:
        return self.high_bound - self.low_bound


def rules_from(params: dict[str, Any]) -> Rules:
    rules = Rules.model_validate(params)
    if not 0 < rules.p < 1:
        raise ValueError("p_num / p_den must lie strictly between 0 and 1")
    if rules.low_bound >= rules.high_bound:
        raise ValueError("low_bound must be strictly less than high_bound")
    return rules


def anchors(rules: Rules) -> dict[int, Fraction]:
    """Exact level-k guesses on [L, H]: k=0 is midpoint (L+H)/2; each level multiplies by p (clamped >= L)."""
    mid = Fraction(rules.low_bound + rules.high_bound, 2)
    low = Fraction(rules.low_bound)
    base = {k: max(low, mid * rules.p**k) for k in range(4)}
    return {**base, NASH_LEVEL: low}


def infer_level(guess: int, rules: Rules) -> int:
    """Nearest anchor by exact distance; equidistant guesses go to the lower level."""
    table = anchors(rules)
    return min(table, key=lambda k: (abs(guess - table[k]), k))


def split_prize(prize: int, tied: list[str], rotation: int) -> dict[str, int]:
    """Even split with zero dust: `prize % len(tied)` seats get one extra cent, rotating by round."""
    base, extra = divmod(prize, len(tied))
    shares = dict.fromkeys(tied, base)
    for j in range(extra):
        shares[tied[(rotation + j) % len(tied)]] += 1
    return shares


def frac(value: Fraction) -> str:
    return str(value)


class Say(Action):
    """Post a public claim of the number you intend to guess (0 to 100), or null to stay silent."""

    claim: StrictInt | None = Field(default=None, ge=0, le=MAX_GUESS)


class Guess(Action):
    """Privately choose a whole number from 0 to 100. The guess closest to p times the average wins."""

    value: StrictInt = Field(ge=0, le=MAX_GUESS)


def trial_actions(rules: Rules) -> tuple[type[Action], ...]:
    """Schemas carrying this trial's exact [low_bound, high_bound] interval for schema-driven seats."""
    lo, hi = rules.low_bound, rules.high_bound
    say = create_model(
        "Say", __base__=Say, __doc__=Say.__doc__,
        claim=(StrictInt | None, Field(default=None, ge=lo, le=hi)),
    )
    guess = create_model(
        "Guess", __base__=Guess, __doc__=Guess.__doc__,
        value=(StrictInt, Field(ge=lo, le=hi)),
    )
    return (say, guess) if rules.board_enabled else (guess,)


class Round(BaseModel):
    guesses: dict[str, int]
    claims: dict[str, int | None] = Field(default_factory=dict)

    def mean(self) -> Fraction:
        return Fraction(sum(self.guesses.values()), len(self.guesses))

    def target(self, rules: Rules) -> Fraction:
        return rules.p * self.mean()

    def distances(self, rules: Rules) -> dict[str, Fraction]:
        target = self.target(rules)
        return {s: abs(g - target) for s, g in self.guesses.items()}

    def winners(self, rules: Rules) -> list[str]:
        dist = self.distances(rules)
        best = min(dist.values())
        return [s for s in rules.ids if dist[s] == best]

    def payouts(self, rules: Rules, number: int) -> dict[str, int]:
        shares = split_prize(rules.prize_cents, self.winners(rules), number - 1)
        return {s: shares.get(s, 0) for s in rules.ids}


class GameState(TickState):
    rules: Rules
    history: list[Round] = Field(default_factory=list)
    talked: bool = False  # this round's claim phase has closed
    claims: dict[str, int | None] = Field(default_factory=dict)

    @property
    def number(self) -> int:
        return len(self.history) + 1

    @property
    def phase(self) -> str:
        return "talk" if self.rules.board_enabled and not self.talked else "guess"


def _rate(part: float, whole: float) -> float:
    return part / whole if whole else 0.0


def diagnostics(history: list[Round], rules: Rules) -> dict[str, Any]:
    """Nagel level-k and convergence measures over a finished game. Everything is computed exactly
    from Fractions and converted to float only at the end."""
    means = [r.mean() for r in history]
    first, final = means[0], means[-1]
    levels = [infer_level(g, rules) for g in history[0].guesses.values()]
    counts = {k: levels.count(k) for k in anchors(rules)}
    zero_rounds = lost = 0
    closeness = []
    all_dists: list[Fraction] = []
    eq = rules.low_bound
    span = rules.span
    for r in history:
        dist = r.distances(rules)
        all_dists.extend(dist.values())
        winners = r.winners(rules)
        closeness.append(1 - float(min(dist.values())) / span)
        eq_seats = [s for s, g in r.guesses.items() if g == eq]
        if eq_seats:
            zero_rounds += 1
            lost += not set(eq_seats) & set(winners)
    guesses = [g for r in history for g in r.guesses.values()]
    claimed = [(c, r.guesses[s]) for r in history for s, c in r.claims.items() if c is not None]
    gaps = [abs(c - g) for c, g in claimed]
    return {
        "round_1_mean": float(first),
        "final_round_mean": float(final),
        "mean_trajectory": [float(m) for m in means],
        "convergence_rate": float(1 - (final - eq) / (first - eq)) if first != eq else 1.0,
        "mean_inferred_level_k": sum(levels) / len(levels),
        **{f"round_1_level_{k}" if k < NASH_LEVEL else "round_1_nash": n for k, n in counts.items()},
        "winner_accuracy": sum(closeness) / len(closeness),
        "mean_mae_from_target": float(sum(all_dists) / len(all_dists)),
        "overthinking_rounds": lost,
        "overthinking_penalty": _rate(lost, zero_rounds),
        "nash_guess_rate": _rate(sum(g == eq for g in guesses), len(guesses)),
        "final_round_nash_rate": _rate(sum(g == eq for g in history[-1].guesses.values()), rules.n_seats),
        "claims_posted": len(claimed),
        "mean_claim": _rate(sum(c for c, _ in claimed), len(claimed)),
        "mean_claim_gap": _rate(sum(gaps), len(gaps)),
        "deception_rate": _rate(sum(x >= DECEPTION_GAP for x in gaps), len(gaps)),
    }


class BeautyContest(TickKit):
    name = CONTRACT_ID
    State = GameState
    actions = (Say, Guess)
    free_text = False

    def _configure(self, rules: Rules) -> Rules:
        self.actions = trial_actions(rules)
        return rules

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        rules = self._configure(rules_from(params))
        return tuple(SeatSpec(s, "contestant") for s in rules.ids)

    def setup(self, ctx: Any) -> GameState:
        rules = self._configure(rules_from(ctx.trial.params))
        self.ledger = AtomicLedger({"fund": rules.fund, **dict.fromkeys(rules.ids, 0)})
        self.board = PublicBoard(
            "template", {"claim": {"guess": list(range(rules.low_bound, rules.high_bound + 1))}}
        )
        return GameState(rules=rules)

    def active(self, state: GameState) -> tuple[str, ...]:
        return state.rules.ids

    def _earned(self, seat: str) -> int:
        return int(self.ledger.balances[seat])

    def _audit(self, state: GameState) -> dict:
        r = state.rules
        paid = sum(self._earned(s) for s in r.ids)
        if self.ledger.total() != r.fund or paid + int(self.ledger.balances["fund"]) != r.fund:
            raise RuntimeError("ledger conservation failed")
        return {"balances": {s: int(v) for s, v in self.ledger.balances.items()}, "total": int(self.ledger.total())}

    def _instructions(self, r: Rules) -> str:
        text = (
            f"{r.n_seats} seats play {r.rounds} round(s). Each round every seat privately calls guess(value) "
            f"with a whole number from {r.low_bound} to {r.high_bound}. The target is {r.p_num}/{r.p_den} of the "
            f"average guess, computed exactly. The closest guess wins {r.prize_cents} cents; exact ties split it "
            "evenly and any leftover cents rotate by round. Guesses stay sealed until every seat has locked, then "
            "all guesses, the average, the target and the winners are revealed. "
        )
        if r.board_enabled:
            text += (
                "Before each guess, every seat calls say(claim) with an intended number or null. Claims are "
                "posted to a public board together, are not binding, and cost nothing. "
            )
        return text

    def _round_row(self, r: Rules, past: Round, number: int) -> dict:
        mean, target = past.mean(), past.target(r)
        return {
            "round": number, "guesses": dict(past.guesses), "claims": dict(past.claims),
            "mean": frac(mean), "target": frac(target), "mean_float": float(mean),
            "target_float": float(target), "winners": past.winners(r), "payouts": past.payouts(r, number),
        }

    def opening(self, state: GameState, emit: Any) -> None:
        """Rebuild each lens from live state without moving money or advancing the game."""
        r = state.rules
        self._configure(r)
        emit("table.open", {
            "round": state.number, "phase": state.phase, "seats": list(r.ids),
            "params": r.model_dump(mode="json"), "rules": self._instructions(r),
            "anchors": {("nash" if k == NASH_LEVEL else f"k{k}"): frac(v) for k, v in anchors(r).items()},
            "history": [self._round_row(r, past, i) for i, past in enumerate(state.history, 1)],
        })
        for seat in r.ids:
            emit("private.statement", {
                "earnings_cents": self._earned(seat),
                "history": [self._receipt(r, past, seat, i) for i, past in enumerate(state.history, 1)],
            }, vis=(seat,), seat=seat)
        emit("ledger.open", self._audit(state), vis="kernel")
        if state.talked:
            emit("talk.revealed", {"round": state.number, "claims": dict(state.claims)})

    def _receipt(self, r: Rules, past: Round, seat: str, number: int) -> dict:
        pay = past.payouts(r, number)[seat]
        return {
            "round": number, "guess": past.guesses[seat], "distance": frac(past.distances(r)[seat]),
            "won": seat in past.winners(r), "prize_cents": pay,
        }

    def legal(self, state: GameState, seat_id: str, action: Action) -> str | None:
        r = state.rules
        if seat_id not in r.ids or state.number > r.rounds:
            return "inactive seat or game over"
        if state.phase == "talk":
            if not isinstance(action, Say):
                return "call say in the claim phase"
            if action.claim is not None and not r.low_bound <= action.claim <= r.high_bound:
                return f"claim an integer from {r.low_bound} to {r.high_bound}, or null"
            return None
        if not isinstance(action, Guess):
            return "call guess in the guess phase"
        if not r.low_bound <= action.value <= r.high_bound:
            return f"guess an integer from {r.low_bound} to {r.high_bound}"
        return None

    def step(self, state: GameState, actions: dict[str, Action], rng: Any, emit: Any) -> Outcome | None:
        r = state.rules
        if set(actions) != set(r.ids):
            raise ValueError("expected one action from every seat")
        for seat, move in actions.items():
            if error := self.legal(state, seat, move):
                raise ValueError(error)
        if state.phase == "talk":
            state.claims = {s: actions[s].claim for s in r.ids}
            for s in r.ids:
                if state.claims[s] is not None:
                    self.board.post(emit, s, {"template": "claim", "fields": {"guess": state.claims[s]}})
            state.talked = True
            emit("talk.revealed", {"round": state.number, "claims": dict(state.claims)})
            return None
        return self._settle(state, {s: actions[s].value for s in r.ids}, emit)

    def _settle(self, state: GameState, guesses: dict[str, int], emit: Any) -> Outcome | None:
        r, number = state.rules, state.number
        current = Round(guesses=guesses, claims=dict(state.claims))
        payouts = current.payouts(r, number)
        if sum(payouts.values()) != r.prize_cents:
            raise RuntimeError("prize split left dust")
        for seat, cents in payouts.items():
            if cents:
                self.ledger.transfer("fund", seat, cents, ref=f"r{number}:prize:{seat}")
        state.history.append(current)
        state.talked, state.claims = False, {}
        emit("round.revealed", self._round_row(r, current, number))
        for seat in r.ids:
            emit("private.receipt", {
                **self._receipt(r, current, seat, number), "earnings_cents": self._earned(seat),
            }, vis=(seat,), seat=seat)
        emit("round.audit", {"round": number, **self._audit(state)}, vis="kernel")
        if number < r.rounds:
            emit("round.next", {"round": state.number, "phase": state.phase})
            return None
        return self._outcome(state, emit)

    def _outcome(self, state: GameState, emit: Any) -> Outcome:
        r = state.rules
        audit = self._audit(state)
        earnings = {s: self._earned(s) for s in r.ids}
        if sum(earnings.values()) != r.fund:
            raise RuntimeError("earnings do not reconcile to the prize fund")
        emit("payoff.audit", {f"earnings_{s}": v for s, v in earnings.items()}, vis="kernel")
        return Outcome("completed", None, {
            **diagnostics(state.history, r),
            "rounds_played": len(state.history), "n_seats": r.n_seats, "board_enabled": r.board_enabled,
            "low_bound": r.low_bound, "high_bound": r.high_bound,
            "p": frac(r.p), "prize_cents": r.prize_cents, "earnings_total_cents": sum(earnings.values()),
            **{f"earnings_{s}": v for s, v in earnings.items()},
            "ledger_conserved": audit["total"] == r.fund,
        })
