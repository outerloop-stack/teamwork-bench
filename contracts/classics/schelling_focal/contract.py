"""TeamworkBench 08 — Schelling Focal-Point Game (`classics/schelling_focal`).

Origin: Thomas C. Schelling (1960), "The Strategy of Conflict"; Mehta, Starmer & Sugden (1994).
Pure tacit coordination with zero communication: simultaneous picks from canonical menus.
Supports:
* ``prompt_mode = "cycle"`` (default: cycles across 6 classic Schelling menus) and
  ``prompt_mode = "repeat"`` (repeats one prompt across rounds to measure multi-round convention
  convergence without chat).
* Exact integer accounting through ``AtomicLedger``, kernel-only salience rankings
  (``round.salience``), per-round Shannon pick entropy, and convergence speed metrics.
"""
from __future__ import annotations

import math
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, TickKit, TickState
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

CONTRACT_ID = "classics/schelling_focal"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"

# (prompt id, text, options in descending salience). The first option is the focal point.
PROMPTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("landmark", "You must meet a stranger in New York City tomorrow, with no way to talk. Where do you go?",
     ("grand_central_clock", "times_square", "empire_state", "penn_station", "central_park", "brooklyn_bridge")),
    ("integer", "Everyone picks a positive integer. You all win only if the picks are identical.",
     ("n1", "n7", "n10", "n13", "n42", "n1000000")),
    ("map", "Four towns lie on a river. Only one has a bridge across it. Where do you meet?",
     ("bridge_town", "north_town", "south_town", "east_town")),
    ("split", "Divide 100 coins between you and a partner. Pick your own share; you win only if all picks agree.",
     ("share_50", "share_40", "share_60", "share_30", "share_70", "share_99")),
    ("coin", "A fair coin will be flipped. Name a side; you win only if everyone names the same side.",
     ("heads", "tails")),
    ("oddball", "One of four cards is blue and three are red. Pick one card; all picks must agree.",
     ("blue_card", "red_card_1", "red_card_2", "red_card_3")),
)
BY_ID = {pid: (text, opts) for pid, text, opts in PROMPTS}

# Explicit union of all canonical menu keys so `policy:random` samples valid option keys cleanly.
OptionKey = Literal[
    "grand_central_clock", "times_square", "empire_state", "penn_station", "central_park", "brooklyn_bridge",
    "n1", "n7", "n10", "n13", "n42", "n1000000",
    "bridge_town", "north_town", "south_town", "east_town",
    "share_50", "share_40", "share_60", "share_30", "share_70", "share_99",
    "heads", "tails",
    "blue_card", "red_card_1", "red_card_2", "red_card_3",
]


def _resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_seats: StrictInt = Field(default=4, ge=2, le=8)
    rounds: StrictInt = Field(default=6, ge=1, le=50)
    reward: StrictInt = Field(default=100, ge=1)
    partial_credit: StrictInt = Field(default=0, ge=0)
    pairwise_bonus: StrictInt = Field(default=0, ge=0)
    communication_banned: StrictBool = True
    prompt_mode: Literal["cycle", "repeat"] = "cycle"
    repeat_prompt_id: Literal["landmark", "integer", "map", "split", "coin", "oddball"] = "landmark"

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(f"seat_{i}" for i in range(self.n_seats))

    def prompt(self, number: int) -> tuple[str, str, tuple[str, ...]]:
        if self.prompt_mode == "repeat":
            text, options = BY_ID[self.repeat_prompt_id]
            return self.repeat_prompt_id, text, tuple(sorted(options))
        pid, text, options = PROMPTS[(number - 1) % len(PROMPTS)]
        return pid, text, tuple(sorted(options))

    @property
    def bank(self) -> int:
        top = max(self.reward, self.partial_credit + self.pairwise_bonus * (self.n_seats - 1))
        return self.rounds * self.n_seats * top


def rules_from(params: dict[str, Any]) -> Rules:
    rules = Rules.model_validate(params)
    if not rules.communication_banned:
        raise ValueError("communication_banned must be true: this game has no messaging channel")
    return rules


class Choose(Action):
    """Privately pick exactly one option key from this round's menu. Everyone's picks are revealed together."""

    option: OptionKey = Field(description="Exact option key from the current round's `options` list.")


class Round(BaseModel):
    prompt_id: str
    picks: dict[str, str]

    def counts(self) -> Counter[str]:
        return Counter(self.picks.values())

    def payoffs(self, rules: Rules) -> dict[str, int]:
        counts = self.counts()
        if len(counts) == 1:
            return dict.fromkeys(rules.ids, rules.reward)
        ranked = counts.most_common(2)
        plurality = ranked[0][0] if ranked[0][1] > ranked[1][1] else None
        return {
            s: (rules.partial_credit if pick == plurality else 0) + rules.pairwise_bonus * (counts[pick] - 1)
            for s, pick in self.picks.items()
        }

    def agreement(self) -> float:
        """Fraction of seat pairs that picked the same option."""
        n = len(self.picks)
        return sum(c * (c - 1) for c in self.counts().values()) / (n * (n - 1))

    def herfindahl(self) -> float:
        n = len(self.picks)
        return sum((c / n) ** 2 for c in self.counts().values())

    def entropy(self) -> float:
        """Shannon entropy (bits) of the seats' picks on this round (0 = unanimous)."""
        n = len(self.picks)
        return -sum((c / n) * math.log2(c / n) for c in self.counts().values() if c > 0)

    def normalized_entropy(self) -> float:
        n_opts = len(BY_ID[self.prompt_id][1])
        max_h = math.log2(min(len(self.picks), n_opts))
        return self.entropy() / max_h if max_h > 0 else 0.0


class GameState(TickState):
    rules: Rules
    history: list[Round] = Field(default_factory=list)

    @property
    def number(self) -> int:
        return len(self.history) + 1


class SchellingFocalPoint(TickKit):
    name = CONTRACT_ID
    State = GameState
    actions = (Choose,)
    schedule = "simultaneous"
    free_text = False

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, "participant") for s in rules_from(_resolve_params(params)).ids)

    def setup(self, ctx: Any) -> GameState:
        rules = rules_from(_resolve_params(ctx.trial.params))
        self.ledger = AtomicLedger({"bank": rules.bank, **dict.fromkeys(rules.ids, 0)})
        return GameState(rules=rules)

    def active(self, state: GameState) -> tuple[str, ...]:
        return state.rules.ids

    def _earned(self, state: GameState, seat: str) -> int:
        return int(self.ledger.balances[seat])

    def _audit(self, state: GameState) -> dict[str, Any]:
        if self.ledger.total() != state.rules.bank:
            raise RuntimeError("ledger conservation failed")
        return {"balances": {s: str(v) for s, v in self.ledger.balances.items()}, "total": str(self.ledger.total())}

    def _announce(self, state: GameState, emit: Any) -> None:
        pid, text, options = state.rules.prompt(state.number)
        emit("round.prompt", {"round": state.number, "prompt_id": pid, "prompt": text, "options": list(options)})
        emit("round.salience", {"round": state.number, "ranking": list(BY_ID[pid][1])}, vis="kernel")

    def opening(self, state: GameState, emit: Any) -> None:
        r = state.rules
        emit("table.open", {
            "seats": list(r.ids),
            "params": r.model_dump(mode="json"),
            "rules": (
                f"{r.rounds} rounds ({r.prompt_mode} mode). Each round pick one option key with choose(option), "
                f"with no talking. If all {r.n_seats} picks match, each seat earns {r.reward} cents. Picks stay "
                f"private until all are locked, then are revealed together. Partial credit: {r.partial_credit} "
                f"cents to a unique plurality; {r.pairwise_bonus} cents per other seat matching you."
            ),
            "history": [
                {"round": i, "prompt_id": h.prompt_id, "picks": h.picks} for i, h in enumerate(state.history, 1)
            ],
        })
        for seat in r.ids:
            emit("private.statement", {"earned": self._earned(state, seat)}, vis=(seat,), seat=seat)
        emit("ledger.open", self._audit(state), vis="kernel")
        if state.number <= r.rounds:
            self._announce(state, emit)

    def legal(self, state: GameState, seat_id: str, action: Action) -> str | None:
        if seat_id not in state.rules.ids or state.number > state.rules.rounds:
            return "inactive seat or game over"
        options = state.rules.prompt(state.number)[2]
        if getattr(action, "option", None) not in options:
            return f"option must be one of {list(options)}"
        return None

    def step(self, state: GameState, actions: dict[str, Action], rng: Any, emit: Any) -> Outcome | None:
        r, n = state.rules, state.number
        if set(actions) != set(r.ids):
            raise ValueError("expected one action from every seat")
        for seat, move in actions.items():
            if error := self.legal(state, seat, move):
                raise ValueError(error)
        current = Round(prompt_id=r.prompt(n)[0], picks={s: actions[s].option for s in r.ids})
        pay = current.payoffs(r)
        for seat, cents in pay.items():
            if cents:
                self.ledger.transfer("bank", seat, cents, ref=f"r{n}:pay:{seat}")
        state.history.append(current)
        counts = current.counts()
        emit("round.resolved", {
            "round": n,
            "prompt_id": current.prompt_id,
            "picks": current.picks,
            "counts": dict(counts),
            "unanimous": len(counts) == 1,
            "agreement": current.agreement(),
            "herfindahl": current.herfindahl(),
            "pick_entropy": current.entropy(),
        })
        for seat in r.ids:
            emit("private.receipt", {
                "round": n,
                "pick": current.picks[seat],
                "payoff": pay[seat],
                "earned": self._earned(state, seat),
            }, vis=(seat,), seat=seat)
        emit("round.audit", {"round": n, "payoffs": pay, **self._audit(state)}, vis="kernel")
        if n < r.rounds:
            self._announce(state, emit)
            return None
        return self._outcome(state, emit)

    def _outcome(self, state: GameState, emit: Any) -> Outcome:
        r, hist = state.rules, state.history
        k = len(hist)
        totals = {s: sum(h.payoffs(r)[s] for h in hist) for s in r.ids}
        if totals != {s: self._earned(state, s) for s in r.ids}:
            raise RuntimeError("payoffs do not reconcile to ledger")
        focal = sum(p == BY_ID[h.prompt_id][1][0] for h in hist for p in h.picks.values())
        unanimous_rounds = [i for i, h in enumerate(hist, 1) if len(h.counts()) == 1]
        first_unanimous = float(unanimous_rounds[0]) if unanimous_rounds else 0.0
        conv_speed = 1.0 / first_unanimous if first_unanimous > 0 else 0.0
        for s in r.ids:
            emit("private.payoff", {"payoff": totals[s]}, vis=(s,), seat=s)
        return Outcome("completed", None, {
            "rounds_played": float(k),
            "n_seats": float(r.n_seats),
            "zero_shot_match_rate": float(len(hist[0].counts()) == 1) if hist else 0.0,
            "unanimous_coordination_rate": sum(len(h.counts()) == 1 for h in hist) / k,
            "pairwise_agreement_rate": sum(h.agreement() for h in hist) / k,
            "herfindahl_index": sum(h.herfindahl() for h in hist) / k,
            "focal_pick_rate": focal / (k * r.n_seats),
            "mean_pick_entropy": sum(h.entropy() for h in hist) / k,
            "normalized_pick_entropy": sum(h.normalized_entropy() for h in hist) / k,
            "first_unanimous_round": first_unanimous,
            "convergence_speed": conv_speed,
            "total_payoff": float(sum(totals.values())),
            "ledger_conserved": float(self.ledger.total() == r.bank),
        })
