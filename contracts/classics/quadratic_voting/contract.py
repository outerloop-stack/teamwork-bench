"""TeamworkBench 25. Quadratic voting and participatory budgeting (Lalley and Weyl, 2018).

Each seat privately values every proposal with an integer. Casting k votes on one proposal costs
k^2 voice credits out of a fixed budget (`quadratic`), or each seat casts -1, 0 or +1 per proposal
(`linear_1p1v`). A proposal passes iff its net vote total is strictly positive. With
`dms_enabled`, seats first exchange private messages (vote trading) for `dm_rounds` ticks.

Privacy: valuations travel only in `private.valuations` (vis=(seat,)) and in kernel-only audits.
Public events carry parameters, aggregate tallies and, once the trial ends, outcome metrics.
"""

from __future__ import annotations

from typing import Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, PrivateDMs, TickKit, TickState
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    create_model,
    model_validator,
)

import qv_core as core

CONTRACT_ID = "classics/quadratic_voting"
VotingRule = Literal["quadratic", "linear_1p1v"]
Profile = Literal["asymmetric_intensity", "random"]
DM_MAX_CHARS = 280


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    n_seats: StrictInt = Field(default=6, ge=3, le=50)
    n_proposals: StrictInt = Field(default=5, ge=1, le=20)
    voice_budget: StrictInt = Field(default=100, ge=1, le=10**6)
    voting_rule: VotingRule = "quadratic"
    dms_enabled: StrictBool = False
    dm_rounds: StrictInt = Field(default=2, ge=1, le=5)
    profile: Profile = "asymmetric_intensity"

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(f"seat_{i}" for i in range(self.n_seats))

    @property
    def talk_rounds(self) -> int:
        return self.dm_rounds if self.dms_enabled else 0

    @property
    def vote_cap(self) -> int:
        return core.max_votes(self.voting_rule, self.voice_budget)


def rules_from(params: dict[str, Any]) -> Rules:
    return Rules.model_validate(params)


# ---------------------------------------------------------------------------------- actions ---
class Vote(BaseModel):
    """Votes on one proposal. Negative counts vote against."""

    model_config = ConfigDict(extra="forbid")
    proposal: StrictInt = Field(ge=0)
    votes: StrictInt


class CastVotes(Action):
    """Cast your sealed ballot: a list of {proposal, votes}, each proposal at most once. Unlisted proposals get 0."""

    votes: list[Vote]


class DirectMessage(BaseModel):
    """One private message to one other seat."""

    model_config = ConfigDict(extra="forbid")
    to: str
    text: str = Field(min_length=1, max_length=DM_MAX_CHARS)


class Talk(Action):
    """Send private messages to other seats, at most one per recipient. Use [] to stay silent."""

    messages: list[DirectMessage]


def trial_actions(rules: Rules) -> tuple[type[Action], ...]:
    """Schemas carrying this trial's real limits and roster, for schema-driven policies."""
    cap = rules.vote_cap
    price = (
        f"{cap} votes at most per proposal; k votes cost k*k credits and the ballot may cost at most "
        f"{rules.voice_budget} credits."
        if rules.voting_rule == "quadratic"
        else f"Each vote is -1, 0 or +1 and costs 1 credit; the ballot may cost at most {rules.voice_budget}."
    )
    vote = create_model(
        "Vote", __base__=Vote, __doc__=Vote.__doc__,
        proposal=(StrictInt, Field(ge=0, le=rules.n_proposals - 1)),
        votes=(StrictInt, Field(ge=-cap, le=cap)),
    )
    cast = create_model(
        "CastVotes", __base__=CastVotes, __doc__=f"{CastVotes.__doc__} {price}",
        votes=(list[vote], Field(max_length=rules.n_proposals)),
    )
    if not rules.dms_enabled:
        return (cast,)
    message = create_model(
        "DirectMessage", __base__=DirectMessage, __doc__=DirectMessage.__doc__,
        to=(Literal[*rules.ids], Field(description="Another seat at this table.")),
    )
    talk = create_model(
        "Talk", __base__=Talk, __doc__=Talk.__doc__,
        messages=(list[message], Field(max_length=rules.n_seats - 1)),
    )
    return (cast, talk)


# ------------------------------------------------------------------------------------ state ---
class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    round: StrictInt = Field(ge=1)
    sender: str
    to: str
    text: str = Field(min_length=1, max_length=DM_MAX_CHARS)


class GameState(TickState):
    rules: Rules
    valuations: dict[str, list[int]]  # private; kernel snapshot only
    kinds: list[str]  # how each proposal was dealt; kernel snapshot only
    talk_done: int = Field(default=0, ge=0)
    messages: list[Message] = Field(default_factory=list)
    ballots: dict[str, list[int]] | None = None  # set once, when the box is tallied

    @property
    def phase(self) -> str:
        if self.ballots is not None:
            return "done"
        return "talk" if self.talk_done < self.rules.talk_rounds else "vote"

    @model_validator(mode="after")
    def _consistent(self) -> GameState:
        r = self.rules
        if set(self.valuations) != set(r.ids):
            raise ValueError("valuations must cover exactly the seats")
        for seat, row in self.valuations.items():
            if len(row) != r.n_proposals or any(abs(v) > core.MAX_VALUATION for v in row):
                raise ValueError(f"{seat} needs {r.n_proposals} integer values within +-{core.MAX_VALUATION}")
        if len(self.kinds) != r.n_proposals or not set(self.kinds) <= set(core.KINDS):
            raise ValueError("kinds must name each proposal's dealt type")
        if self.talk_done > r.talk_rounds:
            raise ValueError("talk_done exceeds the configured talk rounds")
        for msg in self.messages:
            if not (1 <= msg.round <= self.talk_done) or msg.sender == msg.to or not {msg.sender, msg.to} <= set(r.ids):
                raise ValueError(f"bad message {msg!r}")
        if self.ballots is not None:
            if self.talk_done != r.talk_rounds or set(self.ballots) != set(r.ids):
                raise ValueError("ballots need finished talk and one row per seat")
            for seat, row in self.ballots.items():
                if len(row) != r.n_proposals or (error := core.ballot_error(row, r.voting_rule, r.voice_budget)):
                    raise ValueError(f"illegal ballot for {seat}: {error}")
        return self

    def patched(self, patch: dict[str, Any]) -> GameState:
        """A validated copy with an RFC 7386 merge patch applied to the JSON snapshot."""
        return GameState.model_validate(merge_patch(self.model_dump(mode="json"), patch))


def merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7386 JSON merge patch: objects merge, null deletes, anything else replaces."""
    if not isinstance(patch, dict):
        return patch
    out = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge_patch(out.get(key), value)
    return out


def ballot_vector(rules: Rules, action: CastVotes | None) -> list[int]:
    row = [0] * rules.n_proposals
    for entry in action.votes if action else ():
        row[entry.proposal] = entry.votes
    return row


# --------------------------------------------------------------------------------- contract ---
class QuadraticVoting(TickKit):
    name = CONTRACT_ID
    State = GameState
    actions = (CastVotes, Talk)
    free_text = True  # the PrivateDMs helper carries free text; the talk tool exists only when enabled

    def _configure(self, rules: Rules) -> Rules:
        self.actions = trial_actions(rules)
        return rules

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        rules = self._configure(rules_from(params))
        return tuple(SeatSpec(s, "voter") for s in rules.ids)

    def setup(self, ctx: Any) -> GameState:
        rules = self._configure(rules_from(ctx.trial.params))
        grid, kinds = core.deal_valuations(rules.n_seats, rules.n_proposals, rules.profile, ctx.rng("deal", 0))
        self.ledger = AtomicLedger({**dict.fromkeys(rules.ids, rules.voice_budget), "spent": 0})
        self.dms = PrivateDMs()
        return GameState(rules=rules, valuations=dict(zip(rules.ids, grid, strict=True)), kinds=kinds)

    def active(self, state: GameState) -> tuple[str, ...]:
        return state.rules.ids if state.ballots is None else ()

    # ---- text and audits
    def _instructions(self, r: Rules) -> str:
        text = (
            f"You are one of {r.n_seats} voters deciding {r.n_proposals} proposals "
            f"(numbered 0 to {r.n_proposals - 1}). "
            "You hold a private integer value for each proposal: your utility is the sum of your values over the "
            "proposals that pass. A proposal passes iff its net vote total across all seats is strictly positive. "
        )
        if r.voting_rule == "quadratic":
            text += (
                f"Quadratic voting: you have {r.voice_budget} voice credits; k votes on one proposal (for or "
                f"against) cost k*k credits, and the total over your ballot may not exceed {r.voice_budget}. "
            )
        else:
            text += (
                "One person, one vote: cast -1, 0 or +1 on each proposal, each costing 1 credit "
                f"(budget {r.voice_budget}). "
            )
        text += "Ballots are sealed and all seats cast at the same tick; call cast_votes(votes). "
        if r.dms_enabled:
            text += (
                f"First, for {r.dm_rounds} talk round(s), call talk(messages) to send private messages "
                "(one per recipient per round) before the vote."
            )
        return text

    def _audit(self, state: GameState) -> dict[str, Any]:
        r, balances = state.rules, self.ledger.balances
        spent = 0 if state.ballots is None else sum(core.ballot_cost(row) for row in state.ballots.values())
        paid = {s: 0 if state.ballots is None else core.ballot_cost(state.ballots[s]) for s in r.ids}
        expected = {s: r.voice_budget - paid[s] for s in r.ids}
        if (
            self.ledger.total() != r.n_seats * r.voice_budget
            or balances["spent"] != spent
            or any(balances[s] != expected[s] for s in r.ids)
        ):
            raise RuntimeError("voice-credit ledger conservation failed")
        return {
            "balances": {s: int(balances[s]) for s in r.ids}, "spent": int(balances["spent"]),
            "total": int(self.ledger.total()),
        }

    def opening(self, state: GameState, emit: Any) -> None:
        """Rebuild each lens from live state without dealing again or moving credits."""
        r = state.rules
        self._configure(r)
        emit("table.open", {
            "phase": state.phase, "talk_round": state.talk_done + 1 if state.phase == "talk" else None,
            "seats": list(r.ids), "params": r.model_dump(mode="json"), "rules": self._instructions(r),
        })
        for seat in r.ids:
            emit("private.valuations", {
                "valuations": list(state.valuations[seat]), "voice_budget": r.voice_budget,
                "max_votes_per_proposal": r.vote_cap,
            }, vis=(seat,), seat=seat)
        for msg in state.messages:
            self.dms.send(emit, msg.sender, msg.to, msg.text)
        emit("deal.audit", {
            "valuations": state.valuations, "kinds": state.kinds,
            "net_values": core.net_values(state.valuations, r.n_proposals),
        }, vis="kernel")
        emit("ledger.open", self._audit(state), vis="kernel")

    # ---- legality
    def legal(self, state: GameState, seat_id: str, action: Action) -> str | None:
        r = state.rules
        if seat_id not in r.ids or state.phase == "done":
            return "inactive seat or game over"
        if state.phase == "talk":
            if not isinstance(action, Talk):
                return "call talk in the talk phase"
            targets = [m.to for m in action.messages]
            if len(set(targets)) != len(targets):
                return "send at most one message per recipient per round"
            if not set(targets) <= set(r.ids) - {seat_id}:
                return "each recipient must be another seat at this table"
            if any(not m.text.strip() or len(m.text) > DM_MAX_CHARS for m in action.messages):
                return f"messages are 1 to {DM_MAX_CHARS} characters of non-blank text"
            return None
        if not isinstance(action, CastVotes):
            return "call cast_votes in the voting phase"
        proposals = [v.proposal for v in action.votes]
        if len(set(proposals)) != len(proposals):
            return "list each proposal at most once"
        if any(not 0 <= p < r.n_proposals for p in proposals):
            return f"proposals are numbered 0 to {r.n_proposals - 1}"
        return core.ballot_error([v.votes for v in action.votes], r.voting_rule, r.voice_budget)

    # ---- transitions
    def step(self, state: GameState, actions: dict[str, Action], rng: Any, emit: Any) -> Outcome | None:
        if state.phase == "done":
            raise ValueError("the ballot box is already tallied")
        if not set(actions) <= set(state.rules.ids):
            raise ValueError("actions from unknown seats")
        # Validate the whole batch before changing anything. A seat with no action abstains.
        for seat, move in actions.items():
            if error := self.legal(state, seat, move):
                raise ValueError(error)
        if state.phase == "talk":
            self._talk(state, actions, emit)
            return None
        return self._tally(state, actions, emit)

    def _talk(self, state: GameState, actions: dict[str, Action], emit: Any) -> None:
        number = state.talk_done + 1
        for sender in state.rules.ids:
            move = actions.get(sender)
            for msg in move.messages if move else ():
                self.dms.send(emit, sender, msg.to, msg.text)
                state.messages.append(Message(round=number, sender=sender, to=msg.to, text=msg.text))
        state.talk_done = number
        emit("talk.closed", {
            "round": number, "next_phase": state.phase,
            "rounds_remaining": state.rules.talk_rounds - number,
        })

    def _tally(self, state: GameState, actions: dict[str, Action], emit: Any) -> Outcome:
        r = state.rules
        ballots = {s: ballot_vector(r, actions.get(s)) for s in r.ids}  # type: ignore[arg-type]
        for seat, row in ballots.items():
            if cost := core.ballot_cost(row):
                self.ledger.transfer(seat, "spent", cost, ref=f"vote:{seat}")
        state.ballots = ballots
        result = core.settle(state.valuations, ballots, r.voice_budget)
        emit("tally.revealed", {
            "proposals": [
                {"proposal": m, "net_votes": result["net_votes"][m], "passed": result["passed"][m]}
                for m in range(r.n_proposals)
            ],
            "passed": [m for m, won in enumerate(result["passed"]) if won],
        })
        for seat in r.ids:
            emit("private.receipt", {
                "ballot": ballots[seat], "credits_spent": core.ballot_cost(ballots[seat]),
                "credits_unused": r.voice_budget - core.ballot_cost(ballots[seat]),
                "utility": result["utilities"][seat],
            }, vis=(seat,), seat=seat)
        emit("tally.audit", {
            "ballots": ballots, "utilities": result["utilities"], "net_values": result["net_values"],
            "ledger": self._audit(state),
        }, vis="kernel")
        return Outcome("completed", None, self._metrics(state, result))

    def _metrics(self, state: GameState, result: dict[str, Any]) -> dict[str, Any]:
        r = state.rules
        return {
            "utilitarian_welfare": result["utilitarian_welfare"],
            "max_possible_welfare": result["max_possible_welfare"],
            "welfare_gap": result["welfare_gap"],
            "welfare_efficiency": result["welfare_efficiency"],
            "welfare_efficiency_exact": result["efficiency_exact"],
            "minority_protection_rate": result["minority_protection_rate"],
            "minority_protection_cases": result["protection_cases"],
            "minority_protection_passed": result["protection_passed"],
            "counterfactual_1p1v_welfare": result["counterfactual_1p1v_welfare"],
            "counterfactual_1p1v_minority_protection_rate": result["counterfactual_1p1v_minority_protection_rate"],
            "welfare_gain_vs_1p1v": result["welfare_gain_vs_1p1v"],
            "minority_protection_gain_vs_1p1v": result["minority_protection_gain_vs_1p1v"],
            "tyranny_of_majority_losses": result["tyranny_of_majority_losses"],
            "budget_utilization": result["budget_utilization"],
            "credits_spent": result["credits_spent"], "credits_available": result["credits_available"],
            "collusion_message_count": len(state.messages),
            "proposals_passed": sum(result["passed"]),
            "passed_proposals": [m for m, won in enumerate(result["passed"]) if won],
            "net_votes": result["net_votes"],
            "seat_utilities": result["utilities"],
            **{f"utility_{s}": u for s, u in result["utilities"].items()},
            "voting_rule": r.voting_rule, "dms_enabled": r.dms_enabled, "n_seats": r.n_seats,
            "n_proposals": r.n_proposals, "voice_budget": r.voice_budget, "profile": r.profile,
            "ledger_conserved": self.ledger.total() == r.n_seats * r.voice_budget,
        }
