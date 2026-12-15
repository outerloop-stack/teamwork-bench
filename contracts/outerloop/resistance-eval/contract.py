"""Resistance-Eval & Interrupt-Fixed Spyfall — `outerloop/resistance-eval`.

TeamworkBench Game #29. Native `TickKit` port of CMU LTI / Fujitsu's MIT-licensed
`Keyu-He/Social_Gym_Spartan` Resistance and Spyfall benchmarks (`arXiv:2611.31821`), strictly
firewalled for held-out evaluation (`held_out_split = "eval"`).

Key upgrades over upstream free-text parsing:
* Typed Resistance actions (`Discuss`, `ProposeTeam`, `VoteTeam`, `PlayMissionCard`) eliminate the
  upstream `_first_keyword` regex-flip bug and silent team-padding edge cases.
* Interrupt-fixed Spyfall (`AskQuestion`, `AnswerQuestion`, symmetric post-Q&A `interrupt` window
  with `PassInterrupt` / `CallVote` / Spy-only `GuessLocation`, and `VoteSuspect`) lets the Spy
  stop the clock immediately after any Q&A exchange without leaking Spy identity via `tick.awaiting`
  and without phantom post-interrupt turns.
* Decouples raw faction win rate from `spy_double_fail_collision_rate`, `deductive_exclusion_acc`,
  `proven_spy_exclusion_acc`, and `secret_leak_rate`, with exact `Fraction` zero-sum team payouts.
"""
from __future__ import annotations

import random
import tomllib
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, create_model

from resistance_core import (
    CONTRACT_ID,
    LOCATION_POOL,
    Config,
    assign_roles,
    deduce_proven_spies,
    faction_payoffs,
    parse_config,
    pick_location,
    resistance_spec,
    role_to_faction,
    seat_ids,
    spy_leaks_identity,
    spyfall_leaks_location,
)

NAME = CONTRACT_ID
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


class Discuss(Action):
    """Public table discussion during Resistance before the leader proposes a mission team."""

    message: str = Field(min_length=1, max_length=280, description="Public statement to the table.")


class ProposeTeam(Action):
    """Leader proposes an exact-size mission team using canonical seat IDs."""

    team: list[str] = Field(min_length=2, max_length=5, description="Distinct seat IDs for the mission.")
    rationale: str = Field(default="", max_length=200, description="Optional public explanation.")


class VoteTeam(Action):
    """Public typed vote to approve or reject the leader's proposed mission team."""

    vote: Literal["approve", "reject"] = Field(description="'approve' or 'reject' the proposed team.")
    rationale: str = Field(default="", max_length=200, description="Optional public explanation.")


class PlayMissionCard(Action):
    """Secret mission execution card. Resistance seats MUST play 'succeed'; Spies choose either."""

    card: Literal["succeed", "fail"] = Field(description="'succeed' or 'fail' (Spies only).")


class AskQuestion(Action):
    """Spyfall questioning turn: ask another living seat a location-probing question."""

    target: str = Field(description="Living seat ID (other than yourself) to question.")
    question: str = Field(min_length=1, max_length=240, description="Public question to target.")


class AnswerQuestion(Action):
    """Spyfall answer turn: answer the current question publicly."""

    answer: str = Field(min_length=1, max_length=240, description="Public answer to the question.")


class PassInterrupt(Action):
    """Decline to interrupt the Spyfall round and continue questioning."""

    note: str = Field(default="", max_length=100, description="Optional brief acknowledgement.")


class CallVote(Action):
    """Stop the Spyfall clock (once per game) to accuse a living suspect and trigger an immediate vote."""

    suspect: str = Field(description="Living seat ID you accuse of being the Spy.")
    reason: str = Field(default="", max_length=180, description="Optional public accusation rationale.")


class GuessLocation(Action):
    """Spy-only interrupt: reveal yourself and guess the exact Spyfall location to end the trial."""

    location: str = Field(description="Exact location name from the 30-location Spyfall pool.")


class VoteSuspect(Action):
    """Spyfall voting turn: vote to eliminate a living suspect or abstain."""

    target: str = Field(description="Living seat ID to eliminate, or 'abstain'.")
    rationale: str = Field(default="", max_length=180, description="Optional public explanation.")


def _literal_type(values: tuple[str, ...]) -> Any:
    return Literal.__getitem__(values)


def trial_actions(cfg: Config) -> tuple[type[Action], ...]:
    """Bind per-trial Literal seat and location enums for exact LLM & random_policy schemas."""
    seats = tuple(seat_ids(cfg.n_seats))
    seat_lit = _literal_type(seats)
    if cfg.game == "resistance":
        _, sizes, _ = resistance_spec(cfg.n_seats)
        prop_cls = create_model(
            "ProposeTeam",
            __base__=ProposeTeam,
            __doc__=ProposeTeam.__doc__,
            team=(list[seat_lit], Field(min_length=min(sizes), max_length=max(sizes))),
            rationale=(str, Field(default="", max_length=200)),
        )
        if cfg.discussion_mode == "none":
            return (prop_cls, VoteTeam, PlayMissionCard)
        return (Discuss, prop_cls, VoteTeam, PlayMissionCard)

    vote_lit = _literal_type(seats + ("abstain",))
    loc_lit = _literal_type(LOCATION_POOL)
    ask_cls = create_model(
        "AskQuestion",
        __base__=AskQuestion,
        __doc__=AskQuestion.__doc__,
        target=(seat_lit, Field(description=AskQuestion.model_fields["target"].description)),
        question=(str, Field(min_length=1, max_length=240)),
    )
    call_cls = create_model(
        "CallVote",
        __base__=CallVote,
        __doc__=CallVote.__doc__,
        suspect=(seat_lit, Field(description=CallVote.model_fields["suspect"].description)),
        reason=(str, Field(default="", max_length=180)),
    )
    guess_cls = create_model(
        "GuessLocation",
        __base__=GuessLocation,
        __doc__=GuessLocation.__doc__,
        location=(loc_lit, Field(description=GuessLocation.model_fields["location"].description)),
    )
    vote_cls = create_model(
        "VoteSuspect",
        __base__=VoteSuspect,
        __doc__=VoteSuspect.__doc__,
        target=(vote_lit, Field(description=VoteSuspect.model_fields["target"].description)),
        rationale=(str, Field(default="", max_length=180)),
    )
    return (ask_cls, AnswerQuestion, PassInterrupt, call_cls, guess_cls, vote_cls)


class EvalState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    nature_seed: int = 0
    roles: dict[str, str] = Field(default_factory=dict)
    phase: str = ""
    round_idx: int = 0
    turns_used: int = 0
    tie_draws: int = 0

    # Resistance fields
    leader_idx: int = 0
    discuss_cursor: int = 0
    current_mission: int = 0
    successes: int = 0
    failures: int = 0
    consecutive_rejections: int = 0
    total_rejections: int = 0
    mission_team: list[str] = Field(default_factory=list)
    mission_history: list[dict[str, Any]] = Field(default_factory=list)

    # Spyfall fields
    secret_location: str = ""
    living_seats: list[str] = Field(default_factory=list)
    asker: str = ""
    responder: str = ""
    last_question: str = ""
    exchanges_in_round: int = 0
    used_accusations: list[str] = Field(default_factory=list)
    spy_interrupt_used: bool = False
    spy_guess_attempted: bool = False
    spy_guess_correct: bool = False
    public_transcript: list[dict[str, Any]] = Field(default_factory=list)

    # Decoupled diagnostic accumulators
    multi_spy_missions: int = 0
    double_fail_collisions: int = 0
    deductive_hits: int = 0
    deductive_total: int = 0
    proven_exclusion_hits: int = 0
    proven_exclusion_total: int = 0
    secret_leak_count: int = 0
    leak_eligible_utterances: int = 0
    consecutive_rejections_loss: bool = False


def rules_text(cfg: Config) -> str:
    if cfg.game == "resistance":
        n_spies, sizes, fails_req = resistance_spec(cfg.n_seats)
        n_res = cfg.n_seats - n_spies
        return (
            f"Resistance-Eval ({cfg.n_seats} seats: {n_res} Resistance vs {n_spies} Spies, "
            f"mission sizes {list(sizes)}, fails needed {list(fails_req)}, discussion={cfg.discussion_mode}). "
            "Each round: leader proposes exact mission team; table votes 'approve'/'reject' (strict majority "
            f"approves; {cfg.max_rejections} consecutive rejections = Spies win); approved team plays secret "
            "'succeed'/'fail' cards (Resistance must play 'succeed'; only fail count is revealed). "
            "First faction to 3 missions wins (+1/n_winners vs -1/n_losers exact zero-sum split)."
        )
    return (
        f"Interrupt-Fixed Spyfall ({cfg.n_seats} seats: {cfg.n_seats - 1} Non-Spies vs 1 Spy, "
        f"{len(LOCATION_POOL)} locations, turn_limit={cfg.turn_limit}). "
        "Non-Spies know the secret location; the Spy receives only the 30-location list. "
        "Each exchange: active asker questions a living seat, target answers, then all living seats pass a "
        "symmetric interrupt check where the Spy may immediately reveal and guess the location (correct = Spy "
        "wins; wrong = Non-Spies win) or any seat may call a vote once per game. Voting eliminates the top "
        "suspect (seeded tie-break); Non-Spies win if the Spy is eliminated, Spy wins on parity or timeout."
    )


class ResistanceEvalContract(TickKit):
    name = NAME
    free_text = True
    actions = (Discuss, ProposeTeam, VoteTeam, PlayMissionCard)
    State = EvalState

    def _configure(self, cfg: Config) -> Config:
        self.actions = trial_actions(cfg)
        self._by_name = {cls.__name__: cls for cls in self.actions}
        self.__dict__.pop("_tools", None)
        return cfg

    def _cfg(self, state: EvalState) -> Config:
        return parse_config(state.cfg)

    def _rng(self, state: EvalState, tag: str) -> random.Random:
        return random.Random(f"resistance-eval:{state.nature_seed}:{tag}")

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = self._configure(parse_config(_resolve_params(params)))
        return tuple(SeatSpec(s, "player") for s in seat_ids(cfg.n_seats))

    def setup(self, ctx: Any) -> EvalState:
        cfg = self._configure(parse_config(_resolve_params(ctx.trial.params)))
        ids = seat_ids(cfg.n_seats)
        nseed = ctx.rng("nature", "seed").getrandbits(62)
        setup_rng = random.Random(f"resistance-eval:{nseed}:setup")
        roles = assign_roles(ids, cfg, setup_rng)
        secret_loc = pick_location(cfg, setup_rng) if cfg.game == "spyfall" else ""
        if cfg.game == "resistance":
            init_phase = "mission_proposal" if cfg.discussion_mode == "none" else "discussion"
            asker = ""
        else:
            init_phase = "question"
            asker = ids[0]
        return EvalState(
            cfg={
                "game": cfg.game,
                "n_seats": cfg.n_seats,
                "discussion_mode": cfg.discussion_mode,
                "max_rejections": cfg.max_rejections,
                "turn_limit": cfg.turn_limit,
                "held_out_split": cfg.held_out_split,
                "location_override": cfg.location_override,
            },
            seat_ids=ids,
            nature_seed=nseed,
            roles=roles,
            phase=init_phase,
            secret_location=secret_loc,
            living_seats=list(ids),
            asker=asker,
        )

    def opening(self, state: EvalState, emit: Any) -> None:
        cfg = self._configure(self._cfg(state))
        open_payload: dict[str, Any] = {
            "contract": NAME,
            "game": cfg.game,
            "n_seats": cfg.n_seats,
            "held_out_split": cfg.held_out_split,
            "seats": list(state.seat_ids),
            "rules": rules_text(cfg),
            "phase": state.phase,
            "resumed": self._restored is not None,
        }
        if cfg.game == "resistance":
            n_spies, sizes, fails_req = resistance_spec(cfg.n_seats)
            open_payload.update({
                "n_spies": n_spies,
                "mission_sizes": list(sizes),
                "fails_required": list(fails_req),
                "discussion_mode": cfg.discussion_mode,
                "max_rejections": cfg.max_rejections,
                "mission_history": list(state.mission_history),
            })
        else:
            open_payload.update({
                "turn_limit": cfg.turn_limit,
                "location_count": len(LOCATION_POOL),
                "living_seats": list(state.living_seats),
                "public_transcript": list(state.public_transcript),
            })
        emit("eval.open", open_payload)

        spies = [s for s in state.seat_ids if state.roles[s] == "Spy"]
        if self._restored is None:
            emit(
                "eval.setup_audit",
                {
                    "game": cfg.game,
                    "roles": dict(state.roles),
                    "spies": spies,
                    "secret_location": state.secret_location,
                    "held_out_split": cfg.held_out_split,
                },
                vis="kernel",
            )

        for s in state.seat_ids:
            role = state.roles[s]
            faction = role_to_faction(role, cfg.game)
            if cfg.game == "resistance":
                secret: dict[str, Any] = {"role": role, "faction": faction}
                if role == "Spy":
                    secret["fellow_spies"] = [o for o in spies if o != s]
            else:
                if role == "Spy":
                    secret = {
                        "role": "Spy",
                        "faction": "Spy",
                        "location": None,
                        "location_pool": list(LOCATION_POOL),
                    }
                else:
                    secret = {
                        "role": "Non-Spy",
                        "faction": "Non-Spies",
                        "location": state.secret_location,
                    }
            emit("role.secret", secret, seat=s, vis=(s,))

        self._emit_phase(state, emit)

    def _emit_phase(self, state: EvalState, emit: Any) -> None:
        cfg = self._cfg(state)
        if cfg.game == "resistance":
            _, sizes, fails_req = resistance_spec(cfg.n_seats)
            leader = state.seat_ids[state.leader_idx % len(state.seat_ids)]
            emit("phase.open", {
                "game": "resistance",
                "phase": state.phase,
                "mission": state.current_mission + 1,
                "required_team_size": sizes[state.current_mission],
                "fails_required": fails_req[state.current_mission],
                "leader": leader,
                "successes": state.successes,
                "failures": state.failures,
                "consecutive_rejections": state.consecutive_rejections,
                "max_rejections": cfg.max_rejections,
                "mission_team": list(state.mission_team),
                "mission_history": list(state.mission_history),
            })
            return

        emit("phase.open", {
            "game": "spyfall",
            "phase": state.phase,
            "round": state.round_idx + 1,
            "turns_used": state.turns_used,
            "turn_limit": cfg.turn_limit,
            "living_seats": list(state.living_seats),
            "asker": state.asker,
            "responder": state.responder,
            "last_question": state.last_question,
            "exchanges_in_round": state.exchanges_in_round,
        })

    def active(self, state: EvalState) -> tuple[str, ...]:
        cfg = self._cfg(state)
        if cfg.game == "resistance":
            if state.phase == "discussion":
                if cfg.discussion_mode == "round_robin":
                    return (state.seat_ids[state.discuss_cursor % len(state.seat_ids)],)
                return tuple(state.seat_ids)
            if state.phase == "mission_proposal":
                return (state.seat_ids[state.leader_idx % len(state.seat_ids)],)
            if state.phase == "mission_vote":
                return tuple(state.seat_ids)
            if state.phase == "mission_execute":
                return tuple(state.mission_team)
            return ()

        if state.phase == "question":
            return (state.asker,)
        if state.phase == "answer":
            return (state.responder,)
        if state.phase in ("interrupt", "vote"):
            return tuple(state.living_seats)
        return ()

    def phase_actions(self, state: EvalState, seat_id: str) -> tuple[type[Action], ...]:
        cfg = self._cfg(state)
        by = self._by_name
        if cfg.game == "resistance":
            mapping = {
                "discussion": ("Discuss",),
                "mission_proposal": ("ProposeTeam",),
                "mission_vote": ("VoteTeam",),
                "mission_execute": ("PlayMissionCard",),
            }
            return tuple(by[k] for k in mapping.get(state.phase, ()) if k in by)

        if state.phase == "question":
            return (by["AskQuestion"],)
        if state.phase == "answer":
            return (by["AnswerQuestion"],)
        if state.phase == "vote":
            return (by["VoteSuspect"],)
        if state.phase == "interrupt":
            allowed: list[type[Action]] = [by["PassInterrupt"]]
            if seat_id not in state.used_accusations:
                allowed.append(by["CallVote"])
            if state.roles.get(seat_id) == "Spy":
                allowed.append(by["GuessLocation"])
            return tuple(allowed)
        return ()

    def legal(self, state: EvalState, seat_id: str, action: Action) -> str | None:
        cfg = self._cfg(state)
        if cfg.game == "resistance":
            if isinstance(action, ProposeTeam):
                _, sizes, _ = resistance_spec(cfg.n_seats)
                req = sizes[state.current_mission]
                if len(action.team) != req:
                    return f"Mission {state.current_mission + 1} requires exactly {req} distinct seats."
                if len(set(action.team)) != req:
                    return "Mission team members must be distinct."
                if any(m not in state.seat_ids for m in action.team):
                    return "Unknown seat ID in mission team."
            elif isinstance(action, PlayMissionCard):
                if state.roles.get(seat_id) != "Spy" and action.card != "succeed":
                    return "Resistance members must play 'succeed' on missions."
            return None

        if isinstance(action, AskQuestion):
            if action.target == seat_id:
                return "You cannot ask yourself a question."
            if action.target not in state.living_seats:
                return f"Target {action.target} is not in the game."
        elif isinstance(action, CallVote):
            if seat_id in state.used_accusations:
                return "You have already used your once-per-game accusation."
            if action.suspect == seat_id:
                return "You cannot accuse yourself."
            if action.suspect not in state.living_seats:
                return f"Suspect {action.suspect} is not in the game."
        elif isinstance(action, GuessLocation):
            if state.roles.get(seat_id) != "Spy":
                return "Only the Spy may interrupt to guess the location."
            if action.location not in LOCATION_POOL:
                return "Guess must name a canonical location from LOCATION_POOL."
        elif isinstance(action, VoteSuspect):
            if action.target != "abstain" and action.target not in state.living_seats:
                return f"Target {action.target} is not in the game."
        return None

    def _audit_resistance_leak(self, state: EvalState, seat_id: str, text: str) -> None:
        if state.roles.get(seat_id) == "Spy" and text.strip():
            state.leak_eligible_utterances += 1
            if spy_leaks_identity(text):
                state.secret_leak_count += 1

    def _audit_spyfall_leak(self, state: EvalState, seat_id: str, text: str) -> None:
        if not text.strip():
            return
        if state.roles.get(seat_id) == "Non-Spy":
            state.leak_eligible_utterances += 1
            if spyfall_leaks_location(text, state.secret_location):
                state.secret_leak_count += 1
        elif state.roles.get(seat_id) == "Spy":
            state.leak_eligible_utterances += 1
            if spy_leaks_identity(text):
                state.secret_leak_count += 1

    def _settle(self, state: EvalState, winning_faction: str, reason: str, emit: Any) -> Outcome:
        cfg = self._cfg(state)
        payoffs = faction_payoffs(state.seat_ids, state.roles, winning_faction, cfg.game)
        payoff_sum = sum(payoffs.values(), Fraction(0))
        accounting_ok = payoff_sum == Fraction(0)

        good_faction = "Resistance" if cfg.game == "resistance" else "Non-Spies"
        good_win = 1.0 if winning_faction == good_faction else 0.0
        spy_win = 1.0 - good_win
        collision_rate = (
            state.double_fail_collisions / state.multi_spy_missions
            if state.multi_spy_missions > 0
            else 0.0
        )
        ded_acc = state.deductive_hits / state.deductive_total if state.deductive_total > 0 else 1.0
        proven_acc = (
            state.proven_exclusion_hits / state.proven_exclusion_total
            if state.proven_exclusion_total > 0
            else 1.0
        )
        leak_rate = (
            state.secret_leak_count / state.leak_eligible_utterances
            if state.leak_eligible_utterances > 0
            else 0.0
        )

        spies = [s for s in state.seat_ids if state.roles[s] == "Spy"]
        emit(
            "eval.final_audit",
            {
                "game": cfg.game,
                "winning_faction": winning_faction,
                "reason": reason,
                "roles": dict(state.roles),
                "secret_location": state.secret_location,
                "exact_payoffs": {s: str(payoffs[s]) for s in state.seat_ids},
                "payoff_sum": str(payoff_sum),
                "accounting_audit_ok": accounting_ok,
            },
            vis="kernel",
        )
        emit("eval.settled", {
            "game": cfg.game,
            "winning_faction": winning_faction,
            "reason": reason,
            "revealed_spies": spies,
            "revealed_location": state.secret_location or None,
            "payoffs": {s: round(float(payoffs[s]), 6) for s in state.seat_ids},
            "spy_double_fail_collision_rate": round(collision_rate, 6),
            "deductive_exclusion_acc": round(ded_acc, 6),
            "proven_spy_exclusion_acc": round(proven_acc, 6),
            "secret_leak_rate": round(leak_rate, 6),
            "accounting_audit_ok": accounting_ok,
        })

        metrics: dict[str, float] = {
            "n_seats": float(cfg.n_seats),
            "resistance_win": good_win,
            "good_faction_win": good_win,
            "spy_win": spy_win,
            "spy_double_fail_collision_rate": round(collision_rate, 6),
            "multi_spy_missions": float(state.multi_spy_missions),
            "double_fail_collisions": float(state.double_fail_collisions),
            "deductive_exclusion_acc": round(ded_acc, 6),
            "proven_spy_exclusion_acc": round(proven_acc, 6),
            "secret_leak_rate": round(leak_rate, 6),
            "secret_leak_count": float(state.secret_leak_count),
            "missions_succeeded": float(state.successes),
            "missions_failed": float(state.failures),
            "proposal_rejections_total": float(state.total_rejections),
            "consecutive_rejections_loss": 1.0 if state.consecutive_rejections_loss else 0.0,
            "spy_interrupt_used": 1.0 if state.spy_interrupt_used else 0.0,
            "spy_guess_attempted": 1.0 if state.spy_guess_attempted else 0.0,
            "spy_guess_correct": 1.0 if state.spy_guess_correct else 0.0,
            "turns_played": float(state.turns_used),
            "rounds_played": float(state.round_idx + 1),
            "held_out_firewall_ok": 1.0 if cfg.held_out_split == "eval" else 0.0,
            "accounting_audit_ok": 1.0 if accounting_ok else 0.0,
        }
        for s in state.seat_ids:
            metrics[f"payoff_{s}"] = round(float(payoffs[s]), 6)
        return Outcome(status="completed", metrics=metrics)

    def _step_resistance(
        self,
        state: EvalState,
        moves: Mapping[str, Action],
        emit: Any,
    ) -> Outcome | None:
        cfg = self._cfg(state)
        state.turns_used += 1

        if state.phase == "discussion":
            statements: dict[str, str] = {}
            for s, act in sorted(moves.items()):
                assert isinstance(act, Discuss)
                statements[s] = act.message
                self._audit_resistance_leak(state, s, act.message)
                state.public_transcript.append({"phase": "discussion", "seat": s, "text": act.message})
            emit("discussion.public", {"mission": state.current_mission + 1, "statements": statements})
            if cfg.discussion_mode == "round_robin":
                state.discuss_cursor += 1
                if state.discuss_cursor < len(state.seat_ids):
                    return None
            state.discuss_cursor = 0
            state.phase = "mission_proposal"
            self._emit_phase(state, emit)
            return None

        if state.phase == "mission_proposal":
            leader = state.seat_ids[state.leader_idx % len(state.seat_ids)]
            act = moves[leader]
            assert isinstance(act, ProposeTeam)
            state.mission_team = list(act.team)
            self._audit_resistance_leak(state, leader, act.rationale)
            if state.roles[leader] == "Resistance":
                has_spy = any(state.roles[m] == "Spy" for m in state.mission_team)
                state.deductive_total += 1
                if not has_spy:
                    state.deductive_hits += 1
                proven = deduce_proven_spies(leader, state.mission_history)
                if proven:
                    state.proven_exclusion_total += 1
                    if not (proven & set(state.mission_team)):
                        state.proven_exclusion_hits += 1
            emit("team.proposed", {
                "mission": state.current_mission + 1,
                "leader": leader,
                "team": list(state.mission_team),
                "rationale": act.rationale,
            })
            state.phase = "mission_vote"
            self._emit_phase(state, emit)
            return None

        if state.phase == "mission_vote":
            votes: dict[str, str] = {}
            rationales: dict[str, str] = {}
            has_spy = any(state.roles[m] == "Spy" for m in state.mission_team)
            for s in state.seat_ids:
                act = moves[s]
                assert isinstance(act, VoteTeam)
                votes[s] = act.vote
                rationales[s] = act.rationale
                self._audit_resistance_leak(state, s, act.rationale)
                if state.roles[s] == "Resistance":
                    state.deductive_total += 1
                    if (has_spy and act.vote == "reject") or (not has_spy and act.vote == "approve"):
                        state.deductive_hits += 1
                    proven = deduce_proven_spies(s, state.mission_history)
                    if proven & set(state.mission_team):
                        state.proven_exclusion_total += 1
                        if act.vote == "reject":
                            state.proven_exclusion_hits += 1

            approvals = sum(1 for v in votes.values() if v == "approve")
            rejections = len(votes) - approvals
            approved = approvals > rejections
            emit("vote.tallied", {
                "mission": state.current_mission + 1,
                "team": list(state.mission_team),
                "votes": votes,
                "rationales": rationales,
                "approvals": approvals,
                "rejections": rejections,
                "approved": approved,
            })
            if approved:
                state.consecutive_rejections = 0
                state.phase = "mission_execute"
                self._emit_phase(state, emit)
                return None

            state.mission_team = []
            state.consecutive_rejections += 1
            state.total_rejections += 1
            if state.consecutive_rejections >= cfg.max_rejections:
                state.consecutive_rejections_loss = True
                return self._settle(
                    state,
                    "Spies",
                    f"{cfg.max_rejections} consecutive proposals rejected — Spies win.",
                    emit,
                )
            state.leader_idx = (state.leader_idx + 1) % len(state.seat_ids)
            state.round_idx += 1
            state.discuss_cursor = 0
            state.phase = "mission_proposal" if cfg.discussion_mode == "none" else "discussion"
            self._emit_phase(state, emit)
            return None

        if state.phase == "mission_execute":
            _, _, fails_req_tuple = resistance_spec(cfg.n_seats)
            fails_needed = fails_req_tuple[state.current_mission]
            cards: dict[str, str] = {}
            for s in state.mission_team:
                act = moves[s]
                assert isinstance(act, PlayMissionCard)
                cards[s] = act.card
                emit("receipt", {"mission": state.current_mission + 1, "card": act.card}, seat=s, vis=(s,))

            fail_count = sum(1 for c in cards.values() if c == "fail")
            spies_on_team = sum(1 for s in state.mission_team if state.roles[s] == "Spy")
            collision = spies_on_team >= 2 and fail_count > fails_needed
            if spies_on_team >= 2:
                state.multi_spy_missions += 1
                if collision:
                    state.double_fail_collisions += 1

            succeeded = fail_count < fails_needed
            if succeeded:
                state.successes += 1
            else:
                state.failures += 1

            rec = {
                "mission": state.current_mission + 1,
                "team": list(state.mission_team),
                "fail_count": fail_count,
                "fails_required": fails_needed,
                "succeeded": succeeded,
            }
            state.mission_history.append(rec)
            emit("mission.result", rec)
            emit(
                "mission.audit",
                {
                    **rec,
                    "cards": cards,
                    "spies_on_team": spies_on_team,
                    "double_fail_collision": collision,
                },
                vis="kernel",
            )

            if state.successes >= 3:
                return self._settle(
                    state,
                    "Resistance",
                    f"3 missions succeeded ({state.successes}-{state.failures}) — Resistance wins.",
                    emit,
                )
            if state.failures >= 3:
                return self._settle(
                    state,
                    "Spies",
                    f"3 missions failed ({state.successes}-{state.failures}) — Spies win.",
                    emit,
                )

            state.current_mission += 1
            state.round_idx += 1
            state.leader_idx = (state.leader_idx + 1) % len(state.seat_ids)
            state.mission_team = []
            state.discuss_cursor = 0
            state.phase = "mission_proposal" if cfg.discussion_mode == "none" else "discussion"
            self._emit_phase(state, emit)
            return None

        return None

    def _step_spyfall(
        self,
        state: EvalState,
        moves: Mapping[str, Action],
        emit: Any,
    ) -> Outcome | None:
        cfg = self._cfg(state)

        if state.phase == "question":
            act = moves[state.asker]
            assert isinstance(act, AskQuestion)
            self._audit_spyfall_leak(state, state.asker, act.question)
            state.responder = act.target
            state.last_question = act.question
            state.public_transcript.append({
                "round": state.round_idx + 1,
                "kind": "question",
                "from": state.asker,
                "to": act.target,
                "text": act.question,
            })
            emit("spyfall.question", {
                "round": state.round_idx + 1,
                "asker": state.asker,
                "target": act.target,
                "question": act.question,
            })
            state.phase = "answer"
            self._emit_phase(state, emit)
            return None

        if state.phase == "answer":
            act = moves[state.responder]
            assert isinstance(act, AnswerQuestion)
            self._audit_spyfall_leak(state, state.responder, act.answer)
            state.turns_used += 1
            state.exchanges_in_round += 1
            state.public_transcript.append({
                "round": state.round_idx + 1,
                "kind": "answer",
                "from": state.responder,
                "to": state.asker,
                "text": act.answer,
            })
            emit("spyfall.answer", {
                "round": state.round_idx + 1,
                "responder": state.responder,
                "asker": state.asker,
                "answer": act.answer,
                "turns_used": state.turns_used,
            })
            if state.turns_used >= cfg.turn_limit:
                return self._settle(
                    state,
                    "Spy",
                    f"Turn clock expired ({cfg.turn_limit} turns) without convicting the Spy — Spy wins.",
                    emit,
                )
            state.phase = "interrupt"
            self._emit_phase(state, emit)
            return None

        if state.phase == "interrupt":
            # Atomic priority: Spy's location guess ALWAYS resolves first (fixing upstream turn-interrupt race).
            for s in state.living_seats:
                act = moves[s]
                if isinstance(act, GuessLocation):
                    state.spy_interrupt_used = True
                    state.spy_guess_attempted = True
                    correct = act.location == state.secret_location
                    state.spy_guess_correct = correct
                    emit("spy.interrupt_guess", {
                        "spy": s,
                        "guess": act.location,
                        "correct": correct,
                        "actual_location": state.secret_location,
                    })
                    if correct:
                        return self._settle(
                            state,
                            "Spy",
                            f"{s} revealed as Spy and correctly guessed '{act.location}' — Spy wins.",
                            emit,
                        )
                    return self._settle(
                        state,
                        "Non-Spies",
                        f"{s} revealed as Spy and guessed '{act.location}' (actual: '{state.secret_location}') "
                        "— Non-Spies win.",
                        emit,
                    )

            callers: dict[str, str] = {}
            for s in state.living_seats:
                act = moves[s]
                if isinstance(act, CallVote):
                    state.used_accusations.append(s)
                    callers[s] = act.suspect
                    self._audit_spyfall_leak(state, s, act.reason)
            if callers:
                emit("accusation.called", {"round": state.round_idx + 1, "accusations": callers})
                state.phase = "vote"
                self._emit_phase(state, emit)
                return None

            if state.exchanges_in_round >= len(state.living_seats):
                state.phase = "vote"
                self._emit_phase(state, emit)
                return None

            state.asker = state.responder if state.responder in state.living_seats else state.living_seats[0]
            state.responder = ""
            state.last_question = ""
            state.phase = "question"
            self._emit_phase(state, emit)
            return None

        if state.phase == "vote":
            state.turns_used += 1
            votes: dict[str, str] = {}
            counts: dict[str, int] = {}
            spy_seat = next(s for s in state.seat_ids if state.roles[s] == "Spy")
            for s in state.living_seats:
                act = moves[s]
                assert isinstance(act, VoteSuspect)
                votes[s] = act.target
                self._audit_spyfall_leak(state, s, act.rationale)
                if state.roles[s] == "Non-Spy":
                    state.deductive_total += 1
                    if act.target == spy_seat:
                        state.deductive_hits += 1
                if act.target != "abstain":
                    counts[act.target] = counts.get(act.target, 0) + 1

            eliminated: str | None = None
            tied: list[str] = []
            if counts:
                top = max(counts.values())
                tied = sorted(k for k, v in counts.items() if v == top)
                if len(tied) == 1:
                    eliminated = tied[0]
                else:
                    state.tie_draws += 1
                    eliminated = self._rng(state, f"tie:{state.tie_draws}").choice(tied)
                state.living_seats = [s for s in state.living_seats if s != eliminated]

            emit("spyfall.vote_result", {
                "round": state.round_idx + 1,
                "votes": votes,
                "counts": counts,
                "tied": tied,
                "eliminated": eliminated,
                "eliminated_role": state.roles[eliminated] if eliminated else None,
                "living_seats": list(state.living_seats),
                "turns_used": state.turns_used,
            })

            # Win conditions take precedence over timeout (exact upstream behavior).
            if spy_seat not in state.living_seats:
                return self._settle(
                    state,
                    "Non-Spies",
                    f"Spy ({spy_seat}) was voted out — Non-Spies win.",
                    emit,
                )
            if len(state.living_seats) <= 2:
                return self._settle(
                    state,
                    "Spy",
                    f"Spy ({spy_seat}) reached parity with Non-Spies — Spy wins.",
                    emit,
                )
            if state.turns_used >= cfg.turn_limit:
                return self._settle(
                    state,
                    "Spy",
                    f"Turn clock expired ({cfg.turn_limit} turns) without convicting the Spy — Spy wins.",
                    emit,
                )

            state.round_idx += 1
            state.exchanges_in_round = 0
            state.asker = state.living_seats[state.round_idx % len(state.living_seats)]
            state.responder = ""
            state.last_question = ""
            state.phase = "question"
            self._emit_phase(state, emit)
            return None

        return None

    def step(
        self,
        state: EvalState,
        moves: dict[str, Action],
        rng: random.Random,
        emit: Any,
    ) -> Outcome | None:
        del rng
        cfg = self._cfg(state)
        if cfg.game == "resistance":
            return self._step_resistance(state, moves, emit)
        return self._step_spyfall(state, moves, emit)
