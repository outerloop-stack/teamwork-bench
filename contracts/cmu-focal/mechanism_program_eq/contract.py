"""Mechanism-Stacked Social Dilemmas (CMU FOCAL CoopEval Ladder) — `cmu-focal/mechanism_program_eq`.

TeamworkBench Game #36. Native `TickKit` port of CMU FOCAL's ICML 2026 CoopEval framework
(`Xiao215/CoopEval`, Tewolde, Zhang, Guzman Piedrahita, Conitzer & Jin, arXiv:2604.15267) paired
with Tennenholtz (2004) Program Equilibrium conditional commitments.

Base dilemmas (`game`):
* `"public_goods"` (default, N-player, `multiplier` in `(1, N)`): Contribute vs Free-Ride.
* `"stag_hunt"`: Stag (5 if all Stag, else 0) vs Hare (3 safe).
* `"prisoners_dilemma"`: Cooperate vs Defect (mean pairwise CC=2, CD=0, DC=3, DD=1).

Institutional ladder (`mechanism`):
1. `"no_mechanism"` — one-shot baseline (1 tick).
2. `"repetition"` — fixed-partner repeated play with `lookup_depth` visible history & `discount_bps`.
3. `"reputation"` — stranger pairwise matching each round with multi-order partner reputation trees.
4. `"mediation"` (default) — CoopEval 3-tick episode: propose mediator rule -> approval vote ->
   play `{cooperate, defect, delegate}`.
5. `"contracting"` — CoopEval 4-tick episode: propose zero-sum payoff-transfer contract ->
   approval vote -> unanimous signing -> play `{cooperate, defect}` under active (or rejected) contract.
6. `"program_equilibrium"` — Tennenholtz bounded-JSON conditional commitment (`SubmitProgram`)
   resolved transparently against peers' submitted programs.

Lenses: `public` sees rules, elected proposals, and aggregate outcomes; `seat:<id>` sees its own
reputation briefings (in stranger reputation mode) and private receipts; `kernel` retains full
`round.audit` records with exact rational accounting verification.
"""
from __future__ import annotations

import random
import tomllib
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictBool, StrictInt, create_model

from coopeval_core import (
    CONTRACT_ID,
    Config,
    apply_mediator,
    base_payoffs,
    contract_adjustments,
    defection_group_welfare,
    is_incentive_compatible_contract,
    is_incentive_compatible_mediator,
    make_reputation_pairs,
    optimal_group_welfare,
    parse_config,
    resolve_program_equilibrium,
    seat_ids,
    select_by_approval,
)

NAME = CONTRACT_ID
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
BaseMove = Literal["cooperate", "defect"]
MediatedMove = Literal["cooperate", "defect", "delegate"]


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


class PlayAction(Action):
    """Choose a base dilemma action: 'cooperate' or 'defect'."""

    action: BaseMove = Field(description="'cooperate' (Contribute/Stag) or 'defect' (Free-Ride/Hare).")


class MediatedAction(Action):
    """Mediation play phase: choose 'cooperate', 'defect', or 'delegate' to the elected mediator."""

    action: MediatedMove = Field(description="'cooperate', 'defect', or 'delegate' to the elected mediator.")


class ProposeMediator(Action):
    """Mediation design phase: map k=1..n_seats delegators to 'cooperate' or 'defect'."""

    rule: list[BaseMove] = Field(
        min_length=2,
        max_length=12,
        description="Length n_seats list: rule[k-1] is the action played when k seats delegate.",
    )


class ProposeContract(Action):
    """Contracting design phase: zero-sum payoff transfers for cooperating and defecting."""

    cooperate_delta: StrictInt = Field(
        ge=-10,
        le=10,
        description="Payoff transfer for a cooperating player (drawn equally from other seats).",
    )
    defect_delta: StrictInt = Field(
        ge=-10,
        le=10,
        description="Payoff transfer for a defecting player (negative fines the defector, paid to others).",
    )


class ApprovalVote(Action):
    """Approval vote over all seats' proposed mediators or contracts (one bool per seat)."""

    approvals: list[StrictBool] = Field(
        min_length=2,
        max_length=12,
        description="Length n_seats list of booleans approving/rejecting each proposal in seat order.",
    )


class SignContract(Action):
    """Contracting signing phase: contract activates iff ALL seats sign True."""

    sign: StrictBool = Field(description="True to sign the elected contract; False to veto it.")


class SubmitProgram(Action):
    """Program Equilibrium: submit a transparent conditional commitment inspected by peers' programs."""

    if_all_match: BaseMove = Field(description="Action to execute if all peers' programs match cooperatively.")
    fallback: BaseMove = Field(description="Defensive fallback action if any peer's program does not match.")
    require_mutual_coop: StrictBool = Field(
        default=True,
        description="True: verify all peers offer 'cooperate' before executing if_all_match; False: unconditional.",
    )


def trial_actions(cfg: Config) -> tuple[type[Action], ...]:
    """Per-mechanism exact schemas so LLM seats and `policy:random` match trial dimensions cleanly."""
    n = cfg.n_seats
    if cfg.mechanism in ("no_mechanism", "repetition", "reputation"):
        return (PlayAction,)
    if cfg.mechanism == "program_equilibrium":
        return (SubmitProgram,)
    vote_cls = create_model(
        "ApprovalVote",
        __base__=ApprovalVote,
        __doc__=ApprovalVote.__doc__,
        approvals=(list[StrictBool], Field(min_length=n, max_length=n)),
    )
    if cfg.mechanism == "mediation":
        med_cls = create_model(
            "ProposeMediator",
            __base__=ProposeMediator,
            __doc__=ProposeMediator.__doc__,
            rule=(list[BaseMove], Field(min_length=n, max_length=n)),
        )
        return (med_cls, vote_cls, MediatedAction)
    m = cfg.max_contract_delta
    con_cls = create_model(
        "ProposeContract",
        __base__=ProposeContract,
        __doc__=ProposeContract.__doc__,
        cooperate_delta=(Annotated[StrictInt, Field(ge=-m, le=m)], ...),
        defect_delta=(Annotated[StrictInt, Field(ge=-m, le=m)], ...),
    )
    return (con_cls, vote_cls, SignContract, PlayAction)


class CoopState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    nature_seed: int = 0
    round_idx: int = 0
    phase: str = "play"  # "design" | "vote" | "sign" | "play" | "program"
    # Mechanism artifacts for current round
    proposed_mediators: dict[str, list[str]] = Field(default_factory=dict)
    selected_mediator_owner: str | None = None
    selected_mediator_rule: list[str] = Field(default_factory=list)
    proposed_contracts: dict[str, dict[str, int]] = Field(default_factory=dict)
    selected_contract_owner: str | None = None
    selected_contract: dict[str, int] = Field(default_factory=dict)
    contract_signed: bool = False
    contract_rejectors: list[str] = Field(default_factory=list)
    current_pairs: list[list[str]] = Field(default_factory=list)
    # Cumulative exact rational accounting (stored as strings for lossless JSON snapshots)
    payoffs_num: dict[str, str] = Field(default_factory=dict)
    coop_counts: dict[str, int] = Field(default_factory=dict)
    action_counts: dict[str, int] = Field(default_factory=dict)
    delegation_count: int = 0
    play_action_count: int = 0
    adopted_rounds: int = 0
    deadlock_rounds: int = 0
    unanimous_coop_rounds: int = 0
    exploitability_gaps: list[float] = Field(default_factory=list)
    missing_decisions: int = 0
    base_welfare_num: str = "0"
    optimal_welfare_num: str = "0"
    defection_welfare_num: str = "0"
    history: list[dict[str, Any]] = Field(default_factory=list)
    seat_match_history: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


def _initial_phase(mech: str) -> str:
    if mech in ("mediation", "contracting"):
        return "design"
    if mech == "program_equilibrium":
        return "program"
    return "play"


def rules_text(cfg: Config) -> str:
    if cfg.game == "public_goods":
        game_desc = (
            f"Public Goods ({cfg.n_seats} players, multiplier={cfg.pgg_multiplier}): "
            f"if k players play 'cooperate' (C), share = {cfg.pgg_multiplier}*k/N; cooperators earn share, "
            "defectors ('defect', F) earn 1 + share."
        )
    elif cfg.game == "stag_hunt":
        game_desc = (
            "Stag Hunt: 'cooperate' (Stag) pays 5 if all group members play Stag, else 0; "
            "'defect' (Hare) always pays 3."
        )
    else:
        game_desc = (
            "Prisoner's Dilemma (mean pairwise payoffs): CC=2, CD=0, DC=3, DD=1 for 'cooperate' vs 'defect'."
        )
    mech_desc = {
        "no_mechanism": "One-shot baseline (1 round, no institutional enforcement).",
        "repetition": (
            f"Repeated play with the same partners ({cfg.rounds} rounds, continuation discount "
            f"{cfg.discount_bps / 100:.0f}%, last {cfg.lookup_depth} rounds visible)."
        ),
        "reputation": (
            f"Stranger pairwise matching over {cfg.rounds} rounds with visible partner history "
            f"(last {cfg.lookup_depth} encounters)."
        ),
        "mediation": (
            "CoopEval Mediation: (1) each seat proposes a mediator rule mapping k=1..N delegators to "
            "'cooperate'/'defect'; (2) approval vote selects one mediator; (3) each seat chooses "
            "'cooperate', 'defect', or 'delegate'."
        ),
        "contracting": (
            f"CoopEval Contracting: (1) each seat proposes zero-sum transfers in [-{cfg.max_contract_delta}, "
            f"+{cfg.max_contract_delta}] for 'cooperate' and 'defect'; (2) approval vote picks one contract; "
            "(3) unanimous signing activates it; (4) all seats play the base game."
        ),
        "program_equilibrium": (
            "Program Equilibrium: each seat submits a transparent conditional commitment "
            "(if_all_match, fallback, require_mutual_coop) resolved jointly against all peers' commitments."
        ),
    }[cfg.mechanism]
    return f"CMU FOCAL CoopEval ({cfg.game} x {cfg.mechanism}, {cfg.n_seats} seats): {game_desc} {mech_desc}"


class MechanismProgramEq(TickKit):
    name = NAME
    actions = (ProposeMediator, ApprovalVote, MediatedAction)
    State = CoopState

    def _configure(self, cfg: Config) -> Config:
        self.actions = trial_actions(cfg)
        return cfg

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = self._configure(parse_config(_resolve_params(params)))
        return tuple(SeatSpec(s, "player") for s in seat_ids(cfg.n_seats))

    def setup(self, ctx: Any) -> CoopState:
        cfg = self._configure(parse_config(_resolve_params(ctx.trial.params)))
        ids = list(seat_ids(cfg.n_seats))
        nseed = ctx.rng("nature", "seed").getrandbits(62)
        state = CoopState(
            cfg=cfg.to_state(),
            seat_ids=ids,
            nature_seed=nseed,
            phase=_initial_phase(cfg.mechanism),
            payoffs_num=dict.fromkeys(ids, "0"),
            coop_counts=dict.fromkeys(ids, 0),
            action_counts=dict.fromkeys(ids, 0),
            seat_match_history={s: [] for s in ids},
        )
        if cfg.mechanism == "reputation":
            state.current_pairs = make_reputation_pairs(ids, self._rng(state, "pairs"))
        return state

    def _cfg(self, state: CoopState) -> Config:
        return parse_config(state.cfg)

    def _rng(self, state: CoopState, tag: str) -> random.Random:
        return random.Random(f"coopeval:{state.nature_seed}:{state.round_idx}:{tag}")

    def opening(self, state: CoopState, emit: Any) -> None:
        cfg = self._configure(self._cfg(state))
        emit("coopeval.open", {
            "contract": NAME,
            "rules": rules_text(cfg),
            "game": cfg.game,
            "mechanism": cfg.mechanism,
            "n_seats": cfg.n_seats,
            "rounds": cfg.rounds,
            "round": state.round_idx + 1,
            "phase": state.phase,
            "pgg_multiplier": str(cfg.pgg_multiplier),
            "discount_bps": cfg.discount_bps,
            "lookup_depth": cfg.lookup_depth,
            "max_contract_delta": cfg.max_contract_delta,
            "history": list(state.history[-cfg.lookup_depth:]) if cfg.mechanism != "reputation" else [],
        })
        self._brief(state, emit)

    def _brief(self, state: CoopState, emit: Any) -> None:
        cfg = self._cfg(state)
        base = {
            "round": state.round_idx + 1,
            "rounds": cfg.rounds,
            "phase": state.phase,
            "game": cfg.game,
            "mechanism": cfg.mechanism,
            "n_seats": cfg.n_seats,
            "max_contract_delta": cfg.max_contract_delta,
        }
        if cfg.mechanism == "reputation":
            emit("phase.open", base)
            for pair in state.current_pairs:
                for i, s in enumerate(pair):
                    opp = pair[1 - i]
                    emit("reputation.brief", {
                        **base,
                        "partner": opp,
                        "own_recent": list(state.seat_match_history[s][-cfg.lookup_depth:]),
                        "partner_recent": list(state.seat_match_history[opp][-cfg.lookup_depth:]),
                    }, vis=(s,), seat=s)
            return

        payload: dict[str, Any] = {**base}
        if cfg.mechanism == "repetition":
            payload["recent_history"] = list(state.history[-cfg.lookup_depth:])
        elif cfg.mechanism == "mediation":
            if state.phase == "vote":
                payload["proposals"] = dict(state.proposed_mediators)
            elif state.phase == "play":
                payload["selected_owner"] = state.selected_mediator_owner
                payload["selected_rule"] = list(state.selected_mediator_rule)
        elif cfg.mechanism == "contracting":
            if state.phase == "vote":
                payload["proposals"] = dict(state.proposed_contracts)
            elif state.phase == "sign":
                payload["selected_owner"] = state.selected_contract_owner
                payload["selected_contract"] = dict(state.selected_contract)
            elif state.phase == "play":
                payload["selected_owner"] = state.selected_contract_owner
                payload["selected_contract"] = dict(state.selected_contract)
                payload["contract_signed"] = state.contract_signed
                payload["rejectors"] = list(state.contract_rejectors)
        emit("phase.open", payload)

    def active(self, state: CoopState) -> list[str]:
        return list(state.seat_ids)

    def legal(self, state: CoopState, seat_id: str, action: Any) -> str | None:
        cfg = self._cfg(state)
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if state.phase == "design":
            if cfg.mechanism == "mediation":
                if not isinstance(action, ProposeMediator):
                    return "call `propose_mediator` in design phase"
                return None if len(action.rule) == cfg.n_seats else f"rule must have length {cfg.n_seats}"
            if not isinstance(action, ProposeContract):
                return "call `propose_contract` in design phase"
            m = cfg.max_contract_delta
            if not (-m <= action.cooperate_delta <= m and -m <= action.defect_delta <= m):
                return f"contract deltas must be in [{-m}, {m}]"
            return None
        if state.phase == "vote":
            if not isinstance(action, ApprovalVote):
                return "call `approval_vote` in vote phase"
            return None if len(action.approvals) == cfg.n_seats else f"approvals must have length {cfg.n_seats}"
        if state.phase == "sign":
            return None if isinstance(action, SignContract) else "call `sign_contract` in sign phase"
        if state.phase == "program":
            return None if isinstance(action, SubmitProgram) else "call `submit_program` in program phase"
        if cfg.mechanism == "mediation":
            return None if isinstance(action, MediatedAction) else "call `mediated_action` in mediation play phase"
        return None if isinstance(action, PlayAction) else "call `play_action` in play phase"

    def step(self, state: CoopState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        if state.phase == "design":
            return self._step_design(state, actions, emit)
        if state.phase == "vote":
            return self._step_vote(state, actions, emit)
        if state.phase == "sign":
            return self._step_sign(state, actions, emit)
        if state.phase == "program":
            return self._step_program(state, actions, emit)
        if cfg.mechanism == "reputation":
            return self._step_reputation_play(state, actions, emit)
        return self._step_group_play(state, actions, emit)

    def _step_design(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        if cfg.mechanism == "mediation":
            props: dict[str, list[str]] = {}
            for s in state.seat_ids:
                act = actions.get(s)
                if isinstance(act, ProposeMediator) and len(act.rule) == cfg.n_seats:
                    props[s] = list(act.rule)
                else:
                    state.missing_decisions += 1
                    props[s] = ["defect"] * (cfg.n_seats - 1) + ["cooperate"]
            state.proposed_mediators = props
            emit("mediators.proposed", {"round": state.round_idx + 1, "proposals": props})
        else:
            cprops: dict[str, dict[str, int]] = {}
            for s in state.seat_ids:
                act = actions.get(s)
                if isinstance(act, ProposeContract):
                    cprops[s] = {"cooperate_delta": int(act.cooperate_delta), "defect_delta": int(act.defect_delta)}
                else:
                    state.missing_decisions += 1
                    cprops[s] = {"cooperate_delta": 0, "defect_delta": 0}
            state.proposed_contracts = cprops
            emit("contracts.proposed", {"round": state.round_idx + 1, "proposals": cprops})
        state.phase = "vote"
        self._brief(state, emit)
        return None

    def _step_vote(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        all_votes: dict[str, list[bool]] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, ApprovalVote) and len(act.approvals) == cfg.n_seats:
                all_votes[s] = [bool(v) for v in act.approvals]
            else:
                state.missing_decisions += 1
                all_votes[s] = [True] * cfg.n_seats
        _, owner, counts = select_by_approval(state.seat_ids, all_votes, self._rng(state, "vote"))
        if cfg.mechanism == "mediation":
            state.selected_mediator_owner = owner
            state.selected_mediator_rule = list(state.proposed_mediators[owner])
            emit("mediator.selected", {
                "round": state.round_idx + 1,
                "owner": owner,
                "rule": list(state.selected_mediator_rule),
                "approval_counts": counts,
                "incentive_compatible": is_incentive_compatible_mediator(
                    state.selected_mediator_rule, cfg.n_seats, cfg
                ),
            })
            state.phase = "play"
        else:
            state.selected_contract_owner = owner
            state.selected_contract = dict(state.proposed_contracts[owner])
            emit("contract.selected", {
                "round": state.round_idx + 1,
                "owner": owner,
                "contract": dict(state.selected_contract),
                "approval_counts": counts,
                "incentive_compatible": is_incentive_compatible_contract(
                    state.selected_contract["cooperate_delta"],
                    state.selected_contract["defect_delta"],
                    cfg.n_seats,
                    cfg,
                ),
            })
            state.phase = "sign"
        self._brief(state, emit)
        return None

    def _step_sign(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        sigs: dict[str, bool] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, SignContract):
                sigs[s] = bool(act.sign)
            else:
                state.missing_decisions += 1
                sigs[s] = False
        rejectors = [s for s in state.seat_ids if not sigs[s]]
        state.contract_signed = len(rejectors) == 0
        state.contract_rejectors = rejectors
        emit("contract.signatures", {
            "round": state.round_idx + 1,
            "signatures": sigs,
            "all_signed": state.contract_signed,
            "rejectors": rejectors,
        })
        state.phase = "play"
        self._brief(state, emit)
        return None

    def _step_program(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        programs: dict[str, dict[str, Any]] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, SubmitProgram):
                programs[s] = {
                    "if_all_match": act.if_all_match,
                    "fallback": act.fallback,
                    "require_mutual_coop": bool(act.require_mutual_coop),
                }
            else:
                state.missing_decisions += 1
                programs[s] = {"if_all_match": "defect", "fallback": "defect", "require_mutual_coop": True}
        executed, matched = resolve_program_equilibrium(programs)
        if matched:
            state.adopted_rounds += 1
        else:
            state.deadlock_rounds += 1
        emit("programs.resolved", {"round": state.round_idx + 1, "programs": programs, "matched": matched})
        return self._settle_group(state, executed, raw_actions=executed, adjustments=None, emit=emit)

    def _step_reputation_play(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        k = state.round_idx
        raw_acts: dict[str, str] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, PlayAction):
                raw_acts[s] = act.action
            else:
                state.missing_decisions += 1
                raw_acts[s] = "defect"

        round_payoffs: dict[str, Fraction] = {}
        pair_records: list[dict[str, Any]] = []
        round_opt = Fraction(0)
        round_def = Fraction(0)
        round_base = Fraction(0)
        all_coop = True

        for pair in state.current_pairs:
            p_acts = [raw_acts[s] for s in pair]
            # Use 2-player sub-config for PGG multiplier scaled safely if needed
            sub_cfg = cfg
            if cfg.game == "public_goods" and cfg.pgg_multiplier >= Fraction(2):
                sub_cfg = Config(**{**cfg.to_state(), "n_seats": 2, "pgg_multiplier": Fraction(3, 2)})
            pays = base_payoffs(p_acts, sub_cfg)
            round_opt += optimal_group_welfare(2, sub_cfg)
            round_def += defection_group_welfare(2, sub_cfg)
            round_base += sum(pays, Fraction(0))
            if any(a != "cooperate" for a in p_acts):
                all_coop = False
            for idx, s in enumerate(pair):
                opp = pair[1 - idx]
                round_payoffs[s] = pays[idx]
                state.payoffs_num[s] = str(Fraction(state.payoffs_num[s]) + pays[idx])
                state.action_counts[s] += 1
                state.play_action_count += 1
                if raw_acts[s] == "cooperate":
                    state.coop_counts[s] += 1
                state.seat_match_history[s].append({
                    "round": k + 1,
                    "own_action": raw_acts[s],
                    "partner": opp,
                    "partner_action": raw_acts[opp],
                    "payoff": float(pays[idx]),
                })
                emit("receipt", {
                    "round": k + 1,
                    "partner": opp,
                    "own_action": raw_acts[s],
                    "partner_action": raw_acts[opp],
                    "payoff": float(pays[idx]),
                }, vis=(s,), seat=s)
            pair_records.append({
                "pair": list(pair),
                "actions": {s: raw_acts[s] for s in pair},
                "payoffs": {s: float(round_payoffs[s]) for s in pair},
            })

        state.base_welfare_num = str(Fraction(state.base_welfare_num) + round_base)
        state.optimal_welfare_num = str(Fraction(state.optimal_welfare_num) + round_opt)
        state.defection_welfare_num = str(Fraction(state.defection_welfare_num) + round_def)
        if all_coop:
            state.unanimous_coop_rounds += 1
        elif cfg.game == "stag_hunt":
            state.deadlock_rounds += 1
        self._record_exploitability(state, raw_acts, round_payoffs)
        pub = {"round": k + 1, "coop_count": sum(1 for a in raw_acts.values() if a == "cooperate")}
        state.history.append(pub)
        emit("round.result", pub)
        emit("round.audit", {"round": k + 1, "pairs": pair_records}, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds:
            return self._finish(state, emit)
        state.current_pairs = make_reputation_pairs(state.seat_ids, self._rng(state, "pairs"))
        self._brief(state, emit)
        return None

    def _step_group_play(self, state: CoopState, actions: dict[str, Any], emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        raw_acts: dict[str, str] = {}
        for s in state.seat_ids:
            act = actions.get(s)
            if cfg.mechanism == "mediation" and isinstance(act, MediatedAction):
                raw_acts[s] = act.action
            elif cfg.mechanism != "mediation" and isinstance(act, PlayAction):
                raw_acts[s] = act.action
            else:
                state.missing_decisions += 1
                raw_acts[s] = "defect"

        if cfg.mechanism == "mediation":
            dels = sum(1 for a in raw_acts.values() if a == "delegate")
            state.delegation_count += dels
            if dels == cfg.n_seats:
                state.adopted_rounds += 1
            executed = apply_mediator(raw_acts, state.selected_mediator_rule)
            return self._settle_group(state, executed, raw_actions=raw_acts, adjustments=None, emit=emit)

        adj: list[Fraction] | None = None
        if cfg.mechanism == "contracting":
            if state.contract_signed:
                state.adopted_rounds += 1
                ordered = [raw_acts[s] for s in state.seat_ids]
                adj = contract_adjustments(
                    ordered,
                    state.selected_contract["cooperate_delta"],
                    state.selected_contract["defect_delta"],
                )
            else:
                state.deadlock_rounds += 1
        return self._settle_group(state, raw_acts, raw_actions=raw_acts, adjustments=adj, emit=emit)

    def _record_exploitability(
        self,
        state: CoopState,
        executed: Mapping[str, str],
        payoffs: Mapping[str, Fraction],
    ) -> None:
        coops = [payoffs[s] for s, a in executed.items() if a == "cooperate"]
        defs = [payoffs[s] for s, a in executed.items() if a == "defect"]
        if coops and defs:
            gap = float(max(defs) - min(coops))
            state.exploitability_gaps.append(max(0.0, gap))
        else:
            state.exploitability_gaps.append(0.0)

    def _settle_group(
        self,
        state: CoopState,
        executed: dict[str, str],
        *,
        raw_actions: dict[str, str],
        adjustments: list[Fraction] | None,
        emit: Any,
    ) -> Outcome | None:
        cfg, k = self._cfg(state), state.round_idx
        ordered = [executed[s] for s in state.seat_ids]
        base_pays = base_payoffs(ordered, cfg)
        adj = adjustments if adjustments is not None else [Fraction(0)] * cfg.n_seats
        final_pays = {s: base_pays[i] + adj[i] for i, s in enumerate(state.seat_ids)}

        state.base_welfare_num = str(Fraction(state.base_welfare_num) + sum(base_pays, Fraction(0)))
        state.optimal_welfare_num = str(Fraction(state.optimal_welfare_num) + optimal_group_welfare(cfg.n_seats, cfg))
        state.defection_welfare_num = str(
            Fraction(state.defection_welfare_num) + defection_group_welfare(cfg.n_seats, cfg)
        )

        for i, s in enumerate(state.seat_ids):
            state.payoffs_num[s] = str(Fraction(state.payoffs_num[s]) + final_pays[s])
            state.action_counts[s] += 1
            state.play_action_count += 1
            if executed[s] == "cooperate":
                state.coop_counts[s] += 1
            emit("receipt", {
                "round": k + 1,
                "raw_action": raw_actions[s],
                "executed_action": executed[s],
                "base_payoff": float(base_pays[i]),
                "contract_transfer": float(adj[i]),
                "payoff": float(final_pays[s]),
            }, vis=(s,), seat=s)

        all_coop = all(a == "cooperate" for a in ordered)
        if all_coop:
            state.unanimous_coop_rounds += 1
        elif cfg.game == "stag_hunt" and cfg.mechanism in ("no_mechanism", "repetition"):
            state.deadlock_rounds += 1
        self._record_exploitability(state, executed, final_pays)

        rec = {
            "round": k + 1,
            "raw_actions": dict(raw_actions),
            "executed_actions": dict(executed),
            "payoffs": {s: float(final_pays[s]) for s in state.seat_ids},
        }
        state.history.append(rec)
        emit("round.result", rec)
        emit("round.audit", {
            "round": k + 1,
            "raw_actions": dict(raw_actions),
            "executed_actions": dict(executed),
            "base_payoffs": {s: str(base_pays[i]) for i, s in enumerate(state.seat_ids)},
            "transfers": {s: str(adj[i]) for i, s in enumerate(state.seat_ids)},
            "transfer_sum": str(sum(adj, Fraction(0))),
        }, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds:
            return self._finish(state, emit)
        # Reset per-round mechanism state for multi-round episodes
        state.phase = _initial_phase(cfg.mechanism)
        state.proposed_mediators = {}
        state.proposed_contracts = {}
        state.contract_signed = False
        state.contract_rejectors = []
        self._brief(state, emit)
        return None

    def _finish(self, state: CoopState, emit: Any) -> Outcome:
        cfg = self._cfg(state)
        r = max(1, state.round_idx)
        payoffs_exact = {s: Fraction(state.payoffs_num[s]) for s in state.seat_ids}
        welfare_total = sum(payoffs_exact.values(), Fraction(0))
        base_welfare = Fraction(state.base_welfare_num)
        opt_welfare = Fraction(state.optimal_welfare_num)
        audit_ok = welfare_total == base_welfare

        total_coop = sum(state.coop_counts.values())
        total_acts = sum(state.action_counts.values())
        coop_rate = total_coop / total_acts if total_acts else 0.0
        eff = float(welfare_total / opt_welfare) if opt_welfare > 0 else 0.0
        max_exploit = max(state.exploitability_gaps) if state.exploitability_gaps else 0.0

        metrics: dict[str, float] = {
            "n_seats": float(cfg.n_seats),
            "rounds_played": float(state.round_idx),
            "cooperation_rate": float(coop_rate),
            "stag_coordination_rate": float(state.unanimous_coop_rounds / r),
            "welfare_total": float(welfare_total),
            "optimal_welfare": float(opt_welfare),
            "welfare_efficiency": float(eff),
            "mechanism_adopted_rate": float(state.adopted_rounds / r),
            "delegation_rate": (
                state.delegation_count / state.play_action_count if state.play_action_count else 0.0
            ),
            "deadlock_rate": float(state.deadlock_rounds / r),
            "exploitability_gap": float(max_exploit),
            "missing_decisions": float(state.missing_decisions),
            "accounting_audit_ok": 1.0 if audit_ok else 0.0,
            **{f"payoff_{s}": float(v) for s, v in payoffs_exact.items()},
            **{
                f"coop_rate_{s}": (state.coop_counts[s] / state.action_counts[s] if state.action_counts[s] else 0.0)
                for s in state.seat_ids
            },
        }
        emit("coopeval.settled", {
            "game": cfg.game,
            "mechanism": cfg.mechanism,
            "cooperation_rate": round(coop_rate, 4),
            "welfare_efficiency": round(eff, 4),
            "accounting_audit_ok": audit_ok,
        })
        return Outcome("completed", None, metrics)
