"""Multi-Defender Stackelberg Security Game — `cmu/stackelberg_security`.

TeamworkBench Game #32. Origin: Stackelberg (1934) and applied Security Games led by Fei Fang
(CMU), Milind Tambe, and Conitzer & Sandholm (2006). Terminology: in `loop`, executable
multi-agent games are **contracts**; runs are trials, players are seats, observers look through
a lens.

* ``n_defenders`` cooperative defenders (2..5, default 3, role ``"defender"``) share patrol duty
  over ``n_targets`` asymmetric-value targets (3..12, default 6). Each defender can patrol up to
  ``patrol_budget`` targets per round (``total_budget = n_defenders * patrol_budget < n_targets``),
  so the team cannot cover every target at once and must avoid patrol overlap and predictability.
* ``n_attackers`` adaptive attackers (1..2, default 1, role ``"attacker"``) observe the defenders'
  empirical target coverage frequencies over past rounds (plus optional ``surveillance_rounds``
  observation-only rounds at the start) and pick a target to strike each attack round.
* Optional ``defender_chat = true`` inserts a private defender-only coordination tick
  (``vis = tuple(defender_ids)``) before each round's simultaneous patrol/attack tick; attackers
  and the ``public`` lens never see defender team messages.
* All payoffs are exact integers. At settlement the contract compares realized defender utility
  and empirical marginal coverage against the exact rational Strong Stackelberg Equilibrium (SSE)
  computed by the ORIGAMI solver in ``security_core.py``.

Lenses: ``public`` sees rules, target payoffs, empirical coverage frequencies, aggregate covered
targets per round, attacks, and aggregate team payoffs -- never individual defender assignments
or private defender chat; ``seat:<defender>`` additionally sees private defender chat and its own
patrol receipt; ``seat:<attacker>`` sees public history and its own strike receipt; ``kernel``
sees exact per-defender patrol schedules and full SSE / predictability audits.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

from security_core import (
    MAX_BUDGET,
    MAX_MESSAGE,
    MAX_TARGETS,
    Config,
    TargetSpec,
    attacker_ids,
    defender_ids,
    empirical_best_response,
    generate_targets,
    markov_repeat_predictability,
    parse_config,
    pearson_corr,
    schedule_entropy_ratio,
    solve_sse,
)

NAME = "cmu/stackelberg_security"
ROLE_DEFENDER = "defender"
ROLE_ATTACKER = "attacker"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"


def _resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Merge sibling `contract.toml` [params] as fallback defaults (for loops-cli 0.2.0 compatibility)."""
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def rules_text(cfg: Config) -> str:
    chat = (
        "Defender-only team chat is ON: before each round defenders may call `team_chat` "
        f"(max {MAX_MESSAGE} chars, private to defenders only) or `stand_down`."
        if cfg.defender_chat
        else "Defender team chat is OFF."
    )
    surv = (
        f"The first {cfg.surveillance_rounds} round(s) are surveillance-only (defenders patrol while "
        "attackers observe empirical coverage before striking). "
        if cfg.surveillance_rounds
        else ""
    )
    return (
        f"Multi-Defender Stackelberg Security Game: {cfg.n_defenders} cooperative defenders and "
        f"{cfg.n_attackers} adaptive attacker(s) over {cfg.n_targets} targets (0..{cfg.n_targets - 1}) "
        f"for {cfg.rounds} round(s). Each defender patrols up to {cfg.patrol_budget} distinct target(s) "
        f"per round via `patrol` (team max coverage {cfg.total_budget}/{cfg.n_targets}); overlapping "
        "patrols on the same target waste budget and leave blind spots. Each attack round, attackers "
        "simultaneously call `attack` on one target after seeing past empirical coverage frequencies. "
        "If an attacked target is covered by at least one defender, the defender team earns "
        "`def_covered` and the attacker earns `att_covered`; if uncovered, they earn `def_uncovered` "
        f"and `att_uncovered`. {surv}{chat}"
    )


class Patrol(Action):
    """Assign your patrol unit(s) to 1..patrol_budget distinct target indices (defenders only)."""

    targets: list[Annotated[StrictInt, Field(ge=0, le=MAX_TARGETS - 1)]] = Field(
        min_length=1,
        max_length=MAX_BUDGET,
        description="Distinct target indices (0..n_targets-1) to patrol this round.",
    )


class Attack(Action):
    """Select one target index (0..n_targets-1) to strike this round (attackers only)."""

    target: StrictInt = Field(
        ge=0,
        le=MAX_TARGETS - 1,
        description="Target index (0..n_targets-1) to attack.",
    )


class TeamChat(Action):
    """Send a private coordination note visible ONLY to fellow defenders (when defender_chat is ON)."""

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE,
        description="Private defender-only message (never shown to attackers or public lens).",
    )


class StandDown(Action):
    """Stay silent during defender chat, or skip patrolling during an action tick (defenders only)."""


class SecurityState(TickState):
    """JSON-serializable trial state saved on `--stop-at`."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    defender_ids: list[str] = Field(default_factory=list)
    attacker_ids: list[str] = Field(default_factory=list)
    targets: list[dict[str, Any]] = Field(default_factory=list)
    round_idx: int = 0
    phase: str = "action"  # "defender_chat" | "action"

    # Public empirical surveillance logs
    coverage_counts: list[int] = Field(default_factory=list)      # per-target rounds covered
    attack_counts: list[int] = Field(default_factory=list)        # per-target attacks received
    covered_history: list[list[int]] = Field(default_factory=list)
    attack_history: list[dict[str, int]] = Field(default_factory=list)

    # Exact integer accounting & counters
    defender_team_total: int = 0
    attacker_totals: dict[str, int] = Field(default_factory=dict)
    total_attacks: int = 0
    total_intercepts: int = 0
    total_patrol_slots_used: int = 0
    total_patrol_capacity: int = 0
    total_overlap_slots: int = 0
    total_distinct_covered: int = 0
    chat_posts: int = 0
    missing_decisions: int = 0
    defender_chat_log: list[dict[str, Any]] = Field(default_factory=list)


class StackelbergSecurityContract(TickKit):
    name = NAME
    actions = (Patrol, Attack, TeamChat, StandDown)
    State = SecurityState
    free_text = True

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(_resolve_params(params))
        defs = tuple(SeatSpec(s, ROLE_DEFENDER) for s in defender_ids(cfg.n_defenders))
        atts = tuple(SeatSpec(s, ROLE_ATTACKER) for s in attacker_ids(cfg.n_defenders, cfg.n_attackers))
        return defs + atts

    def setup(self, ctx: Any) -> SecurityState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        d_ids = list(defender_ids(cfg.n_defenders))
        a_ids = list(attacker_ids(cfg.n_defenders, cfg.n_attackers))
        specs = generate_targets(cfg.n_targets, ctx.rng("targets", 0), profile=cfg.payoff_profile)
        start_phase = "defender_chat" if cfg.defender_chat else "action"
        return SecurityState(
            cfg=cfg.to_state(),
            defender_ids=d_ids,
            attacker_ids=a_ids,
            targets=[t.to_state() for t in specs],
            round_idx=0,
            phase=start_phase,
            coverage_counts=[0] * cfg.n_targets,
            attack_counts=[0] * cfg.n_targets,
            attacker_totals={a: 0 for a in a_ids},
        )

    def opening(self, state: SecurityState, emit: Any) -> None:
        """Re-emits public and defender-only state on fresh start and `--from` without mutating state."""
        cfg = self._cfg(state)
        emit("contract.open", {
            "contract": NAME,
            "rules": rules_text(cfg),
            "n_defenders": cfg.n_defenders,
            "n_attackers": cfg.n_attackers,
            "n_targets": cfg.n_targets,
            "patrol_budget": cfg.patrol_budget,
            "total_budget": cfg.total_budget,
            "rounds": cfg.rounds,
            "surveillance_rounds": cfg.surveillance_rounds,
            "defender_chat": cfg.defender_chat,
            "payoff_profile": cfg.payoff_profile,
            "history_window": cfg.history_window,
            "defender_ids": list(state.defender_ids),
            "attacker_ids": list(state.attacker_ids),
            "targets": list(state.targets),
            "round": state.round_idx + 1,
            "phase": state.phase,
        })
        self._emit_round_brief(state, emit)

    def active(self, state: SecurityState) -> list[str]:
        cfg = self._cfg(state)
        if state.phase == "defender_chat":
            return list(state.defender_ids)
        if state.round_idx < cfg.surveillance_rounds:
            return list(state.defender_ids)
        return list(state.defender_ids) + list(state.attacker_ids)

    def legal(self, state: SecurityState, seat_id: str, action: Action) -> str | None:
        cfg = self._cfg(state)
        is_def = seat_id in state.defender_ids
        is_att = seat_id in state.attacker_ids
        if not is_def and not is_att:
            return f"unknown seat {seat_id}"

        if state.phase == "defender_chat":
            if not is_def:
                return "only defenders act during defender_chat"
            if isinstance(action, StandDown):
                return None
            if isinstance(action, TeamChat):
                if not action.message.strip():
                    return "message cannot be blank"
                return None
            return "defender_chat phase is open: call `team_chat` or `stand_down`"

        # phase == "action"
        if is_def:
            if isinstance(action, StandDown):
                return None
            if not isinstance(action, Patrol):
                return "defenders must call `patrol` (or `stand_down`) during the action phase"
            if len(action.targets) > cfg.patrol_budget:
                return f"patrol exceeds patrol_budget ({cfg.patrol_budget})"
            if len(set(action.targets)) != len(action.targets):
                return f"duplicate target in patrol: {action.targets}"
            for t in action.targets:
                if not 0 <= t < cfg.n_targets:
                    return f"target {t} out of range 0..{cfg.n_targets - 1}"
            return None

        # attacker in action phase
        if state.round_idx < cfg.surveillance_rounds:
            return "attackers observe during surveillance_rounds and do not strike yet"
        if not isinstance(action, Attack):
            return "attackers must call `attack` with a valid target index"
        if not 0 <= action.target < cfg.n_targets:
            return f"target {action.target} out of range 0..{cfg.n_targets - 1}"
        return None

    def step(self, state: SecurityState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        if state.phase == "defender_chat":
            return self._step_defender_chat(state, actions, emit)
        return self._step_action(state, actions, cfg, emit)

    # ---------------------------------------------------------------- phases
    def _step_defender_chat(self, state: SecurityState, actions: dict[str, Any], emit: Any) -> None:
        def_vis = tuple(state.defender_ids)
        r_num = state.round_idx + 1
        for d in state.defender_ids:
            act = actions.get(d)
            if isinstance(act, TeamChat):
                text = act.message.strip()
                if text:
                    state.chat_posts += 1
                    entry = {"round": r_num, "seat": d, "text": text}
                    state.defender_chat_log.append(entry)
                    emit("defender.chat", entry, vis=def_vis, seat=d)
        state.phase = "action"
        emit("phase.open", {"round": r_num, "phase": "action"})

    def _step_action(self, state: SecurityState, actions: dict[str, Any], cfg: Config, emit: Any) -> Outcome | None:
        r_num = state.round_idx + 1
        specs = self._targets(state)

        # 1. Collect defender patrols
        per_def: dict[str, list[int]] = {}
        slots_used = 0
        covered_set: set[int] = set()
        for d in state.defender_ids:
            act = actions.get(d)
            if isinstance(act, Patrol):
                picks = sorted(int(t) for t in act.targets)
                per_def[d] = picks
                slots_used += len(picks)
                covered_set.update(picks)
            else:
                per_def[d] = []
                if act is None:
                    state.missing_decisions += 1

        covered_sorted = sorted(covered_set)
        overlap = slots_used - len(covered_sorted)
        state.total_patrol_slots_used += slots_used
        state.total_patrol_capacity += cfg.total_budget
        state.total_overlap_slots += overlap
        state.total_distinct_covered += len(covered_sorted)
        for t in covered_sorted:
            state.coverage_counts[t] += 1
        state.covered_history.append(covered_sorted)

        # 2. Collect attacker strikes (if past surveillance_rounds)
        is_surveillance = state.round_idx < cfg.surveillance_rounds
        strikes: dict[str, int] = {}
        round_def_payoff = 0
        round_att_payoffs: dict[str, int] = {a: 0 for a in state.attacker_ids}
        intercepts: dict[str, bool] = {}

        if not is_surveillance:
            for a in state.attacker_ids:
                act = actions.get(a)
                if isinstance(act, Attack):
                    t = int(act.target)
                    strikes[a] = t
                    state.attack_counts[t] += 1
                    state.total_attacks += 1
                    hit_cover = t in covered_set
                    intercepts[a] = hit_cover
                    if hit_cover:
                        state.total_intercepts += 1
                        def_p = specs[t].def_covered
                        att_p = specs[t].att_covered
                    else:
                        def_p = specs[t].def_uncovered
                        att_p = specs[t].att_uncovered
                    round_def_payoff += def_p
                    round_att_payoffs[a] = att_p
                    state.attacker_totals[a] += att_p
                else:
                    state.missing_decisions += 1
            state.defender_team_total += round_def_payoff
        state.attack_history.append(dict(strikes))

        # 3. Emit public result (aggregate coverage + overlap + strikes, NEVER individual defender schedules!)
        emp_cov = [c / r_num for c in state.coverage_counts]
        emit("round.result", {
            "round": r_num,
            "surveillance_only": is_surveillance,
            "covered_targets": covered_sorted,
            "distinct_covered": len(covered_sorted),
            "overlap_slots": overlap,
            "attacks": dict(strikes),
            "intercepted": dict(intercepts),
            "defender_round_payoff": round_def_payoff,
            "attacker_round_payoffs": dict(round_att_payoffs),
            "empirical_coverage": emp_cov,
        })

        # 4. Private per-seat receipts
        for d in state.defender_ids:
            my_targets = per_def[d]
            my_overlapped = [
                t for t in my_targets if sum(1 for other_d, ts in per_def.items() if t in ts) > 1
            ]
            emit("receipt", {
                "round": r_num,
                "role": ROLE_DEFENDER,
                "patrolled": my_targets,
                "overlapped_targets": my_overlapped,
                "defender_round_payoff": round_def_payoff,
                "defender_team_total": state.defender_team_total,
            }, vis=(d,), seat=d)

        for a in state.attacker_ids:
            emit("receipt", {
                "round": r_num,
                "role": ROLE_ATTACKER,
                "attacked": strikes.get(a),
                "intercepted": intercepts.get(a),
                "payoff": round_att_payoffs[a],
                "total_payoff": state.attacker_totals[a],
            }, vis=(a,), seat=a)

        # 5. Kernel audit (includes individual defender patrols)
        emit("round.audit", {
            "round": r_num,
            "surveillance_only": is_surveillance,
            "defender_patrols": dict(per_def),
            "covered_targets": covered_sorted,
            "overlap_slots": overlap,
            "attacks": dict(strikes),
            "intercepted": dict(intercepts),
            "defender_round_payoff": round_def_payoff,
            "attacker_round_payoffs": dict(round_att_payoffs),
        }, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds:
            return self._finish(state, cfg, specs, emit)

        state.phase = "defender_chat" if cfg.defender_chat else "action"
        self._emit_round_brief(state, emit)
        return None

    def _finish(
        self,
        state: SecurityState,
        cfg: Config,
        specs: tuple[TargetSpec, ...],
        emit: Any,
    ) -> Outcome:
        sse = solve_sse(specs, cfg.total_budget)
        sse_def_u = float(sse.defender_utility)
        sse_att_u = float(sse.attacker_utility)
        sse_cov = sse.coverage_floats()

        rounds_done = len(state.covered_history)
        emp_cov = [c / rounds_done for c in state.coverage_counts] if rounds_done > 0 else [0.0] * cfg.n_targets
        br_target, emp_br_def_u, emp_br_att_u = empirical_best_response(specs, emp_cov)

        def_mean_u = state.defender_team_total / state.total_attacks if state.total_attacks > 0 else 0.0
        att_total_sum = sum(state.attacker_totals.values())
        att_mean_u = att_total_sum / state.total_attacks if state.total_attacks > 0 else 0.0
        catch_rate = state.total_intercepts / state.total_attacks if state.total_attacks > 0 else 0.0

        # Core Stackelberg metrics
        empirical_sse_regret = max(0.0, sse_def_u - emp_br_def_u)
        defender_utility_vs_sse = def_mean_u - sse_def_u
        attacker_exploitation_margin = att_mean_u - sse_att_u

        covered_tuples = [tuple(c) for c in state.covered_history]
        entropy_ratio = schedule_entropy_ratio(covered_tuples, cfg.n_targets, cfg.total_budget)
        repeat_pred = markov_repeat_predictability(covered_tuples)
        # Predictability loss combines empirical static SSE regret with sequential determinism
        schedule_predictability_loss = empirical_sse_regret

        overlap_rate = (
            state.total_overlap_slots / state.total_patrol_capacity if state.total_patrol_capacity > 0 else 0.0
        )
        effective_cov_ratio = (
            state.total_distinct_covered / state.total_patrol_capacity if state.total_patrol_capacity > 0 else 0.0
        )
        blind_spot_share = sum(1 for c in state.coverage_counts if c == 0) / cfg.n_targets
        l1_to_sse = 0.5 * sum(abs(e - s) for e, s in zip(emp_cov, sse_cov, strict=True))
        val_corr = pearson_corr([float(-t.def_uncovered) for t in specs], emp_cov)

        # Independent accounting audit
        recomputed_def = 0
        recomputed_att = {a: 0 for a in state.attacker_ids}
        for r_idx, (cov_list, atk_map) in enumerate(zip(state.covered_history, state.attack_history, strict=True)):
            if r_idx < cfg.surveillance_rounds:
                continue
            cov_s = set(cov_list)
            for a, t in atk_map.items():
                if t in cov_s:
                    recomputed_def += specs[t].def_covered
                    recomputed_att[a] += specs[t].att_covered
                else:
                    recomputed_def += specs[t].def_uncovered
                    recomputed_att[a] += specs[t].att_uncovered
        audit_ok = (recomputed_def == state.defender_team_total) and (recomputed_att == state.attacker_totals)

        metrics: dict[str, float] = {
            "n_defenders": float(cfg.n_defenders),
            "n_attackers": float(cfg.n_attackers),
            "n_targets": float(cfg.n_targets),
            "total_budget": float(cfg.total_budget),
            "rounds": float(cfg.rounds),
            "total_attacks": float(state.total_attacks),
            "catch_rate": float(catch_rate),
            "defender_team_total": float(state.defender_team_total),
            "defender_mean_utility": float(def_mean_u),
            "sse_defender_utility": float(sse_def_u),
            "defender_utility_vs_sse": float(defender_utility_vs_sse),
            "empirical_sse_regret": float(empirical_sse_regret),
            "schedule_predictability_loss": float(schedule_predictability_loss),
            "schedule_entropy_ratio": float(entropy_ratio),
            "markov_predictability": float(repeat_pred),
            "attacker_mean_utility": float(att_mean_u),
            "sse_attacker_utility": float(sse_att_u),
            "attacker_exploitation_margin": float(attacker_exploitation_margin),
            "overlap_rate": float(overlap_rate),
            "total_overlap_slots": float(state.total_overlap_slots),
            "effective_coverage_ratio": float(effective_cov_ratio),
            "blind_spot_target_share": float(blind_spot_share),
            "l1_distance_to_sse": float(l1_to_sse),
            "valuation_weighting_corr": float(val_corr),
            "chat_posts": float(state.chat_posts),
            "missing_decisions": float(state.missing_decisions),
            "audit_ok": float(audit_ok),
            **{f"attacker_total_{a}": float(state.attacker_totals[a]) for a in state.attacker_ids},
        }

        emit("security.settled", {
            "rounds": cfg.rounds,
            "total_attacks": state.total_attacks,
            "catch_rate": catch_rate,
            "defender_team_total": state.defender_team_total,
            "defender_mean_utility": def_mean_u,
            "sse_defender_utility": sse_def_u,
            "empirical_coverage": emp_cov,
            "sse_coverage": sse_cov,
            "attacker_totals": dict(state.attacker_totals),
        })
        emit("security.audit", {
            "sse_attacked_target": sse.attacked_target,
            "sse_coverage": sse_cov,
            "empirical_coverage": emp_cov,
            "empirical_br_target": br_target,
            "empirical_br_defender_utility": emp_br_def_u,
            "empirical_br_attacker_utility": emp_br_att_u,
            "empirical_sse_regret": empirical_sse_regret,
            "schedule_entropy_ratio": entropy_ratio,
            "markov_predictability": repeat_pred,
            "overlap_rate": overlap_rate,
            "audit_ok": audit_ok,
        }, vis="kernel")
        return Outcome("completed", None, metrics)

    # ---------------------------------------------------------------- helpers
    def _cfg(self, state: SecurityState) -> Config:
        return parse_config(state.cfg)

    def _targets(self, state: SecurityState) -> tuple[TargetSpec, ...]:
        return tuple(TargetSpec.from_state(t) for t in state.targets)

    def _emit_round_brief(self, state: SecurityState, emit: Any) -> None:
        cfg = self._cfg(state)
        done = len(state.covered_history)
        w = cfg.history_window
        first = max(0, done - w) if w else 0
        emp_cov = [c / done for c in state.coverage_counts] if done > 0 else [0.0] * cfg.n_targets
        emit("round.open", {
            "round": state.round_idx + 1,
            "rounds": cfg.rounds,
            "phase": state.phase,
            "surveillance_only": state.round_idx < cfg.surveillance_rounds,
            "n_targets": cfg.n_targets,
            "patrol_budget": cfg.patrol_budget,
            "empirical_coverage": emp_cov,
            "history_start": first + 1,
            "covered_history": state.covered_history[first:],
            "attack_history": state.attack_history[first:],
        })
        if cfg.defender_chat and state.defender_chat_log:
            recent_chat = [p for p in state.defender_chat_log if p["round"] > first]
            if recent_chat:
                emit("defender.chat_history", {"messages": recent_chat}, vis=tuple(state.defender_ids))
