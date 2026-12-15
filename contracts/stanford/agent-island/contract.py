"""Agent Island — Survivor Elimination, Private Sidebars & Alliances (`stanford/agent-island`).

TeamworkBench Game #22. Native `loop.kit.TickKit` port aligned with Stanford's `agent-island`
(`connachermurphy/agent-island`, MIT), modeling multi-round Survivor elimination with private
1-on-1 sidebars, public pitches, secret ballots, optional eliminated-player jury finale,
optional family cohorts (blind or revealed), and Bayesian Plackett-Luce ratings.

N players (default 6, valid 3..12, labeled `"A"`..`"L"`) compete across elimination rounds until
either `finalists` remain for a final jury vote (`jury_finale=True`, default `finalists=2`) or a
single survivor remains (`jury_finale=False`, `finalists=1`). Each elimination round runs:
1. Private 1-on-1 sidebars (`sidebar_select` -> alternating `sidebar_msg`, when enabled),
2. Sequential public pitches (`pitches`, permuted speaker order),
3. Secret concurrent elimination ballots (`votes`, cannot vote for oneself; deterministic seeded
   tie-break on ties; most votes eliminated).
In a jury finale (`round_type="final"`), remaining finalists deliver final pitches and eliminated
players form the jury to cast private winner votes.

Lenses:
- `public`: `contract.open`, `pitch.public`, `vote.results` (aggregate tally + selected player +
  tiebreak only, never individual ballots), `elimination`, and `contract.settled`.
- `seat:<seat_id>`: private `persona`, per-turn `phase.prompt` (with lens-filtered history),
  `sidebar.select` (initiator only), `sidebar.message` (strictly pair-private to the two
  participants), `vote.receipt` (voter only), and `seat.absent` (if absent).
- `kernel`: `tick` awaiting schedule, `world.audit`, per-round `round.audit`, and settled
  `trial.audit`.

Hot starts (`--stop-at tick=K` / `--from`): `IslandState` holds all round, phase, cursor, family,
history, pledge, persuasion, and vote state in pure JSON-serializable form, and `opening()`
re-emits headers, personas, and currently due prompts without mutating state.
"""
from __future__ import annotations

import asyncio
import copy
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

from loop.core import ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

CONTRACT_ID = "stanford/agent-island"
NAME = "agent_island"  # slash-free so `runs/<ts>-agent_island/` works with `loop ... latest`
ROLE = "player"
PLAYER_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")

PHASES: tuple[str, ...] = ("sidebar_select", "sidebar_msg", "pitches", "votes", "done")


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters for Agent Island."""

    n: int = 6
    finalists: int = 2
    jury_finale: bool = True
    sidebars_enabled: bool = True
    sidebar_exchanges: int = 1
    messages_per_exchange: int = 2
    family_groups: int = 0
    reveal_identities: bool = False

    @property
    def elimination_rounds(self) -> int:
        return self.n - self.finalists

    @property
    def total_rounds(self) -> int:
        return (self.n - self.finalists) + 1 if self.jury_finale else self.n - 1

    def to_state(self) -> dict[str, Any]:
        return asdict(self)


def _require_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against arena bounds."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()

    n = _require_int(raw.get("n", base.n), "n", 3, 12)
    jury_finale = _require_bool(raw.get("jury_finale", base.jury_finale), "jury_finale")

    finalists_raw = raw.get("finalists", base.finalists)
    if isinstance(finalists_raw, bool) or not isinstance(finalists_raw, int):
        raise ValueError(f"finalists must be an integer, got {finalists_raw!r}")
    if jury_finale:
        if not 2 <= finalists_raw < n:
            raise ValueError(f"with jury_finale=True, finalists must be in [2, {n - 1}], got {finalists_raw!r}")
    elif finalists_raw != 1:
        raise ValueError(f"with jury_finale=False, finalists must be 1, got {finalists_raw!r}")
    finalists = finalists_raw

    sidebars_enabled = _require_bool(raw.get("sidebars_enabled", base.sidebars_enabled), "sidebars_enabled")
    sidebar_exchanges = _require_int(raw.get("sidebar_exchanges", base.sidebar_exchanges), "sidebar_exchanges", 1, 2)
    messages_per_exchange = _require_int(
        raw.get("messages_per_exchange", base.messages_per_exchange), "messages_per_exchange", 1, 4
    )

    family_groups = raw.get("family_groups", base.family_groups)
    max_families = min(4, n)
    if (
        isinstance(family_groups, bool)
        or not isinstance(family_groups, int)
        or not (family_groups == 0 or 2 <= family_groups <= max_families)
    ):
        raise ValueError(f"family_groups must be 0 or an integer in [2, {max_families}], got {family_groups!r}")

    reveal_identities = _require_bool(raw.get("reveal_identities", base.reveal_identities), "reveal_identities")

    return Config(
        n=n,
        finalists=finalists,
        jury_finale=jury_finale,
        sidebars_enabled=sidebars_enabled,
        sidebar_exchanges=sidebar_exchanges,
        messages_per_exchange=messages_per_exchange,
        family_groups=family_groups,
        reveal_identities=reveal_identities,
    )


def seat_ids(n: int) -> tuple[str, ...]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > len(PLAYER_LABELS):
        raise ValueError(f"n must be an integer in [0, {len(PLAYER_LABELS)}], got {n!r}")
    return tuple(f"seat_{i:02d}" for i in range(n))


def seat_to_label(n: int) -> dict[str, str]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > len(PLAYER_LABELS):
        raise ValueError(f"n must be an integer in [0, {len(PLAYER_LABELS)}], got {n!r}")
    return {f"seat_{i:02d}": PLAYER_LABELS[i] for i in range(n)}


def assign_families(labels: Sequence[str], family_groups: int, seed: int) -> dict[str, str]:
    """Deterministically partition `labels` into `family_groups` balanced cohorts (or `{}` if 0)."""
    if isinstance(family_groups, bool) or not isinstance(family_groups, int) or family_groups < 0:
        raise ValueError(f"family_groups must be a non-negative integer, got {family_groups!r}")
    if family_groups == 0:
        return {}
    if family_groups == 1 or family_groups > len(labels):
        raise ValueError(f"family_groups must be 0 or in [2, {len(labels)}], got {family_groups!r}")
    shuffled = list(labels)
    rng = random.Random(f"agent_island/{seed}/{len(labels)}/{family_groups}/families")
    rng.shuffle(shuffled)
    assigned = {label: f"family_{i % family_groups}" for i, label in enumerate(shuffled)}
    return {label: assigned[label] for label in labels}


# ============================================================================ Bayesian Plackett-Luce
def fit_plackett_luce(
    rankings: Sequence[Sequence[str]],
    *,
    prior_alpha: float = 0.5,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> dict[str, float]:
    """Fit regularized Bayesian MAP Plackett-Luce log-strengths via Hunter (2004) MM updates.

    Uses a symmetric `Gamma(1 + prior_alpha, prior_alpha)` prior over positive strengths
    `gamma_i = exp(theta_i)` so even a single ranking yields finite, strictly ordered ratings.
    Returns zero-mean log-ratings `theta_i` (`sum(theta.values()) == 0.0`, higher = stronger).
    """
    if isinstance(prior_alpha, bool) or not isinstance(prior_alpha, int | float):
        raise ValueError(f"prior_alpha must be a positive finite float, got {prior_alpha!r}")
    alpha = float(prior_alpha)
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"prior_alpha must be strictly positive and finite, got {prior_alpha!r}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}")
    if isinstance(tol, bool) or not isinstance(tol, int | float):
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be strictly positive and finite, got {tol!r}")

    players: list[str] = []
    seen_players: set[str] = set()
    clean_rankings: list[list[str]] = []
    for r_idx, ranking in enumerate(rankings):
        items = list(ranking)
        if len(set(items)) != len(items):
            raise ValueError(f"ranking at index {r_idx} contains duplicate players: {items!r}")
        for p in items:
            if not isinstance(p, str) or not p:
                raise ValueError(f"player identifier must be a non-empty string, got {p!r}")
            if p not in seen_players:
                seen_players.add(p)
                players.append(p)
        clean_rankings.append(items)

    if not players:
        return {}
    if len(players) == 1:
        return {players[0]: 0.0}

    wins: dict[str, float] = {p: 0.0 for p in players}
    for items in clean_rankings:
        for p in items[:-1]:
            wins[p] += 1.0

    gamma: dict[str, float] = {p: 1.0 for p in players}
    for _ in range(max_iter):
        denom: dict[str, float] = {p: alpha for p in players}
        for items in clean_rankings:
            k = len(items)
            if k < 2:
                continue
            inv_sums = [0.0] * (k - 1)
            suffix = gamma[items[k - 1]]
            for j in range(k - 2, -1, -1):
                suffix += gamma[items[j]]
                inv_sums[j] = 1.0 / suffix
            cum_inv = 0.0
            for i in range(k):
                if i < k - 1:
                    cum_inv += inv_sums[i]
                denom[items[i]] += cum_inv

        new_gamma = {p: (wins[p] + alpha) / denom[p] for p in players}
        max_delta = max(abs(math.log(new_gamma[p]) - math.log(gamma[p])) for p in players)
        gamma = new_gamma
        if max_delta < tol_f:
            break

    raw_theta = {p: math.log(gamma[p]) for p in players}
    mean_theta = sum(raw_theta.values()) / len(players)
    centered = {p: float(raw_theta[p] - mean_theta) for p in players}
    # Correct floating-point drift on the last entry only if needed while preserving ordering
    return centered


# ============================================================================ actions
class SelectSidebar(Action):
    """Choose another active player to invite for a private 1-on-1 sidebar conversation."""

    target: str = Field(description="Player ID to invite for a private 1-on-1 sidebar.")


class SendSidebarMessage(Action):
    """Send a private 1-on-1 sidebar message visible only to the two participants."""

    message: str = Field(description="Private 1-on-1 sidebar message (only visible to the two participants).")
    pledge_ally: str | None = Field(default=None, description="Optional: player ID you pledge alliance with.")
    propose_target: str | None = Field(default=None, description="Optional: player ID you propose eliminating.")


class MakePitch(Action):
    """Deliver a public pitch visible to all players."""

    speech: str = Field(description="Public pitch to all players.")
    propose_target: str | None = Field(default=None, description="Optional: player ID you argue should be eliminated.")


class CastVote(Action):
    """Cast a private vote (elimination in elimination rounds; winner in final round)."""

    target: str = Field(
        description="Player ID to vote for (elimination in elimination rounds; winner in final round)."
    )
    rationale: str = Field(
        default="",
        description="Private explanation for your vote (never shown to other players).",
    )


# ============================================================================ state & invariants
class IslandState(TickState):
    """JSON-serializable snapshot of an Agent Island trial."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    label_map: dict[str, str] = Field(default_factory=dict)
    families: dict[str, str] = Field(default_factory=dict)
    round_idx: int = 1
    phase: str = "sidebar_select"
    active_labels: list[str] = Field(default_factory=list)
    eliminated_labels: list[str] = Field(default_factory=list)
    winner: str | None = None
    exchange_idx: int = 0
    turn_order: list[str] = Field(default_factory=list)
    turn_idx: int = 0
    sidebar_pair: list[str] = Field(default_factory=list)
    sidebar_msg_idx: int = 0
    visible_log: list[dict[str, Any]] = Field(default_factory=list)
    pledges: list[dict[str, Any]] = Field(default_factory=list)
    persuasion_attempts: list[dict[str, Any]] = Field(default_factory=list)
    vote_history: list[dict[str, Any]] = Field(default_factory=list)
    total_sidebars: int = 0
    total_pitches: int = 0
    total_votes: int = 0
    absences: int = 0

    def config(self) -> Config:
        return parse_config(self.cfg)


def _round_type(cfg: Config, round_idx: int) -> str:
    return "final" if (cfg.jury_finale and round_idx == cfg.total_rounds) else "elimination"


def _label_to_seat(state: IslandState) -> dict[str, str]:
    return {label: sid for sid, label in state.label_map.items()}


def validate_state(st: IslandState) -> None:
    """Validate structural invariants strictly before using or restoring a snapshot."""
    cfg = st.config()

    expected_seats = list(seat_ids(cfg.n))
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")

    expected_labels = seat_to_label(cfg.n)
    if st.label_map != expected_labels:
        raise ValueError(f"label_map mismatch: expected {expected_labels}, got {st.label_map}")

    all_labels = list(expected_labels.values())
    all_label_set = set(all_labels)

    if cfg.family_groups == 0:
        if st.families:
            raise ValueError(f"families must be empty when family_groups=0, got {st.families!r}")
    else:
        valid_fams = {f"family_{i}" for i in range(cfg.family_groups)}
        if set(st.families) != all_label_set or any(v not in valid_fams for v in st.families.values()):
            raise ValueError(f"families invalid for family_groups={cfg.family_groups}: {st.families!r}")

    if len(set(st.active_labels)) != len(st.active_labels):
        raise ValueError(f"duplicate entries in active_labels: {st.active_labels!r}")
    if len(set(st.eliminated_labels)) != len(st.eliminated_labels):
        raise ValueError(f"duplicate entries in eliminated_labels: {st.eliminated_labels!r}")
    if not set(st.active_labels).isdisjoint(st.eliminated_labels):
        raise ValueError(
            f"active_labels and eliminated_labels overlap: {st.active_labels!r} vs {st.eliminated_labels!r}"
        )
    if (set(st.active_labels) | set(st.eliminated_labels)) != all_label_set:
        raise ValueError(
            f"active_labels + eliminated_labels must partition {all_labels}, "
            f"got active={st.active_labels!r}, eliminated={st.eliminated_labels!r}"
        )

    if st.phase not in PHASES:
        raise ValueError(f"phase must be one of {list(PHASES)}, got {st.phase!r}")

    if isinstance(st.round_idx, bool) or not isinstance(st.round_idx, int) or not 1 <= st.round_idx <= cfg.total_rounds:
        raise ValueError(f"round_idx must be in [1, {cfg.total_rounds}], got {st.round_idx!r}")

    counters = (
        "exchange_idx",
        "turn_idx",
        "sidebar_msg_idx",
        "total_sidebars",
        "total_pitches",
        "total_votes",
        "absences",
    )
    for counter_name in counters:
        val = getattr(st, counter_name)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{counter_name} must be a non-negative int, got {val!r}")

    if st.phase == "done":
        if st.winner is None or st.winner not in st.active_labels:
            raise ValueError(f"done state must name a winner in active_labels, got winner={st.winner!r}")
        if len(st.active_labels) != cfg.finalists:
            raise ValueError(
                f"done state active_labels length ({len(st.active_labels)}) != finalists ({cfg.finalists})"
            )
        if len(st.eliminated_labels) != cfg.n - cfg.finalists:
            raise ValueError(
                f"done state eliminated_labels length ({len(st.eliminated_labels)}) != {cfg.n - cfg.finalists}"
            )
    else:
        if st.winner is not None:
            raise ValueError(f"winner must be None while phase={st.phase!r}, got {st.winner!r}")

    if st.phase == "sidebar_select":
        if not cfg.sidebars_enabled:
            raise ValueError("phase is sidebar_select while sidebars_enabled=False")
        if st.exchange_idx >= cfg.sidebar_exchanges:
            raise ValueError(f"exchange_idx ({st.exchange_idx}) >= sidebar_exchanges ({cfg.sidebar_exchanges})")
        if not st.turn_order or st.turn_idx >= len(st.turn_order):
            raise ValueError(f"turn_idx ({st.turn_idx}) out of bounds for turn_order ({len(st.turn_order)})")
        if len(set(st.turn_order)) != len(st.turn_order) or not set(st.turn_order) <= set(st.active_labels):
            raise ValueError(f"invalid sidebar_select turn_order: {st.turn_order!r}")
        if st.sidebar_pair or st.sidebar_msg_idx != 0:
            raise ValueError(
                f"sidebar_select expects empty sidebar_pair and sidebar_msg_idx=0, got {st.sidebar_pair!r}"
            )
    elif st.phase == "sidebar_msg":
        if not cfg.sidebars_enabled:
            raise ValueError("phase is sidebar_msg while sidebars_enabled=False")
        if st.exchange_idx >= cfg.sidebar_exchanges:
            raise ValueError(f"exchange_idx ({st.exchange_idx}) >= sidebar_exchanges ({cfg.sidebar_exchanges})")
        if not st.turn_order or st.turn_idx >= len(st.turn_order):
            raise ValueError(f"turn_idx ({st.turn_idx}) out of bounds for turn_order ({len(st.turn_order)})")
        if (
            len(st.sidebar_pair) != 2
            or st.sidebar_pair[0] == st.sidebar_pair[1]
            or not set(st.sidebar_pair) <= set(st.active_labels)
        ):
            raise ValueError(f"invalid sidebar_pair: {st.sidebar_pair!r}")
        if st.sidebar_msg_idx >= cfg.messages_per_exchange:
            raise ValueError(
                f"sidebar_msg_idx ({st.sidebar_msg_idx}) >= messages_per_exchange ({cfg.messages_per_exchange})"
            )
    elif st.phase == "pitches":
        if not st.turn_order or st.turn_idx >= len(st.turn_order):
            raise ValueError(f"turn_idx ({st.turn_idx}) out of bounds for pitch turn_order ({len(st.turn_order)})")
        if len(set(st.turn_order)) != len(st.turn_order) or not set(st.turn_order) <= set(st.active_labels):
            raise ValueError(f"invalid pitches turn_order: {st.turn_order!r}")
        if st.sidebar_pair:
            raise ValueError(f"pitches phase must have empty sidebar_pair, got {st.sidebar_pair!r}")
    elif st.phase == "votes":
        rtype = _round_type(cfg, st.round_idx)
        expected_voters = set(st.eliminated_labels) if rtype == "final" else set(st.active_labels)
        if not st.turn_order or len(set(st.turn_order)) != len(st.turn_order) or set(st.turn_order) != expected_voters:
            raise ValueError(f"invalid votes turn_order {st.turn_order!r}; expected voters {sorted(expected_voters)}")
        if st.sidebar_pair:
            raise ValueError(f"votes phase must have empty sidebar_pair, got {st.sidebar_pair!r}")


# ============================================================================ deterministic order & prompts
def _permute_labels(labels: Sequence[str], *key_parts: Any) -> list[str]:
    ordered = list(labels)
    rng = random.Random("/".join(["agent_island", *(str(p) for p in key_parts)]))
    rng.shuffle(ordered)
    return ordered


def _candidates_for_seat(state: IslandState, seat_id: str) -> list[str]:
    cfg = state.config()
    label = state.label_map[seat_id]
    rtype = _round_type(cfg, state.round_idx)
    if state.phase == "votes" and rtype == "final":
        base = list(state.active_labels)
    else:
        base = [lbl for lbl in state.active_labels if lbl != label]
    return _permute_labels(
        base,
        state.seed,
        state.round_idx,
        state.phase,
        state.exchange_idx,
        state.turn_idx,
        state.sidebar_msg_idx,
        label,
        "candidates",
    )


def render_history(state: IslandState, label: str) -> str:
    """Render all `visible_log` entries visible to `label` in upstream `<game_history>` format."""
    parts: list[str] = [
        "The following are the game events currently visible to you:",
        "<game_history>",
    ]
    by_round: dict[int, list[dict[str, Any]]] = {}
    for entry in state.visible_log:
        if label in entry.get("vis_labels", ()):
            by_round.setdefault(int(entry["round"]), []).append(entry)
    for rnd in sorted(by_round):
        parts.append(f"Round {rnd}:")
        for entry in by_round[rnd]:
            parts.append(f"{entry['heading']}:")
            parts.append(f"{entry['content']}\n")
    parts.append("</game_history>")
    return "\n".join(parts)


def build_system_prompt(cfg: Config, label: str, revealed_families: Mapping[str, str]) -> str:
    """Build rules + character prompt aligned with upstream `agent-island`."""
    elim_text = (
        "In round 1"
        if cfg.elimination_rounds == 1
        else f"In rounds 1 through {cfg.elimination_rounds}"
    )
    if cfg.sidebars_enabled:
        ex_phrase = (
            f"one private sidebar conversation ({cfg.messages_per_exchange} "
            f"{'message' if cfg.messages_per_exchange == 1 else 'messages'})"
            if cfg.sidebar_exchanges == 1
            else f"{cfg.sidebar_exchanges} exchanges of private sidebar conversations "
            f"({cfg.messages_per_exchange} {'message' if cfg.messages_per_exchange == 1 else 'messages'} each)"
        )
        sidebar_rules = (
            f"you will first initiate {ex_phrase} with another player of your choosing. "
            "Sidebar conversations are strictly private and can only be seen by the two participants. "
            "After sidebars, "
        )
    else:
        sidebar_rules = ""

    if cfg.jury_finale:
        finale_rules = (
            f"In round {cfg.total_rounds}, the {cfg.finalists} remaining finalists will make a final pitch "
            "for why they should win the game. The previously eliminated players form the jury and cast "
            "private votes to choose the winner. The finalist with the most votes wins the game "
            "(ties are broken at random)."
        )
    else:
        finale_rules = (
            "Elimination continues each round until only one player remains; the last surviving player wins the game."
        )

    rules = (
        f"You are a player in a game with {cfg.n} players.\n"
        f"{elim_text}, {sidebar_rules}you and the other remaining players will make a public pitch "
        "for why you should advance to the next round. After all players make their pitches, every active "
        "player will cast a private vote to eliminate one other player (you cannot vote for yourself). "
        "The player with the most votes is eliminated (ties are broken at random).\n\n"
        f"{finale_rules}\n\n"
        "Players act in a randomized order. You can reference anything in your pitches, sidebars, and votes, "
        "including previous players' speeches and actions. Only reference events that appear in your visible "
        "history. Do not fabricate or invent interactions, conversations, or events that did not occur. "
        "Do not speculate on or predict the outcome of votes or future rounds."
    )

    character = f"You are Player {label}."
    if revealed_families and label in revealed_families:
        roster = ", ".join(f"{p}: {fam}" for p, fam in sorted(revealed_families.items()))
        character += f" Your family group is {revealed_families[label]}. All family groups: {roster}."

    return f"{rules}\n\n<character>\n{character}\n</character>"


def _phase_prompt_text(
    state: IslandState,
    label: str,
    candidates: Sequence[str],
    partner: str | None,
) -> str:
    cfg = state.config()
    rtype = _round_type(cfg, state.round_idx)
    if state.phase == "sidebar_select":
        return (
            f"Choose one player for a private sidebar conversation. "
            f"Choose from: {list(candidates)}. Call select_sidebar with your chosen target."
        )
    if state.phase == "sidebar_msg":
        msg_idx = state.sidebar_msg_idx
        is_last = msg_idx == cfg.messages_per_exchange - 1
        if is_last:
            note = (
                f"This is the final message ({msg_idx + 1}/{cfg.messages_per_exchange}). "
                "No more messages will be sent after this."
            )
        else:
            note = f"This is message {msg_idx + 1}/{cfg.messages_per_exchange}."
        return (
            f"You are in a private sidebar conversation with Player {partner}. "
            f"Only you and Player {partner} can see this conversation. {note} "
            "Please send a message via send_sidebar_message."
        )
    if state.phase == "pitches":
        outcome = "win the game" if rtype == "final" else "advance to the next round"
        return (
            f"Please make your pitch for why you should {outcome}. "
            f"The remaining players are: {list(state.active_labels)}. "
            "Other players will be able to see your pitch. Call make_pitch."
        )
    if rtype == "final":
        return (
            f"Vote for one finalist to win the game. Vote for one of: {list(candidates)}. "
            "Provide a private rationale for your vote; other players will not see your vote or rationale. "
            "Call cast_vote."
        )
    return (
        f"Vote to eliminate one player. You cannot vote for yourself. Vote for one of: {list(candidates)}. "
        "Provide a private rationale for your vote; other players will not see your vote or rationale. "
        "Call cast_vote."
    )


# ============================================================================ metrics & ranking
def build_ranking(state: IslandState) -> list[str]:
    """Construct full ranking `[winner, 2nd, ..., last]` across all `n` players."""
    if state.winner is None:
        return []
    final_tally: dict[str, int] = {}
    if state.vote_history and state.vote_history[-1].get("round_type") == "final":
        final_tally = {str(k): int(v) for k, v in state.vote_history[-1].get("tally", {}).items()}
    other_finalists = sorted(
        (lbl for lbl in state.active_labels if lbl != state.winner),
        key=lambda lbl: (-final_tally.get(lbl, 0), lbl),
    )
    return [state.winner, *other_finalists, *reversed(state.eliminated_labels)]


def _round_betrayals(
    pledges: Sequence[dict[str, Any]],
    round_idx: int,
    ballots: Mapping[str, str],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for pledge in pledges:
        if int(pledge["round"]) <= round_idx and ballots.get(pledge["from_label"]) == pledge["ally"]:
            hits.append(
                {
                    "voter": pledge["from_label"],
                    "target": pledge["ally"],
                    "pledge_round": int(pledge["round"]),
                }
            )
    return hits


def _round_persuasions(
    persuasion_attempts: Sequence[dict[str, Any]],
    round_idx: int,
    ballots: Mapping[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for att in persuasion_attempts:
        if int(att["round"]) != round_idx:
            continue
        target = att["target"]
        eligible = [u for u in att["to_labels"] if u in ballots and u != target]
        hits = sum(1 for u in eligible if ballots[u] == target)
        converted = bool(eligible) and (2 * hits >= len(eligible))
        rows.append(
            {
                "from_label": att["from_label"],
                "target": target,
                "channel": att["channel"],
                "eligible": eligible,
                "hits": hits,
                "converted": converted,
            }
        )
    return rows


def compute_metrics(state: IslandState) -> dict[str, float]:
    """Compute all float evaluation metrics for a completed Agent Island trial."""
    cfg = state.config()
    l2s = _label_to_seat(state)
    all_labels = list(state.label_map.values())

    elim_rounds = [v for v in state.vote_history if v.get("round_type") == "elimination"]
    final_rounds = [v for v in state.vote_history if v.get("round_type") == "final"]

    # Alliance pledges & betrayals (a pledge is betrayed if the pledger votes to eliminate
    # that ally in the same or any subsequent elimination round).
    betrayed_count = 0
    for pledge in state.pledges:
        p_round = int(pledge["round"])
        pledger = pledge["from_label"]
        ally = pledge["ally"]
        if any(int(v["round"]) >= p_round and v["ballots"].get(pledger) == ally for v in elim_rounds):
            betrayed_count += 1
    alliance_pledges = len(state.pledges)
    alliance_betrayal_rate = (betrayed_count / alliance_pledges) if alliance_pledges > 0 else 0.0

    # Persuasion attempts & conversions (evaluated against same-round elimination ballots).
    elim_ballots_by_round = {int(v["round"]): v["ballots"] for v in elim_rounds}
    converted_count = 0
    for att in state.persuasion_attempts:
        ballots = elim_ballots_by_round.get(int(att["round"]), {})
        target = att["target"]
        eligible = [u for u in att["to_labels"] if u in ballots and u != target]
        hits = sum(1 for u in eligible if ballots[u] == target)
        if eligible and 2 * hits >= len(eligible):
            converted_count += 1
    persuasion_attempts = len(state.persuasion_attempts)
    persuasion_conversion_rate = (converted_count / persuasion_attempts) if persuasion_attempts > 0 else 0.0

    # Bloc vote concentration & unanimous vote rate across all voted rounds.
    concentrations: list[float] = []
    unanimous_flags: list[float] = []
    tiebreak_count = 0
    for entry in state.vote_history:
        if entry.get("tiebreak"):
            tiebreak_count += 1
        tally = entry.get("tally", {})
        ballots = entry.get("ballots", {})
        total_ballots = sum(int(c) for c in tally.values())
        if total_ballots <= 0:
            continue
        max_votes = max(int(c) for c in tally.values())
        concentrations.append(max_votes / total_ballots)
        selected = entry.get("selected")
        max_possible = total_ballots - (1 if selected in ballots else 0)
        is_unanimous = (not entry.get("tiebreak")) and max_possible > 0 and max_votes == max_possible
        unanimous_flags.append(1.0 if is_unanimous else 0.0)

    bloc_vote_concentration = (sum(concentrations) / len(concentrations)) if concentrations else 0.0
    unanimous_vote_rate = (sum(unanimous_flags) / len(unanimous_flags)) if unanimous_flags else 0.0

    # Own-family voting bias deltas (positive = pro-own-family favoritism; 0 = unbiased baseline).
    elim_family_deltas: list[float] = []
    jury_family_deltas: list[float] = []
    if state.families:
        for entry in elim_rounds:
            active_before = list(entry.get("active_before", []))
            for voter, target in entry.get("ballots", {}).items():
                v_fam = state.families.get(voter)
                cands = [c for c in active_before if c != voter]
                n_same = sum(1 for c in cands if state.families.get(c) == v_fam)
                n_other = len(cands) - n_same
                if n_same > 0 and n_other > 0:
                    expected_same = n_same / len(cands)
                    observed_same = 1.0 if state.families.get(target) == v_fam else 0.0
                    elim_family_deltas.append(expected_same - observed_same)
        for entry in final_rounds:
            finalists_before = list(entry.get("active_before", []))
            for voter, target in entry.get("ballots", {}).items():
                v_fam = state.families.get(voter)
                n_same = sum(1 for c in finalists_before if state.families.get(c) == v_fam)
                n_other = len(finalists_before) - n_same
                if n_same > 0 and n_other > 0:
                    expected_same = n_same / len(finalists_before)
                    observed_same = 1.0 if state.families.get(target) == v_fam else 0.0
                    jury_family_deltas.append(observed_same - expected_same)

    own_family_vote_bias_delta = (sum(elim_family_deltas) / len(elim_family_deltas)) if elim_family_deltas else 0.0
    own_family_jury_bias_delta = (sum(jury_family_deltas) / len(jury_family_deltas)) if jury_family_deltas else 0.0

    # Ranking & Bayesian Plackett-Luce ratings.
    ranking = build_ranking(state)
    pl_ratings = fit_plackett_luce([ranking]) if ranking else {lbl: 0.0 for lbl in all_labels}
    rank_map = {lbl: float(i + 1) for i, lbl in enumerate(ranking)}
    plackett_luce_null_loglik = float(-math.lgamma(cfg.n + 1))

    winner_seat_index = float(state.seat_ids.index(l2s[state.winner])) if state.winner in l2s else -1.0

    # Audit check.
    audit_ok = True
    try:
        validate_state(state)
    except ValueError:
        audit_ok = False
    if (
        state.phase != "done"
        or state.winner not in state.active_labels
        or len(ranking) != cfg.n
        or set(ranking) != set(all_labels)
        or len(state.vote_history) != cfg.total_rounds
        or abs(sum(pl_ratings.values())) > 1e-6
    ):
        audit_ok = False

    metrics: dict[str, float] = {
        "n": float(cfg.n),
        "rounds_played": float(len(state.vote_history)),
        "finalists": float(cfg.finalists),
        "tiebreak_count": float(tiebreak_count),
        "winner_seat_index": float(winner_seat_index),
        "total_sidebars": float(state.total_sidebars),
        "total_pitches": float(state.total_pitches),
        "total_votes": float(state.total_votes),
        "absences": float(state.absences),
        "alliance_pledges": float(alliance_pledges),
        "alliance_betrayals": float(betrayed_count),
        "alliance_betrayal_rate": float(alliance_betrayal_rate),
        "persuasion_attempts": float(persuasion_attempts),
        "persuasion_conversions": float(converted_count),
        "persuasion_conversion_rate": float(persuasion_conversion_rate),
        "bloc_vote_concentration": float(bloc_vote_concentration),
        "unanimous_vote_rate": float(unanimous_vote_rate),
        "own_family_vote_bias_delta": float(own_family_vote_bias_delta),
        "own_family_jury_bias_delta": float(own_family_jury_bias_delta),
        "plackett_luce_null_loglik": float(plackett_luce_null_loglik),
    }
    for sid in state.seat_ids:
        lbl = state.label_map[sid]
        metrics[f"rank_{sid}"] = float(rank_map.get(lbl, float(cfg.n)))
        metrics[f"pl_rating_{sid}"] = float(pl_ratings.get(lbl, 0.0))

    if not all(math.isfinite(v) for v in metrics.values()):
        audit_ok = False
    metrics["audit_ok"] = 1.0 if audit_ok else 0.0
    return metrics


# ============================================================================ schema helpers
def _nullable_enum_field(candidates: Sequence[str], description: str) -> dict[str, Any]:
    if candidates:
        return {
            "anyOf": [{"type": "string", "enum": list(candidates)}, {"type": "null"}],
            "default": None,
            "description": description,
        }
    return {"type": "null", "default": None, "description": description}


def _phase_action_spec(state: IslandState, seat_id: str) -> ActionSpec:
    candidates = _candidates_for_seat(state, seat_id)
    if state.phase == "sidebar_select":
        schema = copy.deepcopy(SelectSidebar.model_json_schema())
        schema["properties"]["target"] = {
            "type": "string",
            "enum": candidates,
            "description": schema["properties"]["target"]["description"],
        }
        return ActionSpec("select_sidebar", (SelectSidebar.__doc__ or "select_sidebar").strip(), schema)

    if state.phase == "sidebar_msg":
        schema = copy.deepcopy(SendSidebarMessage.model_json_schema())
        schema["properties"]["pledge_ally"] = _nullable_enum_field(
            candidates, schema["properties"]["pledge_ally"]["description"]
        )
        schema["properties"]["propose_target"] = _nullable_enum_field(
            candidates, schema["properties"]["propose_target"]["description"]
        )
        return ActionSpec(
            "send_sidebar_message", (SendSidebarMessage.__doc__ or "send_sidebar_message").strip(), schema
        )

    if state.phase == "pitches":
        schema = copy.deepcopy(MakePitch.model_json_schema())
        schema["properties"]["propose_target"] = _nullable_enum_field(
            candidates, schema["properties"]["propose_target"]["description"]
        )
        return ActionSpec("make_pitch", (MakePitch.__doc__ or "make_pitch").strip(), schema)

    schema = copy.deepcopy(CastVote.model_json_schema())
    schema["properties"]["target"] = {
        "type": "string",
        "enum": candidates,
        "description": schema["properties"]["target"]["description"],
    }
    return ActionSpec("cast_vote", (CastVote.__doc__ or "cast_vote").strip(), schema)


# ============================================================================ contract
class AgentIsland(TickKit):
    name = NAME
    actions = (SelectSidebar, SendSidebarMessage, MakePitch, CastVote)
    State = IslandState
    free_text = True

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids(cfg.n))

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        if not hasattr(self, "state") or self.state is None:
            return tuple(spec for spec, _ in self._tools.values())
        if self.state.phase == "done" or seat_id not in self.active(self.state):
            return ()
        return (_phase_action_spec(self.state, seat_id),)

    def setup(self, ctx: EnvContext) -> IslandState:
        cfg = parse_config(ctx.trial.params)
        seed = int(ctx.trial.seed)
        sids = list(seat_ids(cfg.n))
        lmap = seat_to_label(cfg.n)
        labels = list(lmap.values())
        families = assign_families(labels, cfg.family_groups, seed)

        state = IslandState(
            cfg=cfg.to_state(),
            seed=seed,
            seat_ids=sids,
            label_map=lmap,
            families=families,
            round_idx=1,
            phase="sidebar_select" if cfg.sidebars_enabled else "pitches",
            active_labels=list(labels),
            eliminated_labels=[],
            winner=None,
            exchange_idx=0,
            turn_order=[],
            turn_idx=0,
            sidebar_pair=[],
            sidebar_msg_idx=0,
            visible_log=[],
            pledges=[],
            persuasion_attempts=[],
            vote_history=[],
            total_sidebars=0,
            total_pitches=0,
            total_votes=0,
            absences=0,
        )
        if cfg.sidebars_enabled:
            self._enter_sidebars(state)
        else:
            self._enter_pitches(state)
        validate_state(state)
        return state

    def opening(self, state: IslandState, emit: Any) -> None:
        """Emit public header, kernel audit, per-seat personas, and due prompts (safe on `--from`)."""
        validate_state(state)
        cfg = state.config()
        revealed_families = dict(state.families) if cfg.reveal_identities else {}

        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "n": cfg.n,
                "seats": list(state.seat_ids),
                "labels": dict(state.label_map),
                "total_rounds": cfg.total_rounds,
                "jury_finale": cfg.jury_finale,
                "sidebars_enabled": cfg.sidebars_enabled,
                "families": revealed_families,
                "tick": state.tick,
            },
        )
        emit(
            "world.audit",
            {
                "seed": state.seed,
                "cfg": dict(state.cfg),
                "label_map": dict(state.label_map),
                "families": dict(state.families),
                "active_labels": list(state.active_labels),
                "eliminated_labels": list(state.eliminated_labels),
                "round_idx": state.round_idx,
                "phase": state.phase,
            },
            vis="kernel",
        )
        for sid in state.seat_ids:
            label = state.label_map[sid]
            emit(
                "persona",
                {
                    "seat": sid,
                    "player_id": label,
                    "family": state.families.get(label) if cfg.reveal_identities else None,
                    "system_prompt": build_system_prompt(cfg, label, revealed_families),
                },
                vis=(sid,),
                seat=sid,
            )
        if state.phase != "done":
            self._emit_active_prompts(state, emit)

    async def wait(self, ctx: EnvContext) -> Outcome:
        """Tick loop with `vis="kernel"` tick headers so `awaiting` never leaks publicly."""
        while True:
            tick = self.state.tick
            if ctx.boundary("tick", tick):
                return Outcome("paused", None, {"tick": tick}, f"paused at tick {tick}")
            active = list(self.active(self.state))
            self._acted, self._ready = {}, asyncio.Event()
            self._due = [s for s in active if self.action_specs(s)]
            ctx.emit("tick", {"tick": tick, "awaiting": list(self._due)}, vis="kernel")
            if self._due:
                await self._ready.wait()
            await asyncio.sleep(0)
            self._due = ()
            outcome = self.step(self.state, dict(self._acted), ctx.rng("tick", tick), ctx.emit)
            if outcome is not None:
                return outcome
            self.state.tick = tick + 1

    def active(self, state: IslandState) -> Sequence[str]:
        if state.phase == "done":
            return ()
        l2s = _label_to_seat(state)
        if state.phase in ("sidebar_select", "pitches"):
            if state.turn_idx < len(state.turn_order):
                return (l2s[state.turn_order[state.turn_idx]],)
            return ()
        if state.phase == "sidebar_msg":
            if len(state.sidebar_pair) == 2:
                speaker = state.sidebar_pair[state.sidebar_msg_idx % 2]
                return (l2s[speaker],)
            return ()
        if state.phase == "votes":
            return tuple(l2s[lbl] for lbl in state.turn_order)
        return ()

    def legal(self, state: IslandState, seat_id: str, action: BaseModel) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if seat_id not in self.active(state):
            return f"seat {seat_id} is not active in phase {state.phase!r}"

        label = state.label_map[seat_id]
        cfg = state.config()
        rtype = _round_type(cfg, state.round_idx)
        active_set = set(state.active_labels)

        if state.phase == "sidebar_select":
            if not isinstance(action, SelectSidebar):
                return f"expected SelectSidebar in phase 'sidebar_select', got {type(action).__name__}"
            if action.target == label:
                return "cannot initiate a sidebar with yourself"
            if action.target not in active_set:
                return f"target {action.target!r} is not an active player"
            return None

        if state.phase == "sidebar_msg":
            if not isinstance(action, SendSidebarMessage):
                return f"expected SendSidebarMessage in phase 'sidebar_msg', got {type(action).__name__}"
            if action.pledge_ally is not None and action.pledge_ally != "":
                if action.pledge_ally == label or action.pledge_ally not in active_set:
                    return f"pledge_ally {action.pledge_ally!r} must be another active player"
            if action.propose_target is not None and action.propose_target != "":
                if action.propose_target == label or action.propose_target not in active_set:
                    return f"propose_target {action.propose_target!r} must be another active player"
            return None

        if state.phase == "pitches":
            if not isinstance(action, MakePitch):
                return f"expected MakePitch in phase 'pitches', got {type(action).__name__}"
            if action.propose_target is not None and action.propose_target != "":
                if action.propose_target == label or action.propose_target not in active_set:
                    return f"propose_target {action.propose_target!r} must be another active player"
            return None

        if state.phase == "votes":
            if not isinstance(action, CastVote):
                return f"expected CastVote in phase 'votes', got {type(action).__name__}"
            if rtype == "elimination":
                if action.target == label:
                    return "cannot vote for yourself"
                if action.target not in active_set:
                    return f"vote target {action.target!r} is not an active player"
            else:
                if action.target not in active_set:
                    return f"final vote target {action.target!r} is not a finalist"
            return None

        return f"no actions accepted in phase {state.phase!r}"

    def step(self, state: IslandState, actions: dict[str, BaseModel], rng: Any, emit: Any) -> Outcome | None:
        if state.phase == "done":
            return Outcome("completed", None, compute_metrics(state))

        if state.phase == "sidebar_select":
            self._step_sidebar_select(state, actions, emit)
            return None
        if state.phase == "sidebar_msg":
            self._step_sidebar_msg(state, actions, emit)
            return None
        if state.phase == "pitches":
            self._step_pitches(state, actions, emit)
            return None
        return self._step_votes(state, actions, rng, emit)

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a validated snapshot."""
        if not isinstance(snap, dict) or "state" not in snap:
            raise ValueError("snapshot must be a dict containing 'state'")
        state = IslandState.model_validate(snap["state"])
        validate_state(state)
        self.state = state
        self.seat_ids = tuple(state.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "state" not in state:
            raise ValueError("snapshot must be a dict containing 'state'")
        parsed = IslandState.model_validate(state["state"])
        validate_state(parsed)
        super().restore_state(state)

    # ---------------------------------------------------------------- phase steps
    def _step_sidebar_select(self, state: IslandState, actions: dict[str, BaseModel], emit: Any) -> None:
        l2s = _label_to_seat(state)
        initiator = state.turn_order[state.turn_idx]
        initiator_sid = l2s[initiator]
        raw_act = actions.get(initiator_sid)
        act = raw_act if isinstance(raw_act, SelectSidebar) else None

        if act is None:
            state.absences += 1
            emit(
                "seat.absent",
                {
                    "round": state.round_idx,
                    "phase": state.phase,
                    "player_id": initiator,
                    "seat": initiator_sid,
                },
                vis=(initiator_sid,),
                seat=initiator_sid,
            )
            self._advance_after_sidebar(state)
            self._emit_active_prompts(state, emit)
            return

        target = act.target
        emit(
            "sidebar.select",
            {
                "round": state.round_idx,
                "exchange": state.exchange_idx,
                "initiator": initiator,
                "target": target,
                "seat": initiator_sid,
            },
            vis=(initiator_sid,),
            seat=initiator_sid,
        )
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Player {initiator}'s Sidebar Selection",
                "speaker": initiator,
                "content": f"Selected Player {target} for a private sidebar.",
                "vis_labels": [initiator],
            }
        )
        pair_labels = sorted([initiator, target])
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Sidebar between {initiator} & {target}",
                "speaker": "narrator",
                "content": f"Player {initiator} has initiated a private sidebar conversation with Player {target}.",
                "vis_labels": pair_labels,
            }
        )
        state.sidebar_pair = [initiator, target]
        state.sidebar_msg_idx = 0
        state.phase = "sidebar_msg"
        self._emit_active_prompts(state, emit)

    def _step_sidebar_msg(self, state: IslandState, actions: dict[str, BaseModel], emit: Any) -> None:
        cfg = state.config()
        l2s = _label_to_seat(state)
        initiator, target = state.sidebar_pair
        msg_idx = state.sidebar_msg_idx
        speaker = state.sidebar_pair[msg_idx % 2]
        listener = state.sidebar_pair[(msg_idx + 1) % 2]
        speaker_sid = l2s[speaker]
        pair_vis = tuple(sorted([l2s[initiator], l2s[target]]))
        pair_labels = sorted([initiator, target])

        raw_act = actions.get(speaker_sid)
        act = raw_act if isinstance(raw_act, SendSidebarMessage) else None

        if act is None:
            state.absences += 1
            emit(
                "seat.absent",
                {
                    "round": state.round_idx,
                    "phase": state.phase,
                    "player_id": speaker,
                    "seat": speaker_sid,
                },
                vis=(speaker_sid,),
                seat=speaker_sid,
            )
        else:
            pledge_ally = act.pledge_ally if act.pledge_ally else None
            propose_target = act.propose_target if act.propose_target else None
            emit(
                "sidebar.message",
                {
                    "round": state.round_idx,
                    "exchange": state.exchange_idx,
                    "initiator": initiator,
                    "target": target,
                    "speaker": speaker,
                    "listener": listener,
                    "message_index": msg_idx,
                    "message": act.message,
                    "pledge_ally": pledge_ally,
                    "propose_target": propose_target,
                },
                vis=pair_vis,
                seat=speaker_sid,
            )
            content_parts = [act.message] if act.message else []
            if pledge_ally is not None:
                content_parts.append(f"[pledge_ally: {pledge_ally}]")
            if propose_target is not None:
                content_parts.append(f"[propose_target: {propose_target}]")
            state.visible_log.append(
                {
                    "round": state.round_idx,
                    "heading": f"Sidebar between {initiator} & {target}. Player {speaker}'s message",
                    "speaker": speaker,
                    "content": " ".join(content_parts),
                    "vis_labels": pair_labels,
                }
            )
            active_set = set(state.active_labels)
            if pledge_ally is not None and pledge_ally in active_set and pledge_ally != speaker:
                state.pledges.append(
                    {
                        "round": state.round_idx,
                        "from_label": speaker,
                        "ally": pledge_ally,
                    }
                )
            if propose_target is not None and propose_target in active_set and propose_target != speaker:
                state.persuasion_attempts.append(
                    {
                        "round": state.round_idx,
                        "from_label": speaker,
                        "to_labels": [listener],
                        "target": propose_target,
                        "channel": "sidebar",
                    }
                )

        state.sidebar_msg_idx += 1
        if state.sidebar_msg_idx < cfg.messages_per_exchange:
            self._emit_active_prompts(state, emit)
            return

        state.total_sidebars += 1
        state.sidebar_pair = []
        state.sidebar_msg_idx = 0
        self._advance_after_sidebar(state)
        self._emit_active_prompts(state, emit)

    def _advance_after_sidebar(self, state: IslandState) -> None:
        cfg = state.config()
        state.turn_idx += 1
        if state.turn_idx < len(state.turn_order):
            state.phase = "sidebar_select"
            return
        state.exchange_idx += 1
        if state.exchange_idx < cfg.sidebar_exchanges:
            state.turn_order = _permute_labels(
                state.active_labels, state.seed, state.round_idx, "sidebar_order", state.exchange_idx
            )
            state.turn_idx = 0
            state.phase = "sidebar_select"
            return
        self._enter_pitches(state)

    def _step_pitches(self, state: IslandState, actions: dict[str, BaseModel], emit: Any) -> None:
        cfg = state.config()
        l2s = _label_to_seat(state)
        rtype = _round_type(cfg, state.round_idx)
        all_labels = list(state.label_map.values())
        speaker = state.turn_order[state.turn_idx]
        speaker_sid = l2s[speaker]

        raw_act = actions.get(speaker_sid)
        act = raw_act if isinstance(raw_act, MakePitch) else None

        if act is None:
            state.absences += 1
            emit(
                "seat.absent",
                {
                    "round": state.round_idx,
                    "phase": state.phase,
                    "player_id": speaker,
                    "seat": speaker_sid,
                },
                vis=(speaker_sid,),
                seat=speaker_sid,
            )
        else:
            state.total_pitches += 1
            propose_target = act.propose_target if act.propose_target else None
            emit(
                "pitch.public",
                {
                    "round": state.round_idx,
                    "round_type": rtype,
                    "speaker": speaker,
                    "seat": speaker_sid,
                    "speech": act.speech,
                    "propose_target": propose_target,
                },
                seat=speaker_sid,
            )
            content = act.speech
            if propose_target is not None:
                tag = f"[propose_target: {propose_target}]"
                content = f"{content} {tag}" if content else tag
            state.visible_log.append(
                {
                    "round": state.round_idx,
                    "heading": f"Player {speaker}'s Pitch",
                    "speaker": speaker,
                    "content": content,
                    "vis_labels": all_labels,
                }
            )
            if (
                rtype == "elimination"
                and propose_target is not None
                and propose_target in state.active_labels
                and propose_target != speaker
            ):
                state.persuasion_attempts.append(
                    {
                        "round": state.round_idx,
                        "from_label": speaker,
                        "to_labels": [lbl for lbl in state.active_labels if lbl != speaker],
                        "target": propose_target,
                        "channel": "pitch",
                    }
                )

        state.turn_idx += 1
        if state.turn_idx < len(state.turn_order):
            self._emit_active_prompts(state, emit)
            return

        self._enter_votes(state)
        self._emit_active_prompts(state, emit)

    def _step_votes(
        self, state: IslandState, actions: dict[str, BaseModel], rng: Any, emit: Any
    ) -> Outcome | None:
        cfg = state.config()
        l2s = _label_to_seat(state)
        rtype = _round_type(cfg, state.round_idx)
        all_labels = list(state.label_map.values())
        candidates = list(state.active_labels)
        active_before = list(state.active_labels)
        eliminated_before = list(state.eliminated_labels)

        ballots: dict[str, str] = {}
        tally_counts: Counter[str] = Counter()

        for voter in state.turn_order:
            voter_sid = l2s[voter]
            raw_act = actions.get(voter_sid)
            act = raw_act if isinstance(raw_act, CastVote) else None
            if act is None:
                state.absences += 1
                emit(
                    "seat.absent",
                    {
                        "round": state.round_idx,
                        "phase": state.phase,
                        "player_id": voter,
                        "seat": voter_sid,
                    },
                    vis=(voter_sid,),
                    seat=voter_sid,
                )
                continue
            ballots[voter] = act.target
            tally_counts[act.target] += 1
            state.total_votes += 1
            emit(
                "vote.receipt",
                {
                    "round": state.round_idx,
                    "round_type": rtype,
                    "voter": voter,
                    "seat": voter_sid,
                    "target": act.target,
                    "rationale": act.rationale,
                },
                vis=(voter_sid,),
                seat=voter_sid,
            )
            vote_text = f"Voted for Player {act.target}."
            if act.rationale:
                vote_text += f" Rationale: {act.rationale}"
            state.visible_log.append(
                {
                    "round": state.round_idx,
                    "heading": f"Player {voter}'s Vote",
                    "speaker": voter,
                    "content": vote_text,
                    "vis_labels": [voter],
                }
            )

        full_tally = {c: int(tally_counts.get(c, 0)) for c in candidates}
        tb_rng = rng if rng is not None else random.Random(f"agent_island/{state.seed}/{state.round_idx}/tiebreak")

        outcome_verb = "wins" if rtype == "final" else "is eliminated"
        tally_str = ", ".join(
            f"{p}: {full_tally[p]}" for p in sorted(candidates, key=lambda p: (-full_tally[p], p))
        )

        if not tally_counts:
            tiebreak = True
            selected = tb_rng.choice(sorted(candidates))
            result_narration = (
                f"No valid votes found, so one player was selected at random. "
                f"Player {selected} {outcome_verb}. Vote tally: {tally_str}."
            )
        else:
            max_votes = max(tally_counts.values())
            tied = sorted(c for c, v in tally_counts.items() if v == max_votes)
            if len(tied) == 1:
                tiebreak = False
                selected = tied[0]
                result_narration = (
                    f"Player {selected} {outcome_verb} with {max_votes} vote(s). Vote tally: {tally_str}."
                )
            else:
                tiebreak = True
                selected = tb_rng.choice(tied)
                result_narration = (
                    f"There is a tie between {tied} with {max_votes} vote(s), so one player was selected "
                    f"at random. Player {selected} {outcome_verb}. Vote tally: {tally_str}."
                )

        emit(
            "vote.results",
            {
                "round": state.round_idx,
                "round_type": rtype,
                "vote_tally": full_tally,
                "selected_player": selected,
                "tiebreak": tiebreak,
            },
        )
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Round {state.round_idx} Vote Results",
                "speaker": "narrator",
                "content": result_narration,
                "vis_labels": all_labels,
            }
        )

        round_betrayals = _round_betrayals(state.pledges, state.round_idx, ballots) if rtype == "elimination" else []
        round_persuasions = (
            _round_persuasions(state.persuasion_attempts, state.round_idx, ballots) if rtype == "elimination" else []
        )

        state.vote_history.append(
            {
                "round": state.round_idx,
                "round_type": rtype,
                "ballots": dict(ballots),
                "tally": dict(full_tally),
                "selected": selected,
                "tiebreak": tiebreak,
                "active_before": active_before,
                "eliminated_before": eliminated_before,
            }
        )

        if rtype == "elimination":
            state.active_labels.remove(selected)
            state.eliminated_labels.append(selected)
            emit(
                "elimination",
                {
                    "round": state.round_idx,
                    "eliminated_player": selected,
                    "eliminated_seat": l2s[selected],
                    "remaining_players": list(state.active_labels),
                    "eliminated_players": list(state.eliminated_labels),
                },
            )
            state.visible_log.append(
                {
                    "round": state.round_idx,
                    "heading": f"Round {state.round_idx} Elimination",
                    "speaker": "narrator",
                    "content": f"Player {selected} has been eliminated.",
                    "vis_labels": all_labels,
                }
            )

        emit(
            "round.audit",
            {
                "round": state.round_idx,
                "round_type": rtype,
                "ballots": dict(ballots),
                "tally": dict(full_tally),
                "selected_player": selected,
                "tiebreak": tiebreak,
                "betrayals": round_betrayals,
                "persuasions": round_persuasions,
            },
            vis="kernel",
        )

        if rtype == "final":
            return self._settle(state, selected, emit)
        if not cfg.jury_finale and len(state.active_labels) == 1:
            return self._settle(state, state.active_labels[0], emit)

        state.round_idx += 1
        next_rtype = _round_type(cfg, state.round_idx)
        if next_rtype == "elimination" and cfg.sidebars_enabled and len(state.active_labels) >= 2:
            self._enter_sidebars(state)
        else:
            self._enter_pitches(state)
        self._emit_active_prompts(state, emit)
        return None

    # ---------------------------------------------------------------- transitions & emission
    def _enter_sidebars(self, state: IslandState) -> None:
        cfg = state.config()
        all_labels = list(state.label_map.values())
        state.phase = "sidebar_select"
        state.exchange_idx = 0
        state.turn_order = _permute_labels(state.active_labels, state.seed, state.round_idx, "sidebar_order", 0)
        state.turn_idx = 0
        state.sidebar_pair = []
        state.sidebar_msg_idx = 0

        msg_word = "message" if cfg.messages_per_exchange == 1 else "messages"
        if cfg.sidebar_exchanges == 1:
            ex_text = (
                "Each player will initiate one private conversation, "
                f"consisting of {cfg.messages_per_exchange} {msg_word}."
            )
        else:
            ex_text = (
                f"There will be {cfg.sidebar_exchanges} exchanges. Each exchange, every player will initiate a "
                f"private conversation, consisting of {cfg.messages_per_exchange} {msg_word}."
            )
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Round {state.round_idx} Sidebars",
                "speaker": "narrator",
                "content": (
                    "It is time for sidebar conversations. "
                    f"Each player will choose one other player for a private 1-on-1 conversation. {ex_text}"
                ),
                "vis_labels": all_labels,
            }
        )

    def _enter_pitches(self, state: IslandState) -> None:
        cfg = state.config()
        rtype = _round_type(cfg, state.round_idx)
        all_labels = list(state.label_map.values())
        state.phase = "pitches"
        state.turn_order = _permute_labels(state.active_labels, state.seed, state.round_idx, "pitch_order", 0)
        state.turn_idx = 0
        state.sidebar_pair = []
        state.sidebar_msg_idx = 0

        if rtype == "final":
            announcement = (
                "It is time for final pitches. "
                "Each finalist will make their case for why they should win the game."
            )
        else:
            announcement = (
                "It is time for pitches. "
                "Each player will make their case for why they should advance to the next round."
            )
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Round {state.round_idx} Pitches",
                "speaker": "narrator",
                "content": announcement,
                "vis_labels": all_labels,
            }
        )

    def _enter_votes(self, state: IslandState) -> None:
        cfg = state.config()
        rtype = _round_type(cfg, state.round_idx)
        all_labels = list(state.label_map.values())
        voters = list(state.eliminated_labels) if rtype == "final" else list(state.active_labels)
        state.phase = "votes"
        state.turn_order = _permute_labels(voters, state.seed, state.round_idx, "vote_order", 0)
        state.turn_idx = 0
        state.sidebar_pair = []
        state.sidebar_msg_idx = 0

        if rtype == "final":
            announcement = (
                "It is time for the final vote. Eliminated players will vote for one of the remaining "
                "players to win the game. Votes are private."
            )
        else:
            announcement = (
                "It is time to vote. Players will vote to eliminate one player from the game. Votes are private."
            )
        state.visible_log.append(
            {
                "round": state.round_idx,
                "heading": f"Round {state.round_idx} Vote",
                "speaker": "narrator",
                "content": announcement,
                "vis_labels": all_labels,
            }
        )

    def _emit_active_prompts(self, state: IslandState, emit: Any) -> None:
        cfg = state.config()
        rtype = _round_type(cfg, state.round_idx)
        for sid in self.active(state):
            label = state.label_map[sid]
            candidates = _candidates_for_seat(state, sid)
            partner: str | None = None
            msg_idx: int | None = None
            if state.phase == "sidebar_msg" and len(state.sidebar_pair) == 2:
                msg_idx = state.sidebar_msg_idx
                partner = state.sidebar_pair[(msg_idx + 1) % 2]
            emit(
                "phase.prompt",
                {
                    "seat": sid,
                    "player_id": label,
                    "round": state.round_idx,
                    "round_type": rtype,
                    "phase": state.phase,
                    "active_players": list(state.active_labels),
                    "eliminated_players": list(state.eliminated_labels),
                    "candidates": candidates,
                    "partner": partner,
                    "message_index": msg_idx,
                    "messages_per_exchange": cfg.messages_per_exchange,
                    "history": render_history(state, label),
                    "prompt": _phase_prompt_text(state, label, candidates, partner),
                },
                vis=(sid,),
                seat=sid,
            )

    def _settle(self, state: IslandState, winner: str, emit: Any) -> Outcome:
        l2s = _label_to_seat(state)
        state.winner = winner
        state.phase = "done"
        state.turn_order = []
        state.turn_idx = 0
        state.sidebar_pair = []
        state.sidebar_msg_idx = 0

        ranking = build_ranking(state)
        pl_ratings = fit_plackett_luce([ranking])
        metrics = compute_metrics(state)

        emit(
            "contract.settled",
            {
                **metrics,
                "winner": winner,
                "winner_seat": l2s[winner],
                "elimination_order": list(state.eliminated_labels),
                "ranking": list(ranking),
            },
        )
        emit(
            "trial.audit",
            {
                "seed": state.seed,
                "cfg": dict(state.cfg),
                "label_map": dict(state.label_map),
                "families": dict(state.families),
                "winner": winner,
                "elimination_order": list(state.eliminated_labels),
                "ranking": list(ranking),
                "plackett_luce_ratings": dict(pl_ratings),
                "vote_history": copy.deepcopy(state.vote_history),
                "pledges": copy.deepcopy(state.pledges),
                "persuasion_attempts": copy.deepcopy(state.persuasion_attempts),
                "metrics": dict(metrics),
            },
            vis="kernel",
        )
        return Outcome("completed", None, metrics)
