"""Deterministic private-observation-driven baseline policies for `classics/hanabi`.

Every policy observes ONLY the seat's private `persona` and `board` events — never peeking
into `HanabiContract._engine` or hidden own cards (`own_cards` is ignored even in `seer` mode):

* ``simple_agent``       — exact faithful port of DeepMind's `upstream/simple_agent.py`:
                           plays the first hinted own card, else gives `RevealColor` for the
                           first playable teammate card without a color hint, else discards
                           slot 0 (or plays slot 0 when information tokens are full).
* ``pragmatic_hint``     — cooperative deduction + Gricean hint policy: plays guaranteed-playable
                           cards immediately (combining `own_card_knowledge` with public card
                           counting), plays freshly hinted playable-plausible cards when
                           `life_tokens > 1` (skipping known-dead cards), chooses clean
                           `RevealRank` / `RevealColor` hints that identify playable cards
                           without false positives, saves critical last-copy cards when
                           `information_tokens >= 2`, discards known-dead cards before the
                           oldest unhinted chop, and stalls safely with a hint when tokens are full.
* ``cautious_discarder`` — never plays unless a card is 100% guaranteed playable from
                           `own_card_knowledge`; otherwise hints playable cards, discards the
                           oldest unhinted card when below max tokens, or gives a legal hint
                           when tokens are full (`fuse_tokens_burned == 0`).
* ``reckless_player``    — floor baseline that blindly calls `Play(card_index=0)` every turn.

Compatible with `loop run . -s N@py:policies:<name>`, `loop.core.run_trial` via
`make_seat_harness` / `run_policy_trial`, and direct `on_event` / `choose` loops.
"""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

from loop.core import ActionPort, Outcome, SeatRunner, Trial, run_trial
from loop.kit import Action

from contract import (
    NAME,
    Discard,
    HanabiContract,
    Play,
    RevealColor,
    RevealRank,
    action_to_call,
    cards_per_rank,
)

DEFAULT_TRIAL_TIMEOUT_SEC = 300.0

Color = Literal["R", "Y", "G", "W", "B"]
_VALID_COLORS: frozenset[str] = frozenset({"R", "Y", "G", "W", "B"})

__all__ = [
    "DEFAULT_TRIAL_TIMEOUT_SEC",
    "POLICY_REGISTRY",
    "BasePolicy",
    "CautiousDiscarderPolicy",
    "PragmaticHintPolicy",
    "RecklessPlayerPolicy",
    "SimpleAgentPolicy",
    "action_to_call",
    "cautious_discarder",
    "make_policy",
    "make_seat_harness",
    "pragmatic_hint",
    "reckless_player",
    "run_policy_trial",
    "run_policy_trial_async",
    "simple_agent",
]


# ============================================================================ private-observation deduction helpers
def _as_color(value: Any) -> Color:
    text = str(value)
    if text not in _VALID_COLORS:
        raise ValueError(f"invalid Hanabi color {value!r}")
    return cast(Color, text)


def _infer_num_ranks(board: Mapping[str, Any], rules: Mapping[str, Any]) -> int:
    raw_ranks = rules.get("ranks")
    if isinstance(raw_ranks, int) and not isinstance(raw_ranks, bool) and raw_ranks >= 1:
        return raw_ranks
    max_rank = 0
    for know in board.get("own_card_knowledge", []):
        for r in know.get("plausible_ranks", []):
            max_rank = max(max_rank, int(r))
        hr = know.get("hinted_rank")
        if isinstance(hr, int) and not isinstance(hr, bool):
            max_rank = max(max_rank, hr)
    for hand in board.get("teammate_hands", {}).values():
        for card in hand:
            max_rank = max(max_rank, int(card.get("rank", 0)))
            for r in card.get("knowledge", {}).get("plausible_ranks", []):
                max_rank = max(max_rank, int(r))
    for card in board.get("discard_pile", []):
        max_rank = max(max_rank, int(card.get("rank", 0)))
    for top in board.get("fireworks", {}).values():
        max_rank = max(max_rank, int(top))
    return max_rank if max_rank >= 2 else 5


def _raw_plausible_pairs(
    knowledge: Mapping[str, Any],
    fireworks: Mapping[str, int],
    num_ranks: int,
) -> list[tuple[str, int]]:
    colors = [str(c) for c in knowledge.get("plausible_colors", []) if str(c) in fireworks]
    if not colors:
        hinted_c = knowledge.get("hinted_color")
        colors = [str(hinted_c)] if hinted_c is not None and str(hinted_c) in fireworks else list(fireworks.keys())
    ranks = [int(r) for r in knowledge.get("plausible_ranks", []) if 1 <= int(r) <= num_ranks]
    if not ranks:
        hinted_r = knowledge.get("hinted_rank")
        ranks = [int(hinted_r)] if hinted_r is not None else list(range(1, num_ranks + 1))
    return [(c, r) for c in colors for r in ranks]


def _is_guaranteed_playable(pairs: Sequence[tuple[str, int]], fireworks: Mapping[str, int]) -> bool:
    return bool(pairs) and all(r == int(fireworks[c]) + 1 for c, r in pairs)


def _has_playable_pair(pairs: Sequence[tuple[str, int]], fireworks: Mapping[str, int]) -> bool:
    return any(r == int(fireworks[c]) + 1 for c, r in pairs)


def _is_known_already_played(pairs: Sequence[tuple[str, int]], fireworks: Mapping[str, int]) -> bool:
    return bool(pairs) and all(r <= int(fireworks[c]) for c, r in pairs)


def _discard_counts(board: Mapping[str, Any]) -> Counter[tuple[str, int]]:
    counts: Counter[tuple[str, int]] = Counter()
    for card in board.get("discard_pile", []):
        counts[(str(card["color"]), int(card["rank"]))] += 1
    return counts


def _visible_counts(board: Mapping[str, Any]) -> Counter[tuple[str, int]]:
    counts: Counter[tuple[str, int]] = Counter()
    for color, top in board.get("fireworks", {}).items():
        for r in range(1, int(top) + 1):
            counts[(str(color), r)] += 1
    for card in board.get("discard_pile", []):
        counts[(str(card["color"]), int(card["rank"]))] += 1
    for hand in board.get("teammate_hands", {}).values():
        for card in hand:
            counts[(str(card["color"]), int(card["rank"]))] += 1
    return counts


def _max_achievable_by_color(
    fireworks: Mapping[str, int],
    discards: Counter[tuple[str, int]],
    num_ranks: int,
) -> dict[str, int]:
    achievable: dict[str, int] = {}
    for color, top in fireworks.items():
        top_rank = int(top)
        cur = top_rank
        while cur < num_ranks:
            nxt = cur + 1
            if discards[(str(color), nxt)] >= cards_per_rank(nxt, num_ranks):
                break
            cur = nxt
        achievable[str(color)] = cur
    return achievable


def _is_card_dead(
    color: str,
    rank: int,
    fireworks: Mapping[str, int],
    max_achievable: Mapping[str, int],
) -> bool:
    return rank <= int(fireworks[color]) or rank > int(max_achievable.get(color, rank))


def _is_known_dead(
    pairs: Sequence[tuple[str, int]],
    fireworks: Mapping[str, int],
    max_achievable: Mapping[str, int],
) -> bool:
    return bool(pairs) and all(_is_card_dead(c, r, fireworks, max_achievable) for c, r in pairs)


def _is_card_critical(
    color: str,
    rank: int,
    fireworks: Mapping[str, int],
    discards: Counter[tuple[str, int]],
    max_achievable: Mapping[str, int],
    num_ranks: int,
) -> bool:
    if rank <= int(fireworks[color]) or rank > int(max_achievable.get(color, num_ranks)):
        return False
    total = cards_per_rank(rank, num_ranks)
    return total > 0 and discards[(color, rank)] >= total - 1


def _refined_own_pairs_all(board: Mapping[str, Any], num_ranks: int) -> list[list[tuple[str, int]]]:
    """Refine own plausible `(color, rank)` pairs via strictly public card counting."""
    fireworks = board.get("fireworks", {})
    visible = _visible_counts(board)
    own_k = board.get("own_card_knowledge", [])
    pairs_by_slot: list[list[tuple[str, int]]] = []
    for know in own_k:
        raw = _raw_plausible_pairs(know, fireworks, num_ranks)
        filtered = [(c, r) for (c, r) in raw if visible[(c, r)] < cards_per_rank(r, num_ranks)]
        pairs_by_slot.append(filtered if filtered else raw)

    # Fixed-point elimination from 100%-identified own slots (never empties a slot).
    changed = True
    while changed:
        changed = False
        fixed_counts: Counter[tuple[str, int]] = Counter()
        for slot_pairs in pairs_by_slot:
            if len(slot_pairs) == 1:
                fixed_counts[slot_pairs[0]] += 1
        if not fixed_counts:
            break
        for idx, slot_pairs in enumerate(pairs_by_slot):
            if len(slot_pairs) <= 1:
                continue
            narrowed = [
                (c, r)
                for (c, r) in slot_pairs
                if visible[(c, r)] + fixed_counts[(c, r)] < cards_per_rank(r, num_ranks)
            ]
            if narrowed and len(narrowed) < len(slot_pairs):
                pairs_by_slot[idx] = narrowed
                changed = True
    return pairs_by_slot


def _apply_hint_knowledge(
    hand: Sequence[Mapping[str, Any]],
    hint_kind: Literal["color", "rank"],
    hint_value: str | int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Project `HanabiHand` card knowledge after applying a color or rank reveal."""
    projected: list[dict[str, Any]] = []
    touched: list[int] = []
    for idx, card in enumerate(hand):
        know = card.get("knowledge", {})
        hc = know.get("hinted_color")
        hr = know.get("hinted_rank")
        pc = [str(c) for c in know.get("plausible_colors", [])]
        pr = [int(r) for r in know.get("plausible_ranks", [])]
        if hint_kind == "color":
            target_c = str(hint_value)
            if str(card["color"]) == target_c:
                touched.append(idx)
                hc = target_c
                pc = [target_c]
            else:
                reduced_c = [c for c in pc if c != target_c]
                if reduced_c:
                    pc = reduced_c
        else:
            target_r = int(hint_value)
            if int(card["rank"]) == target_r:
                touched.append(idx)
                hr = target_r
                pr = [target_r]
            else:
                reduced_r = [r for r in pr if r != target_r]
                if reduced_r:
                    pr = reduced_r
        projected.append(
            {
                "hinted_color": hc,
                "hinted_rank": hr,
                "plausible_colors": pc,
                "plausible_ranks": pr,
            }
        )
    return projected, touched


def _move_actor(mv: Mapping[str, Any]) -> str | None:
    actor = mv.get("seat") or mv.get("actor") or mv.get("player")
    return str(actor) if actor is not None else None


def _moves_after_seat(recent_moves: Sequence[Any], seat_id: str) -> list[dict[str, Any]]:
    """Return structured move records occurring strictly after `seat_id`'s latest move."""
    items = [mv for mv in recent_moves if isinstance(mv, dict)]
    if not items:
        return []

    turn_key: str | None = None
    for candidate_key in ("turn", "tick"):
        if all(
            isinstance(mv.get(candidate_key), int) and not isinstance(mv.get(candidate_key), bool)
            for mv in items
        ):
            turn_key = candidate_key
            break

    if turn_key is not None:
        ordered = sorted(items, key=lambda mv: int(mv[turn_key]))
        last_own_turn = max(
            (int(mv[turn_key]) for mv in ordered if _move_actor(mv) == seat_id),
            default=-1,
        )
        return [mv for mv in ordered if int(mv[turn_key]) > last_own_turn]

    ordered = list(items)
    if len(ordered) > 1 and _move_actor(ordered[-1]) == seat_id and _move_actor(ordered[0]) != seat_id:
        ordered.reverse()
    last_idx = -1
    for idx, mv in enumerate(ordered):
        if _move_actor(mv) == seat_id:
            last_idx = idx
    return ordered[last_idx + 1 :]


def _extract_hint_record(
    mv: Mapping[str, Any],
) -> tuple[str, Literal["color", "rank"], str | int, list[int] | None] | None:
    args = mv.get("args") if isinstance(mv.get("args"), Mapping) else {}
    target = mv.get("target_seat") or mv.get("target") or args.get("target_seat") or args.get("target")
    if target is None:
        return None
    kind_raw = str(
        mv.get("tool") or mv.get("action") or mv.get("move_type") or mv.get("type") or mv.get("move") or ""
    ).lower()
    raw_indices = (
        mv.get("matched_indices")
        or mv.get("card_indices")
        or mv.get("revealed_indices")
        or mv.get("touched_indices")
        or mv.get("indices")
    )
    indices = [int(x) for x in raw_indices] if isinstance(raw_indices, list) else None
    color = mv.get("color") if mv.get("color") is not None else args.get("color")
    rank = mv.get("rank") if mv.get("rank") is not None else args.get("rank")

    if ("color" in kind_raw or (color is not None and rank is None and not kind_raw)) and color is not None:
        return (str(target), "color", str(color), indices)
    if ("rank" in kind_raw or (rank is not None and color is None and not kind_raw)) and rank is not None:
        return (str(target), "rank", int(rank), indices)
    return None


def _is_structured_move_log(recent_moves: Sequence[Any]) -> bool:
    for mv in recent_moves:
        if isinstance(mv, Mapping) and (
            _move_actor(mv) is not None
            or any(k in mv for k in ("tool", "action", "move_type", "type", "move"))
        ):
            return True
    return False


def _played_card_from_move(mv: Mapping[str, Any]) -> tuple[str, int] | None:
    """Return `(color, rank)` if `mv` is a successful `play` move."""
    kind_raw = str(
        mv.get("tool") or mv.get("action") or mv.get("move_type") or mv.get("type") or mv.get("move") or ""
    ).lower()
    if "play" not in kind_raw:
        return None
    if mv.get("played_ok") is False:
        return None
    card = mv.get("card")
    if isinstance(card, Mapping) and "color" in card and "rank" in card:
        return (str(card["color"]), int(card["rank"]))
    return None


def _freshly_hinted_indices_for_seat(
    board: Mapping[str, Any],
    seat_id: str,
    hand_knowledge: Sequence[Mapping[str, Any]],
    *,
    filter_stale: bool = False,
    num_ranks: int = 5,
) -> list[int]:
    """Identify card slots in `seat_id`'s hand touched by a reveal since `seat_id`'s last turn.

    When `filter_stale=True`, excludes slots whose plausible `(color, rank)` set overlaps a card
    that a teammate successfully played *after* the hint was given (preventing duplicate misfires).
    """
    recent_moves = board.get("recent_moves", [])
    hand_len = len(hand_knowledge)
    if hand_len == 0:
        return []

    if not recent_moves:
        # Synthetic single-board calls with no move log: treat explicitly hinted slots as fresh.
        return [
            idx
            for idx, know in enumerate(hand_knowledge)
            if know.get("hinted_color") is not None or know.get("hinted_rank") is not None
        ]

    if not _is_structured_move_log(recent_moves):
        return []

    moves_after = _moves_after_seat(recent_moves, seat_id)
    hint_pos_by_slot: dict[int, int] = {}
    for pos, mv in enumerate(moves_after):
        rec = _extract_hint_record(mv)
        if rec is None or rec[0] != seat_id:
            continue
        _, hint_kind, hint_val, matched = rec
        if matched is not None:
            touched = [idx for idx in matched if 0 <= idx < hand_len]
        elif hint_kind == "color":
            touched = [idx for idx, know in enumerate(hand_knowledge) if know.get("hinted_color") == hint_val]
        else:
            touched = [idx for idx, know in enumerate(hand_knowledge) if know.get("hinted_rank") == hint_val]
        for idx in touched:
            hint_pos_by_slot[idx] = pos

    if not filter_stale or not hint_pos_by_slot:
        return sorted(hint_pos_by_slot)

    fireworks = board.get("fireworks", {})
    fresh: list[int] = []
    for idx in sorted(hint_pos_by_slot):
        hint_pos = hint_pos_by_slot[idx]
        played_after = {
            card
            for later_mv in moves_after[hint_pos + 1 :]
            if (card := _played_card_from_move(later_mv)) is not None
        }
        if played_after:
            raw_pairs = set(_raw_plausible_pairs(hand_knowledge[idx], fireworks, num_ranks))
            if raw_pairs & played_after:
                continue
        fresh.append(idx)
    return fresh


def _select_pragmatic_play_index(
    pairs_by_slot: Sequence[Sequence[tuple[str, int]]],
    candidate_indices: Sequence[int],
    fireworks: Mapping[str, int],
    max_achievable: Mapping[str, int],
) -> int | None:
    """Shared Gricean focus rule: pick the lowest-index plausible-playable, non-dead candidate."""
    for idx in sorted(set(candidate_indices)):
        if not (0 <= idx < len(pairs_by_slot)):
            continue
        pairs = pairs_by_slot[idx]
        if not pairs:
            continue
        if _is_known_already_played(pairs, fireworks) or _is_known_dead(pairs, fireworks, max_achievable):
            continue
        if _has_playable_pair(pairs, fireworks):
            return idx
    return None


def _chop_index(hand_knowledge: Sequence[Mapping[str, Any]]) -> int | None:
    """Return the oldest unhinted slot (lowest `card_index` with neither color nor rank hinted)."""
    for idx, know in enumerate(hand_knowledge):
        if know.get("hinted_color") is None and know.get("hinted_rank") is None:
            return idx
    return None


def _action_from_legal_entry(entry: Mapping[str, Any]) -> Action | None:
    tool = str(entry.get("tool", ""))
    args = entry.get("args")
    if not isinstance(args, Mapping):
        return None
    if tool == "play" and "card_index" in args:
        return Play(card_index=int(args["card_index"]))
    if tool == "discard" and "card_index" in args:
        return Discard(card_index=int(args["card_index"]))
    if tool == "reveal_color" and "target_seat" in args and "color" in args:
        return RevealColor(target_seat=str(args["target_seat"]), color=_as_color(args["color"]))
    if tool == "reveal_rank" and "target_seat" in args and "rank" in args:
        return RevealRank(target_seat=str(args["target_seat"]), rank=int(args["rank"]))
    return None


def _is_action_legal(action: Action, legal_moves: Sequence[Mapping[str, Any]]) -> bool:
    if not legal_moves:
        return True
    tool, payload = action_to_call(action)
    return any(entry.get("tool") == tool and entry.get("args") == payload for entry in legal_moves)


# ============================================================================ policy base & baselines
class BasePolicy(ABC):
    """Stateful policy observing ONLY private `persona` and `board` events."""

    name: ClassVar[str] = "base"

    def __init__(self) -> None:
        self.seat: str = ""
        self.persona: dict[str, Any] = {}
        self.rules: dict[str, Any] = {}
        self.board: dict[str, Any] | None = None
        self.turn: int = 0

    def clone(self) -> BasePolicy:
        """Return a fresh instance of this policy with identical configuration."""
        return type(self)()

    def on_event(self, kind: str, payload: dict[str, Any]) -> None:
        """Apply one private `persona` or `board` event (ignoring all other event kinds)."""
        if kind == "persona":
            self.persona = dict(payload)
            if payload.get("seat"):
                self.seat = str(payload["seat"])
            raw_rules = payload.get("rules")
            if isinstance(raw_rules, Mapping):
                self.rules = dict(raw_rules)
            return

        if kind == "board":
            if payload.get("seat"):
                self.seat = str(payload["seat"])
            turn = payload.get("turn")
            if isinstance(turn, int) and not isinstance(turn, bool):
                self.turn = turn
            # Never store or inspect hidden own cards (`own_cards` is ignored even in `seer` mode).
            self.board = {k: v for k, v in payload.items() if k != "own_cards"}

    def fallback_call(self) -> tuple[str, dict[str, Any]] | None:
        """Return a deterministic legal `(tool, args)` call from the latest `board` if available."""
        if self.board is not None:
            for entry in self.board.get("legal_moves", []):
                if isinstance(entry, Mapping) and isinstance(entry.get("tool"), str) and isinstance(
                    entry.get("args"), Mapping
                ):
                    return str(entry["tool"]), dict(entry["args"])
        return action_to_call(Play(card_index=0))

    def choose(self, seat_id: str = "") -> Action:
        """Select the next legal `Action` for `seat_id` from observed private state alone."""
        if seat_id and not self.seat:
            self.seat = seat_id
        active_seat = seat_id or self.seat
        if self.board is None:
            return Play(card_index=0)

        action = self._decide(active_seat)
        legal_moves = self.board.get("legal_moves", [])
        if legal_moves and not _is_action_legal(action, legal_moves):
            for entry in legal_moves:
                converted = _action_from_legal_entry(entry)
                if converted is not None:
                    return converted
        return action

    @abstractmethod
    def _decide(self, seat_id: str) -> Action:
        """Return the policy's chosen `Action` given `self.board` and `self.rules`."""

    def _max_info_tokens(self) -> int:
        assert self.board is not None
        raw = self.board.get("max_information_tokens")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        rule_val = self.rules.get("max_information_tokens")
        if isinstance(rule_val, int) and not isinstance(rule_val, bool):
            return rule_val
        return 8


class SimpleAgentPolicy(BasePolicy):
    """Exact faithful port of DeepMind's `upstream/simple_agent.py`."""

    name: ClassVar[str] = "simple_agent"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        assert self.board is not None
        own_knowledge = self.board.get("own_card_knowledge", [])
        for card_index, know in enumerate(own_knowledge):
            if know.get("hinted_color") is not None or know.get("hinted_rank") is not None:
                return Play(card_index=card_index)

        fireworks = self.board.get("fireworks", {})
        info_tokens = int(self.board.get("information_tokens", 0))
        if info_tokens > 0:
            for other_seat, hand in self.board.get("teammate_hands", {}).items():
                for card in hand:
                    color = str(card["color"])
                    rank = int(card["rank"])
                    know = card.get("knowledge", {})
                    if rank == int(fireworks[color]) + 1 and know.get("hinted_color") is None:
                        return RevealColor(target_seat=str(other_seat), color=_as_color(color))

        if info_tokens < self._max_info_tokens():
            return Discard(card_index=0)
        return Play(card_index=0)


class PragmaticHintPolicy(BasePolicy):
    """Cooperative deduction + Gricean play-hint and critical-save policy."""

    name: ClassVar[str] = "pragmatic_hint"

    def _decide(self, seat_id: str) -> Action:
        assert self.board is not None
        board = self.board
        fireworks: Mapping[str, int] = board.get("fireworks", {})
        num_ranks = _infer_num_ranks(board, self.rules)
        discards = _discard_counts(board)
        max_achievable = _max_achievable_by_color(fireworks, discards, num_ranks)
        info_tokens = int(board.get("information_tokens", 0))
        max_info = self._max_info_tokens()
        life_tokens = int(board.get("life_tokens", 1))
        own_k: list[dict[str, Any]] = list(board.get("own_card_knowledge", []))
        own_pairs = _refined_own_pairs_all(board, num_ranks)

        # 1. Play any card guaranteed playable from `own_card_knowledge` + public card counting.
        guaranteed_slots: list[tuple[int, int, int]] = []
        for idx, pairs in enumerate(own_pairs):
            if _is_guaranteed_playable(pairs, fireworks):
                min_rank = min(r for _, r in pairs)
                completes_stack = 1 if min_rank == num_ranks else 0
                guaranteed_slots.append((completes_stack, min_rank, -idx))
        if guaranteed_slots:
            guaranteed_slots.sort(reverse=True)
            return Play(card_index=-guaranteed_slots[0][2])

        # 2. Gricean play-hint convention: play a freshly hinted plausible-playable card when life > 1.
        if life_tokens > 1:
            fresh_indices = _freshly_hinted_indices_for_seat(
                board, seat_id, own_k, filter_stale=True, num_ranks=num_ranks
            )
            pragmatic_idx = _select_pragmatic_play_index(own_pairs, fresh_indices, fireworks, max_achievable)
            if pragmatic_idx is not None:
                return Play(card_index=pragmatic_idx)

        # 3. Cooperative hint selection when information tokens are available.
        if info_tokens > 0:
            best_hint = self._choose_cooperative_hint(
                board=board,
                fireworks=fireworks,
                discards=discards,
                max_achievable=max_achievable,
                num_ranks=num_ranks,
                info_tokens=info_tokens,
                life_tokens=life_tokens,
            )
            if best_hint is not None:
                return best_hint

        # 4. Discard when below max information tokens: known-dead first, then oldest unhinted chop.
        #    If every own card is hinted and alive (e.g. awaiting a second hint at 1 life), stall safely first.
        if info_tokens < max_info:
            has_dead = any(_is_known_dead(pairs, fireworks, max_achievable) for pairs in own_pairs)
            has_chop = _chop_index(own_k) is not None
            if (
                not has_dead
                and not has_chop
                and info_tokens > 0
                and any(_has_playable_pair(pairs, fireworks) for pairs in own_pairs)
            ):
                stall_hint = self._choose_stall_hint(
                    board=board,
                    fireworks=fireworks,
                    discards=discards,
                    max_achievable=max_achievable,
                    num_ranks=num_ranks,
                )
                if stall_hint is not None:
                    return stall_hint
            return self._choose_discard(own_k, own_pairs, fireworks, max_achievable, num_ranks)

        # 5. Never blindly play an unknown card while info tokens are full: give a safe stall hint.
        if info_tokens > 0:
            stall_hint = self._choose_stall_hint(
                board=board,
                fireworks=fireworks,
                discards=discards,
                max_achievable=max_achievable,
                num_ranks=num_ranks,
            )
            if stall_hint is not None:
                return stall_hint

        return Play(card_index=0)

    def _choose_discard(
        self,
        own_k: Sequence[Mapping[str, Any]],
        own_pairs: Sequence[Sequence[tuple[str, int]]],
        fireworks: Mapping[str, int],
        max_achievable: Mapping[str, int],
        num_ranks: int,
    ) -> Discard:
        for idx, pairs in enumerate(own_pairs):
            if _is_known_dead(pairs, fireworks, max_achievable):
                return Discard(card_index=idx)

        chop = _chop_index(own_k)
        if chop is not None:
            return Discard(card_index=chop)

        for idx, know in enumerate(own_k):
            if know.get("hinted_rank") != num_ranks:
                return Discard(card_index=idx)
        return Discard(card_index=0)

    def _teammate_state_summary(
        self,
        board: Mapping[str, Any],
        other_seat: str,
        hand: Sequence[Mapping[str, Any]],
        fireworks: Mapping[str, int],
        discards: Counter[tuple[str, int]],
        max_achievable: Mapping[str, int],
        num_ranks: int,
    ) -> dict[str, Any]:
        know_list = [card.get("knowledge", {}) for card in hand]
        pairs_list = [_raw_plausible_pairs(k, fireworks, num_ranks) for k in know_list]
        guaranteed_indices = {idx for idx, pairs in enumerate(pairs_list) if _is_guaranteed_playable(pairs, fireworks)}
        fresh_indices = set(
            _freshly_hinted_indices_for_seat(board, other_seat, know_list, filter_stale=True, num_ranks=num_ranks)
        )
        fresh_play_idx = _select_pragmatic_play_index(pairs_list, sorted(fresh_indices), fireworks, max_achievable)
        has_known_dead = any(_is_known_dead(pairs, fireworks, max_achievable) for pairs in pairs_list)
        chop = _chop_index(know_list)
        chop_is_critical = False
        if chop is not None and chop < len(hand):
            chop_card = hand[chop]
            chop_is_critical = _is_card_critical(
                str(chop_card["color"]),
                int(chop_card["rank"]),
                fireworks,
                discards,
                max_achievable,
                num_ranks,
            )
        return {
            "know_list": know_list,
            "pairs_list": pairs_list,
            "guaranteed_indices": guaranteed_indices,
            "fresh_indices": fresh_indices,
            "fresh_play_idx": fresh_play_idx,
            "has_known_dead": has_known_dead,
            "chop": chop,
            "chop_is_critical": chop_is_critical,
        }

    def _enumerate_teammate_hints(
        self,
        teammate_hands: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> list[tuple[int, str, Sequence[Mapping[str, Any]], Literal["color", "rank"], str | int]]:
        candidates: list[tuple[int, str, Sequence[Mapping[str, Any]], Literal["color", "rank"], str | int]] = []
        for order_idx, (other_seat, hand) in enumerate(teammate_hands.items()):
            if not hand:
                continue
            seen_ranks: list[int] = []
            seen_colors: list[str] = []
            for card in hand:
                r = int(card["rank"])
                c = str(card["color"])
                if r not in seen_ranks:
                    seen_ranks.append(r)
                if c not in seen_colors:
                    seen_colors.append(c)
            for r in sorted(seen_ranks):
                candidates.append((order_idx, str(other_seat), hand, "rank", r))
            for c in sorted(seen_colors):
                candidates.append((order_idx, str(other_seat), hand, "color", c))
        return candidates

    def _choose_cooperative_hint(
        self,
        *,
        board: Mapping[str, Any],
        fireworks: Mapping[str, int],
        discards: Counter[tuple[str, int]],
        max_achievable: Mapping[str, int],
        num_ranks: int,
        info_tokens: int,
        life_tokens: int,
    ) -> Action | None:
        teammate_hands: Mapping[str, Sequence[Mapping[str, Any]]] = board.get("teammate_hands", {})
        if not teammate_hands:
            return None

        summaries: dict[str, dict[str, Any]] = {}
        claimed_playable: set[tuple[str, int]] = set()
        for other_seat, hand in teammate_hands.items():
            summary = self._teammate_state_summary(
                board, str(other_seat), hand, fireworks, discards, max_achievable, num_ranks
            )
            summaries[str(other_seat)] = summary
            for idx, card in enumerate(hand):
                c, r = str(card["color"]), int(card["rank"])
                if r != int(fireworks[c]) + 1:
                    continue
                if idx in summary["guaranteed_indices"] or (
                    life_tokens > 1 and summary["fresh_play_idx"] == idx
                ):
                    claimed_playable.add((c, r))

        # Check if the immediate next teammate's chop is a critical card at risk of discard.
        teammate_order = [str(s) for s in teammate_hands]
        immediate_chop_danger = False
        if teammate_order and info_tokens >= 2:
            nxt_seat = teammate_order[0]
            nxt_sum = summaries[nxt_seat]
            immediate_chop_danger = (
                nxt_sum["chop_is_critical"]
                and not nxt_sum["guaranteed_indices"]
                and nxt_sum["fresh_play_idx"] is None
                and not nxt_sum["has_known_dead"]
            )

        best_key: tuple[Any, ...] | None = None
        best_action: Action | None = None

        for order_idx, other_seat, hand, hint_kind, hint_val in self._enumerate_teammate_hints(teammate_hands):
            summary = summaries[other_seat]
            old_pairs_list: list[list[tuple[str, int]]] = summary["pairs_list"]
            guaranteed_before: set[int] = summary["guaranteed_indices"]
            fresh_before: set[int] = summary["fresh_indices"]
            chop: int | None = summary["chop"]

            proj_know, touched = _apply_hint_knowledge(hand, hint_kind, hint_val)
            if not touched:
                continue
            new_pairs_list = [_raw_plausible_pairs(k, fireworks, num_ranks) for k in proj_know]
            info_gain = sum(
                max(0, len(old_p) - len(new_p))
                for old_p, new_p in zip(old_pairs_list, new_pairs_list, strict=True)
            )
            if info_gain == 0:
                continue

            # Evaluate newly guaranteed playable cards, false positives, focus playability, and critical saves.
            new_guaranteed_unclaimed: set[tuple[str, int]] = set()
            new_guaranteed_fresh_only = True
            new_guaranteed_has_max_rank = 0
            false_positives = 0
            for idx in range(len(hand)):
                c = str(hand[idx]["color"])
                r = int(hand[idx]["rank"])
                is_playable = r == int(fireworks[c]) + 1
                now_guar = _is_guaranteed_playable(new_pairs_list[idx], fireworks)
                if is_playable and now_guar and idx not in guaranteed_before:
                    if (c, r) not in claimed_playable or (idx in fresh_before and life_tokens == 1):
                        new_guaranteed_unclaimed.add((c, r))
                        if idx not in fresh_before:
                            new_guaranteed_fresh_only = False
                        if r == num_ranks:
                            new_guaranteed_has_max_rank = 1
                if idx in touched and not is_playable:
                    if (
                        not _is_known_already_played(new_pairs_list[idx], fireworks)
                        and not _is_known_dead(new_pairs_list[idx], fireworks, max_achievable)
                        and _has_playable_pair(new_pairs_list[idx], fireworks)
                    ):
                        false_positives += 1

            focus_idx = _select_pragmatic_play_index(new_pairs_list, touched, fireworks, max_achievable)
            focus_is_valid_play = False
            focus_is_unhinted = False
            focus_is_max_rank = 0
            if focus_idx is not None:
                fc = str(hand[focus_idx]["color"])
                fr = int(hand[focus_idx]["rank"])
                old_k = hand[focus_idx].get("knowledge", {})
                was_unhinted = old_k.get("hinted_color") is None and old_k.get("hinted_rank") is None
                if (
                    fr == int(fireworks[fc]) + 1
                    and focus_idx not in guaranteed_before
                    and (fc, fr) not in claimed_playable
                    and (was_unhinted or focus_idx not in fresh_before)
                ):
                    focus_is_valid_play = True
                    focus_is_unhinted = was_unhinted
                    focus_is_max_rank = 1 if fr == num_ranks else 0

            # Critical save evaluation (only safe if no touched unplayable card looks playable!).
            saves_chop_critical = False
            saves_any_critical = 0
            if info_tokens >= 2 and false_positives == 0:
                for idx in touched:
                    old_k = hand[idx].get("knowledge", {})
                    if old_k.get("hinted_color") is not None or old_k.get("hinted_rank") is not None:
                        continue
                    c, r = str(hand[idx]["color"]), int(hand[idx]["rank"])
                    if _is_card_critical(c, r, fireworks, discards, max_achievable, num_ranks):
                        saves_any_critical += 1
                        if idx == chop:
                            saves_chop_critical = True

            # Setup hint at life == 1: touch an unhinted playable card cleanly so a teammate can finish it.
            setup_at_one_life = False
            if life_tokens == 1 and info_tokens >= 2 and false_positives == 0:
                for idx in touched:
                    c, r = str(hand[idx]["color"]), int(hand[idx]["rank"])
                    old_k = hand[idx].get("knowledge", {})
                    if (
                        r == int(fireworks[c]) + 1
                        and idx not in guaranteed_before
                        and (c, r) not in claimed_playable
                        and old_k.get("hinted_color") is None
                        and old_k.get("hinted_rank") is None
                    ):
                        setup_at_one_life = True
                        break

            # Determine priority tier.
            teammate_busy = (
                1 if (guaranteed_before or (life_tokens > 1 and summary["fresh_play_idx"] is not None)) else 0
            )
            tier = 0
            if new_guaranteed_unclaimed and (not new_guaranteed_fresh_only or life_tokens == 1):
                tier = 6 if false_positives == 0 else 5
            elif life_tokens > 1 and focus_is_valid_play and false_positives == 0:
                # If immediate next seat has a critical chop at risk and this hint is for a later seat,
                # prioritize saving the next seat's chop over hinting a later seat.
                tier = 4 if (order_idx == 0 or not immediate_chop_danger) else 2
            elif saves_chop_critical and order_idx == 0 and immediate_chop_danger:
                tier = 3
            elif life_tokens > 1 and focus_is_valid_play and focus_is_unhinted and info_tokens >= 2:
                tier = 2 if (order_idx == 0 or not immediate_chop_danger) else 1
            elif saves_chop_critical:
                tier = 2
            elif saves_any_critical > 0 and info_tokens >= 3:
                tier = 1
            elif setup_at_one_life:
                tier = 1

            if tier == 0:
                continue

            action: Action = (
                RevealRank(target_seat=other_seat, rank=int(hint_val))
                if hint_kind == "rank"
                else RevealColor(target_seat=other_seat, color=_as_color(hint_val))
            )
            score_key = (
                tier,
                -teammate_busy,
                len(new_guaranteed_unclaimed),
                -false_positives,
                1 if saves_chop_critical else 0,
                max(new_guaranteed_has_max_rank, focus_is_max_rank),
                1 if focus_is_unhinted else 0,
                saves_any_critical,
                info_gain,
                -order_idx,
                1 if hint_kind == "rank" else 0,
                str(hint_val),
            )
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_action = action

        return best_action

    def _choose_stall_hint(
        self,
        *,
        board: Mapping[str, Any],
        fireworks: Mapping[str, int],
        discards: Counter[tuple[str, int]],
        max_achievable: Mapping[str, int],
        num_ranks: int,
    ) -> Action | None:
        """Select a safe, informative hint when info tokens are full and discarding is illegal."""
        teammate_hands: Mapping[str, Sequence[Mapping[str, Any]]] = board.get("teammate_hands", {})
        best_key: tuple[Any, ...] | None = None
        best_action: Action | None = None

        for order_idx, other_seat, hand, hint_kind, hint_val in self._enumerate_teammate_hints(teammate_hands):
            know_list = [card.get("knowledge", {}) for card in hand]
            old_pairs_list = [_raw_plausible_pairs(k, fireworks, num_ranks) for k in know_list]
            chop = _chop_index(know_list)
            proj_know, touched = _apply_hint_knowledge(hand, hint_kind, hint_val)
            if not touched:
                continue
            new_pairs_list = [_raw_plausible_pairs(k, fireworks, num_ranks) for k in proj_know]
            info_gain = sum(
                max(0, len(old_p) - len(new_p))
                for old_p, new_p in zip(old_pairs_list, new_pairs_list, strict=True)
            )
            false_positives = 0
            saves_critical = 0
            saves_chop_crit = 0
            reveals_dead = 0
            for idx in touched:
                c, r = str(hand[idx]["color"]), int(hand[idx]["rank"])
                is_playable = r == int(fireworks[c]) + 1
                if not is_playable:
                    if (
                        not _is_known_already_played(new_pairs_list[idx], fireworks)
                        and not _is_known_dead(new_pairs_list[idx], fireworks, max_achievable)
                        and _has_playable_pair(new_pairs_list[idx], fireworks)
                    ):
                        false_positives += 1
                if _is_known_dead(new_pairs_list[idx], fireworks, max_achievable) and not _is_known_dead(
                    old_pairs_list[idx], fireworks, max_achievable
                ):
                    reveals_dead += 1
                old_k = know_list[idx]
                if (
                    old_k.get("hinted_color") is None
                    and old_k.get("hinted_rank") is None
                    and _is_card_critical(c, r, fireworks, discards, max_achievable, num_ranks)
                ):
                    saves_critical += 1
                    if idx == chop:
                        saves_chop_crit = 1

            action: Action = (
                RevealRank(target_seat=other_seat, rank=int(hint_val))
                if hint_kind == "rank"
                else RevealColor(target_seat=other_seat, color=_as_color(hint_val))
            )
            score_key = (
                1 if false_positives == 0 else 0,
                -false_positives,
                saves_chop_crit,
                saves_critical,
                reveals_dead,
                info_gain,
                -order_idx,
                1 if hint_kind == "rank" else 0,
                str(hint_val),
            )
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_action = action

        return best_action


class CautiousDiscarderPolicy(BasePolicy):
    """Zero-fuse-burn baseline: plays ONLY 100% guaranteed-playable cards from `own_card_knowledge`."""

    name: ClassVar[str] = "cautious_discarder"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        assert self.board is not None
        board = self.board
        fireworks: Mapping[str, int] = board.get("fireworks", {})
        num_ranks = _infer_num_ranks(board, self.rules)
        info_tokens = int(board.get("information_tokens", 0))
        max_info = self._max_info_tokens()
        own_k: list[dict[str, Any]] = list(board.get("own_card_knowledge", []))

        # 1. Play ONLY if 100% guaranteed playable from `own_card_knowledge`.
        for idx, know in enumerate(own_k):
            raw_pairs = _raw_plausible_pairs(know, fireworks, num_ranks)
            if _is_guaranteed_playable(raw_pairs, fireworks):
                return Play(card_index=idx)

        # 2. Hint playable cards in teammate hands when info tokens are available.
        if info_tokens > 0:
            play_hint = self._choose_playable_hint(board, fireworks, num_ranks)
            if play_hint is not None:
                return play_hint

        # 3. Discard the oldest unhinted card when below max info tokens.
        if info_tokens < max_info:
            chop = _chop_index(own_k)
            if chop is not None:
                return Discard(card_index=chop)
            for idx, know in enumerate(own_k):
                if _is_known_already_played(_raw_plausible_pairs(know, fireworks, num_ranks), fireworks):
                    return Discard(card_index=idx)
            return Discard(card_index=0)

        # 4. When info tokens are full and no playable hint exists, give any legal hint (never guess-play).
        if info_tokens > 0:
            any_hint = self._choose_any_legal_hint(board, fireworks, num_ranks)
            if any_hint is not None:
                return any_hint

        return Play(card_index=0)

    def _choose_playable_hint(
        self,
        board: Mapping[str, Any],
        fireworks: Mapping[str, int],
        num_ranks: int,
    ) -> Action | None:
        teammate_hands: Mapping[str, Sequence[Mapping[str, Any]]] = board.get("teammate_hands", {})
        best_key: tuple[Any, ...] | None = None
        best_action: Action | None = None

        for order_idx, (other_seat, hand) in enumerate(teammate_hands.items()):
            for card_idx, card in enumerate(hand):
                color = str(card["color"])
                rank = int(card["rank"])
                if rank != int(fireworks[color]) + 1:
                    continue
                old_know = card.get("knowledge", {})
                old_pairs = _raw_plausible_pairs(old_know, fireworks, num_ranks)
                if _is_guaranteed_playable(old_pairs, fireworks):
                    continue

                hint_options: list[tuple[Literal["rank", "color"], int | str, Action]] = []
                if old_know.get("hinted_rank") is None:
                    hint_options.append(("rank", rank, RevealRank(target_seat=str(other_seat), rank=rank)))
                if old_know.get("hinted_color") is None:
                    hint_options.append(
                        ("color", color, RevealColor(target_seat=str(other_seat), color=_as_color(color)))
                    )

                for hint_kind, hint_val, action in hint_options:
                    proj_know, _ = _apply_hint_knowledge(hand, hint_kind, hint_val)
                    new_pairs = _raw_plausible_pairs(proj_know[card_idx], fireworks, num_ranks)
                    makes_guaranteed = 1 if _is_guaranteed_playable(new_pairs, fireworks) else 0
                    already_partial = 1 if (
                        old_know.get("hinted_color") is not None or old_know.get("hinted_rank") is not None
                    ) else 0
                    score_key = (
                        makes_guaranteed,
                        already_partial,
                        -len(new_pairs),
                        -order_idx,
                        -card_idx,
                        1 if hint_kind == "rank" else 0,
                    )
                    if best_key is None or score_key > best_key:
                        best_key = score_key
                        best_action = action

        return best_action

    def _choose_any_legal_hint(
        self,
        board: Mapping[str, Any],
        fireworks: Mapping[str, int],
        num_ranks: int,
    ) -> Action | None:
        teammate_hands: Mapping[str, Sequence[Mapping[str, Any]]] = board.get("teammate_hands", {})
        best_key: tuple[Any, ...] | None = None
        best_action: Action | None = None

        for order_idx, (other_seat, hand) in enumerate(teammate_hands.items()):
            if not hand:
                continue
            old_pairs_list = [_raw_plausible_pairs(c.get("knowledge", {}), fireworks, num_ranks) for c in hand]
            seen_ranks = sorted({int(c["rank"]) for c in hand})
            seen_colors = sorted({str(c["color"]) for c in hand})
            options: list[tuple[Literal["rank", "color"], int | str, Action]] = [
                ("rank", r, RevealRank(target_seat=str(other_seat), rank=r)) for r in seen_ranks
            ] + [
                ("color", c, RevealColor(target_seat=str(other_seat), color=_as_color(c))) for c in seen_colors
            ]
            for hint_kind, hint_val, action in options:
                proj_know, touched = _apply_hint_knowledge(hand, hint_kind, hint_val)
                if not touched:
                    continue
                new_pairs_list = [_raw_plausible_pairs(k, fireworks, num_ranks) for k in proj_know]
                info_gain = sum(
                    max(0, len(old_p) - len(new_p))
                    for old_p, new_p in zip(old_pairs_list, new_pairs_list, strict=True)
                )
                score_key = (
                    info_gain,
                    -order_idx,
                    1 if hint_kind == "rank" else 0,
                    str(hint_val),
                )
                if best_key is None or score_key > best_key:
                    best_key = score_key
                    best_action = action

        return best_action


class RecklessPlayerPolicy(BasePolicy):
    """Floor baseline that blindly calls `Play(card_index=0)` every turn."""

    name: ClassVar[str] = "reckless_player"

    def _decide(self, seat_id: str) -> Action:
        del seat_id
        return Play(card_index=0)


POLICY_REGISTRY: dict[str, type[BasePolicy]] = {
    "simple_agent": SimpleAgentPolicy,
    "pragmatic_hint": PragmaticHintPolicy,
    "cautious_discarder": CautiousDiscarderPolicy,
    "reckless_player": RecklessPlayerPolicy,
}


def make_policy(name: str) -> BasePolicy:
    """Instantiate a fresh baseline policy by registry name."""
    cls = POLICY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unknown policy {name!r}; expected one of {sorted(POLICY_REGISTRY)}")
    return cls()


# ============================================================================ loop.core harnesses & runner
def make_seat_harness(policy: BasePolicy | str) -> SeatRunner:
    """Wrap a `BasePolicy` (or policy name) as an async `SeatRunner` for `loop.core.run_trial`."""
    claimed_seat: str | None = None

    async def seat_fn(seat_id: str, port: ActionPort, rng: random.Random) -> None:
        nonlocal claimed_seat
        del rng
        if isinstance(policy, str):
            active_policy = make_policy(policy)
        elif claimed_seat is None or claimed_seat == seat_id:
            claimed_seat = seat_id
            active_policy = policy
        else:
            active_policy = policy.clone()

        cursor = 0
        while True:
            batch = await port.observe(seat_id, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                if ev.kind in ("persona", "board") and isinstance(ev.data, dict):
                    active_policy.on_event(ev.kind, ev.data)
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                action = active_policy.choose(seat_id)
                tool_name, payload = action_to_call(action)
                ack = await port.act(seat_id, batch.action_token, tool_name, payload)
                if getattr(ack, "status", None) == "rejected":
                    fallback = active_policy.fallback_call()
                    if fallback is not None and fallback != (tool_name, payload):
                        await port.act(seat_id, batch.action_token, fallback[0], fallback[1])

    return seat_fn


async def run_policy_trial_async(
    params: Mapping[str, Any] | None,
    seed: int,
    policy_by_seat: str | Mapping[str, str | BasePolicy] = "pragmatic_hint",
    *,
    trial_timeout_sec: float = DEFAULT_TRIAL_TIMEOUT_SEC,
) -> tuple[Outcome, list[dict[str, Any]]]:
    """Run one `HanabiContract` trial asynchronously via `loop.core.run_trial` and return `(outcome, events)`."""
    raw_params = dict(params or {})
    env = HanabiContract()
    specs = env.seats(raw_params)
    sids = tuple(spec.seat_id for spec in specs)

    runners: dict[str, SeatRunner] = {}
    seat_bindings: list[tuple[str, str]] = []
    if isinstance(policy_by_seat, str):
        for sid in sids:
            pol = make_policy(policy_by_seat)
            runners[sid] = make_seat_harness(pol)
            seat_bindings.append((sid, f"policy:{policy_by_seat}"))
    else:
        missing = [sid for sid in sids if sid not in policy_by_seat]
        if missing:
            raise ValueError(f"policy_by_seat missing policies for seats: {missing}")
        for sid in sids:
            spec_val = policy_by_seat[sid]
            if isinstance(spec_val, BasePolicy):
                pol = spec_val
                label = f"policy:{pol.name}"
            else:
                pol = make_policy(spec_val)
                label = f"policy:{spec_val}"
            runners[sid] = make_seat_harness(pol)
            seat_bindings.append((sid, label))

    trial = Trial(
        trial_id=f"policy-{seed}",
        contract=getattr(env, "name", NAME),
        params=raw_params,
        seed=int(seed),
        branch="main",
        seats=tuple(seat_bindings),
    )
    events: list[dict[str, Any]] = []
    outcome = await run_trial(
        env,
        trial,
        runners,
        sink=lambda ev: events.append(ev.to_dict()),
        trial_timeout_sec=trial_timeout_sec,
    )
    return outcome, events


def run_policy_trial(
    params: Mapping[str, Any] | None,
    seed: int,
    policy_by_seat: str | Mapping[str, str | BasePolicy] = "pragmatic_hint",
    *,
    trial_timeout_sec: float = DEFAULT_TRIAL_TIMEOUT_SEC,
) -> tuple[Outcome, list[dict[str, Any]]]:
    """Synchronously run one `HanabiContract` trial via `loop.core.run_trial` and return `(outcome, events)`."""
    return asyncio.run(
        run_policy_trial_async(
            params,
            seed,
            policy_by_seat=policy_by_seat,
            trial_timeout_sec=trial_timeout_sec,
        )
    )


# Top-level `loop run . -s N@py:policies:<name>` seat runners
simple_agent: SeatRunner = make_seat_harness("simple_agent")
pragmatic_hint: SeatRunner = make_seat_harness("pragmatic_hint")
cautious_discarder: SeatRunner = make_seat_harness("cautious_discarder")
reckless_player: SeatRunner = make_seat_harness("reckless_player")
