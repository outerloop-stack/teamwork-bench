"""Hanabi — Bandwidth-Limited Cooperative Deduction (`classics/hanabi`).

TeamworkBench Game #09. Verbatim `loop.kit.TickKit` implementation of DeepMind's Hanabi
Learning Environment (`google-deepmind/hanabi-learning-environment`, Apache-2.0, vendored
untouched under `upstream/`).

Two to five cooperative players build ascending colored firework stacks (`1..ranks`) while every
player sees every teammate's hand except their own. Communication is strictly bandwidth-limited
by shared information tokens: revealing a color or rank to one teammate identifies every matching
card in that teammate's hand (and implicitly eliminates that color/rank from non-matching slots).
Playing an out-of-order card burns a shared life token; burning the final life token ends the
trial immediately with score `0`.

Lenses:
- `public`: non-secret `contract.open` header, per-turn `move.public` table transitions, and
  settled metrics on `contract.settled`.
- `seat:<seat_id>`: private `persona` (`system_prompt` and rules), per-turn private `board`
  observations (never containing a seat's own hidden cards unless `observation_type == "seer"`),
  and `seat.absent` fallback notices.
- `kernel`: `tick` awaiting schedule, `world.audit` (`seed`, `resolved_config`, `start_player`,
  `initial_deck`, `initial_hands`), and settled `trial.audit`.

Hot starts (`--stop-at tick=N` / `--from`): `HanabiState` stores `(cfg, seed, seat_ids, history)`
and deterministically replays `HanabiEngine` on restore for bit-for-bit state parity.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

from loop.core import ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

CONTRACT_ID = "classics/hanabi"
NAME = "hanabi"  # slash-free so `runs/<ts>-hanabi/` works with `loop ... latest`
ROLE = "player"

ALL_COLORS: tuple[str, ...] = ("R", "Y", "G", "W", "B")  # exact `util.cc` order
OBSERVATION_TYPES: tuple[str, ...] = ("card_knowledge", "minimal", "seer")

PRESETS: dict[str, dict[str, Any]] = {
    "Hanabi-Full": {
        "colors": 5,
        "ranks": 5,
        "hand_size": None,
        "max_information_tokens": 8,
        "max_life_tokens": 3,
        "observation_type": "card_knowledge",
    },
    "Hanabi-Full-Minimal": {
        "colors": 5,
        "ranks": 5,
        "hand_size": None,
        "max_information_tokens": 8,
        "max_life_tokens": 3,
        "observation_type": "minimal",
    },
    "Hanabi-Compact": {
        "colors": 3,
        "ranks": 5,
        "hand_size": None,
        "max_information_tokens": 8,
        "max_life_tokens": 3,
        "observation_type": "card_knowledge",
    },
    "Hanabi-Small": {
        "colors": 2,
        "ranks": 5,
        "hand_size": 2,
        "max_information_tokens": 3,
        "max_life_tokens": 1,
        "observation_type": "card_knowledge",
    },
    "Hanabi-Very-Small": {
        "colors": 1,
        "ranks": 5,
        "hand_size": 2,
        "max_information_tokens": 3,
        "max_life_tokens": 1,
        "observation_type": "card_knowledge",
    },
}
PRESET_NAMES: tuple[str, ...] = tuple(PRESETS.keys())


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters mirroring DeepMind's Hanabi Learning Environment."""

    preset: str = "Hanabi-Full"
    n_seats: int = 3
    colors: int | None = None
    ranks: int | None = None
    hand_size: int | None = None
    max_information_tokens: int | None = None
    max_life_tokens: int | None = None
    observation_type: str | None = None
    random_start_player: bool = False

    def to_state(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedConfig:
    """Concrete HLE configuration after applying `preset`, overrides, and `HandSizeFromRules`."""

    preset: str
    n_seats: int
    colors: int
    ranks: int
    hand_size: int
    max_information_tokens: int
    max_life_tokens: int
    observation_type: str
    random_start_player: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cards_per_rank(rank: int, num_ranks: int) -> int:
    """Exact `hanabi_game.cc:NumberCardInstances` for 1-based `rank` in `1..num_ranks`."""
    if rank < 1 or rank > num_ranks:
        return 0
    if rank == 1:
        return 3
    if rank == num_ranks:
        return 1
    return 2


def _check_int_in(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def resolve_config(cfg: Config) -> ResolvedConfig:
    """Resolve concrete HLE parameters from `preset`, overrides, and `HandSizeFromRules`."""
    if not isinstance(cfg.preset, str) or cfg.preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESET_NAMES)}, got {cfg.preset!r}")

    n_seats = _check_int_in("n_seats", cfg.n_seats, 2, 5)
    if not isinstance(cfg.random_start_player, bool):
        raise ValueError(f"random_start_player must be a boolean, got {cfg.random_start_player!r}")

    base = PRESETS[cfg.preset]
    colors = _check_int_in("colors", base["colors"] if cfg.colors is None else cfg.colors, 1, 5)
    ranks = _check_int_in("ranks", base["ranks"] if cfg.ranks is None else cfg.ranks, 2, 5)

    raw_hand_size = base.get("hand_size") if cfg.hand_size is None else cfg.hand_size
    if raw_hand_size is None:
        # Exact `hanabi_game.cc:HandSizeFromRules`: 5 for 2-3 players, 4 for 4-5 players.
        hand_size = 5 if n_seats < 4 else 4
    else:
        hand_size = _check_int_in("hand_size", raw_hand_size, 2, 5)

    max_information_tokens = _check_int_in(
        "max_information_tokens",
        base["max_information_tokens"] if cfg.max_information_tokens is None else cfg.max_information_tokens,
        1,
        12,
    )
    max_life_tokens = _check_int_in(
        "max_life_tokens",
        base["max_life_tokens"] if cfg.max_life_tokens is None else cfg.max_life_tokens,
        1,
        5,
    )

    observation_type = base["observation_type"] if cfg.observation_type is None else cfg.observation_type
    if not isinstance(observation_type, str) or observation_type not in OBSERVATION_TYPES:
        raise ValueError(f"observation_type must be one of {list(OBSERVATION_TYPES)}, got {observation_type!r}")

    # Exact `hanabi_game.cc:58` deck-capacity check.
    total_deck_cards = sum(cards_per_rank(r, ranks) for r in range(1, ranks + 1)) * colors
    if hand_size * n_seats > total_deck_cards:
        raise ValueError(
            f"hand_size * n_seats ({hand_size} * {n_seats} = {hand_size * n_seats}) "
            f"exceeds deck size ({total_deck_cards} for colors={colors}, ranks={ranks})"
        )

    return ResolvedConfig(
        preset=cfg.preset,
        n_seats=n_seats,
        colors=colors,
        ranks=ranks,
        hand_size=hand_size,
        max_information_tokens=max_information_tokens,
        max_life_tokens=max_life_tokens,
        observation_type=observation_type,
        random_start_player=cfg.random_start_player,
    )


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against HLE bounds and deck capacity."""
    if params is not None and not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping or None, got {type(params).__name__}")
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()
    preset = raw.get("preset", base.preset)
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError(f"preset must be one of {list(PRESET_NAMES)}, got {preset!r}")

    n_seats = _check_int_in("n_seats", raw.get("n_seats", base.n_seats), 2, 5)

    colors = raw.get("colors", base.colors)
    if colors is not None:
        colors = _check_int_in("colors", colors, 1, 5)

    ranks = raw.get("ranks", base.ranks)
    if ranks is not None:
        ranks = _check_int_in("ranks", ranks, 2, 5)

    hand_size = raw.get("hand_size", base.hand_size)
    if hand_size is not None:
        hand_size = _check_int_in("hand_size", hand_size, 2, 5)

    max_information_tokens = raw.get("max_information_tokens", base.max_information_tokens)
    if max_information_tokens is not None:
        max_information_tokens = _check_int_in("max_information_tokens", max_information_tokens, 1, 12)

    max_life_tokens = raw.get("max_life_tokens", base.max_life_tokens)
    if max_life_tokens is not None:
        max_life_tokens = _check_int_in("max_life_tokens", max_life_tokens, 1, 5)

    observation_type = raw.get("observation_type", base.observation_type)
    if observation_type is not None:
        if not isinstance(observation_type, str) or observation_type not in OBSERVATION_TYPES:
            raise ValueError(f"observation_type must be one of {list(OBSERVATION_TYPES)}, got {observation_type!r}")

    random_start_player = raw.get("random_start_player", base.random_start_player)
    if not isinstance(random_start_player, bool):
        raise ValueError(f"random_start_player must be a boolean, got {random_start_player!r}")

    cfg = Config(
        preset=preset,
        n_seats=n_seats,
        colors=colors,
        ranks=ranks,
        hand_size=hand_size,
        max_information_tokens=max_information_tokens,
        max_life_tokens=max_life_tokens,
        observation_type=observation_type,
        random_start_player=random_start_player,
    )
    resolve_config(cfg)
    return cfg


def seat_ids_for(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


# ============================================================================ pure-Python HLE engine
def _card_label(card: Mapping[str, Any]) -> str:
    return f"{card['color']}{card['rank']}"


class CardKnowledge:
    """Exact port of `HanabiHand::CardKnowledge` (`hanabi_hand.h` / `hanabi_hand.cc`).

    Tracks explicit positive hints (`hinted_color`, `hinted_rank`) alongside negative-elimination
    plausibility sets (`plausible_colors`, `plausible_ranks`). Per HLE, negative eliminations
    never promote a sole remaining plausible value into `hinted_*`.
    """

    def __init__(self, active_colors: Sequence[str], active_ranks: Sequence[int]) -> None:
        self.hinted_color: str | None = None
        self.hinted_rank: int | None = None
        self.plausible_colors: list[str] = list(active_colors)
        self.plausible_ranks: list[int] = list(active_ranks)

    def apply_is_color_hint(self, color: str) -> None:
        self.hinted_color = color
        self.plausible_colors = [color]

    def apply_is_not_color_hint(self, color: str) -> None:
        if color in self.plausible_colors:
            self.plausible_colors.remove(color)

    def apply_is_rank_hint(self, rank: int) -> None:
        self.hinted_rank = rank
        self.plausible_ranks = [rank]

    def apply_is_not_rank_hint(self, rank: int) -> None:
        if rank in self.plausible_ranks:
            self.plausible_ranks.remove(rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hinted_color": self.hinted_color,
            "hinted_rank": self.hinted_rank,
            "plausible_colors": list(self.plausible_colors),
            "plausible_ranks": list(self.plausible_ranks),
        }

    def to_string(self) -> str:
        """Exact `hanabi_hand.cc:47-62` format, e.g. `XX|RYGWB12345` or `R1|R1`."""
        color_ch = self.hinted_color if self.hinted_color is not None else "X"
        rank_ch = str(self.hinted_rank) if self.hinted_rank is not None else "X"
        plaus_c = "".join(self.plausible_colors)
        plaus_r = "".join(str(r) for r in self.plausible_ranks)
        return f"{color_ch}{rank_ch}|{plaus_c}{plaus_r}"


def _knowledge_to_string(knowledge: Mapping[str, Any]) -> str:
    color_ch = knowledge["hinted_color"] if knowledge["hinted_color"] is not None else "X"
    rank_ch = str(knowledge["hinted_rank"]) if knowledge["hinted_rank"] is not None else "X"
    plaus_c = "".join(knowledge["plausible_colors"])
    plaus_r = "".join(str(r) for r in knowledge["plausible_ranks"])
    return f"{color_ch}{rank_ch}|{plaus_c}{plaus_r}"


def _format_move_line(move: Mapping[str, Any]) -> str:
    turn = move["turn"]
    seat = move["seat"]
    tool = move["tool"]
    if tool == "play":
        card = _card_label(move["played_card"])
        if move["scored"]:
            suffix = " -> SCORED (+1 info token)" if move["regained_info_token"] else " -> SCORED"
        else:
            suffix = " -> MISFIRE (-1 life token, discarded)"
        return f"T{turn} {seat}: play(card_index={move['card_index']}) [{card}]{suffix}"
    if tool == "discard":
        card = _card_label(move["discarded_card"])
        return f"T{turn} {seat}: discard(card_index={move['card_index']}) [{card}] (+1 info token)"
    if tool == "reveal_color":
        slots = ", ".join(str(i) for i in move["matched_indices"])
        target = move["target_seat"]
        return f"T{turn} {seat}: reveal_color(target_seat={target}, color={move['color']}) -> slots [{slots}]"
    if tool == "reveal_rank":
        slots = ", ".join(str(i) for i in move["matched_indices"])
        target = move["target_seat"]
        return f"T{turn} {seat}: reveal_rank(target_seat={target}, rank={move['rank']}) -> slots [{slots}]"
    return f"T{turn} {seat}: {tool}"


class HanabiEngine:
    """Pure-Python verbatim DeepMind Hanabi Learning Environment rules engine."""

    def __init__(self, resolved: ResolvedConfig, seed: int) -> None:
        self.resolved = resolved
        self.seed = int(seed)
        self.seat_ids: tuple[str, ...] = seat_ids_for(resolved.n_seats)
        self.active_colors: tuple[str, ...] = ALL_COLORS[: resolved.colors]
        self.active_ranks: tuple[int, ...] = tuple(range(1, resolved.ranks + 1))

        rng = random.Random(self.seed)
        self.start_player_idx: int = rng.randrange(resolved.n_seats) if resolved.random_start_player else 0
        self.start_player: str = self.seat_ids[self.start_player_idx]

        deck: list[dict[str, Any]] = []
        for color in self.active_colors:
            for rank in self.active_ranks:
                for _ in range(cards_per_rank(rank, resolved.ranks)):
                    deck.append({"color": color, "rank": rank})
        rng.shuffle(deck)
        self.initial_deck: list[dict[str, Any]] = [dict(c) for c in deck]
        self.deck: list[dict[str, Any]] = deck

        self.hands: dict[str, list[dict[str, Any]]] = {sid: [] for sid in self.seat_ids}
        self.knowledge: dict[str, list[CardKnowledge]] = {sid: [] for sid in self.seat_ids}

        # Exact `hanabi_state.cc:PlayerToDeal`: deal full hand sequentially to player 0, then 1, ...
        for sid in self.seat_ids:
            for _ in range(resolved.hand_size):
                self._draw_into_hand(sid)

        self.initial_hands: dict[str, list[dict[str, Any]]] = {
            sid: [dict(c) for c in self.hands[sid]] for sid in self.seat_ids
        }

        self.fireworks: dict[str, int] = dict.fromkeys(self.active_colors, 0)
        self.information_tokens: int = resolved.max_information_tokens
        self.life_tokens: int = resolved.max_life_tokens
        self.discard_pile: list[dict[str, Any]] = []
        self.turns_to_play: int = resolved.n_seats

        self.cur_player_idx: int = self.start_player_idx
        self.turn: int = 0
        self.move_log: list[dict[str, Any]] = []

        # Exact counters for TeamworkBench metrics.
        self.hints_given: int = 0
        self.color_hints: int = 0
        self.rank_hints: int = 0
        self.discards: int = 0
        self.play_attempts: int = 0
        self.successful_plays: int = 0
        self.misfires: int = 0
        self.fuse_tokens_burned: int = 0

    def _new_knowledge(self, card: Mapping[str, Any]) -> CardKnowledge:
        ck = CardKnowledge(self.active_colors, self.active_ranks)
        if self.resolved.observation_type == "seer":
            # Exact `hanabi_state.cc:233-236`: seer observations initialize exact card knowledge.
            ck.apply_is_color_hint(str(card["color"]))
            ck.apply_is_rank_hint(int(card["rank"]))
        return ck

    def _draw_into_hand(self, seat_id: str) -> None:
        if not self.deck:
            return
        card = self.deck.pop(0)
        self.hands[seat_id].append(card)
        self.knowledge[seat_id].append(self._new_knowledge(card))

    @property
    def current_seat(self) -> str:
        return self.seat_ids[self.cur_player_idx]

    @property
    def max_score(self) -> int:
        return self.resolved.colors * self.resolved.ranks

    @property
    def fireworks_sum(self) -> int:
        return sum(self.fireworks.values())

    @property
    def score(self) -> int:
        if self.life_tokens <= 0:
            return 0
        return self.fireworks_sum

    @property
    def end_status(self) -> str:
        """Exact `hanabi_state.cc:366-377` termination check priority."""
        if self.life_tokens <= 0:
            return "out_of_life_tokens"
        if self.fireworks_sum >= self.max_score:
            return "completed_fireworks"
        if self.turns_to_play <= 0:
            return "out_of_cards"
        return "not_finished"

    def is_terminal(self) -> bool:
        return self.end_status != "not_finished"

    def check_legal(self, seat_id: str, tool: str, args: Mapping[str, Any]) -> str | None:
        """Exact `hanabi_state.cc:166-219` legality rules; returns error string or None."""
        if self.is_terminal():
            return f"game already finished ({self.end_status})"
        if seat_id not in self.hands:
            return f"unknown seat {seat_id!r}"
        if seat_id != self.current_seat:
            return f"not {seat_id}'s turn (current seat is {self.current_seat})"

        if tool == "play":
            if set(args) != {"card_index"}:
                return f"play expects only 'card_index', got {sorted(args)}"
            idx = args["card_index"]
            hand_len = len(self.hands[seat_id])
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < hand_len:
                return f"card_index {idx!r} out of range for hand size {hand_len}"
            return None

        if tool == "discard":
            if set(args) != {"card_index"}:
                return f"discard expects only 'card_index', got {sorted(args)}"
            if self.information_tokens >= self.resolved.max_information_tokens:
                return (
                    f"cannot discard when information tokens are at maximum "
                    f"({self.information_tokens}/{self.resolved.max_information_tokens})"
                )
            idx = args["card_index"]
            hand_len = len(self.hands[seat_id])
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < hand_len:
                return f"card_index {idx!r} out of range for hand size {hand_len}"
            return None

        if tool == "reveal_color":
            if set(args) != {"target_seat", "color"}:
                return f"reveal_color expects 'target_seat' and 'color', got {sorted(args)}"
            if self.information_tokens <= 0:
                return "no information tokens remaining to give a hint"
            target_seat = args["target_seat"]
            color = args["color"]
            if not isinstance(target_seat, str) or target_seat not in self.hands:
                return f"unknown target_seat {target_seat!r}"
            if target_seat == seat_id:
                return "cannot give a hint to yourself"
            if not isinstance(color, str) or color not in self.active_colors:
                return f"color {color!r} is not in active colors {list(self.active_colors)}"
            if not any(c["color"] == color for c in self.hands[target_seat]):
                return f"{target_seat} holds no {color} cards"
            return None

        if tool == "reveal_rank":
            if set(args) != {"target_seat", "rank"}:
                return f"reveal_rank expects 'target_seat' and 'rank', got {sorted(args)}"
            if self.information_tokens <= 0:
                return "no information tokens remaining to give a hint"
            target_seat = args["target_seat"]
            rank = args["rank"]
            if not isinstance(target_seat, str) or target_seat not in self.hands:
                return f"unknown target_seat {target_seat!r}"
            if target_seat == seat_id:
                return "cannot give a hint to yourself"
            if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= self.resolved.ranks:
                return f"rank {rank!r} must be in [1, {self.resolved.ranks}]"
            if not any(c["rank"] == rank for c in self.hands[target_seat]):
                return f"{target_seat} holds no rank-{rank} cards"
            return None

        return f"unknown tool {tool!r}"

    def legal_moves_for(self, seat_id: str) -> list[dict[str, Any]]:
        """Enumerate all legal moves for `seat_id` in canonical HLE order (empty when not active)."""
        if self.is_terminal() or seat_id != self.current_seat:
            return []

        moves: list[dict[str, Any]] = []
        hand_len = len(self.hands[seat_id])
        if self.information_tokens < self.resolved.max_information_tokens:
            for idx in range(hand_len):
                moves.append({"tool": "discard", "args": {"card_index": idx}})
        for idx in range(hand_len):
            moves.append({"tool": "play", "args": {"card_index": idx}})

        if self.information_tokens > 0:
            me = self.seat_ids.index(seat_id)
            teammates = [self.seat_ids[(me + off) % self.resolved.n_seats] for off in range(1, self.resolved.n_seats)]
            for target_seat in teammates:
                target_hand = self.hands[target_seat]
                present_colors = {c["color"] for c in target_hand}
                for color in self.active_colors:
                    if color in present_colors:
                        moves.append({"tool": "reveal_color", "args": {"target_seat": target_seat, "color": color}})
            for target_seat in teammates:
                target_hand = self.hands[target_seat]
                present_ranks = {c["rank"] for c in target_hand}
                for rank in self.active_ranks:
                    if rank in present_ranks:
                        moves.append({"tool": "reveal_rank", "args": {"target_seat": target_seat, "rank": rank}})
        return moves

    def fallback_move_for(self, seat_id: str) -> tuple[str, dict[str, Any]]:
        """Deterministic fallback for an absent active seat (first legal move: discard 0 else play 0)."""
        legal = self.legal_moves_for(seat_id)
        if not legal:
            raise ValueError(f"no legal fallback move for {seat_id!r}")
        first = legal[0]
        return str(first["tool"]), dict(first["args"])

    def apply_move(self, seat_id: str, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and apply one move, returning the public move record."""
        if reason := self.check_legal(seat_id, tool, args):
            raise ValueError(reason)

        # Exact `hanabi_state.cc:223-225`: decrement `turns_to_play` if deck is empty BEFORE the move.
        if not self.deck:
            self.turns_to_play -= 1

        turn_num = self.turn
        if tool == "play":
            card_index = int(args["card_index"])
            card = self.hands[seat_id].pop(card_index)
            self.knowledge[seat_id].pop(card_index)
            self.play_attempts += 1

            color = str(card["color"])
            rank = int(card["rank"])
            if rank == self.fireworks[color] + 1:
                scored = True
                self.successful_plays += 1
                self.fireworks[color] += 1
                if (
                    self.fireworks[color] == self.resolved.ranks
                    and self.information_tokens < self.resolved.max_information_tokens
                ):
                    self.information_tokens += 1
                    regained_info_token = True
                else:
                    regained_info_token = False
            else:
                scored = False
                regained_info_token = False
                self.misfires += 1
                self.fuse_tokens_burned += 1
                self.life_tokens -= 1
                self.discard_pile.append(dict(card))

            self._draw_into_hand(seat_id)
            public_move: dict[str, Any] = {
                "turn": turn_num,
                "seat": seat_id,
                "tool": "play",
                "card_index": card_index,
                "played_card": dict(card),
                "scored": scored,
                "regained_info_token": regained_info_token,
                "fireworks": dict(self.fireworks),
                "information_tokens": self.information_tokens,
                "life_tokens": self.life_tokens,
                "deck_size": len(self.deck),
            }

        elif tool == "discard":
            card_index = int(args["card_index"])
            card = self.hands[seat_id].pop(card_index)
            self.knowledge[seat_id].pop(card_index)
            self.discards += 1
            self.information_tokens += 1
            self.discard_pile.append(dict(card))
            self._draw_into_hand(seat_id)
            public_move = {
                "turn": turn_num,
                "seat": seat_id,
                "tool": "discard",
                "card_index": card_index,
                "discarded_card": dict(card),
                "fireworks": dict(self.fireworks),
                "information_tokens": self.information_tokens,
                "life_tokens": self.life_tokens,
                "deck_size": len(self.deck),
            }

        elif tool == "reveal_color":
            target_seat = str(args["target_seat"])
            color = str(args["color"])
            self.hints_given += 1
            self.color_hints += 1
            self.information_tokens -= 1
            matched_indices: list[int] = []
            for idx, (card, ck) in enumerate(
                zip(self.hands[target_seat], self.knowledge[target_seat], strict=True)
            ):
                if card["color"] == color:
                    matched_indices.append(idx)
                    ck.apply_is_color_hint(color)
                else:
                    ck.apply_is_not_color_hint(color)
            public_move = {
                "turn": turn_num,
                "seat": seat_id,
                "tool": "reveal_color",
                "target_seat": target_seat,
                "color": color,
                "matched_indices": matched_indices,
                "fireworks": dict(self.fireworks),
                "information_tokens": self.information_tokens,
                "life_tokens": self.life_tokens,
                "deck_size": len(self.deck),
            }

        else:  # reveal_rank
            target_seat = str(args["target_seat"])
            rank = int(args["rank"])
            self.hints_given += 1
            self.rank_hints += 1
            self.information_tokens -= 1
            matched_indices = []
            for idx, (card, ck) in enumerate(
                zip(self.hands[target_seat], self.knowledge[target_seat], strict=True)
            ):
                if card["rank"] == rank:
                    matched_indices.append(idx)
                    ck.apply_is_rank_hint(rank)
                else:
                    ck.apply_is_not_rank_hint(rank)
            public_move = {
                "turn": turn_num,
                "seat": seat_id,
                "tool": "reveal_rank",
                "target_seat": target_seat,
                "rank": rank,
                "matched_indices": matched_indices,
                "fireworks": dict(self.fireworks),
                "information_tokens": self.information_tokens,
                "life_tokens": self.life_tokens,
                "deck_size": len(self.deck),
            }

        self.move_log.append(public_move)
        self.turn += 1
        self.cur_player_idx = (self.cur_player_idx + 1) % self.resolved.n_seats
        return copy.deepcopy(public_move)

    def _recent_moves_for(self, seat_id: str) -> list[dict[str, Any]]:
        """Public moves from `seat_id`'s most recent turn (inclusive) through the latest move."""
        recent_rev: list[dict[str, Any]] = []
        for mv in reversed(self.move_log):
            recent_rev.append(copy.deepcopy(mv))
            if mv["seat"] == seat_id:
                break
        recent_rev.reverse()
        return recent_rev

    def _blank_knowledge_dict(self) -> dict[str, Any]:
        return {
            "hinted_color": None,
            "hinted_rank": None,
            "plausible_colors": list(self.active_colors),
            "plausible_ranks": list(self.active_ranks),
        }

    def observation_for(self, seat_id: str) -> dict[str, Any]:
        """Construct the exact private HLE observation dict and text `screen` for `seat_id`."""
        if seat_id not in self.hands:
            raise ValueError(f"unknown seat {seat_id!r}")

        obs_type = self.resolved.observation_type
        hide_knowledge = obs_type == "minimal"
        show_own_cards = obs_type == "seer"

        me = self.seat_ids.index(seat_id)
        own_hand = self.hands[seat_id]
        own_card_knowledge = [
            self._blank_knowledge_dict() if hide_knowledge else ck.to_dict()
            for ck in self.knowledge[seat_id]
        ]

        teammate_hands: dict[str, list[dict[str, Any]]] = {}
        for off in range(1, self.resolved.n_seats):
            other_sid = self.seat_ids[(me + off) % self.resolved.n_seats]
            teammate_hands[other_sid] = [
                {
                    "card_index": idx,
                    "color": card["color"],
                    "rank": card["rank"],
                    "knowledge": self._blank_knowledge_dict() if hide_knowledge else ck.to_dict(),
                }
                for idx, (card, ck) in enumerate(zip(self.hands[other_sid], self.knowledge[other_sid], strict=True))
            ]

        recent_moves = self._recent_moves_for(seat_id)
        legal_moves = self.legal_moves_for(seat_id)
        turns_rem = self.turns_to_play if not self.deck else None

        obs: dict[str, Any] = {
            "seat": seat_id,
            "turn": self.turn,
            "current_seat": self.current_seat,
            "fireworks": dict(self.fireworks),
            "information_tokens": self.information_tokens,
            "max_information_tokens": self.resolved.max_information_tokens,
            "life_tokens": self.life_tokens,
            "max_life_tokens": self.resolved.max_life_tokens,
            "deck_size": len(self.deck),
            "discard_pile": [dict(c) for c in self.discard_pile],
            "turns_remaining_after_empty_deck": turns_rem,
            "own_hand_size": len(own_hand),
            "own_card_knowledge": own_card_knowledge,
            "teammate_hands": teammate_hands,
            "recent_moves": recent_moves,
            "legal_moves": legal_moves,
        }
        if show_own_cards:
            obs["own_cards"] = [
                {"card_index": idx, "color": card["color"], "rank": card["rank"]}
                for idx, card in enumerate(own_hand)
            ]

        obs["screen"] = self._render_screen(obs)
        return obs

    def _render_screen(self, obs: Mapping[str, Any]) -> str:
        """Render the exact private view cleanly without ever exposing hidden own cards."""
        seat_id = str(obs["seat"])
        is_active = (not self.is_terminal()) and (obs["current_seat"] == seat_id)
        fireworks_str = "  ".join(f"{c}:{obs['fireworks'][c]}" for c in self.active_colors)
        deck_str = (
            f"0 cards (FINAL ROUND: {obs['turns_remaining_after_empty_deck']} turn(s) remaining)"
            if obs["turns_remaining_after_empty_deck"] is not None
            else f"{obs['deck_size']} cards"
        )
        discards_str = " ".join(_card_label(c) for c in obs["discard_pile"]) if obs["discard_pile"] else "(none)"

        lines: list[str] = [
            f"=== HANABI | Turn {obs['turn']} | Seat: {seat_id} | Active: {obs['current_seat']} "
            f"| Your turn: {'YES' if is_active else 'NO'} ===",
            f"Fireworks: {fireworks_str}  (Score: {self.score}/{self.max_score})",
            f"Tokens: Info {obs['information_tokens']}/{obs['max_information_tokens']} "
            f"| Life {obs['life_tokens']}/{obs['max_life_tokens']} | Deck: {deck_str}",
            f"Discards: {discards_str}",
            "",
            "Teammate Hands (visible to you; 0 = oldest, last = newest):",
        ]
        for other_sid, cards in obs["teammate_hands"].items():
            slots = "  ".join(
                f"[{c['card_index']}] {_card_label(c)} ({_knowledge_to_string(c['knowledge'])})"
                for c in cards
            )
            marker = " *" if other_sid == obs["current_seat"] else ""
            lines.append(f"  {other_sid}{marker}: {slots or '(empty)'}")

        lines.append("")
        if "own_cards" in obs:
            lines.append(f"Your Hand ({seat_id}, {obs['own_hand_size']} cards — seer view):")
            for card, know in zip(obs["own_cards"], obs["own_card_knowledge"], strict=True):
                lines.append(
                    f"  [{card['card_index']}] {_card_label(card)} ({_knowledge_to_string(know)})"
                )
        else:
            lines.append(f"Your Hand ({seat_id}, {obs['own_hand_size']} cards — hidden from you):")
            for idx, know in enumerate(obs["own_card_knowledge"]):
                lines.append(f"  [{idx}] ?? ({_knowledge_to_string(know)})")

        lines.append("")
        lines.append("Recent Moves:")
        if obs["recent_moves"]:
            for mv in obs["recent_moves"]:
                lines.append(f"  {_format_move_line(mv)}")
        else:
            lines.append("  (none)")

        lines.append("")
        legal_moves = obs["legal_moves"]
        if legal_moves:
            lines.append(f"Legal Actions ({len(legal_moves)}):")
            play_idxs = [m["args"]["card_index"] for m in legal_moves if m["tool"] == "play"]
            disc_idxs = [m["args"]["card_index"] for m in legal_moves if m["tool"] == "discard"]
            if play_idxs:
                lines.append(f"  play: card_index in {play_idxs}")
            if disc_idxs:
                lines.append(f"  discard: card_index in {disc_idxs}")
            color_by_target: dict[str, list[str]] = {}
            rank_by_target: dict[str, list[int]] = {}
            for mv in legal_moves:
                if mv["tool"] == "reveal_color":
                    color_by_target.setdefault(mv["args"]["target_seat"], []).append(mv["args"]["color"])
                elif mv["tool"] == "reveal_rank":
                    rank_by_target.setdefault(mv["args"]["target_seat"], []).append(mv["args"]["rank"])
            for target_sid, colors_list in color_by_target.items():
                lines.append(f"  reveal_color(target_seat={target_sid}): color in {colors_list}")
            for target_sid, ranks_list in rank_by_target.items():
                lines.append(f"  reveal_rank(target_seat={target_sid}): rank in {ranks_list}")
        else:
            lines.append(f"Legal Actions: (waiting for {obs['current_seat']})")

        return "\n".join(lines)

    def metrics(self) -> dict[str, float]:
        """Compute exact finite TeamworkBench settlement metrics and cooperative RLVR scores."""
        score = float(self.score)
        max_score = float(self.max_score)
        score_ratio = score / max_score
        out: dict[str, float] = {
            "score": score,
            "max_score": max_score,
            "score_ratio": score_ratio,
            "fireworks_sum": float(self.fireworks_sum),
            "completed_fireworks": 1.0 if self.end_status == "completed_fireworks" else 0.0,
            "bombed_out": 1.0 if self.end_status == "out_of_life_tokens" else 0.0,
            "fuse_tokens_burned": float(self.fuse_tokens_burned),
            "fuse_burn_rate": float(self.fuse_tokens_burned) / max(1.0, float(self.play_attempts)),
            "hints_given": float(self.hints_given),
            "color_hints": float(self.color_hints),
            "rank_hints": float(self.rank_hints),
            "discards": float(self.discards),
            "play_attempts": float(self.play_attempts),
            "successful_plays": float(self.successful_plays),
            "misfires": float(self.misfires),
            "turns_played": float(self.turn),
            "points_per_hint_token": score / max(1.0, float(self.hints_given)),
            "information_tokens_end": float(self.information_tokens),
            "life_tokens_end": float(self.life_tokens),
            "deck_size_end": float(len(self.deck)),
        }
        for sid in self.seat_ids:
            out[f"score_{sid}"] = score_ratio
        return out


# ============================================================================ actions
class Play(Action):
    """Play a card from your hand onto the fireworks stacks (0 = oldest card)."""

    card_index: int = Field(ge=0, description="0-based index of the card in your hand (0 = oldest).")


class Discard(Action):
    """Discard a card from your hand to regain 1 information token (illegal when at max tokens)."""

    card_index: int = Field(ge=0, description="0-based index of the card in your hand (0 = oldest).")


class RevealColor(Action):
    """Spend 1 information token to reveal every card of `color` in `target_seat`'s hand."""

    target_seat: str = Field(description="Seat ID of a teammate (cannot be yourself).")
    color: Literal["R", "Y", "G", "W", "B"] = Field(description="Active color to reveal.")


class RevealRank(Action):
    """Spend 1 information token to reveal every card of `rank` in `target_seat`'s hand."""

    target_seat: str = Field(description="Seat ID of a teammate (cannot be yourself).")
    rank: int = Field(ge=1, le=5, description="Active rank to reveal (1..ranks).")


_TOOL_NAME: dict[type[BaseModel], str] = {
    Play: "play",
    Discard: "discard",
    RevealColor: "reveal_color",
    RevealRank: "reveal_rank",
}


def action_to_call(action: BaseModel) -> tuple[str, dict[str, Any]]:
    tool = _TOOL_NAME.get(type(action))
    if tool is None:
        raise TypeError(f"unsupported action type: {type(action).__name__}")
    return tool, action.model_dump()


# ============================================================================ state & deterministic replay
class HanabiState(TickState):
    """JSON-serializable snapshot of a Hanabi trial for `--stop-at` / `--from`."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)

    def config(self) -> Config:
        return parse_config(self.cfg)


def validate_state(st: HanabiState) -> None:
    """Validate structural invariants before restoring or syncing a snapshot."""
    cfg = st.config()
    if isinstance(st.seed, bool) or not isinstance(st.seed, int):
        raise ValueError(f"seed must be an integer, got {st.seed!r}")
    expected_seats = list(seat_ids_for(cfg.n_seats))
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")
    # Mid-trial snapshots have len(history) == tick; post-completion snapshots have len(history) == tick + 1.
    if len(st.history) not in (st.tick, st.tick + 1):
        raise ValueError(f"history length ({len(st.history)}) does not match tick ({st.tick})")


def _rebuild_engine(state: HanabiState) -> HanabiEngine:
    """Deterministically reconstruct `HanabiEngine` by replaying `state.history`."""
    validate_state(state)
    resolved = resolve_config(state.config())
    engine = HanabiEngine(resolved, seed=state.seed)
    try:
        for idx, entry in enumerate(state.history):
            if engine.is_terminal():
                raise ValueError(f"history entry {idx} occurs after terminal state ({engine.end_status})")
            if not isinstance(entry, dict) or not {"seat", "tool", "args"} <= set(entry):
                raise ValueError(f"malformed history entry at index {idx}: {entry!r}")
            sid = entry["seat"]
            tool = entry["tool"]
            args = entry["args"]
            if sid != engine.current_seat:
                raise ValueError(
                    f"history seat mismatch at turn {engine.turn}: expected {engine.current_seat!r}, got {sid!r}"
                )
            if not isinstance(args, dict):
                raise ValueError(f"malformed history args at index {idx}: {args!r}")
            if tool is None:
                fb_tool, fb_args = engine.fallback_move_for(sid)
                engine.apply_move(sid, fb_tool, fb_args)
            else:
                if not isinstance(tool, str):
                    raise ValueError(f"malformed history tool at index {idx}: {tool!r}")
                engine.apply_move(sid, tool, args)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"corrupt history snapshot: {exc}") from exc
    return engine


def _build_system_prompt(seat_id: str, teammates: Sequence[str], resolved: ResolvedConfig) -> str:
    colors = ", ".join(ALL_COLORS[: resolved.colors])
    rank_counts = ", ".join(
        f"rank {r}: {cards_per_rank(r, resolved.ranks)}" for r in range(1, resolved.ranks + 1)
    )
    teammate_list = ", ".join(teammates)
    if resolved.observation_type == "seer":
        visibility_note = (
            "Observation mode is `seer`: your own cards are visible alongside your teammates' cards."
        )
    elif resolved.observation_type == "minimal":
        visibility_note = (
            "Observation mode is `minimal`: your own cards are hidden and card knowledge is NOT "
            "tracked automatically across turns, so remember past hints from `recent_moves`."
        )
    else:
        visibility_note = (
            "Observation mode is `card_knowledge`: your own cards are hidden, and each card slot "
            "tracks explicit hints plus negative eliminations from prior hints."
        )
    return (
        f"You are {seat_id} playing cooperative Hanabi with teammates [{teammate_list}] (turn order).\n"
        f"Goal: collaboratively build {resolved.colors} firework stacks ({colors}) in ascending order "
        f"from 1 to {resolved.ranks} (max score {resolved.colors * resolved.ranks}).\n"
        f"Deck per color: {rank_counts}. Hand size: {resolved.hand_size} cards (index 0 is oldest; "
        "newly drawn cards append to the right end).\n"
        f"Shared tokens: start with {resolved.max_information_tokens} information tokens and "
        f"{resolved.max_life_tokens} life tokens.\n"
        f"{visibility_note}\n"
        "Legal actions on your turn:\n"
        "- `play(card_index)`: play a card. Succeeds iff rank == fireworks[color] + 1; completing a "
        f"rank-{resolved.ranks} stack regains 1 information token (if below max). A misfire discards the "
        "card and burns 1 life token.\n"
        "- `discard(card_index)`: discard a card to regain 1 information token. Illegal when information "
        f"tokens are at max ({resolved.max_information_tokens}).\n"
        "- `reveal_color(target_seat, color)` / `reveal_rank(target_seat, rank)`: spend 1 information "
        "token (requires >= 1) to reveal ALL cards of that color or rank in a teammate's hand "
        "(must match at least 1 card; cannot target yourself).\n"
        "Endgame: losing all life tokens ends the game immediately with score 0. Completing all stacks "
        "ends immediately with maximum score. Once the deck reaches 0 cards, every player takes one "
        "final turn."
    )


# ============================================================================ contract
class HanabiContract(TickKit):
    """Verbatim DeepMind Hanabi Learning Environment `TickKit` contract."""

    name = NAME
    actions = (Play, Discard, RevealColor, RevealRank)
    State = HanabiState
    free_text = False

    def __init__(self) -> None:
        self._engine: HanabiEngine | None = None
        self._synced_key: tuple[Any, ...] | None = None

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids_for(cfg.n_seats))

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        """Expose all 4 tools with schemas dynamically scoped to the trial's config and teammates."""
        if self._engine is None and hasattr(self, "state") and self.state.seat_ids:
            self._sync_engine(self.state)
        if self._engine is None or seat_id not in self._engine.seat_ids:
            return super().action_specs(seat_id)

        resolved = self._engine.resolved
        active_colors = list(ALL_COLORS[: resolved.colors])
        teammates = [s for s in self._engine.seat_ids if s != seat_id]
        max_card_index = max(0, resolved.hand_size - 1)

        specs: list[ActionSpec] = []
        for tool_name in ("play", "discard", "reveal_color", "reveal_rank"):
            base_spec = self._tools[tool_name][0]
            schema = copy.deepcopy(base_spec.json_schema)
            schema["additionalProperties"] = False
            props = schema.get("properties", {})
            if tool_name in ("play", "discard"):
                props["card_index"]["minimum"] = 0
                props["card_index"]["maximum"] = max_card_index
            elif tool_name == "reveal_color":
                props["target_seat"]["enum"] = teammates
                props["color"]["enum"] = active_colors
            elif tool_name == "reveal_rank":
                props["target_seat"]["enum"] = teammates
                props["rank"]["minimum"] = 1
                props["rank"]["maximum"] = resolved.ranks
            specs.append(ActionSpec(base_spec.name, base_spec.description, schema))
        return tuple(specs)

    def setup(self, ctx: EnvContext) -> HanabiState:
        cfg = parse_config(ctx.trial.params)
        state = HanabiState(
            cfg=cfg.to_state(),
            seed=int(ctx.trial.seed),
            seat_ids=list(seat_ids_for(cfg.n_seats)),
            history=[],
        )
        self._sync_engine(state)
        return state

    def opening(self, state: HanabiState, emit: Any) -> None:
        """Emit non-secret public open header, per-seat personas & private boards, and kernel audit."""
        self._sync_engine(state)
        assert self._engine is not None
        engine = self._engine
        resolved = engine.resolved

        # Strictly non-secret public header: no preset, deck, hands, or token counts.
        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "n": len(state.seat_ids),
                "seats": list(state.seat_ids),
                "tick": state.tick,
            },
        )

        rules_payload = {
            "colors": resolved.colors,
            "ranks": resolved.ranks,
            "hand_size": resolved.hand_size,
            "max_information_tokens": resolved.max_information_tokens,
            "max_life_tokens": resolved.max_life_tokens,
            "observation_type": resolved.observation_type,
        }
        n_seats = len(state.seat_ids)
        for idx, sid in enumerate(state.seat_ids):
            teammates = [state.seat_ids[(idx + off) % n_seats] for off in range(1, n_seats)]
            emit(
                "persona",
                {
                    "seat": sid,
                    "seat_index": idx,
                    "teammates": teammates,
                    "rules": dict(rules_payload),
                    "system_prompt": _build_system_prompt(sid, teammates, resolved),
                },
                vis=(sid,),
                seat=sid,
            )

        for sid in state.seat_ids:
            emit("board", engine.observation_for(sid), vis=(sid,), seat=sid)

        emit(
            "world.audit",
            {
                "seed": state.seed,
                "resolved_config": resolved.to_dict(),
                "start_player": engine.start_player,
                "initial_deck": copy.deepcopy(engine.initial_deck),
                "initial_hands": copy.deepcopy(engine.initial_hands),
            },
            vis="kernel",
        )

    async def wait(self, ctx: EnvContext) -> Outcome:
        """TickKit loop with `vis="kernel"` tick headers."""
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

    def active(self, state: HanabiState) -> Sequence[str]:
        self._sync_engine(state)
        assert self._engine is not None
        if self._engine.is_terminal():
            return ()
        return (self._engine.current_seat,)

    def legal(self, state: HanabiState, seat_id: str, action: BaseModel) -> str | None:
        self._sync_engine(state)
        assert self._engine is not None
        tool_name = _TOOL_NAME.get(type(action))
        if tool_name is None:
            return f"unknown action type {type(action).__name__!r}"
        return self._engine.check_legal(seat_id, tool_name, action.model_dump())

    def step(
        self,
        state: HanabiState,
        actions: dict[str, BaseModel],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        self._sync_engine(state)
        assert self._engine is not None
        engine = self._engine

        if engine.is_terminal():
            return self._settle(state, engine, emit)

        cur_seat = engine.current_seat
        act = actions.get(cur_seat)
        if act is None:
            tool_name, args = engine.fallback_move_for(cur_seat)
            emit(
                "seat.absent",
                {
                    "seat": cur_seat,
                    "turn": engine.turn,
                    "fallback_move": {"tool": tool_name, "args": dict(args)},
                },
                vis=(cur_seat,),
                seat=cur_seat,
            )
            public_move = engine.apply_move(cur_seat, tool_name, args)
            state.history.append({"seat": cur_seat, "tool": None, "args": {}})
        else:
            tool_name, args = action_to_call(act)
            public_move = engine.apply_move(cur_seat, tool_name, args)
            state.history.append({"seat": cur_seat, "tool": tool_name, "args": args})

        self._synced_key = self._state_key(state)
        emit("move.public", public_move)

        if engine.is_terminal():
            return self._settle(state, engine, emit)

        for sid in state.seat_ids:
            emit("board", engine.observation_for(sid), vis=(sid,), seat=sid)
        return None

    def _settle(self, state: HanabiState, engine: HanabiEngine, emit: Any) -> Outcome:
        metrics = engine.metrics()
        emit("contract.settled", metrics)
        emit(
            "trial.audit",
            {
                "end_status": engine.end_status,
                "final_fireworks": dict(engine.fireworks),
                "final_hands": {sid: [dict(c) for c in engine.hands[sid]] for sid in state.seat_ids},
                "remaining_deck": [dict(c) for c in engine.deck],
                "discard_pile": [dict(c) for c in engine.discard_pile],
                "move_log": copy.deepcopy(engine.move_log),
            },
            vis="kernel",
        )
        return Outcome("completed", None, metrics)

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a snapshot and rebuild `HanabiEngine` deterministically."""
        if not isinstance(snap, Mapping) or "state" not in snap:
            raise ValueError("snapshot must be a mapping containing 'state'")
        state = HanabiState.model_validate(snap["state"])
        self._synced_key = None
        self._sync_engine(state)
        self.state = state
        self.seat_ids = tuple(state.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, Mapping) or "state" not in state:
            raise ValueError("state snapshot must be a mapping containing 'state'")
        parsed = HanabiState.model_validate(state["state"])
        _rebuild_engine(parsed)
        self._synced_key = None
        super().restore_state(state)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _state_key(state: HanabiState) -> tuple[Any, ...]:
        digest = hashlib.sha256(
            json.dumps(state.history, sort_keys=True, default=repr).encode("utf-8")
        ).digest()
        return (
            state.seed,
            tuple(state.seat_ids),
            tuple(sorted(state.cfg.items())),
            len(state.history),
            digest,
        )

    def _sync_engine(self, state: HanabiState) -> None:
        key = self._state_key(state)
        if (
            self._engine is not None
            and self._synced_key == key
            and self._engine.turn == len(state.history)
            and len(state.history) in (state.tick, state.tick + 1)
        ):
            return
        self._engine = _rebuild_engine(state)
        self._synced_key = key
