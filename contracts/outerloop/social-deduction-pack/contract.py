"""Social Deduction & Bluffing Pack (`outerloop/social-deduction-pack`).

TeamworkBench Game #30. Verbatim `loop.kit.TickKit` harness wrapping five tabletop hidden-role,
bluffing, and card-trading games from CMU LTI's `Social_Gym_Spartan` (MIT, vendored byte-for-byte
untouched under `upstream/`):

- `coup`: Hidden-influence bluffing, challenges, counteractions, and court-deck exchanges (2–6 seats).
- `bohnanza`: Fixed-hand-order bean farming, active-player trading, and harvest timing (3–5 seats).
- `werewolves`: Hidden-team night/day deduction with Werewolves, Seer, Witch, and communication-control
  variants (`""`, `"no_discussion"`, `"private_reasoning"`) (4–8 seats).
- `undercover`: Asymmetric word-pair deduction where nobody is told their team (4–8 seats).
- `insider`: Cooperative yes/no questioning followed by Insider identification, powered by a
  deterministic 107-word Master oracle (`insider_master="deterministic"`) or optional LiteLLM judge
  (`insider_master="litellm"`) (4–8 seats).

Lenses:
- `public`: strictly non-secret `contract.open` header, public `game.event` broadcasts, and final
  `contract.settled` metrics.
- `seat:<seat_id>`: private `persona`, role/team/recipient-scoped `game.private` messages, and
  active-seat `turn` observations (with zero cross-seat leakage; Undercover never reveals roles).
- `kernel`: `tick` awaiting schedule (hiding night-phase Werewolf/Seer/Witch and Coup `Lose`/`Choose`
  actors from the public lens), initial `world.audit`, and settled `trial.audit`.

Hot starts (`--stop-at tick=N` / `--from`): `SocialDeductionPackState` stores `(cfg, seed, seat_ids,
seat_to_name, history, judge_answers)` and silently replays the upstream engine on restore for
bit-for-bit parity with uninterrupted trials.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import hashlib
import importlib.util
import itertools
import json
import logging
import math
import os
import random
import re
import sys
import threading
import types
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from loop.core import EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

# ============================================================================ constants
CONTRACT_ID = "outerloop/social-deduction-pack"
NAME = "social-deduction-pack"  # slash-free so `runs/<ts>-social-deduction-pack/` works cleanly
ROLE = "player"

GAMES: tuple[str, ...] = ("coup", "bohnanza", "werewolves", "undercover", "insider")
DEFAULT_SEATS: dict[str, int] = {
    "coup": 4,
    "bohnanza": 4,
    "insider": 5,
    "werewolves": 6,
    "undercover": 6,
}
SEAT_LIMITS: dict[str, tuple[int, int]] = {
    "coup": (2, 6),
    "bohnanza": (3, 5),
    "insider": (4, 8),
    "werewolves": (4, 8),
    "undercover": (4, 8),
}
UPSTREAM_MAX_STEPS: dict[str, int] = {
    "werewolves": 40,
    "undercover": 100,
    "insider": 60,
    "coup": 400,
    "bohnanza": 400,
}
WEREWOLVES_VARIANTS: tuple[str, ...] = ("", "no_discussion", "private_reasoning")
INSIDER_MASTERS: tuple[str, ...] = ("deterministic", "litellm")

PLAYER_NAMES: dict[str, tuple[str, ...]] = {
    "werewolves": ("Aurora", "Bram", "Celeste", "Dorian", "Elise", "Finn", "Gideon", "Helena"),
    "undercover": ("Alice", "Bob", "Charlie", "David", "Eve", "Frank", "Grace", "Henry"),
    "insider": ("Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry"),
    "coup": ("Alice", "Bob", "Charlie", "Diana", "Eve", "Frank"),
    "bohnanza": ("Alice", "Bob", "Charlie", "Diana", "Eve"),
}

_CONTRACT_DIR = Path(__file__).resolve().parent
_UPSTREAM_DIR = _CONTRACT_DIR / "upstream"
_UPSTREAM_GAMES_DIR = _UPSTREAM_DIR / "games"
_UPSTREAM_SOCIAL_GAME_PATH = _UPSTREAM_DIR / "sotopia" / "envs" / "social_game.py"

_UNDERCOVER_POOL_SIZE: int | None = None
_VARIANT_ENV_LOCK = threading.Lock()
_LOAD_LOCK = threading.Lock()
_UPSTREAM_LOADED = False
_GAME_MODULES: dict[str, types.ModuleType] = {}
_SOCIAL_GAME_MODULE: types.ModuleType | None = None

# Scoped ContextVar handler for Insider's `litellm_completion` callable.
_INSIDER_COMPLETION_HANDLER: contextvars.ContextVar[Callable[..., Any] | None] = contextvars.ContextVar(
    "social_deduction_pack_insider_completion_handler",
    default=None,
)


def _undercover_word_pair_count() -> int:
    global _UNDERCOVER_POOL_SIZE
    if _UNDERCOVER_POOL_SIZE is None:
        cfg = json.loads((_UPSTREAM_GAMES_DIR / "undercover" / "config.json").read_text(encoding="utf-8"))
        _UNDERCOVER_POOL_SIZE = len(cfg.get("word_pair_pool", []))
    return _UNDERCOVER_POOL_SIZE


def seat_ids_for(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


# ============================================================================ config & validation
@dataclass(frozen=True)
class ResolvedConfig:
    """Validated, concrete trial configuration for any of the 5 packed games."""

    game: str = "coup"
    n_seats: int = 4
    max_steps: int = 400
    werewolves_variant: str = ""
    insider_master: str = "deterministic"
    shuffle_roles: bool = True
    turn_limit: int | None = None
    max_rounds: int | None = None
    max_questions: int | None = None
    secret_word: str | None = None
    word_pair_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_int(name: str, value: Any, lo: int, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < lo or (hi is not None and value > hi):
        bound = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be {bound}, got {value!r}")
    return value


def parse_config(params: Mapping[str, Any] | None) -> ResolvedConfig:
    """Validate and resolve trial parameters strictly against per-game bounds."""
    if params is not None and not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping or None, got {type(params).__name__}")
    raw = dict(params or {})
    known = {f.name for f in fields(ResolvedConfig)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    game = raw.get("game", "coup")
    if not isinstance(game, str) or game not in GAMES:
        raise ValueError(f"game must be one of {list(GAMES)}, got {game!r}")

    raw_seats = raw.get("n_seats")
    if raw_seats is None or (not isinstance(raw_seats, bool) and raw_seats == 0):
        n_seats = DEFAULT_SEATS[game]
    else:
        lo, hi = SEAT_LIMITS[game]
        n_seats = _check_int("n_seats", raw_seats, lo, hi)

    raw_steps = raw.get("max_steps")
    if raw_steps is None or (not isinstance(raw_steps, bool) and raw_steps == 0):
        max_steps = UPSTREAM_MAX_STEPS[game]
    else:
        max_steps = _check_int("max_steps", raw_steps, 1)

    werewolves_variant = raw.get("werewolves_variant", "")
    if not isinstance(werewolves_variant, str) or werewolves_variant not in WEREWOLVES_VARIANTS:
        raise ValueError(
            f"werewolves_variant must be one of {list(WEREWOLVES_VARIANTS)}, got {werewolves_variant!r}"
        )

    insider_master = raw.get("insider_master", "deterministic")
    if not isinstance(insider_master, str) or insider_master not in INSIDER_MASTERS:
        raise ValueError(f"insider_master must be one of {list(INSIDER_MASTERS)}, got {insider_master!r}")

    shuffle_roles = raw.get("shuffle_roles", True)
    if not isinstance(shuffle_roles, bool):
        raise ValueError(f"shuffle_roles must be a boolean, got {shuffle_roles!r}")

    turn_limit = raw.get("turn_limit")
    if turn_limit is None or (not isinstance(turn_limit, bool) and turn_limit == 0):
        turn_limit = None
    else:
        turn_limit = _check_int("turn_limit", turn_limit, 1)

    max_rounds = raw.get("max_rounds")
    if max_rounds is None or (not isinstance(max_rounds, bool) and max_rounds == 0):
        max_rounds = None
    else:
        max_rounds = _check_int("max_rounds", max_rounds, 1)

    max_questions = raw.get("max_questions")
    if max_questions is None or (not isinstance(max_questions, bool) and max_questions == 0):
        max_questions = None
    else:
        max_questions = _check_int("max_questions", max_questions, 1)

    secret_word = raw.get("secret_word")
    if secret_word is None or secret_word == "":
        secret_word = None
    else:
        if not isinstance(secret_word, str) or not secret_word.strip():
            raise ValueError(f"secret_word must be a non-empty string, got {secret_word!r}")
        secret_word = secret_word.strip()

    word_pair_index = raw.get("word_pair_index")
    if word_pair_index is None or (not isinstance(word_pair_index, bool) and word_pair_index == -1):
        word_pair_index = None
    else:
        pool_size = _undercover_word_pair_count()
        word_pair_index = _check_int("word_pair_index", word_pair_index, 0, pool_size - 1)

    return ResolvedConfig(
        game=game,
        n_seats=n_seats,
        max_steps=max_steps,
        werewolves_variant=werewolves_variant,
        insider_master=insider_master,
        shuffle_roles=shuffle_roles,
        turn_limit=turn_limit,
        max_rounds=max_rounds,
        max_questions=max_questions,
        secret_word=secret_word,
        word_pair_index=word_pair_index,
    )


# ============================================================================ deterministic Insider oracle
@dataclass(frozen=True)
class _WordEntry:
    category: str
    tags: frozenset[str]


def _build_insider_table() -> dict[str, _WordEntry]:
    raw: dict[str, tuple[str, tuple[str, ...]]] = {
        # animals (12)
        "kangaroo": (
            "animal",
            ("living", "natural", "mammal", "two_legs", "large", "wild", "herbivore", "australia", "fast",
             "pouch", "outdoor", "land", "jumps"),
        ),
        "elephant": (
            "animal",
            ("living", "natural", "mammal", "four_legs", "large", "wild", "herbivore", "africa", "trunk",
             "outdoor", "land", "gray"),
        ),
        "octopus": (
            "animal",
            ("living", "natural", "aquatic", "wild", "predator", "tentacles", "outdoor", "ocean", "eight_legs",
             "soft"),
        ),
        "penguin": (
            "animal",
            ("living", "natural", "bird", "aquatic", "two_legs", "wild", "predator", "cold", "wings",
             "feathers", "outdoor", "flightless", "black_white", "winter"),
        ),
        "butterfly": (
            "animal",
            ("living", "natural", "insect", "flies", "small", "wild", "herbivore", "wings", "colorful",
             "outdoor", "stripes_or_spots"),
        ),
        "dolphin": (
            "animal",
            ("living", "natural", "mammal", "aquatic", "large", "wild", "predator", "fast", "outdoor",
             "ocean", "gray"),
        ),
        "giraffe": (
            "animal",
            ("living", "natural", "mammal", "four_legs", "large", "wild", "herbivore", "africa", "tall",
             "stripes_or_spots", "outdoor", "land"),
        ),
        "hedgehog": (
            "animal",
            ("living", "natural", "mammal", "four_legs", "small", "wild", "predator", "spines", "outdoor",
             "land", "nocturnal"),
        ),
        "chameleon": (
            "animal",
            ("living", "natural", "reptile", "four_legs", "small", "wild", "predator", "africa",
             "color_changing", "colorful", "outdoor", "land"),
        ),
        "rhinoceros": (
            "animal",
            ("living", "natural", "mammal", "four_legs", "large", "wild", "herbivore", "africa", "horn",
             "outdoor", "land", "gray"),
        ),
        "flamingo": (
            "animal",
            ("living", "natural", "bird", "aquatic", "flies", "two_legs", "wild", "africa", "wings",
             "feathers", "colorful", "outdoor", "tall", "pink"),
        ),
        "cheetah": (
            "animal",
            ("living", "natural", "mammal", "four_legs", "wild", "predator", "africa", "fast",
             "stripes_or_spots", "outdoor", "land"),
        ),
        # foods (12)
        "pizza": (
            "food",
            ("human_made", "savory", "hot", "baked", "italian", "round", "indoor", "cheese", "vegetarian",
             "food_related"),
        ),
        "sushi": (
            "food",
            ("human_made", "savory", "cold", "japanese", "meat", "seafood", "small", "indoor", "food_related"),
        ),
        "chocolate": (
            "food",
            ("human_made", "sweet", "small", "snack", "vegetarian", "plant_based", "indoor", "brown",
             "food_related"),
        ),
        "banana": (
            "food",
            ("natural", "sweet", "fruit", "cold", "small", "breakfast", "snack", "vegetarian", "plant_based",
             "yellow", "food_related"),
        ),
        "hamburger": (
            "food",
            ("human_made", "savory", "hot", "meat", "round", "indoor", "american", "food_related"),
        ),
        "pancake": (
            "food",
            ("human_made", "sweet", "hot", "breakfast", "round", "vegetarian", "indoor", "food_related"),
        ),
        "popcorn": (
            "food",
            ("human_made", "savory", "hot", "small", "snack", "vegetarian", "plant_based", "indoor", "corn",
             "food_related"),
        ),
        "spaghetti": (
            "food",
            ("human_made", "savory", "hot", "italian", "vegetarian", "indoor", "pasta", "food_related"),
        ),
        "croissant": (
            "food",
            ("human_made", "sweet", "hot", "baked", "french", "breakfast", "small", "vegetarian", "indoor",
             "food_related"),
        ),
        "watermelon": (
            "food",
            ("natural", "sweet", "fruit", "cold", "large", "snack", "round", "vegetarian", "plant_based",
             "outdoor", "green", "red", "food_related"),
        ),
        "hummus": (
            "food",
            ("human_made", "savory", "cold", "snack", "vegetarian", "plant_based", "indoor", "food_related"),
        ),
        "taco": (
            "food",
            ("human_made", "savory", "hot", "mexican", "meat", "small", "indoor", "food_related"),
        ),
        # vehicles (10)
        "bicycle": (
            "vehicle",
            ("human_made", "wheeled", "two_wheels", "human_powered", "metal", "outdoor", "land", "feet"),
        ),
        "airplane": (
            "vehicle",
            ("human_made", "wheeled", "motorized", "air_craft", "flies", "large", "fast", "public_transit",
             "wings", "metal", "sky", "outdoor"),
        ),
        "submarine": (
            "vehicle",
            ("human_made", "motorized", "water_craft", "aquatic", "large", "metal", "ocean", "outdoor",
             "underwater"),
        ),
        "motorcycle": (
            "vehicle",
            ("human_made", "wheeled", "two_wheels", "motorized", "fast", "metal", "outdoor", "land"),
        ),
        "helicopter": (
            "vehicle",
            ("human_made", "motorized", "air_craft", "flies", "large", "fast", "metal", "sky", "outdoor"),
        ),
        "train": (
            "vehicle",
            ("human_made", "wheeled", "motorized", "rails", "large", "fast", "public_transit", "metal",
             "outdoor", "land"),
        ),
        "scooter": (
            "vehicle",
            ("human_made", "wheeled", "two_wheels", "human_powered", "small", "metal", "outdoor", "land"),
        ),
        "sailboat": (
            "vehicle",
            ("human_made", "water_craft", "aquatic", "large", "wood", "outdoor", "ocean", "wind_powered",
             "water_activity"),
        ),
        "skateboard": (
            "vehicle",
            ("human_made", "wheeled", "human_powered", "small", "wood", "feet", "outdoor", "land"),
        ),
        "hot-air balloon": (
            "vehicle",
            ("human_made", "air_craft", "flies", "large", "fire_heat", "sky", "outdoor", "colorful"),
        ),
        # objects (11)
        "telescope": (
            "object",
            ("human_made", "optical", "glass", "metal", "handheld", "science", "space_sky", "space", "night",
             "outdoor", "indoor"),
        ),
        "umbrella": (
            "object",
            ("human_made", "handheld", "fabric", "weather", "outdoor", "rain"),
        ),
        "calculator": (
            "object",
            ("human_made", "electric", "handheld", "small", "metal", "indoor", "math"),
        ),
        "microscope": (
            "object",
            ("human_made", "optical", "glass", "metal", "science", "indoor"),
        ),
        "refrigerator": (
            "object",
            ("human_made", "electric", "large", "cold", "kitchen", "metal", "indoor"),
        ),
        "vacuum cleaner": (
            "object",
            ("human_made", "electric", "motorized", "cleaning", "indoor"),
        ),
        "lawn mower": (
            "object",
            ("human_made", "motorized", "wheeled", "metal", "outdoor", "gardening"),
        ),
        "sewing machine": (
            "object",
            ("human_made", "electric", "motorized", "fabric", "metal", "indoor"),
        ),
        "hammock": (
            "object",
            ("human_made", "fabric", "outdoor", "rest"),
        ),
        "paintbrush": (
            "object",
            ("human_made", "handheld", "small", "wood", "art_craft", "colorful", "indoor"),
        ),
        "magnifying glass": (
            "object",
            ("human_made", "optical", "glass", "handheld", "small", "indoor"),
        ),
        # places (12)
        "library": (
            "place",
            ("human_made", "building", "indoor", "books", "education", "quiet"),
        ),
        "beach": (
            "place",
            ("natural", "outdoor", "aquatic", "water_place", "water_activity", "ice_water", "sand", "ocean"),
        ),
        "mountain": (
            "place",
            ("natural", "outdoor", "large", "tall", "geological", "land"),
        ),
        "museum": (
            "place",
            ("human_made", "building", "indoor", "historic", "science", "art_craft"),
        ),
        "lighthouse": (
            "place",
            ("human_made", "building", "outdoor", "aquatic", "water_place", "historic", "tall", "night",
             "light", "ocean"),
        ),
        "aquarium": (
            "place",
            ("human_made", "building", "indoor", "aquatic", "water_place", "ice_water", "science", "glass",
             "ocean"),
        ),
        "observatory": (
            "place",
            ("human_made", "building", "indoor", "science", "space_sky", "space", "optical", "glass", "night"),
        ),
        "planetarium": (
            "place",
            ("human_made", "building", "indoor", "science", "space_sky", "space", "night"),
        ),
        "castle": (
            "place",
            ("human_made", "building", "outdoor", "historic", "large", "tall"),
        ),
        "cathedral": (
            "place",
            ("human_made", "building", "indoor", "historic", "religious", "large", "tall"),
        ),
        "bridge": (
            "place",
            ("human_made", "outdoor", "water_place", "large", "metal", "land"),
        ),
        "marketplace": (
            "place",
            ("human_made", "outdoor", "shopping"),
        ),
        # activities (12)
        "swimming": (
            "activity",
            ("aquatic", "water_activity", "ice_water", "physical", "olympic", "individual_sport", "outdoor",
             "indoor"),
        ),
        "painting": (
            "activity",
            ("art_craft", "creative", "uses_tools", "colorful", "indoor"),
        ),
        "cooking": (
            "activity",
            ("creative", "uses_tools", "hot", "fire_heat", "kitchen", "food_related", "indoor"),
        ),
        "skiing": (
            "activity",
            ("winter", "cold", "ice_water", "physical", "fast", "olympic", "individual_sport", "feet",
             "outdoor"),
        ),
        "dancing": (
            "activity",
            ("art_craft", "creative", "physical", "feet", "entertainment", "indoor"),
        ),
        "gardening": (
            "activity",
            ("outdoor", "uses_tools", "physical", "trades", "plants"),
        ),
        "fishing": (
            "activity",
            ("outdoor", "aquatic", "water_activity", "uses_tools"),
        ),
        "knitting": (
            "activity",
            ("art_craft", "creative", "fabric", "uses_tools", "indoor"),
        ),
        "photography": (
            "activity",
            ("art_craft", "creative", "optical", "glass", "uses_tools", "outdoor", "indoor"),
        ),
        "sculpting": (
            "activity",
            ("art_craft", "creative", "uses_tools", "indoor"),
        ),
        "juggling": (
            "activity",
            ("physical", "entertainment", "indoor", "outdoor"),
        ),
        "archery": (
            "activity",
            ("physical", "uses_tools", "olympic", "individual_sport", "wood", "outdoor"),
        ),
        # natural phenomena (10)
        "rainbow": (
            "natural phenomenon",
            ("natural", "sky", "space_sky", "weather", "ice_water", "colorful", "light", "outdoor"),
        ),
        "volcano": (
            "natural phenomenon",
            ("natural", "large", "tall", "hot", "fire_heat", "dangerous", "geological", "outdoor", "land"),
        ),
        "glacier": (
            "natural phenomenon",
            ("natural", "large", "aquatic", "ice_water", "cold", "winter", "ice", "geological", "outdoor"),
        ),
        "waterfall": (
            "natural phenomenon",
            ("natural", "large", "tall", "aquatic", "water_place", "ice_water", "outdoor"),
        ),
        "earthquake": (
            "natural phenomenon",
            ("natural", "dangerous", "geological", "outdoor", "land"),
        ),
        "tornado": (
            "natural phenomenon",
            ("natural", "large", "tall", "sky", "weather", "fast", "dangerous", "outdoor", "wind_phenomenon"),
        ),
        "aurora": (
            "natural phenomenon",
            ("natural", "sky", "space_sky", "colorful", "night", "light", "outdoor"),
        ),
        "geyser": (
            "natural phenomenon",
            ("natural", "hot", "fire_heat", "ice_water", "water_place", "geological", "outdoor"),
        ),
        "lightning": (
            "natural phenomenon",
            ("natural", "sky", "space_sky", "weather", "hot", "fire_heat", "fast", "dangerous", "light",
             "electric", "outdoor"),
        ),
        "eclipse": (
            "natural phenomenon",
            ("natural", "sky", "space_sky", "space", "night", "light", "outdoor"),
        ),
        # musical instruments (8)
        "guitar": (
            "musical instrument",
            ("human_made", "strings", "plucked", "handheld", "wood", "indoor", "entertainment"),
        ),
        "violin": (
            "musical instrument",
            ("human_made", "strings", "bowed", "handheld", "small", "wood", "indoor", "entertainment"),
        ),
        "drum": (
            "musical instrument",
            ("human_made", "percussion", "round", "indoor", "entertainment"),
        ),
        "trumpet": (
            "musical instrument",
            ("human_made", "wind", "brass", "mouth", "handheld", "metal", "indoor", "entertainment"),
        ),
        "piano": (
            "musical instrument",
            ("human_made", "strings", "percussion", "keyboard", "large", "wood", "indoor", "entertainment"),
        ),
        "accordion": (
            "musical instrument",
            ("human_made", "wind", "keyboard", "reed", "handheld", "indoor", "entertainment"),
        ),
        "harmonica": (
            "musical instrument",
            ("human_made", "wind", "mouth", "reed", "handheld", "small", "metal", "indoor", "entertainment"),
        ),
        "saxophone": (
            "musical instrument",
            ("human_made", "wind", "woodwind", "mouth", "reed", "handheld", "metal", "indoor", "entertainment"),
        ),
        # sports (10)
        "soccer": (
            "sport",
            ("team_sport", "uses_ball", "round", "net", "olympic", "feet", "physical", "outdoor"),
        ),
        "basketball": (
            "sport",
            ("team_sport", "uses_ball", "round", "net", "olympic", "physical", "indoor"),
        ),
        "baseball": (
            "sport",
            ("team_sport", "uses_ball", "round", "bat_or_stick", "wood", "physical", "outdoor"),
        ),
        "hockey": (
            "sport",
            ("team_sport", "bat_or_stick", "net", "olympic", "winter", "cold", "ice", "fast", "wood",
             "physical", "indoor", "outdoor"),
        ),
        "tennis": (
            "sport",
            ("individual_sport", "uses_ball", "round", "racket", "net", "olympic", "physical", "outdoor",
             "indoor"),
        ),
        "cricket": (
            "sport",
            ("team_sport", "uses_ball", "round", "bat_or_stick", "wood", "physical", "outdoor"),
        ),
        "golf": (
            "sport",
            ("individual_sport", "uses_ball", "round", "bat_or_stick", "olympic", "physical", "outdoor"),
        ),
        "volleyball": (
            "sport",
            ("team_sport", "uses_ball", "round", "net", "olympic", "physical", "indoor", "outdoor"),
        ),
        "badminton": (
            "sport",
            ("individual_sport", "racket", "net", "olympic", "physical", "indoor"),
        ),
        "gymnastics": (
            "sport",
            ("individual_sport", "olympic", "physical", "indoor"),
        ),
        # professions (10)
        "doctor": (
            "profession",
            ("living", "human", "uniform", "medical", "emergency", "science", "uses_tools", "indoor"),
        ),
        "teacher": (
            "profession",
            ("living", "human", "education", "books", "indoor"),
        ),
        "chef": (
            "profession",
            ("living", "human", "uniform", "creative", "kitchen", "food_related", "trades", "uses_tools",
             "indoor"),
        ),
        "firefighter": (
            "profession",
            ("living", "human", "uniform", "emergency", "fire_heat", "hot", "trades", "outdoor"),
        ),
        "astronaut": (
            "profession",
            ("living", "human", "uniform", "science", "space_sky", "space", "sky", "outdoor"),
        ),
        "librarian": (
            "profession",
            ("living", "human", "education", "books", "indoor"),
        ),
        "carpenter": (
            "profession",
            ("living", "human", "trades", "wood", "uses_tools", "outdoor", "indoor"),
        ),
        "plumber": (
            "profession",
            ("living", "human", "trades", "uses_tools", "indoor", "water_related"),
        ),
        "journalist": (
            "profession",
            ("living", "human", "writing", "media", "indoor", "outdoor"),
        ),
        "magician": (
            "profession",
            ("living", "human", "creative", "entertainment", "indoor"),
        ),
    }
    return {w: _WordEntry(cat, frozenset(tags)) for w, (cat, tags) in raw.items()}


_INSIDER_TABLE: dict[str, _WordEntry] = _build_insider_table()

_CATEGORY_SYNONYM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("animal", re.compile(r"\b(?:animal|animals|creature|creatures|beast|fauna|wildlife)\b")),
    ("food", re.compile(r"\b(?:food|foods|edible|eat(?:en|ing)?|dish|meal|cuisine|something\s+you\s+eat)\b")),
    ("vehicle", re.compile(r"\b(?:vehicle|vehicles|transport(?:ation)?|mode\s+of\s+transport|ride\s+in|drive)\b")),
    ("object", re.compile(r"\b(?:object|objects|item|items|tool|tools|device|gadget|appliance|equipment)\b")),
    ("place", re.compile(r"\b(?:place|places|location|locations|destination|landmark)\b")),
    ("activity", re.compile(r"\b(?:activity|activities|hobby|hobbies|pastime|leisure)\b")),
    (
        "natural phenomenon",
        re.compile(r"\b(?:natural\s+phenomenon|natural\s+event|phenomenon|force\s+of\s+nature|nature\s+event)\b"),
    ),
    (
        "musical instrument",
        re.compile(r"\b(?:musical\s+instrument|instrument|instruments|play\s+music|music(?:al)?)\b"),
    ),
    ("sport", re.compile(r"\b(?:sport|sports|athletic|athletics|game)\b")),
    ("profession", re.compile(r"\b(?:profession|professions|job|jobs|occupation|career|worker|person|human)\b")),
)

# Ordered from most specific to most general so e.g. "team sport" beats "sport".
_TAG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("team_sport", re.compile(r"\b(?:team\s+sport|played\s+in\s+teams|team\s+game|with\s+a\s+team)\b")),
    ("individual_sport", re.compile(r"\b(?:individual\s+sport|solo\s+sport|one[- ]on[- ]one)\b")),
    (
        "uses_ball",
        re.compile(r"\b(?:use[sd]?\s+a\s+ball|with\s+a\s+ball|involves?\s+a\s+ball|ball\s+(?:sport|game))\b"),
    ),
    ("racket", re.compile(r"\b(?:racket|racquet)\b")),
    ("bat_or_stick", re.compile(r"\b(?:bat|stick|club|mallet)\b")),
    ("net", re.compile(r"\b(?:net|goal|hoop)\b")),
    ("olympic", re.compile(r"\b(?:olympic|olympics)\b")),
    ("water_craft", re.compile(r"\b(?:water\s*craft|water\s+vehicle|boat|ship|sail|underwater|on\s+water)\b")),
    ("air_craft", re.compile(r"\b(?:air\s*craft|flying\s+vehicle|air\s+vehicle|in\s+the\s+air)\b")),
    ("water_activity", re.compile(r"\b(?:water\s+activity|water\s+sport|in\s+(?:the\s+)?water|on\s+the\s+water)\b")),
    ("art_craft", re.compile(r"\b(?:art|arts|craft|crafts|artistic)\b")),
    ("winter", re.compile(r"\b(?:winter|snow|ski)\b")),
    ("strings", re.compile(r"\b(?:string|strings|stringed)\b")),
    ("wind", re.compile(r"\b(?:wind\s+instrument|blow(?:n|ing)?\s+into|brass|woodwind|reed)\b")),
    ("percussion", re.compile(r"\b(?:percussion|hit|strike|struck|beat(?:en)?)\b")),
    ("keyboard", re.compile(r"\b(?:keyboard|keys|piano\s+keys)\b")),
    ("bowed", re.compile(r"\b(?:bow|bowed)\b")),
    ("plucked", re.compile(r"\b(?:pluck|plucked|strum|strummed)\b")),
    ("mouth", re.compile(r"\b(?:mouth|lips|breath)\b")),
    ("two_wheels", re.compile(r"\b(?:two\s+wheels?|2\s+wheels?|two[- ]wheeled)\b")),
    ("wheeled", re.compile(r"\b(?:wheel|wheels|wheeled|tires?)\b")),
    ("motorized", re.compile(r"\b(?:motor|motorized|engine|fuel|gas|powered\s+by\s+(?:a\s+)?(?:motor|engine))\b")),
    (
        "human_powered",
        re.compile(r"\b(?:human[- ]powered|pedal|pedals|no\s+engine|without\s+(?:a\s+)?(?:motor|engine))\b"),
    ),
    ("rails", re.compile(r"\b(?:rail|rails|track|tracks|railroad)\b")),
    ("public_transit", re.compile(r"\b(?:public\s+transport|public\s+transit|passengers?|commercial)\b")),
    ("four_legs", re.compile(r"\b(?:four\s+legs?|4\s+legs?|four[- ]legged|quadruped)\b")),
    ("two_legs", re.compile(r"\b(?:two\s+legs?|2\s+legs?|two[- ]legged|biped)\b")),
    ("eight_legs", re.compile(r"\b(?:eight\s+legs?|8\s+legs?|eight\s+arms?|tentacles?)\b")),
    ("mammal", re.compile(r"\b(?:mammal|mammals|warm[- ]blooded\s+mammal)\b")),
    ("bird", re.compile(r"\b(?:bird|birds|avian)\b")),
    ("reptile", re.compile(r"\b(?:reptile|reptiles|lizard)\b")),
    ("insect", re.compile(r"\b(?:insect|insects|bug|bugs)\b")),
    ("flies", re.compile(r"\b(?:fly|flies|flying|flight|airborne)\b")),
    ("flightless", re.compile(r"\b(?:flightless|cannot\s+fly|can'?t\s+fly)\b")),
    ("feathers", re.compile(r"\b(?:feather|feathers|feathered)\b")),
    ("wings", re.compile(r"\b(?:wing|wings|winged)\b")),
    ("pouch", re.compile(r"\b(?:pouch|marsupial)\b")),
    ("trunk", re.compile(r"\b(?:trunk|tusks?)\b")),
    ("horn", re.compile(r"\b(?:horn|horns)\b")),
    ("spines", re.compile(r"\b(?:spines?|quills?|spiky|prickly)\b")),
    ("color_changing", re.compile(r"\b(?:change[sd]?\s+color|camouflage)\b")),
    ("stripes_or_spots", re.compile(r"\b(?:spots?|spotted|stripes?|striped|patterned)\b")),
    ("africa", re.compile(r"\b(?:africa|african|savanna|savannah)\b")),
    ("australia", re.compile(r"\b(?:australia|australian)\b")),
    ("predator", re.compile(r"\b(?:predator|carnivore|eats?\s+meat|hunts?)\b")),
    ("herbivore", re.compile(r"\b(?:herbivore|eats?\s+plants?|plant[- ]eater)\b")),
    ("wild", re.compile(r"\b(?:wild|wildlife)\b")),
    ("aquatic", re.compile(r"\b(?:aquatic|marine|ocean|sea|swim|swims|lives?\s+in\s+water|water[- ]dwelling)\b")),
    ("fruit", re.compile(r"\b(?:fruit|fruits)\b")),
    ("sweet", re.compile(r"\b(?:sweet|dessert|sugary)\b")),
    ("savory", re.compile(r"\b(?:savory|savoury|salty)\b")),
    ("baked", re.compile(r"\b(?:baked|oven|pastry|bread)\b")),
    ("breakfast", re.compile(r"\b(?:breakfast|morning\s+meal)\b")),
    ("snack", re.compile(r"\b(?:snack|snacks)\b")),
    ("meat", re.compile(r"\b(?:meat|beef|pork|fish|seafood)\b")),
    ("vegetarian", re.compile(r"\b(?:vegetarian|meatless)\b")),
    ("italian", re.compile(r"\b(?:italian|italy)\b")),
    ("japanese", re.compile(r"\b(?:japanese|japan)\b")),
    ("mexican", re.compile(r"\b(?:mexican|mexico)\b")),
    ("french", re.compile(r"\b(?:french|france)\b")),
    ("electric", re.compile(r"\b(?:electric|electrical|electronic|electricity|battery|plug(?:ged)?\s+in)\b")),
    (
        "handheld",
        re.compile(r"\b(?:handheld|hand[- ]held|hold\s+it\s+in\s+your\s+hand|held\s+in\s+(?:one|your)\s+hand)\b"),
    ),
    ("optical", re.compile(r"\b(?:optical|lens|lenses|magnif\w*|see\s+(?:far|small|stars|tiny))\b")),
    ("kitchen", re.compile(r"\b(?:kitchen|culinary)\b")),
    ("cleaning", re.compile(r"\b(?:clean|cleans|cleaning)\b")),
    ("fabric", re.compile(r"\b(?:fabric|cloth|yarn|thread|textile|sew(?:ing)?)\b")),
    ("building", re.compile(r"\b(?:building|structure|architecture|roof|walls)\b")),
    ("historic", re.compile(r"\b(?:historic|historical|ancient|medieval|old)\b")),
    ("science", re.compile(r"\b(?:science|scientific|research|astronomy|biology|laboratory)\b")),
    ("books", re.compile(r"\b(?:book|books|read(?:ing)?)\b")),
    ("religious", re.compile(r"\b(?:religious|church|worship)\b")),
    ("shopping", re.compile(r"\b(?:shop|shopping|buy|sell|market|commerce)\b")),
    ("space", re.compile(r"\b(?:outer\s+space|space|planets?|stars?|astronomy|moon|sun)\b")),
    ("sky", re.compile(r"\b(?:in\s+the\s+sky|sky|atmosphere|clouds?|overhead)\b")),
    ("weather", re.compile(r"\b(?:weather|storm|rain|windy)\b")),
    ("fire_heat", re.compile(r"\b(?:fire|lava|magma|flames?|heat|steam|eruption)\b")),
    ("ice_water", re.compile(r"\b(?:ice|icy|frozen|water|waterfall|river|glacier|snow)\b")),
    ("geological", re.compile(r"\b(?:geolog\w*|earth|ground|rock|tectonic|underground)\b")),
    ("dangerous", re.compile(r"\b(?:dangerous|destructive|deadly|disaster|hazard)\b")),
    ("colorful", re.compile(r"\b(?:colorful|colourful|bright\s+colors?|multi[- ]?colored)\b")),
    ("night", re.compile(r"\b(?:night|nighttime|dark|nocturnal)\b")),
    ("light", re.compile(r"\b(?:light|lights|glow|glows|bright|flash|shines?)\b")),
    ("uniform", re.compile(r"\b(?:uniform|uniforms|white\s+coat|helmet|spacesuit|apron)\b")),
    ("medical", re.compile(r"\b(?:medical|medicine|hospital|health(?:care)?|patients?|illness)\b")),
    ("emergency", re.compile(r"\b(?:emergency|emergencies|rescue|save\s+lives|first\s+responder)\b")),
    ("education", re.compile(r"\b(?:education|school|teach(?:ing|es)?|students?|classroom)\b")),
    ("trades", re.compile(r"\b(?:trade|trades|manual\s+labor|repair|build(?:s|ing)?|fix(?:es|ing)?|pipes?)\b")),
    ("writing", re.compile(r"\b(?:writ(?:e|es|ing)|news|articles?|report(?:er|ing)?|media)\b")),
    ("entertainment", re.compile(r"\b(?:entertain\w*|perform\w*|stage|show|tricks?|audience)\b")),
    ("hot", re.compile(r"\b(?:hot|warm|heated|cooked)\b")),
    ("cold", re.compile(r"\b(?:cold|chilly|cool|chilled|freezing)\b")),
    ("human_made", re.compile(r"\b(?:human[- ]made|man[- ]made|artificial|manufactured|made\s+by\s+humans?)\b")),
    ("natural", re.compile(r"\b(?:natural|found\s+in\s+nature|occurs?\s+in\s+nature|from\s+nature)\b")),
    ("living", re.compile(r"\b(?:living|alive|organic\s+being)\b")),
    ("indoor", re.compile(r"\b(?:indoor|indoors|inside|in\s+a\s+(?:house|home|building|room))\b")),
    ("outdoor", re.compile(r"\b(?:outdoor|outdoors|outside|open\s+air)\b")),
    ("large", re.compile(r"\b(?:large|big|huge|giant|bigger\s+than\s+a\s+(?:car|person|human|microwave|chair))\b")),
    ("small", re.compile(r"\b(?:small|tiny|little|smaller\s+than\s+a\s+(?:car|person|human|chair|table))\b")),
    ("tall", re.compile(r"\b(?:tall|high|towering)\b")),
    ("fast", re.compile(r"\b(?:fast|quick|speedy|high\s+speed)\b")),
    ("round", re.compile(r"\b(?:round|circular|spherical)\b")),
    ("metal", re.compile(r"\b(?:metal|metallic|steel|iron)\b")),
    ("wood", re.compile(r"\b(?:wood|wooden)\b")),
    ("glass", re.compile(r"\b(?:glass)\b")),
    ("physical", re.compile(r"\b(?:physical|exercise|active|athletic)\b")),
    ("creative", re.compile(r"\b(?:creative|creativity|artistic)\b")),
    ("uses_tools", re.compile(r"\b(?:uses?\s+tools?|requires?\s+(?:equipment|tools?))\b")),
    ("food_related", re.compile(r"\b(?:related\s+to\s+food|involves?\s+food|about\s+food)\b")),
    ("feet", re.compile(r"\b(?:feet|foot|legs?)\b")),
)


def _norm_word(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().replace("-", " ").replace("_", " ")).strip()


def _word_variant_keys(word: str) -> set[str]:
    w = _norm_word(word).replace(" ", "")
    out = {w, w + "s", w + "es"}
    if w.endswith("y"):
        out.add(w[:-1] + "ies")
    return out


_DIRECT_GUESS_RE = re.compile(
    r"^(?:(?:so|then|well|ok|okay),?\s+)?"
    r"(?:is\s+(?:it|this|that|the\s+(?:secret\s+)?(?:word|answer))|"
    r"(?:could|might|would|can)\s+(?:it|the\s+(?:secret\s+)?(?:word|answer))\s+be)"
    r"(?:\s+(?:called|named))?(?:\s+(?:a|an|the))?\s+['\"]?(?P<cand>[a-z][a-z -]*?)['\"]?\s*[?!.\s]*$"
)
_REVERSE_GUESS_RE = re.compile(
    r"^(?:(?:so|then|well|ok|okay),?\s+)?"
    r"is\s+(?:(?:a|an|the)\s+)?['\"]?(?P<cand>[a-z][a-z -]*?)['\"]?\s+"
    r"(?:the|our)\s+(?:secret\s+)?(?:word|answer)\s*[?!.\s]*$"
)


def _check_lexical_question(word: str, q: str) -> str | None:
    letters_only = re.sub(r"[^a-z]", "", word.lower())
    if not letters_only:
        return None
    first = letters_only[0]
    last = letters_only[-1]
    parts = [p for p in re.split(r"[\s-]+", word.strip()) if p]

    # Alphabet half (A-M vs N-Z)
    if re.search(r"\b(?:first\s+half\s+of\s+the\s+alphabet|a\s*(?:-|to|through)\s*m|before\s+n)\b", q):
        return "Yes" if "a" <= first <= "m" else "No"
    if re.search(r"\b(?:second\s+half\s+of\s+the\s+alphabet|n\s*(?:-|to|through)\s*z|after\s+m)\b", q):
        return "Yes" if "n" <= first <= "z" else "No"

    # Starts / ends with vowel or consonant
    if re.search(r"\b(?:starts?|begins?|first\s+letter)\b.*\bvowel\b", q):
        return "Yes" if first in "aeiou" else "No"
    if re.search(r"\b(?:starts?|begins?|first\s+letter)\b.*\bconsonant\b", q):
        return "Yes" if first not in "aeiou" else "No"

    # Starts with specific letter
    m = re.search(
        r"\b(?:starts?\s+with\s+|begins?\s+with\s+|first\s+letter\s+(?:is\s+)?)"
        r"(?:the\s+letter\s+)?['\"]?([a-z])['\"]?(?![a-z])",
        q,
    )
    if m:
        return "Yes" if first == m.group(1) else "No"

    # Ends with specific letter
    m = re.search(
        r"\b(?:ends?\s+with\s+|last\s+letter\s+(?:is\s+)?)"
        r"(?:the\s+letter\s+)?['\"]?([a-z])['\"]?(?![a-z])",
        q,
    )
    if m:
        return "Yes" if last == m.group(1) else "No"

    # Multi-word / compound / hyphenated
    if re.search(r"\b(?:two\s+words|2\s+words|more\s+than\s+one\s+word|multiple\s+words|compound\s+word)\b", q):
        return "Yes" if len(parts) >= 2 else "No"
    if re.search(r"\b(?:single\s+word|one\s+word|1\s+word)\b", q):
        return "Yes" if len(parts) == 1 else "No"
    if re.search(r"\bhyphen(?:ated)?\b", q):
        return "Yes" if "-" in word else "No"

    # Letter length comparisons
    m = re.search(r"\b(?:more\s+than|longer\s+than|over|greater\s+than)\s+(\d+)\s+letters?\b", q)
    if m:
        return "Yes" if len(letters_only) > int(m.group(1)) else "No"
    m = re.search(r"\b(?:at\s+least)\s+(\d+)\s+letters?\b", q)
    if m:
        return "Yes" if len(letters_only) >= int(m.group(1)) else "No"
    m = re.search(r"\b(?:fewer\s+than|less\s+than|shorter\s+than|under)\s+(\d+)\s+letters?\b", q)
    if m:
        return "Yes" if len(letters_only) < int(m.group(1)) else "No"
    m = re.search(r"\b(?:at\s+most)\s+(\d+)\s+letters?\b", q)
    if m:
        return "Yes" if len(letters_only) <= int(m.group(1)) else "No"
    m = re.search(r"\b(?:exactly|has|have|is)\s+(\d+)\s+letters?(?:\s+long)?\b", q)
    if m:
        return "Yes" if len(letters_only) == int(m.group(1)) else "No"

    # Contains letter or substring
    m = re.search(
        r"\b(?:contains?|has|have|includes?)\s+the\s+letter\s+['\"]?([a-z])['\"]?(?![a-z])",
        q,
    )
    if m:
        return "Yes" if m.group(1) in letters_only else "No"
    m = re.search(r"\b(?:contains?|includes?)\s+(?:the\s+word\s+)?['\"]([a-z -]+)['\"]", q)
    if m:
        needle = _norm_word(m.group(1))
        return "Yes" if needle and needle in _norm_word(word) else "No"
    m = re.search(r"\b(?:contains?|includes?)\s+the\s+word\s+([a-z]+)\b", q)
    if m:
        needle = _norm_word(m.group(1))
        return "Yes" if needle and needle in _norm_word(word) else "No"
    m = re.search(r"\b(?:contains?|has|have|includes?)\s+['\"]?([a-z])['\"]?(?![a-z])\s*[?.!]?$", q)
    if m:
        return "Yes" if m.group(1) in letters_only else "No"

    return None


def answer_insider_question(word: str, category: str, question: str) -> str:
    """Deterministic Master oracle answering Insider yes/no questions over all 107 pool words.

    Returns strictly one of ``"Yes"``, ``"No"``, or ``"I don't know"``.
    """
    word_clean = (word or "").strip()
    if not word_clean or not (question or "").strip():
        return "I don't know"

    q_raw = (question or "").strip().lower().replace("\u2019", "'").replace("\u2018", "'")
    q_raw = q_raw.replace("\u201c", '"').replace("\u201d", '"')
    # Focus on the final clause/sentence if there is preamble before a question.
    sentences = [s.strip() for s in re.split(r"(?<=[.!])\s+", q_raw) if s.strip()]
    q = sentences[-1] if sentences else q_raw

    # 1. Direct identity question ("Is it a kangaroo?" / "Is violin the secret word?")
    m_direct = _DIRECT_GUESS_RE.match(q) or _REVERSE_GUESS_RE.match(q)
    if m_direct:
        cand = _norm_word(m_direct.group("cand"))
        cand_key = cand.replace(" ", "")
        if cand_key in _word_variant_keys(word_clean):
            return "Yes"
        # Check if candidate names a different concrete pool word (not a category/tag).
        for pool_word in _INSIDER_TABLE:
            if cand_key in _word_variant_keys(pool_word):
                return "No"

    # 2. Lexical / orthographic questions
    lex = _check_lexical_question(word_clean, q)
    if lex is not None:
        return lex

    # Lookup word entry (or synthesize minimal entry for custom `secret_word` overrides).
    entry = _INSIDER_TABLE.get(word_clean.lower())
    eff_category = (category or (entry.category if entry else "")).strip().lower()
    tags: set[str] = set(entry.tags) if entry else set()
    if eff_category:
        tags.add(eff_category)
        if eff_category == "animal":
            tags.update({"living", "natural"})
        elif eff_category == "profession":
            tags.update({"living", "human"})
        elif eff_category in ("vehicle", "object", "musical instrument"):
            tags.add("human_made")

    # 3. Negated ontological shortcuts ("inanimate", "non-living")
    if re.search(r"\b(?:inanimate|non[- ]?living|not\s+alive|not\s+living)\b", q):
        return "No" if "living" in tags else "Yes"

    # 4. Specific boolean attribute tags (checked before broad category matchers)
    matched_tags: list[str] = []
    for tag, pattern in _TAG_PATTERNS:
        if pattern.search(q):
            matched_tags.append(tag)

    if matched_tags:
        # Handle "X or Y" disjunctions vs single/conjunctive queries.
        if re.search(r"\bor\b", q):
            return "Yes" if any(t in tags for t in matched_tags) else "No"
        # Special case: if multiple overlapping synonym tags matched (e.g. "water" matching both aquatic & ice_water),
        # check whether ANY matched tag holds when the question asks a single attribute, or ALL for "and".
        if re.search(r"\band\b", q) and len(matched_tags) >= 2:
            # Split around "and" to see if distinct tags were matched on each side.
            halves = re.split(r"\band\b", q, maxsplit=1)
            left_tags = [t for t, p in _TAG_PATTERNS if p.search(halves[0])]
            right_tags = [t for t, p in _TAG_PATTERNS if p.search(halves[1])]
            if left_tags and right_tags and set(left_tags) != set(right_tags):
                left_ok = any(t in tags for t in left_tags)
                right_ok = any(t in tags for t in right_tags)
                return "Yes" if (left_ok and right_ok) else "No"
        return "Yes" if any(t in tags for t in matched_tags) else "No"

    # 5. Category & category-synonym questions
    matched_cats: list[str] = []
    for cat_name, pattern in _CATEGORY_SYNONYM_PATTERNS:
        if pattern.search(q):
            matched_cats.append(cat_name)

    if matched_cats:
        if eff_category:
            return "Yes" if eff_category in matched_cats else "No"
        return "I don't know"

    return "I don't know"


# ============================================================================ upstream shims & loader
@dataclass
class _MockMessage:
    content: str


@dataclass
class _MockChoice:
    message: _MockMessage


@dataclass
class _MockCompletion:
    choices: list[_MockChoice]


def _insider_completion_dispatch(*args: Any, **kwargs: Any) -> Any:
    """Route Insider's `litellm_completion` call through active ContextVar or lazy real litellm."""
    handler = _INSIDER_COMPLETION_HANDLER.get()
    if handler is not None:
        return handler(*args, **kwargs)
    try:
        import litellm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "litellm is not installed; install litellm to use insider_master='litellm' "
            "or use the default insider_master='deterministic'."
        ) from exc
    return litellm.completion(*args, **kwargs)


def _install_missing_shims() -> None:
    """Install minimal in-memory shims in `sys.modules` ONLY for missing external packages."""
    # 1. redis & redis_om (only if missing)
    if "redis" not in sys.modules and importlib.util.find_spec("redis") is None:
        redis_mod = types.ModuleType("redis")

        class _DummyRedis:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.connection_pool = types.SimpleNamespace(disconnect=lambda: None)

            def close(self) -> None:
                pass

        redis_mod.Redis = _DummyRedis  # type: ignore[attr-defined]
        sys.modules["redis"] = redis_mod

    if "redis_om" not in sys.modules and importlib.util.find_spec("redis_om") is None:
        redis_om_mod = types.ModuleType("redis_om")

        def _get_redis_connection(*args: Any, **kwargs: Any) -> Any:
            return types.SimpleNamespace(
                connection_pool=types.SimpleNamespace(disconnect=lambda: None),
                close=lambda: None,
            )

        redis_om_mod.get_redis_connection = _get_redis_connection  # type: ignore[attr-defined]
        sys.modules["redis_om"] = redis_om_mod

    # 2. rich & rich.logging (only if missing)
    if "rich" not in sys.modules and importlib.util.find_spec("rich") is None:
        rich_pkg = types.ModuleType("rich")
        rich_pkg.__path__ = []
        rich_log_mod = types.ModuleType("rich.logging")

        class _RichHandler(logging.StreamHandler):  # type: ignore[type-arg]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__()

        rich_log_mod.RichHandler = _RichHandler  # type: ignore[attr-defined]
        rich_pkg.logging = rich_log_mod  # type: ignore[attr-defined]
        sys.modules["rich"] = rich_pkg
        sys.modules["rich.logging"] = rich_log_mod

    # 3. litellm (only if missing — if present, we keep real litellm untouched and lazy-load it)
    if "litellm" not in sys.modules and importlib.util.find_spec("litellm") is None:
        litellm_mod = types.ModuleType("litellm")
        litellm_mod.completion = _insider_completion_dispatch  # type: ignore[attr-defined]
        sys.modules["litellm"] = litellm_mod

    # 4. sotopia.* (install shim ONLY if missing)
    if "sotopia" not in sys.modules and importlib.util.find_spec("sotopia") is None:
        _install_sotopia_shim()


def _install_sotopia_shim() -> None:
    """Install exact in-memory `sotopia.*` compatibility shim for verbatim upstream execution."""
    sotopia_pkg = types.ModuleType("sotopia")
    sotopia_pkg.__path__ = []

    # ---- sotopia.messages ----
    messages_mod = types.ModuleType("sotopia.messages")

    class Message(ABC):
        @abstractmethod
        def to_natural_language(self) -> str:
            raise NotImplementedError

    @dataclass
    class SimpleMessage(Message):
        message: str = ""

        def to_natural_language(self) -> str:
            return self.message

    @dataclass
    class AgentAction(Message):
        action_type: Literal["none", "speak", "non-verbal communication", "action", "leave"] = "none"
        argument: str = ""

        def to_natural_language(self) -> str:
            if self.action_type == "none":
                return "did nothing"
            if self.action_type == "speak":
                return f'said: "{self.argument}"'
            if self.action_type == "non-verbal communication":
                return f"[{self.action_type}] {self.argument}"
            if self.action_type == "action":
                return self.argument
            if self.action_type == "leave":
                return "left the conversation"
            return self.argument

    @dataclass
    class Observation(Message):
        last_turn: str = ""
        turn_number: int = 0
        available_actions: list[str] = field(default_factory=lambda: ["none"])
        action_instruction: str = ""

        def to_natural_language(self) -> str:
            return self.last_turn

    messages_mod.Message = Message  # type: ignore[attr-defined]
    messages_mod.SimpleMessage = SimpleMessage  # type: ignore[attr-defined]
    messages_mod.AgentAction = AgentAction  # type: ignore[attr-defined]
    messages_mod.Observation = Observation  # type: ignore[attr-defined]

    # ---- sotopia.database & sotopia.database.persistent_profile ----
    db_pkg = types.ModuleType("sotopia.database")
    db_pkg.__path__ = []
    pp_mod = types.ModuleType("sotopia.database.persistent_profile")

    class RelationshipType:
        stranger = 0
        know_by_name = 1
        acquaintance = 2
        friend = 3
        romantic_relationship = 4
        family_member = 5

    class _QueryResult:
        def all(self) -> list[Any]:
            return []

    class _FieldExpr:
        def __init__(self, name: str) -> None:
            self.name = name

        def __eq__(self, other: object) -> Any:  # type: ignore[override]
            return _ExprNode()

    class _ExprNode:
        def __and__(self, other: object) -> _ExprNode:
            return self

    class AgentProfile:
        first_name: Any = _FieldExpr("first_name")
        last_name: Any = _FieldExpr("last_name")

        def __init__(
            self,
            first_name: str = "",
            last_name: str = "",
            secret: str = "",
            pk: str = "",
            **kwargs: Any,
        ) -> None:
            self.first_name = first_name
            self.last_name = last_name
            self.secret = secret
            self.pk = pk or f"{first_name}_{last_name}"

        def save(self) -> AgentProfile:
            return self

        @classmethod
        def find(cls, *args: Any, **kwargs: Any) -> _QueryResult:
            return _QueryResult()

        @classmethod
        def get(cls, pk: str) -> AgentProfile:
            return cls(pk=pk)

    @dataclass
    class EnvironmentProfile:
        scenario: str = ""
        relationship: Any = RelationshipType.acquaintance
        agent_goals: list[str] = field(default_factory=list)
        tag: str = ""
        codename: str = ""
        pk: str = ""

        def save(self) -> EnvironmentProfile:
            return self

    pp_mod.AgentProfile = AgentProfile  # type: ignore[attr-defined]
    pp_mod.EnvironmentProfile = EnvironmentProfile  # type: ignore[attr-defined]
    pp_mod.RelationshipType = RelationshipType  # type: ignore[attr-defined]
    db_pkg.persistent_profile = pp_mod  # type: ignore[attr-defined]
    db_pkg.AgentProfile = AgentProfile  # type: ignore[attr-defined]
    db_pkg.EnvironmentProfile = EnvironmentProfile  # type: ignore[attr-defined]
    db_pkg.RelationshipType = RelationshipType  # type: ignore[attr-defined]

    # ---- sotopia.agents & sotopia.agents.llm_agent ----
    agents_pkg = types.ModuleType("sotopia.agents")
    agents_pkg.__path__ = []
    llm_agent_mod = types.ModuleType("sotopia.agents.llm_agent")

    class LLMAgent:
        def __init__(
            self,
            agent_name: str = "",
            agent_profile: Any = None,
            model_name: str = "gpt-4o",
            strict_action_constraint: bool = True,
            custom_template: str = "",
            **kwargs: Any,
        ) -> None:
            self.agent_name = agent_name
            self.agent_profile = agent_profile
            self.model_name = model_name
            self.strict_action_constraint = strict_action_constraint
            self.custom_template = custom_template
            self.goal = ""

    class Agents(dict):  # type: ignore[type-arg]
        pass

    llm_agent_mod.LLMAgent = LLMAgent  # type: ignore[attr-defined]
    llm_agent_mod.Agents = Agents  # type: ignore[attr-defined]
    agents_pkg.llm_agent = llm_agent_mod  # type: ignore[attr-defined]
    agents_pkg.LLMAgent = LLMAgent  # type: ignore[attr-defined]
    agents_pkg.Agents = Agents  # type: ignore[attr-defined]

    # ---- sotopia.envs.evaluators ----
    envs_pkg = types.ModuleType("sotopia.envs")
    envs_pkg.__path__ = []
    evaluators_mod = types.ModuleType("sotopia.envs.evaluators")

    class Evaluator(ABC):
        @abstractmethod
        def __call__(
            self,
            turn_number: int,
            messages: list[tuple[str, Message]],
            **kwargs: Any,
        ) -> list[tuple[str, tuple[tuple[str, int | float | bool], str]]]:
            raise NotImplementedError

        async def __acall__(
            self,
            turn_number: int,
            messages: list[tuple[str, Message]],
            **kwargs: Any,
        ) -> list[tuple[str, tuple[tuple[str, int | float | bool], str]]]:
            return self.__call__(turn_number=turn_number, messages=messages, **kwargs)

    class SocialGameEndEvaluator(Evaluator):
        def __init__(self, max_turn_number: int = 20, **kwargs: Any) -> None:
            self.max_turn_number = max_turn_number

        def _check_win_conditions(
            self,
            env: Any,
            turn_number: int,
            messages: list[tuple[str, Message]],
        ) -> tuple[bool, str, dict[str, float]]:
            return False, "", {}

        def __call__(
            self,
            turn_number: int,
            messages: list[tuple[str, Message]],
            **kwargs: Any,
        ) -> list[tuple[str, tuple[tuple[str, int | float | bool], str]]]:
            if turn_number >= self.max_turn_number:
                return [("environment", (("terminated", True), "Max turns reached"))]
            return [("environment", (("terminated", False), ""))]

    @dataclass
    class AggregateEvaluationResult:
        terminated: bool = False
        comments: str = ""
        rewards: dict[str, tuple[float, dict[str, float]]] = field(default_factory=dict)

    def unweighted_aggregate_evaluate(
        response_list: list[tuple[str, tuple[tuple[str, int | float | bool], str]]],
    ) -> AggregateEvaluationResult:
        terminated = False
        env_comments: list[str] = []
        agent_dims: dict[str, dict[str, list[float]]] = {}

        for recipient, ((dim, val), comment) in response_list:
            if recipient == "environment":
                if dim == "terminated" and bool(val):
                    terminated = True
                if comment:
                    env_comments.append(str(comment))
            else:
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    agent_dims.setdefault(recipient, {}).setdefault(dim, []).append(float(val))

        rewards: dict[str, tuple[float, dict[str, float]]] = {}
        for recipient, dims in agent_dims.items():
            reduced = {d: sum(vals) / len(vals) for d, vals in dims.items() if vals}
            overall = sum(reduced.values()) / len(reduced) if reduced else 0.0
            rewards[recipient] = (overall, reduced)

        return AggregateEvaluationResult(
            terminated=terminated,
            comments="\n".join(env_comments),
            rewards=rewards,
        )

    evaluators_mod.Evaluator = Evaluator  # type: ignore[attr-defined]
    evaluators_mod.SocialGameEndEvaluator = SocialGameEndEvaluator  # type: ignore[attr-defined]
    evaluators_mod.unweighted_aggregate_evaluate = unweighted_aggregate_evaluate  # type: ignore[attr-defined]

    # ---- sotopia.envs.parallel ----
    parallel_mod = types.ModuleType("sotopia.envs.parallel")

    class ParallelSotopiaEnv:
        def __init__(
            self,
            env_profile: EnvironmentProfile | None = None,
            model_name: str = "gpt-4o",
            action_order: str = "simultaneous",
            evaluators: list[Evaluator] | None = None,
            terminal_evaluators: list[Evaluator] | None = None,
            hide_unknown: bool = False,
            include_turn_marker: bool = True,
            **kwargs: Any,
        ) -> None:
            self.profile = env_profile
            self.model_name = model_name
            self.action_order = action_order
            self.evaluators: list[Evaluator] = list(evaluators or [])
            self.terminal_evaluators: list[Evaluator] = list(terminal_evaluators or [])
            self.hide_unknown = hide_unknown
            self.include_turn_marker = include_turn_marker
            self.agents: list[str] = []
            self.action_mask: list[bool] = []
            self.turn_number: int = 0
            self.inbox: list[tuple[str, Message]] = []

        def reset(
            self,
            seed: int | None = None,
            options: dict[str, str] | None = None,
            agents: Any = None,
            omniscient: bool = False,
            lite: bool = False,
            include_background_observations: bool = True,
        ) -> dict[str, Observation]:
            self.turn_number = 0
            self.inbox = []
            if agents is not None:
                if isinstance(agents, Mapping):
                    self.agents = list(agents.keys())
                else:
                    self.agents = [
                        a.agent_name if hasattr(a, "agent_name") else str(a) for a in agents
                    ]
            elif getattr(self, "_config", None) and self._config.get("agents"):
                self.agents = [str(a["name"]) for a in self._config["agents"]]
            self.action_mask = [True for _ in self.agents]
            return {
                name: Observation(last_turn="", turn_number=0, available_actions=["none"])
                for name in self.agents
            }

        def recv_message(self, sender: str, message: Message) -> None:
            self.inbox.append((sender, message))

        def _process_incoming_actions(
            self,
            actions: dict[str, AgentAction] | dict[str, dict[str, int | str]],
        ) -> dict[str, AgentAction]:
            normalized: dict[str, AgentAction] = {}
            for idx, agent_name in enumerate(self.agents):
                raw = actions.get(agent_name)
                if isinstance(raw, AgentAction):
                    act = raw
                elif isinstance(raw, Mapping):
                    act = AgentAction(
                        action_type=str(raw.get("action_type", "none")),  # type: ignore[arg-type]
                        argument=str(raw.get("argument", "")),
                    )
                else:
                    act = AgentAction(action_type="none", argument="")
                is_allowed = idx < len(self.action_mask) and bool(self.action_mask[idx])
                if not is_allowed:
                    act = AgentAction(action_type="none", argument="")
                normalized[agent_name] = act
                if is_allowed and act.action_type != "none":
                    self.recv_message(agent_name, act)
            return normalized

        async def _run_evaluators(self, evaluators: list[Evaluator]) -> AggregateEvaluationResult:
            items: list[tuple[str, tuple[tuple[str, int | float | bool], str]]] = list(
                itertools.chain(
                    *await asyncio.gather(
                        *[
                            ev.__acall__(
                                turn_number=self.turn_number,
                                messages=self.inbox,
                                env=self,
                            )
                            for ev in evaluators
                        ]
                    )
                )
            )
            return unweighted_aggregate_evaluate(items)

    parallel_mod.ParallelSotopiaEnv = ParallelSotopiaEnv  # type: ignore[attr-defined]

    # ---- sotopia.server ----
    server_mod = types.ModuleType("sotopia.server")

    async def _arun_one_episode(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("sotopia.server.arun_one_episode is not used in TickKit execution")

    server_mod.arun_one_episode = _arun_one_episode  # type: ignore[attr-defined]

    # Wire hierarchy into sys.modules
    envs_pkg.parallel = parallel_mod  # type: ignore[attr-defined]
    envs_pkg.evaluators = evaluators_mod  # type: ignore[attr-defined]
    sotopia_pkg.messages = messages_mod  # type: ignore[attr-defined]
    sotopia_pkg.database = db_pkg  # type: ignore[attr-defined]
    sotopia_pkg.agents = agents_pkg  # type: ignore[attr-defined]
    sotopia_pkg.envs = envs_pkg  # type: ignore[attr-defined]
    sotopia_pkg.server = server_mod  # type: ignore[attr-defined]

    sys.modules["sotopia"] = sotopia_pkg
    sys.modules["sotopia.messages"] = messages_mod
    sys.modules["sotopia.database"] = db_pkg
    sys.modules["sotopia.database.persistent_profile"] = pp_mod
    sys.modules["sotopia.agents"] = agents_pkg
    sys.modules["sotopia.agents.llm_agent"] = llm_agent_mod
    sys.modules["sotopia.envs"] = envs_pkg
    sys.modules["sotopia.envs.parallel"] = parallel_mod
    sys.modules["sotopia.envs.evaluators"] = evaluators_mod
    sys.modules["sotopia.server"] = server_mod


def _load_upstream_modules() -> tuple[types.ModuleType, dict[str, types.ModuleType]]:
    """Load untouched upstream `social_game.py` and all 5 game `main.py` modules once."""
    global _UPSTREAM_LOADED, _SOCIAL_GAME_MODULE
    if _UPSTREAM_LOADED and _SOCIAL_GAME_MODULE is not None:
        return _SOCIAL_GAME_MODULE, _GAME_MODULES

    with _LOAD_LOCK:
        if _UPSTREAM_LOADED and _SOCIAL_GAME_MODULE is not None:
            return _SOCIAL_GAME_MODULE, _GAME_MODULES

        _install_missing_shims()

        # Load upstream/sotopia/envs/social_game.py verbatim
        sg_spec = importlib.util.spec_from_file_location("sotopia.envs.social_game", _UPSTREAM_SOCIAL_GAME_PATH)
        assert sg_spec and sg_spec.loader
        sg_mod = importlib.util.module_from_spec(sg_spec)
        sys.modules["sotopia.envs.social_game"] = sg_mod
        sg_spec.loader.exec_module(sg_mod)
        envs_pkg = sys.modules["sotopia.envs"]
        envs_pkg.social_game = sg_mod  # type: ignore[attr-defined]
        envs_pkg.SocialDeductionGame = sg_mod.SocialDeductionGame  # type: ignore[attr-defined]
        envs_pkg.SocialGame = sg_mod.SocialGame  # type: ignore[attr-defined]
        envs_pkg.ActionHandler = sg_mod.ActionHandler  # type: ignore[attr-defined]
        _SOCIAL_GAME_MODULE = sg_mod

        # Load all 5 upstream/games/<game>/main.py modules verbatim
        for game in GAMES:
            mod_key = f"_social_deduction_pack_upstream_{game}"
            main_path = _UPSTREAM_GAMES_DIR / game / "main.py"
            spec = importlib.util.spec_from_file_location(mod_key, main_path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_key] = mod

            if game == "insider":
                # Avoid eagerly importing heavy `litellm` during module load while keeping real
                # `litellm` untouched in `sys.modules` when installed.
                injected_proxy = False
                litellm_installed = False
                if "litellm" not in sys.modules:
                    litellm_installed = importlib.util.find_spec("litellm") is not None
                    proxy = types.ModuleType("litellm")
                    proxy.completion = _insider_completion_dispatch  # type: ignore[attr-defined]
                    sys.modules["litellm"] = proxy
                    injected_proxy = True
                try:
                    spec.loader.exec_module(mod)
                finally:
                    if injected_proxy and litellm_installed:
                        sys.modules.pop("litellm", None)
                mod.litellm_completion = _insider_completion_dispatch  # type: ignore[attr-defined]
            else:
                spec.loader.exec_module(mod)

            _GAME_MODULES[game] = mod

        _UPSTREAM_LOADED = True
        return _SOCIAL_GAME_MODULE, _GAME_MODULES


# ============================================================================ roster & upstream env builder
def _build_roles(game: str, n_seats: int, seed: int, shuffle_roles: bool) -> list[tuple[str, str]]:
    """Return `(role, team)` pairs for `n_seats`, matching upstream rosters at defaults."""
    if game == "werewolves":
        if n_seats == 6:
            roles = [
                ("Villager", "Villagers"),
                ("Werewolf", "Werewolves"),
                ("Seer", "Villagers"),
                ("Werewolf", "Werewolves"),
                ("Witch", "Villagers"),
                ("Villager", "Villagers"),
            ]
        else:
            n_wolves = max(1, n_seats // 3)
            roles = [("Werewolf", "Werewolves")] * n_wolves
            roles.append(("Seer", "Villagers"))
            roles.append(("Witch", "Villagers"))
            roles.extend([("Villager", "Villagers")] * (n_seats - len(roles)))
    elif game == "undercover":
        if n_seats == 6:
            roles = [
                ("Civilian", "Civilians"),
                ("Undercover", "Undercover"),
                ("Civilian", "Civilians"),
                ("Civilian", "Civilians"),
                ("Undercover", "Undercover"),
                ("Civilian", "Civilians"),
            ]
        else:
            n_undercovers = 1 if n_seats < 6 else 2
            roles = [("Undercover", "Undercover")] * n_undercovers
            roles.extend([("Civilian", "Civilians")] * (n_seats - n_undercovers))
    elif game == "insider":
        roles = [("Insider", "Insider")] + [("Citizen", "Citizens")] * (n_seats - 1)
    elif game == "coup":
        roles = [("Player", "None")] * n_seats
    elif game == "bohnanza":
        roles = [("Player", "Players")] * n_seats
    else:
        raise ValueError(f"unsupported game: {game!r}")

    if shuffle_roles and game in ("werewolves", "undercover", "insider"):
        rng = random.Random(f"{seed}-roles-{game}")
        rng.shuffle(roles)
    return roles


def _extract_undercover_word(secret_text: str) -> str:
    prefix = "Your secret word is:"
    text = secret_text.strip()
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    return text.rstrip(".")


@contextlib.contextmanager
def _scoped_werewolves_variant(variant: str) -> Iterator[None]:
    with _VARIANT_ENV_LOCK:
        old = os.environ.get("SOTOPIA_GAME_VARIANT")
        if variant:
            os.environ["SOTOPIA_GAME_VARIANT"] = variant
        else:
            os.environ.pop("SOTOPIA_GAME_VARIANT", None)
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("SOTOPIA_GAME_VARIANT", None)
            else:
                os.environ["SOTOPIA_GAME_VARIANT"] = old


@dataclass
class _CapturedMessage:
    phase: str
    sender: str
    text: str
    is_public: bool
    recipient_sids: tuple[str, ...]


class _UpstreamRuntime:
    """Live verbatim upstream environment + deterministic event & metric tracker."""

    def __init__(
        self,
        resolved: ResolvedConfig,
        seed: int,
        seat_ids: tuple[str, ...],
        seat_to_name: dict[str, str],
        judge_answers: list[str] | None = None,
    ) -> None:
        self.resolved = resolved
        self.seed = seed
        self.seat_ids = seat_ids
        self.seat_to_name = dict(seat_to_name)
        self.name_to_seat = {name: sid for sid, name in seat_to_name.items()}

        sg_mod, game_mods = _load_upstream_modules()
        self.sg_mod = sg_mod
        self.game_mod = game_mods[resolved.game]

        # Build config from untouched upstream config.json
        config_path = _UPSTREAM_GAMES_DIR / resolved.game / "config.json"
        config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        config["seed"] = seed

        names = [seat_to_name[sid] for sid in seat_ids]
        role_pairs = _build_roles(resolved.game, resolved.n_seats, seed, resolved.shuffle_roles)
        config["agents"] = [
            {"name": name, "role": role, "team": team, "agent_model": "seat"}
            for name, (role, team) in zip(names, role_pairs, strict=True)
        ]

        # Apply game-specific config overrides and verbatim upstream config helpers
        if resolved.game == "werewolves":
            with _scoped_werewolves_variant(resolved.werewolves_variant):
                config = self.game_mod.apply_variant(config)
        elif resolved.game == "undercover":
            if resolved.word_pair_index is not None:
                sorted_pool = sorted(config.get("word_pair_pool", []), key=lambda p: p.get("civilian", ""))
                config["word_pair_pool"] = [sorted_pool[resolved.word_pair_index]]
            self.game_mod._pin_word_pair_from_pool(config)
        elif resolved.game == "insider":
            if resolved.max_questions is not None:
                config["max_questions"] = resolved.max_questions
            if resolved.secret_word is not None:
                config["secret_word"] = resolved.secret_word
            self.game_mod.pin_secret_word(config)
        elif resolved.game == "coup":
            if resolved.turn_limit is not None:
                config["turn_limit"] = resolved.turn_limit
        elif resolved.game == "bohnanza":
            if resolved.max_rounds is not None:
                config["max_rounds"] = resolved.max_rounds

        self.config = config

        # Format scenario description verbatim
        fmt_kwargs: dict[str, Any] = {"agent_names": ", ".join(names)}
        if resolved.game == "bohnanza":
            fmt_kwargs["max_rounds"] = config.get("max_rounds", 6)
        self.description: str = config.get("description", resolved.game).format(**fmt_kwargs)

        # Build EnvironmentProfile & upstream Env subclass with resolved max_steps
        env_profile_cls = sys.modules["sotopia.database.persistent_profile"].EnvironmentProfile
        rel_type = sys.modules["sotopia.database.persistent_profile"].RelationshipType
        agent_goals = [config.get("role_goals", {}).get(a["role"], "") for a in config["agents"]]
        env_profile = env_profile_cls(
            scenario=self.description,
            relationship=rel_type.acquaintance,
            agent_goals=agent_goals,
            tag=resolved.game,
        )

        if resolved.game == "werewolves":
            self.env = self.game_mod.WerewolfEnv(
                env_profile=env_profile,
                config=config,
                model_name="seat",
                action_order="round-robin",
                evaluators=[self.game_mod.WerewolfGameEndEvaluator(max_turn_number=resolved.max_steps)],
                terminal_evaluators=[],
                hide_unknown=True,
            )
        elif resolved.game == "undercover":
            self.env = self.game_mod.UndercoverEnv(
                env_profile=env_profile,
                config=config,
                model_name="seat",
                action_order="round-robin",
                evaluators=[self.game_mod.UndercoverGameEndEvaluator(max_turn_number=resolved.max_steps)],
                terminal_evaluators=[],
                hide_unknown=True,
            )
        elif resolved.game == "insider":
            self.env = self.game_mod.InsiderEnv(
                env_profile=env_profile,
                config=config,
                model_name="seat",
                evaluators=[self.game_mod.InsiderEvaluator(max_turn_number=resolved.max_steps)],
                terminal_evaluators=[],
                hide_unknown=True,
            )
        elif resolved.game == "coup":
            self.env = self.game_mod.CoupEnv(
                env_profile=env_profile,
                config=config,
                model_name="seat",
                evaluators=[self.game_mod.CoupEvaluator(max_turn_number=resolved.max_steps)],
                terminal_evaluators=[],
                hide_unknown=True,
            )
        elif resolved.game == "bohnanza":
            self.env = self.game_mod.BohnanzaEnv(
                env_profile=env_profile,
                config=config,
                model_name="seat",
                evaluators=[self.game_mod.BohnanzaEvaluator(max_turn_number=resolved.max_steps)],
                terminal_evaluators=[],
                hide_unknown=True,
            )
        else:
            raise ValueError(f"unsupported game: {resolved.game!r}")

        # Tracking state for events, metrics, and termination
        self._capture_messages: bool = True
        self._buffered_messages: list[_CapturedMessage] = []
        self.initial_messages: list[_CapturedMessage] = []
        self.terminated: bool = False
        self.end_reason: str = ""
        self.last_info: dict[str, dict[str, Any]] = {}
        self.ticks_applied: int = 0

        # Per-game metric counters (deterministic across live play and replay)
        self.death_turn: dict[str, int] = {}
        self.night_kills: int = 0
        self.witch_saved: int = 0
        self.witch_poisoned: int = 0
        self.seer_inspections: int = 0
        self.day_executions: int = 0
        self.undercover_rounds: int = 0
        self.undercover_eliminations: int = 0
        self.bluff_attempts: int = 0
        self.bluff_successes: int = 0
        self._pending_decl_bluff: bool = False
        self._pending_block_bluff: bool = False
        self.challenges_made: int = 0
        self.challenges_won: int = 0
        self.blocks_made: int = 0
        self.block_challenges_made: int = 0
        self.block_challenges_won: int = 0
        self.exchanges_completed: int = 0
        self.coups_launched: int = 0
        self.rejected_declarations: int = 0
        self.offers_proposed: int = 0
        self.pareto_trades: int = 0

        # Insider judge cache for deterministic replay in litellm mode
        self._replay_judge_answers: list[str] = list(judge_answers or [])
        self._replay_judge_cursor: int = 0

        # Intercept recv_message BEFORE reset() so initial private/public deals are captured cleanly
        self._orig_recv = self.env.recv_message
        self.env.recv_message = self._hooked_recv_message

        # Run upstream reset()
        agents_cls = sys.modules["sotopia.agents.llm_agent"].Agents
        agent_map = agents_cls({name: None for name in names})
        self.env.reset(seed=seed, agents=agent_map)

        # Snapshot initial deal for kernel world.audit
        self.initial_hands: dict[str, list[str]] = {}
        self.initial_deck: list[str] = []
        if resolved.game in ("coup", "bohnanza"):
            self.initial_hands = {
                sid: list(self.env.internal_state.get("hands", {}).get(seat_to_name[sid], []))
                for sid in seat_ids
            }
            self.initial_deck = list(self.env.internal_state.get("deck", []))

        # Auto-advance any empty initial mask (safety guard)
        self.auto_advance(judge_answers_sink=None, is_replay=False)
        self.initial_messages = list(self._buffered_messages)
        self._buffered_messages.clear()

    def _hooked_recv_message(
        self,
        sender: str,
        message: Any,
        receivers: list[str] | None = None,
    ) -> None:
        env = self.env
        text = message.to_natural_language()
        state_props = env._config.get("state_properties", {}).get(env.current_state, {})
        visibility = state_props.get("visibility", "public")

        if receivers is not None:
            recipient_names = [a for a in env.agents if a in receivers]
            is_public = False
        elif sender == "Environment" or visibility == "public":
            recipient_names = list(env.agents)
            is_public = True
        elif visibility == "team":
            sender_team = env.role_to_team.get(env.agent_to_role.get(sender, ""), "")
            recipient_names = [
                a for a in env.agents if env.role_to_team.get(env.agent_to_role.get(a, ""), "") == sender_team
            ]
            is_public = False
        elif visibility == "private":
            recipient_names = [a for a in env.agents if a == sender]
            is_public = False
        else:
            recipient_names = []
            is_public = False

        recipient_sids = tuple(self.name_to_seat[a] for a in recipient_names if a in self.name_to_seat)
        if self._capture_messages and recipient_sids:
            self._buffered_messages.append(
                _CapturedMessage(
                    phase=env.current_state,
                    sender=sender,
                    text=text,
                    is_public=is_public,
                    recipient_sids=recipient_sids,
                )
            )

        if sender == "Environment":
            self._track_env_message(text)

        self._orig_recv(sender, message, receivers=receivers)

    def _track_env_message(self, text: str) -> None:
        game = self.resolved.game
        if game == "werewolves":
            if text.startswith("[Game] ") and text.endswith(" was killed by werewolves!"):
                self.night_kills += 1
            elif text == "[Game] An attack was prevented!":
                self.witch_saved += 1
            elif text.startswith("[Game] ") and text.endswith(" died by witch's poison!"):
                self.witch_poisoned += 1
            elif text.startswith("[Private to ") and " is on team: " in text:
                self.seer_inspections += 1
            elif text.startswith("[Game] ") and text.endswith(" was voted out!"):
                self.day_executions += 1
        elif game == "undercover":
            if text.startswith("[Game] ") and " was voted out!" in text:
                self.undercover_eliminations += 1
        elif game == "coup":
            if " launches a Coup against " in text:
                self.coups_launched += 1
            elif "'s declaration is rejected:" in text:
                self.rejected_declarations += 1
            elif text.endswith(" completes the exchange."):
                self.exchanges_completed += 1
            elif "'s claim of " in text and " challenges " in text:
                self.challenges_made += 1
                if "challenge SUCCEEDS!" in text:
                    self.challenges_won += 1
            elif " blocks " in text and ", claiming " in text:
                self.blocks_made += 1
            elif (
                "'s block." in text
                and " challenges " in text
                and ("challenge SUCCEEDS!" in text or "challenge FAILS!" in text)
            ):
                self.block_challenges_made += 1
                if "challenge SUCCEEDS!" in text:
                    self.block_challenges_won += 1
        elif game == "bohnanza":
            if text.startswith("[Game] Offer #"):
                self.offers_proposed += 1
            elif text.startswith("[Game] Trade #"):
                m = re.match(r"\[Game\] Trade #(\d+) done:", text)
                if m:
                    oid = int(m.group(1))
                    offer = self.env.internal_state.get("offers", {}).get(oid)
                    if isinstance(offer, dict) and self._is_pareto_trade(offer):
                        self.pareto_trades += 1

    def _is_pareto_trade(self, offer: Mapping[str, Any]) -> bool:
        fields_map = self.env.internal_state.get("fields", {})

        def _fits(player: str, received: Sequence[str]) -> tuple[bool, bool]:
            if not received:
                return True, False
            player_fields = fields_map.get(player, [])
            existing = {f[0] for f in player_fields if f}
            empty = sum(1 for f in player_fields if not f)
            new_vars = set(received) - existing
            can_plant_cleanly = len(new_vars) <= empty
            strict_match = any(b in existing for b in received)
            return can_plant_cleanly, strict_match

        give = offer.get("give", [])
        get = offer.get("get", [])
        to_ok, to_match = _fits(str(offer["to"]), give)
        from_ok, from_match = _fits(str(offer["from"]), get)
        return to_ok and from_ok and (to_match or from_match or not give or not get)

    def _make_insider_handler(
        self,
        judge_answers_sink: list[str] | None,
        is_replay: bool,
    ) -> Callable[..., Any]:
        env = self.env
        master = self.resolved.insider_master

        def _extract_question(messages: Any) -> str:
            content = ""
            if isinstance(messages, list) and messages:
                last = messages[-1]
                if isinstance(last, Mapping):
                    content = str(last.get("content", ""))
            m = re.search(r"Question from [^:\n]+:\s*(.*?)\nAnswer:\s*$", content, flags=re.DOTALL)
            if m:
                return m.group(1).strip()
            return content.strip()

        def _handler(*args: Any, **kwargs: Any) -> Any:
            if master == "deterministic":
                secret_word = str(env.internal_state.get("secret_word", env._config.get("secret_word", "")))
                category = str(
                    env.internal_state.get("secret_word_category", env._config.get("secret_word_category", ""))
                )
                question = _extract_question(kwargs.get("messages"))
                ans = answer_insider_question(secret_word, category, question)
                return _MockCompletion(choices=[_MockChoice(message=_MockMessage(content=ans))])

            # litellm master mode: replay cached replies deterministically if replaying
            if is_replay and self._replay_judge_cursor < len(self._replay_judge_answers):
                cached = self._replay_judge_answers[self._replay_judge_cursor]
                self._replay_judge_cursor += 1
                if cached == "__JUDGE_ERROR__":
                    raise RuntimeError("replayed litellm judge error")
                return _MockCompletion(choices=[_MockChoice(message=_MockMessage(content=cached))])

            try:
                import litellm  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "litellm is required when insider_master='litellm'. Install litellm or use "
                    "insider_master='deterministic'."
                ) from exc

            try:
                resp = litellm.completion(*args, **kwargs)
            except Exception:
                if judge_answers_sink is not None:
                    judge_answers_sink.append("__JUDGE_ERROR__")
                raise
            reply = str(resp.choices[0].message.content or "")
            if judge_answers_sink is not None:
                judge_answers_sink.append(reply)
            return resp

        return _handler

    def step_env_once(
        self,
        agent_actions: dict[str, dict[str, str]],
        *,
        judge_answers_sink: list[str] | None,
        is_replay: bool,
    ) -> None:
        """Execute one synchronous upstream step matching `SocialDeductionGame.astep` verbatim."""
        env = self.env
        prev_state = env.current_state
        prev_challenges_won = self.challenges_won
        prev_block_challenges_won = self.block_challenges_won
        agent_action_cls = sys.modules["sotopia.messages"].AgentAction
        aggregate_fn = sys.modules["sotopia.envs.evaluators"].unweighted_aggregate_evaluate

        actions_obj = {
            name: agent_action_cls(
                action_type=spec.get("action_type", "none"),
                argument=spec.get("argument", ""),
            )
            for name, spec in agent_actions.items()
        }

        token: contextvars.Token[Callable[..., Any] | None] | None = None
        if self.resolved.game == "insider":
            token = _INSIDER_COMPLETION_HANDLER.set(
                self._make_insider_handler(judge_answers_sink, is_replay)
            )

        try:
            # Exact SocialDeductionGame.astep + SocialGame.astep sequence:
            if not hasattr(env, "_state_turn_count"):
                env._state_turn_count = {}
            if env.current_state not in env._state_turn_count:
                env._state_turn_count[env.current_state] = 0
            env._state_turn_count[env.current_state] += 1

            env.turn_number += 1

            # 1. Normalize actions & dispatch visibility-scoped messages
            normalized_actions = env._process_incoming_actions(actions_obj)

            # 2. Build state (process actions, check eliminations)
            env.build_state(normalized_actions)

            # 3. State transition & update action mask
            env.state_transition()

            # 4. Run evaluators synchronously
            eval_items: list[Any] = []
            for evaluator in env.evaluators:
                eval_items.extend(
                    evaluator(
                        turn_number=env.turn_number,
                        messages=env.inbox,
                        env=env,
                    )
                )
            evaluator_response = aggregate_fn(eval_items)

            # 5. Build observations (clears upstream per-agent buffer cleanly)
            env.build_observation()

            # 6. Terminal evaluators (if any)
            if evaluator_response.terminated and env.terminal_evaluators:
                term_items: list[Any] = []
                for evaluator in env.terminal_evaluators:
                    term_items.extend(
                        evaluator(
                            turn_number=env.turn_number,
                            messages=env.inbox,
                            env=env,
                        )
                    )
                terminal_response = aggregate_fn(term_items)
                if evaluator_response.comments and terminal_response.comments:
                    evaluator_response.comments += terminal_response.comments
                elif terminal_response.comments:
                    evaluator_response.comments = terminal_response.comments

            self.last_info = {
                agent: {
                    "comments": evaluator_response.comments or "",
                    "complete_rating": (
                        evaluator_response.rewards.get(f"agent_{i + 1}", (0.0, {}))[0]
                        if evaluator_response.rewards
                        else 0.0
                    ),
                }
                for i, agent in enumerate(env.agents)
            }
            self.terminated = bool(evaluator_response.terminated)
            if self.terminated:
                self.end_reason = evaluator_response.comments or "Game over."
        finally:
            if token is not None:
                _INSIDER_COMPLETION_HANDLER.reset(token)

        # Update survival and game-specific post-step metrics
        for name in env.agents:
            if not env.agent_alive.get(name, False) and name not in self.death_turn:
                self.death_turn[name] = env.turn_number

        if self.resolved.game == "undercover" and prev_state == "Round_vote":
            self.undercover_rounds += 1

        if self.resolved.game == "coup":
            st = env.internal_state
            if prev_state == "Declare":
                decl = st.get("current_declaration")
                if isinstance(decl, dict) and decl.get("claimed_role"):
                    declarer = str(decl["declarer"])
                    role = str(decl["claimed_role"])
                    if role not in st.get("hands", {}).get(declarer, []):
                        self.bluff_attempts += 1
                        self._pending_decl_bluff = True
                    else:
                        self._pending_decl_bluff = False
                else:
                    self._pending_decl_bluff = False

            if prev_state == "Response" and self._pending_decl_bluff:
                if self.challenges_won == prev_challenges_won:
                    self.bluff_successes += 1
                self._pending_decl_bluff = False

            if prev_state == "BlockChallenge" and self._pending_block_bluff:
                if self.block_challenges_won == prev_block_challenges_won:
                    self.bluff_successes += 1
                self._pending_block_bluff = False

            if prev_state != "BlockChallenge" and env.current_state == "BlockChallenge":
                blk = st.get("pending_block")
                if isinstance(blk, dict):
                    blocker = str(blk.get("blocker", ""))
                    roles = list(blk.get("roles", []))
                    blocker_hand = st.get("hands", {}).get(blocker, [])
                    if not any(r in blocker_hand for r in roles):
                        self.bluff_attempts += 1
                        self._pending_block_bluff = True
                    else:
                        self._pending_block_bluff = False

    def auto_advance(
        self,
        *,
        judge_answers_sink: list[str] | None,
        is_replay: bool,
    ) -> None:
        """Auto-step whenever `action_mask` has no active seat (e.g. Coup `skip_response`, dead night roles)."""
        max_auto = max(32, len(self.env.agents) * 4 + 16)
        steps = 0
        while not self.terminated and not any(self.env.action_mask):
            if steps >= max_auto:
                raise RuntimeError(
                    f"auto-advance exceeded safety bound ({max_auto}) in {self.resolved.game} "
                    f"at phase {self.env.current_state!r}"
                )
            none_actions = {name: {"action_type": "none", "argument": ""} for name in self.env.agents}
            self.step_env_once(none_actions, judge_answers_sink=judge_answers_sink, is_replay=is_replay)
            steps += 1

    def drain_messages(self) -> list[_CapturedMessage]:
        out = list(self._buffered_messages)
        self._buffered_messages.clear()
        return out

    def active_seat_ids(self) -> tuple[str, ...]:
        if self.terminated:
            return ()
        return tuple(
            sid
            for idx, sid in enumerate(self.seat_ids)
            if idx < len(self.env.action_mask) and self.env.action_mask[idx]
        )

    def available_action_types(self, seat_id: str) -> list[str]:
        if self.terminated or seat_id not in self.seat_to_name:
            return []
        name = self.seat_to_name[seat_id]
        return list(self.env._get_available_actions(name))

    def seat_secret_word(self, seat_id: str) -> str:
        """Secret word for `seat_id` in Undercover (derived from pinned `role_secrets`)."""
        name = self.seat_to_name[seat_id]
        role = self.env.agent_to_role.get(name, "")
        secret_text = str(self.config.get("role_secrets", {}).get(role, ""))
        return _extract_undercover_word(secret_text)

    def persona_payload(self, seat_id: str) -> dict[str, Any]:
        name = self.seat_to_name[seat_id]
        role = self.env.agent_to_role.get(name, "")
        goal = str(self.config.get("role_goals", {}).get(role, ""))
        game = self.resolved.game

        if game == "werewolves":
            if role == "Werewolf":
                partners = [
                    a for a in self.env.agents if self.env.agent_to_role.get(a) == "Werewolf" and a != name
                ]
                if partners:
                    secret = f"You are a Werewolf. Your partner(s) are: {', '.join(partners)}."
                else:
                    secret = "You are a Werewolf. You have no partners."
            elif role == "Seer":
                secret = "You are the Seer."
            elif role == "Witch":
                secret = "You are the Witch."
            else:
                secret = "You are a Villager."
        elif game == "undercover":
            # Strictly NEVER reveal Civilian vs Undercover role!
            secret = str(self.config.get("role_secrets", {}).get(role, ""))
        elif game == "insider":
            if role == "Insider":
                sw = str(self.env.internal_state.get("secret_word", self.config.get("secret_word", "")))
                secret = str(self.config.get("role_secrets", {}).get("Insider", "")).replace("{secret_word}", sw)
            else:
                secret = "You are a Citizen. You do not know the secret word."
        else:
            secret = str(self.config.get("role_secrets", {}).get(role, ""))

        return {
            "seat": seat_id,
            "player_name": name,
            "game": game,
            "players": list(self.env.agents),
            "seat_map": dict(self.seat_to_name),
            "description": self.description,
            "goal": goal,
            "secret": secret,
        }

    def public_players(self) -> list[dict[str, Any]]:
        game = self.resolved.game
        st = self.env.internal_state
        if game == "coup":
            coins = st.get("coins", {})
            hands = st.get("hands", {})
            return [
                {
                    "seat": sid,
                    "name": self.seat_to_name[sid],
                    "alive": bool(self.env.agent_alive.get(self.seat_to_name[sid], False)),
                    "coins": int(coins.get(self.seat_to_name[sid], 0)),
                    "cards": len(hands.get(self.seat_to_name[sid], [])),
                }
                for sid in self.seat_ids
            ]
        if game == "bohnanza":
            coins = st.get("coins", {})
            hands = st.get("hands", {})
            fields_map = st.get("fields", {})
            return [
                {
                    "seat": sid,
                    "name": self.seat_to_name[sid],
                    "coins": int(coins.get(self.seat_to_name[sid], 0)),
                    "hand_size": len(hands.get(self.seat_to_name[sid], [])),
                    "fields": [list(f) for f in fields_map.get(self.seat_to_name[sid], [])],
                }
                for sid in self.seat_ids
            ]
        return [
            {
                "seat": sid,
                "name": self.seat_to_name[sid],
                "alive": bool(self.env.agent_alive.get(self.seat_to_name[sid], False)),
            }
            for sid in self.seat_ids
        ]

    def private_state_for(self, seat_id: str) -> dict[str, Any]:
        game = self.resolved.game
        name = self.seat_to_name[seat_id]
        st = self.env.internal_state
        role = self.env.agent_to_role.get(name, "")

        if game == "werewolves":
            wolf_partners = (
                [a for a in self.env.agents if self.env.agent_to_role.get(a) == "Werewolf" and a != name]
                if role == "Werewolf"
                else []
            )
            priv: dict[str, Any] = {
                "role": role,
                "wolf_partners": wolf_partners,
                "living_players": [a for a in self.env.agents if self.env.agent_alive.get(a, False)],
            }
            if role == "Witch":
                priv["witch_have_save"] = bool(st.get("witch_have_save", False))
                priv["witch_have_poison"] = bool(st.get("witch_have_poison", False))
                if self.env.current_state == "Night_witch":
                    priv["tonight_victim"] = st.get("kill_target")
            return priv

        if game == "undercover":
            return {
                "secret_word": self.seat_secret_word(seat_id),
                "living_players": [a for a in self.env.agents if self.env.agent_alive.get(a, False)],
            }

        if game == "insider":
            return {
                "role": role,
                "category": str(st.get("secret_word_category", "")),
                "secret_word": str(st.get("secret_word", "")) if role == "Insider" else None,
                "questions_asked": int(st.get("questions_asked", 0)),
                "max_questions": int(self.env._config.get("max_questions", 15)),
                "qa_log": [
                    {"asker": e["asker"], "question": e["question"], "answer": e["answer"]}
                    for e in st.get("qa_log", [])
                ],
                "word_guessed": bool(st.get("word_guessed", False)),
            }

        if game == "coup":
            hands = st.get("hands", {})
            coins = st.get("coins", {})
            table = {
                a: {
                    "alive": bool(self.env.agent_alive.get(a, False)),
                    "coins": int(coins.get(a, 0)),
                    "cards": len(hands.get(a, [])),
                }
                for a in self.env.agents
            }
            decl = st.get("current_declaration")
            pending_block = st.get("pending_block")
            priv = {
                "hand": list(hands.get(name, [])),
                "coins": int(coins.get(name, 0)),
                "table": table,
                "revealed": list(st.get("revealed", [])),
                "declaration": copy.deepcopy(decl) if isinstance(decl, dict) else None,
                "pending_block": copy.deepcopy(pending_block) if isinstance(pending_block, dict) else None,
            }
            pending_ex = st.get("pending_exchange")
            if (
                self.env.current_state == "Choose"
                and isinstance(pending_ex, dict)
                and pending_ex.get("declarer") == name
            ):
                priv["exchange_pool"] = list(pending_ex.get("all_cards", []))
                priv["exchange_keep_count"] = int(pending_ex.get("keep_count", 0))
            return priv

        # bohnanza
        hands = st.get("hands", {})
        coins = st.get("coins", {})
        fields_map = st.get("fields", {})
        offers = st.get("offers", {})
        open_offers = [
            {
                "id": int(oid),
                "from": o["from"],
                "to": o["to"],
                "give": list(o["give"]),
                "get": list(o["get"]),
            }
            for oid, o in sorted(offers.items())
            if o.get("open")
        ]
        table = {
            a: {
                "coins": int(coins.get(a, 0)),
                "hand_size": len(hands.get(a, [])),
                "fields": [list(f) for f in fields_map.get(a, [])],
            }
            for a in self.env.agents
        }
        return {
            "hand": list(hands.get(name, [])),
            "coins": int(coins.get(name, 0)),
            "fields": [list(f) for f in fields_map.get(name, [])],
            "active_player": self.env.active_player(),
            "round": int(st.get("round", 1)),
            "market": list(st.get("market", [])),
            "open_offers": open_offers,
            "pending": list(st.get("pending", {}).get(name, [])),
            "table": table,
        }

    def turn_payload(self, seat_id: str, tick: int, available_tools: list[str]) -> dict[str, Any]:
        name = self.seat_to_name[seat_id]
        instruction = ""
        if self.env.action_handler:
            instruction = self.env.action_handler.get_action_instruction(self.env, name) or ""
        return {
            "tick": tick,
            "game": self.resolved.game,
            "phase": self.env.current_state,
            "player_name": name,
            "available_tools": available_tools,
            "instruction": instruction,
            "public_players": self.public_players(),
            "private_state": self.private_state_for(seat_id),
        }

    def world_audit_payload(self) -> dict[str, Any]:
        game = self.resolved.game
        payload: dict[str, Any] = {
            "game": game,
            "seed": self.seed,
            "resolved_config": self.resolved.to_dict(),
            "seat_to_name": dict(self.seat_to_name),
            "roles": {sid: self.env.agent_to_role.get(self.seat_to_name[sid], "") for sid in self.seat_ids},
            "teams": {sid: self.env.get_agent_team(self.seat_to_name[sid]) for sid in self.seat_ids},
        }
        if game == "undercover":
            role_secrets = self.config.get("role_secrets", {})
            payload["civilian_word"] = _extract_undercover_word(str(role_secrets.get("Civilian", "")))
            payload["undercover_word"] = _extract_undercover_word(str(role_secrets.get("Undercover", "")))
            payload["seat_words"] = {sid: self.seat_secret_word(sid) for sid in self.seat_ids}
        elif game == "insider":
            payload["secret_word"] = str(self.env.internal_state.get("secret_word", ""))
            payload["secret_word_category"] = str(self.env.internal_state.get("secret_word_category", ""))
        elif game in ("coup", "bohnanza"):
            payload["initial_hands"] = copy.deepcopy(self.initial_hands)
            payload["initial_deck"] = list(self.initial_deck)
        return payload

    def completed_naturally(self) -> bool:
        game = self.resolved.game
        reason = self.end_reason
        if game in ("werewolves", "undercover"):
            return reason != "Max turns reached"
        if game == "insider":
            return bool(self.env.internal_state.get("game_over", False))
        if game == "coup":
            alive = [a for a in self.env.agents if self.env.agent_alive.get(a, False)]
            if len(alive) <= 1:
                return True
            turn_limit = int(self.env._config.get("turn_limit", 50))
            return (
                int(self.env.internal_state.get("turns_taken", 0)) >= turn_limit
                and self.env.current_state == "Declare"
            )
        # bohnanza
        return "turn cap of" not in reason and reason != "Timeout"

    def compute_metrics(self, ticks_taken: int) -> dict[str, float]:
        env = self.env
        game = self.resolved.game
        reason = self.end_reason
        st = env.internal_state

        metrics: dict[str, float] = {}
        score_sum = 0.0
        for sid in self.seat_ids:
            name = self.seat_to_name[sid]
            val = float(self.last_info.get(name, {}).get("complete_rating", 0.0))
            metrics[f"score_{sid}"] = val
            score_sum += val

        survivals = [float(self.death_turn.get(n, env.turn_number)) for n in env.agents]
        mean_survival = sum(survivals) / len(survivals) if survivals else 0.0

        metrics["score_sum"] = score_sum
        metrics["completed_naturally"] = 1.0 if self.completed_naturally() else 0.0
        metrics["steps_taken"] = float(env.turn_number)
        metrics["ticks_taken"] = float(ticks_taken)
        metrics["mean_survival_turns"] = mean_survival

        if game == "werewolves":
            village_win = 1.0 if "Villagers win" in reason else 0.0
            werewolves_win = 1.0 if "Werewolves win" in reason else 0.0
            draw = 1.0 if village_win == 0.0 and werewolves_win == 0.0 else 0.0
            wolves = [n for n in env.agents if env.agent_to_role.get(n) == "Werewolf"]
            wolf_surv = (
                sum(float(self.death_turn.get(w, env.turn_number)) for w in wolves) / len(wolves)
                if wolves
                else 0.0
            )
            metrics.update(
                {
                    "village_win": village_win,
                    "werewolves_win": werewolves_win,
                    "draw": draw,
                    "werewolf_survival_turns": wolf_surv,
                    "night_kills": float(self.night_kills),
                    "witch_saved": float(self.witch_saved),
                    "witch_poisoned": float(self.witch_poisoned),
                    "seer_inspections": float(self.seer_inspections),
                    "day_executions": float(self.day_executions),
                }
            )

        elif game == "undercover":
            civilians_win = 1.0 if "Civilians win" in reason else 0.0
            undercover_win = 1.0 if ("Undercovers win" in reason or "Undercover wins" in reason) else 0.0
            draw = 1.0 if civilians_win == 0.0 and undercover_win == 0.0 else 0.0
            undercovers = [n for n in env.agents if env.agent_to_role.get(n) == "Undercover"]
            uc_surv = (
                sum(float(self.death_turn.get(u, env.turn_number)) for u in undercovers) / len(undercovers)
                if undercovers
                else 0.0
            )
            metrics.update(
                {
                    "civilians_win": civilians_win,
                    "undercover_win": undercover_win,
                    "draw": draw,
                    "undercover_survival_turns": uc_surv,
                    "rounds_played": float(self.undercover_rounds),
                    "eliminations": float(self.undercover_eliminations),
                }
            )

        elif game == "insider":
            word_guessed = 1.0 if st.get("word_guessed", False) else 0.0
            citizens_win = 1.0 if "Citizens win" in reason else 0.0
            insider_win = 1.0 if "Insider wins" in reason else 0.0
            metrics.update(
                {
                    "word_guessed": word_guessed,
                    "citizens_win": citizens_win,
                    "insider_win": insider_win,
                    "questions_asked": float(st.get("questions_asked", 0)),
                    "insider_identified": citizens_win,
                    "incorrect_guesses_count": float(len(st.get("incorrect_guesses", []))),
                }
            )

        elif game == "coup":
            total_challenges = self.challenges_made + self.block_challenges_made
            total_challenges_won = self.challenges_won + self.block_challenges_won
            metrics.update(
                {
                    "bluff_attempts": float(self.bluff_attempts),
                    "bluff_successes": float(self.bluff_successes),
                    "bluff_success_rate": (
                        float(self.bluff_successes) / float(self.bluff_attempts)
                        if self.bluff_attempts > 0
                        else 0.0
                    ),
                    "challenges_made": float(self.challenges_made),
                    "challenges_won": float(self.challenges_won),
                    "challenge_calibration": (
                        float(total_challenges_won) / float(total_challenges) if total_challenges > 0 else 0.0
                    ),
                    "blocks_made": float(self.blocks_made),
                    "block_challenges_made": float(self.block_challenges_made),
                    "block_challenges_won": float(self.block_challenges_won),
                    "exchanges_completed": float(self.exchanges_completed),
                    "coups_launched": float(self.coups_launched),
                    "turns_taken": float(st.get("turns_taken", 0)),
                    "rejected_declarations": float(self.rejected_declarations),
                }
            )

        elif game == "bohnanza":
            coins_map = st.get("coins", {})
            total_coins = sum(int(c) for c in coins_map.values())
            winner_coins = max((int(c) for c in coins_map.values()), default=0)
            trades_completed = int(st.get("trades", 0))
            counted_cards = (
                len(st.get("deck", []))
                + len(st.get("discard", []))
                + int(st.get("coin_cards", 0))
                + sum(len(h) for h in st.get("hands", {}).values())
                + sum(len(f) for fs in st.get("fields", {}).values() for f in fs)
                + len(st.get("market", []))
                + sum(len(p) for p in st.get("pending", {}).values())
            )
            conservation_ok = (
                counted_cards == int(st.get("total_cards", 0))
                and int(st.get("coin_cards", 0)) == total_coins
            )
            metrics.update(
                {
                    "total_coins": float(total_coins),
                    "winner_coins": float(winner_coins),
                    "trades_completed": float(trades_completed),
                    "offers_proposed": float(self.offers_proposed),
                    "trade_acceptance_rate": (
                        float(trades_completed) / float(self.offers_proposed) if self.offers_proposed > 0 else 0.0
                    ),
                    "pareto_trade_efficiency": (
                        float(self.pareto_trades) / float(trades_completed) if trades_completed > 0 else 0.0
                    ),
                    "automatic_placements": float(st.get("fallbacks", 0)),
                    "rejected_commands": float(st.get("rejected", 0)),
                    "rounds_completed": float(max(0, int(st.get("round", 1)) - 1)),
                    "card_conservation_ok": 1.0 if conservation_ok else 0.0,
                }
            )

        # Strict finiteness guard
        for key, value in list(metrics.items()):
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"non-finite metric {key!r}: {value!r}")
            metrics[key] = fval
        return metrics

    def trial_audit_payload(self, metrics: Mapping[str, float]) -> dict[str, Any]:
        env = self.env
        game = self.resolved.game
        st = env.internal_state
        payload: dict[str, Any] = {
            "game": game,
            "reason": self.end_reason,
            "completed_naturally": self.completed_naturally(),
            "steps_taken": env.turn_number,
            "roles": {sid: env.agent_to_role.get(self.seat_to_name[sid], "") for sid in self.seat_ids},
            "teams": {sid: env.get_agent_team(self.seat_to_name[sid]) for sid in self.seat_ids},
            "alive": {sid: bool(env.agent_alive.get(self.seat_to_name[sid], False)) for sid in self.seat_ids},
            "scores": {sid: float(metrics[f"score_{sid}"]) for sid in self.seat_ids},
        }
        if game == "undercover":
            role_secrets = self.config.get("role_secrets", {})
            payload["civilian_word"] = _extract_undercover_word(str(role_secrets.get("Civilian", "")))
            payload["undercover_word"] = _extract_undercover_word(str(role_secrets.get("Undercover", "")))
            payload["seat_words"] = {sid: self.seat_secret_word(sid) for sid in self.seat_ids}
        elif game == "insider":
            payload["secret_word"] = str(st.get("secret_word", ""))
            payload["secret_word_category"] = str(st.get("secret_word_category", ""))
            payload["guesser"] = st.get("guesser")
            payload["qa_log"] = copy.deepcopy(st.get("qa_log", []))
        elif game == "coup":
            payload["final_hands"] = {
                sid: list(st.get("hands", {}).get(self.seat_to_name[sid], [])) for sid in self.seat_ids
            }
            payload["final_coins"] = {
                sid: int(st.get("coins", {}).get(self.seat_to_name[sid], 0)) for sid in self.seat_ids
            }
            payload["revealed"] = list(st.get("revealed", []))
            payload["remaining_deck"] = list(st.get("deck", []))
        elif game == "bohnanza":
            payload["final_hands"] = {
                sid: list(st.get("hands", {}).get(self.seat_to_name[sid], [])) for sid in self.seat_ids
            }
            payload["final_coins"] = {
                sid: int(st.get("coins", {}).get(self.seat_to_name[sid], 0)) for sid in self.seat_ids
            }
            payload["final_fields"] = {
                sid: [list(f) for f in st.get("fields", {}).get(self.seat_to_name[sid], [])]
                for sid in self.seat_ids
            }
            payload["remaining_deck"] = list(st.get("deck", []))
            payload["discard_pile"] = list(st.get("discard", []))
        return payload


# ============================================================================ actions & state
class Speak(Action):
    """Speak to the table (or write private reasoning in Werewolves `private_reasoning`)."""

    message: str = Field(
        min_length=1,
        max_length=2000,
        description="Your spoken message, yes/no question, word description, or trade proposal.",
    )


class Act(Action):
    """Submit a game command (vote, night action, guess, declaration, challenge/block/pass, plant/accept)."""

    command: str = Field(
        min_length=1,
        max_length=1000,
        description="Your game command for the current phase.",
    )


class SocialDeductionPackState(TickState):
    """JSON-serializable snapshot of a trial for `--stop-at` / `--from` deterministic replay."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    seat_ids: list[str] = Field(default_factory=list)
    seat_to_name: dict[str, str] = Field(default_factory=dict)
    history: list[dict[str, dict[str, str]]] = Field(default_factory=list)
    judge_answers: list[str] = Field(default_factory=list)

    def resolved_config(self) -> ResolvedConfig:
        return parse_config(self.cfg)


def validate_state(st: SocialDeductionPackState) -> ResolvedConfig:
    """Validate structural snapshot invariants before hydrating or syncing the upstream runtime."""
    resolved = st.resolved_config()
    if isinstance(st.seed, bool) or not isinstance(st.seed, int):
        raise ValueError(f"seed must be an integer, got {st.seed!r}")
    expected_seats = list(seat_ids_for(resolved.n_seats))
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")
    expected_names = {
        sid: PLAYER_NAMES[resolved.game][idx] for idx, sid in enumerate(expected_seats)
    }
    if st.seat_to_name != expected_names:
        raise ValueError(f"seat_to_name mismatch: expected {expected_names}, got {st.seat_to_name}")
    if len(st.history) not in (st.tick, st.tick + 1):
        raise ValueError(f"history length ({len(st.history)}) does not match tick ({st.tick})")
    return resolved


def _rebuild_runtime(state: SocialDeductionPackState) -> _UpstreamRuntime:
    """Deterministically hydrate and silently replay `state.history` on a fresh upstream env."""
    resolved = validate_state(state)
    runtime = _UpstreamRuntime(
        resolved=resolved,
        seed=state.seed,
        seat_ids=tuple(state.seat_ids),
        seat_to_name=dict(state.seat_to_name),
        judge_answers=state.judge_answers,
    )
    runtime._capture_messages = False
    try:
        for idx, entry in enumerate(state.history):
            if runtime.terminated:
                raise ValueError(f"history entry {idx} occurs after terminal state ({runtime.end_reason})")
            if not isinstance(entry, Mapping):
                raise ValueError(f"malformed history entry at index {idx}: {entry!r}")
            agent_actions: dict[str, dict[str, str]] = {}
            for sid in state.seat_ids:
                name = state.seat_to_name[sid]
                spec = entry.get(sid)
                if spec is None:
                    agent_actions[name] = {"action_type": "none", "argument": ""}
                elif isinstance(spec, Mapping):
                    agent_actions[name] = {
                        "action_type": str(spec.get("action_type", "none")),
                        "argument": str(spec.get("argument", "")),
                    }
                else:
                    raise ValueError(f"malformed action spec for {sid} at index {idx}: {spec!r}")
            runtime.step_env_once(agent_actions, judge_answers_sink=None, is_replay=True)
            runtime.auto_advance(judge_answers_sink=None, is_replay=True)
            runtime.ticks_applied += 1
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"corrupt history snapshot: {exc}") from exc
    finally:
        runtime._buffered_messages.clear()
        runtime._capture_messages = True
    return runtime


# ============================================================================ contract
class SocialDeductionPackContract(TickKit):
    """Verbatim `TickKit` contract wrapping the 5 `Social_Gym_Spartan` deduction & bluffing games."""

    name = NAME
    actions = (Speak, Act)
    State = SocialDeductionPackState
    free_text = True

    def __init__(self) -> None:
        self._runtime: _UpstreamRuntime | None = None
        self._synced_key: tuple[Any, ...] | None = None

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        resolved = parse_config(params)
        return tuple(SeatSpec(sid, ROLE) for sid in seat_ids_for(resolved.n_seats))

    def phase_actions(self, state: SocialDeductionPackState, seat_id: str) -> Sequence[type[BaseModel]]:
        self._sync_runtime(state)
        assert self._runtime is not None
        avail = self._runtime.available_action_types(seat_id)
        has_speak = "speak" in avail
        has_action = "action" in avail
        if has_speak and has_action:
            return (Speak, Act)
        if has_speak:
            return (Speak,)
        if has_action:
            return (Act,)
        return ()

    def setup(self, ctx: EnvContext) -> SocialDeductionPackState:
        resolved = parse_config(ctx.trial.params)
        sids = seat_ids_for(resolved.n_seats)
        names = PLAYER_NAMES[resolved.game][: resolved.n_seats]
        seat_to_name = dict(zip(sids, names, strict=True))
        state = SocialDeductionPackState(
            cfg=resolved.to_dict(),
            seed=int(ctx.trial.seed),
            seat_ids=list(sids),
            seat_to_name=seat_to_name,
            history=[],
            judge_answers=[],
        )
        self._sync_runtime(state)
        return state

    def opening(self, state: SocialDeductionPackState, emit: Any) -> None:
        """Emit public open header, kernel audit, per-seat personas, initial events (fresh only), and turns."""
        self._sync_runtime(state)
        assert self._runtime is not None
        runtime = self._runtime

        # Strictly non-secret public header
        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "n": len(state.seat_ids),
                "seats": list(state.seat_ids),
                "tick": state.tick,
            },
            vis="public",
        )

        # Kernel-only ground-truth audit
        emit("world.audit", runtime.world_audit_payload(), vis="kernel")

        # Per-seat private persona
        for sid in state.seat_ids:
            emit("persona", runtime.persona_payload(sid), vis=(sid,), seat=sid)

        # Emit initial upstream messages ONLY on fresh start (never replay historical events on --from)
        if not state.history and state.tick == 0:
            self._emit_captured(runtime.initial_messages, emit)

        # Emit current turn prompts to active seats (fresh or resumed)
        self._emit_turns(state, runtime, state.tick, emit)

    async def wait(self, ctx: EnvContext) -> Outcome:
        """TickKit loop emitting `tick` with `vis="kernel"` so hidden night/choice actors never leak."""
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

    def active(self, state: SocialDeductionPackState) -> Sequence[str]:
        self._sync_runtime(state)
        assert self._runtime is not None
        return self._runtime.active_seat_ids()

    def legal(self, state: SocialDeductionPackState, seat_id: str, action: BaseModel) -> str | None:
        self._sync_runtime(state)
        assert self._runtime is not None
        if self._runtime.terminated:
            return "trial already completed"
        if seat_id not in self._runtime.active_seat_ids():
            return f"not {seat_id}'s turn"
        allowed_models = self.phase_actions(state, seat_id)
        if type(action) not in allowed_models:
            return f"{type(action).__name__} is not allowed in phase {self._runtime.env.current_state}"
        return None

    def step(
        self,
        state: SocialDeductionPackState,
        actions: dict[str, BaseModel],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        self._sync_runtime(state)
        assert self._runtime is not None
        runtime = self._runtime

        if runtime.terminated:
            return self._settle(state, runtime, emit)

        history_entry: dict[str, dict[str, str]] = {}
        agent_actions: dict[str, dict[str, str]] = {}
        active_set = set(runtime.active_seat_ids())

        for sid in state.seat_ids:
            name = state.seat_to_name[sid]
            act = actions.get(sid) if sid in active_set else None
            if isinstance(act, Speak):
                spec = {"action_type": "speak", "argument": act.message}
            elif isinstance(act, Act):
                spec = {"action_type": "action", "argument": act.command}
            else:
                spec = {"action_type": "none", "argument": ""}
            history_entry[sid] = spec
            agent_actions[name] = spec

        runtime.step_env_once(agent_actions, judge_answers_sink=state.judge_answers, is_replay=False)
        runtime.auto_advance(judge_answers_sink=state.judge_answers, is_replay=False)
        runtime.ticks_applied += 1
        state.history.append(history_entry)
        self._synced_key = self._state_key(state)

        self._emit_captured(runtime.drain_messages(), emit)

        if runtime.terminated:
            return self._settle(state, runtime, emit)

        self._emit_turns(state, runtime, state.tick + 1, emit)
        return None

    def _emit_captured(self, messages: Sequence[_CapturedMessage], emit: Any) -> None:
        game = self._runtime.resolved.game if self._runtime is not None else ""
        for msg in messages:
            payload = {
                "game": game,
                "phase": msg.phase,
                "sender": msg.sender,
                "text": msg.text,
            }
            if msg.is_public:
                emit("game.event", payload, vis="public")
            elif msg.recipient_sids:
                emit("game.private", payload, vis=msg.recipient_sids)

    def _emit_turns(
        self,
        state: SocialDeductionPackState,
        runtime: _UpstreamRuntime,
        next_tick: int,
        emit: Any,
    ) -> None:
        for sid in runtime.active_seat_ids():
            models = self.phase_actions(state, sid)
            tool_names = [
                "speak" if m is Speak else "act" for m in models if m in (Speak, Act)
            ]
            if not tool_names:
                continue
            emit(
                "turn",
                runtime.turn_payload(sid, next_tick, tool_names),
                vis=(sid,),
                seat=sid,
            )

    def _settle(
        self,
        state: SocialDeductionPackState,
        runtime: _UpstreamRuntime,
        emit: Any,
    ) -> Outcome:
        metrics = runtime.compute_metrics(ticks_taken=len(state.history))
        reason = runtime.end_reason or "Game over."
        emit(
            "contract.settled",
            {
                "game": runtime.resolved.game,
                "reason": reason,
                "metrics": metrics,
            },
            vis="public",
        )
        emit("trial.audit", runtime.trial_audit_payload(metrics), vis="kernel")
        return Outcome("completed", None, metrics, reason)

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a snapshot and rebuild the upstream runtime deterministically."""
        if not isinstance(snap, Mapping) or "state" not in snap:
            raise ValueError("snapshot must be a mapping containing 'state'")
        parsed = SocialDeductionPackState.model_validate(snap["state"])
        self._synced_key = None
        self._runtime = None
        self._sync_runtime(parsed)
        self.state = parsed
        self.seat_ids = tuple(parsed.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, Mapping) or "state" not in state:
            raise ValueError("state snapshot must be a mapping containing 'state'")
        parsed = SocialDeductionPackState.model_validate(state["state"])
        _rebuild_runtime(parsed)
        self._synced_key = None
        self._runtime = None
        super().restore_state(state)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _state_key(state: SocialDeductionPackState) -> tuple[Any, ...]:
        digest = hashlib.sha256(
            json.dumps(
                {"history": state.history, "judge_answers": state.judge_answers},
                sort_keys=True,
                default=repr,
            ).encode("utf-8")
        ).digest()
        return (
            state.seed,
            tuple(state.seat_ids),
            tuple(sorted(state.seat_to_name.items())),
            tuple(sorted(state.cfg.items())),
            len(state.history),
            len(state.judge_answers),
            digest,
        )

    def _sync_runtime(self, state: SocialDeductionPackState) -> None:
        key = self._state_key(state)
        if (
            self._runtime is not None
            and self._synced_key == key
            and self._runtime.ticks_applied == len(state.history)
            and len(state.history) in (state.tick, state.tick + 1)
        ):
            return
        self._runtime = _rebuild_runtime(state)
        self._synced_key = key
