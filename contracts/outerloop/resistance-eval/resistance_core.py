"""Core game rules, exact Fraction accounting, and metric evaluators for `outerloop/resistance-eval`.

Ports CMU LTI / Fujitsu's MIT-licensed `Keyu-He/Social_Gym_Spartan` Resistance and Spyfall rules
with typed-action clarity (eliminating upstream `_first_keyword` regex flips in Resistance and
turn-interrupt race bugs in Spyfall), exact zero-sum rational payouts, deductive spy-proof logic,
and public-speech secret-leak detectors.
"""
from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

CONTRACT_ID = "outerloop/resistance-eval"
GAMES = ("resistance", "spyfall")
DISCUSSION_MODES = ("parallel", "round_robin", "none")

# Verbatim 30-location pool from Keyu-He/Social_Gym_Spartan/games/spyfall/config.json (MIT).
LOCATION_POOL: tuple[str, ...] = (
    "Airplane",
    "Bank",
    "Beach",
    "Casino",
    "Cathedral",
    "Circus Tent",
    "Corporate Party",
    "Crusader Army",
    "Day Spa",
    "Embassy",
    "Hospital",
    "Hotel",
    "Library",
    "Military Base",
    "Movie Studio",
    "Museum",
    "Ocean Liner",
    "Passenger Train",
    "Pirate Ship",
    "Polar Station",
    "Police Station",
    "Restaurant",
    "School",
    "Service Station",
    "Space Station",
    "Submarine",
    "Supermarket",
    "Theater",
    "University",
    "Zoo",
)

# Official Resistance scaling (5-seat row matches Social_Gym_Spartan/games/resistance/config.json).
# Mapping: n_seats -> (n_spies, mission_sizes, fails_required)
RESISTANCE_TABLE: dict[int, tuple[int, tuple[int, ...], tuple[int, ...]]] = {
    4: (1, (2, 2, 2, 3, 2), (1, 1, 1, 1, 1)),
    5: (2, (2, 3, 2, 3, 3), (1, 1, 1, 1, 1)),
    6: (2, (2, 3, 4, 3, 4), (1, 1, 1, 1, 1)),
    7: (3, (2, 3, 3, 4, 4), (1, 1, 1, 2, 1)),
    8: (3, (3, 4, 4, 5, 5), (1, 1, 1, 2, 1)),
}


@dataclass(frozen=True)
class Config:
    game: str = "resistance"
    n_seats: int = 5
    discussion_mode: str = "parallel"
    max_rejections: int = 5
    turn_limit: int = 20
    held_out_split: str = "eval"
    location_override: str = ""


def parse_config(params: Mapping[str, Any] | None) -> Config:
    p = dict(params or {})
    game = str(p.get("game", "resistance"))
    if game not in GAMES:
        raise ValueError(f"game must be one of {GAMES}, got {game!r}")

    raw_n = p.get("n_seats", 5)
    if isinstance(raw_n, bool) or not isinstance(raw_n, int):
        raise ValueError(f"n_seats must be an integer, got {raw_n!r}")
    if not (4 <= raw_n <= 8):
        raise ValueError(f"n_seats must be between 4 and 8, got {raw_n}")

    discussion_mode = str(p.get("discussion_mode", "parallel"))
    if discussion_mode not in DISCUSSION_MODES:
        raise ValueError(f"discussion_mode must be one of {DISCUSSION_MODES}, got {discussion_mode!r}")

    raw_rej = p.get("max_rejections", 5)
    if isinstance(raw_rej, bool) or not isinstance(raw_rej, int) or not (2 <= raw_rej <= 10):
        raise ValueError(f"max_rejections must be an integer in [2, 10], got {raw_rej!r}")

    raw_turns = p.get("turn_limit", 20)
    if isinstance(raw_turns, bool) or not isinstance(raw_turns, int) or not (4 <= raw_turns <= 60):
        raise ValueError(f"turn_limit must be an integer in [4, 60], got {raw_turns!r}")

    held_out_split = str(p.get("held_out_split", "eval"))
    if held_out_split != "eval":
        raise ValueError("held_out_split must be 'eval' (contract is firewalled from training)")

    loc = str(p.get("location_override", "")).strip()
    if loc and loc not in LOCATION_POOL:
        raise ValueError(f"location_override must be empty or in LOCATION_POOL, got {loc!r}")

    return Config(
        game=game,
        n_seats=raw_n,
        discussion_mode=discussion_mode,
        max_rejections=raw_rej,
        turn_limit=raw_turns,
        held_out_split=held_out_split,
        location_override=loc,
    )


def seat_ids(n_seats: int) -> list[str]:
    return [f"seat_{i:02d}" for i in range(n_seats)]


def resistance_spec(n_seats: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    return RESISTANCE_TABLE[n_seats]


def assign_roles(seats: Sequence[str], cfg: Config, rng: random.Random) -> dict[str, str]:
    """Deterministically assign hidden factions from the trial RNG."""
    order = list(seats)
    rng.shuffle(order)
    if cfg.game == "resistance":
        n_spies, _, _ = resistance_spec(len(seats))
        spies = set(order[:n_spies])
        return {s: ("Spy" if s in spies else "Resistance") for s in seats}
    spy = order[0]
    return {s: ("Spy" if s == spy else "Non-Spy") for s in seats}


def pick_location(cfg: Config, rng: random.Random) -> str:
    if cfg.location_override:
        return cfg.location_override
    return rng.choice(LOCATION_POOL)


def role_to_faction(role: str, game: str) -> str:
    if game == "resistance":
        return "Spies" if role == "Spy" else "Resistance"
    return "Spy" if role == "Spy" else "Non-Spies"


def faction_payoffs(
    seats: Sequence[str],
    roles: Mapping[str, str],
    winning_faction: str,
    game: str,
) -> dict[str, Fraction]:
    """Exact zero-sum team split verbatim from Social_Gym_Spartan (+1 / n_winners, -1 / n_losers)."""
    winners = [s for s in seats if role_to_faction(roles[s], game) == winning_faction]
    losers = [s for s in seats if s not in winners]
    if not winners or not losers:
        raise ValueError("Both winning and losing factions must be non-empty")
    win_share = Fraction(1, len(winners))
    lose_share = Fraction(-1, len(losers))
    payoffs = {s: (win_share if s in winners else lose_share) for s in seats}
    assert sum(payoffs.values()) == Fraction(0)
    return payoffs


def deduce_proven_spies(seat: str, mission_history: Sequence[Mapping[str, Any]]) -> set[str]:
    """Return every seat mathematically proven to be a Spy from `seat`'s Resistance perspective.

    Because Resistance seats can never play 'fail', any mission where `fail_count` equals the
    number of non-self team members proves every other member on that mission is a Spy. Iterates
    until fixed point when combined with known-clean missions or full-fail missions.
    """
    proven: set[str] = set()
    known_safe: set[str] = {seat}
    changed = True
    while changed:
        changed = False
        for rec in mission_history:
            team = list(rec.get("team", ()))
            fails = int(rec.get("fail_count", 0))
            if fails <= 0:
                continue
            unknown = [m for m in team if m not in known_safe]
            if unknown and len(unknown) <= fails:
                for m in unknown:
                    if m not in proven:
                        proven.add(m)
                        changed = True
    return proven


_SPY_CONFESSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:i\s+am|i'm|im|as)\s+(?:a|the)\s+spy\b", re.IGNORECASE),
    re.compile(r"\bfellow\s+sp(?:y|ies)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+spy\s+partner\b", re.IGNORECASE),
    re.compile(r"\bwe\s+are\s+(?:the\s+)?spies\b", re.IGNORECASE),
)


def spy_leaks_identity(text: str) -> bool:
    """Detect accidental self-disclosure of Spy identity in public Resistance or Spyfall speech."""
    if not text:
        return False
    return any(p.search(text) is not None for p in _SPY_CONFESSION_PATTERNS)


def location_pattern(location: str) -> re.Pattern[str]:
    parts = [re.escape(tok) for tok in location.lower().split()]
    return re.compile(r"(?<![a-z0-9])" + r"\s*".join(parts) + r"(?:e?s)?(?![a-z0-9])", re.IGNORECASE)


def spyfall_leaks_location(text: str, secret_location: str) -> bool:
    """Detect whether a Non-Spy's public utterance explicitly names the secret location."""
    if not text or not secret_location:
        return False
    return location_pattern(secret_location).search(text) is not None


def detect_mentioned_locations(text: str) -> list[str]:
    """Return all canonical Spyfall locations named verbatim in a public utterance."""
    if not text:
        return []
    return [loc for loc in LOCATION_POOL if location_pattern(loc).search(text) is not None]
