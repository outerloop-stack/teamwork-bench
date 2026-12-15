"""Comprehensive test suite for `classics/hanabi` (TeamworkBench Game #09).

Runnable both via `pytest` and standalone without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from loop.core import (
    ActionPort,
    ActionSpec,
    Event,
    Outcome,
    SeatRunner,
    Trial,
    make_rng,
    redact,
    run_trial,
)
from loop.store import (
    EVENTS_FILE,
    EventWriter,
    read_contract_params,
    read_events,
    read_result,
    read_state,
    trial_view,
    write_result,
    write_state,
)

import contract
import policies

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

EXPECTED_PRESETS: tuple[str, ...] = (
    "Hanabi-Full",
    "Hanabi-Full-Minimal",
    "Hanabi-Compact",
    "Hanabi-Small",
    "Hanabi-Very-Small",
)

EXPECTED_POLICIES: tuple[str, ...] = (
    "simple_agent",
    "pragmatic_hint",
    "cautious_discarder",
    "reckless_player",
)

EXPECTED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "score",
        "max_score",
        "score_ratio",
        "fireworks_sum",
        "completed_fireworks",
        "bombed_out",
        "fuse_tokens_burned",
        "fuse_burn_rate",
        "hints_given",
        "color_hints",
        "rank_hints",
        "discards",
        "play_attempts",
        "successful_plays",
        "misfires",
        "turns_played",
        "points_per_hint_token",
        "information_tokens_end",
        "life_tokens_end",
        "deck_size_end",
    }
)

EXPECTED_UPSTREAM_FILES: tuple[str, ...] = (
    "upstream/LICENSE",
    "upstream/rl_env.py",
    "upstream/simple_agent.py",
    "upstream/hanabi_lib/hanabi_game.cc",
    "upstream/hanabi_lib/hanabi_game.h",
    "upstream/hanabi_lib/hanabi_hand.cc",
    "upstream/hanabi_lib/hanabi_hand.h",
    "upstream/hanabi_lib/hanabi_observation.cc",
    "upstream/hanabi_lib/hanabi_observation.h",
    "upstream/hanabi_lib/hanabi_state.cc",
    "upstream/hanabi_lib/hanabi_state.h",
    "upstream/hanabi_lib/util.cc",
    "upstream/hanabi_lib/util.h",
)


# ============================================================================ helpers
@contextlib.contextmanager
def raises(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    match: str | None = None,
) -> Iterator[None]:
    """Pytest-free assertion context manager so tests run under both `pytest` and raw Python."""
    try:
        yield
    except exc_type as exc:
        if match is not None and re.search(match, str(exc)) is None:
            raise AssertionError(f"exception {exc!r} did not match {match!r}") from exc
    else:
        raise AssertionError(f"expected {exc_type} to be raised")


class _Bag:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _EventCollector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def __call__(self, kind: str, data: dict[str, Any], vis: Any = "public", seat: str | None = None) -> _Bag:
        ev = {"kind": kind, "data": data, "vis": vis, "seat": seat}
        self.events.append(ev)
        return _Bag(**ev)


def boot_env(
    params: dict[str, Any] | None = None,
    seed: int = 1,
) -> tuple[contract.HanabiContract, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for snapshot inspection."""
    raw = dict(params or {})
    env = contract.HanabiContract()
    ctx = _Bag(
        trial=_Bag(params=raw, seed=seed, seats=()),
        rng=lambda stream, key: make_rng(seed, "main", stream, key),
    )
    collector = _EventCollector()
    env.seat_ids = tuple(s.seat_id for s in env.seats(raw))
    env.state = env.setup(ctx)
    env.opening(env.state, collector)
    return env, collector


def run_contract(
    params: dict[str, Any],
    runners: dict[str, SeatRunner] | Callable[[tuple[str, ...]], dict[str, SeatRunner]],
    *,
    seed: int = 1,
    stop_at: tuple[str, Any] | None = None,
    initial_state: dict[str, Any] | None = None,
    on_pause: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Outcome, list[Event], contract.HanabiContract]:
    """Run a `HanabiContract` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.HanabiContract()
    specs = env.seats(params)
    sids = tuple(s.seat_id for s in specs)
    runner_map = runners(sids) if callable(runners) else runners
    trial = Trial(
        trial_id="trial-000",
        contract=contract.NAME,
        params=dict(params),
        seed=seed,
        branch="main",
        seats=tuple((sid, "scripted") for sid in sids),
    )
    events: list[Event] = []
    outcome = asyncio.run(
        run_trial(
            env,
            trial,
            runner_map,
            sink=events.append,
            stop_at=stop_at,
            initial_state=initial_state,
            on_pause=on_pause,
        )
    )
    return outcome, events, env


@dataclasses.dataclass
class SeatView:
    """Per-seat observation state maintained by `make_runner`."""

    seat_id: str
    persona: dict[str, Any]
    board: dict[str, Any]
    boards: list[dict[str, Any]]
    public_moves: list[dict[str, Any]]
    calls_made: list[tuple[str, dict[str, Any]]]
    turn_count: int


def make_runner(
    decide: Callable[[SeatView, ActionPort], tuple[str, dict[str, Any]]],
    *,
    specs_out: dict[str, tuple[ActionSpec, ...]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback_on_reject: bool = False,
) -> SeatRunner:
    """Create an async `SeatRunner` tracking private `persona`/`board` and public moves."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        view = SeatView(
            seat_id=seat_id,
            persona={},
            board={},
            boards=[],
            public_moves=[],
            calls_made=[],
            turn_count=0,
        )
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                if ev.kind == "persona":
                    view.persona = dict(ev.data)
                elif ev.kind == "board":
                    view.board = dict(ev.data)
                    view.boards.append(dict(ev.data))
                elif ev.kind == "move.public":
                    view.public_moves.append(dict(ev.data))
            if obs.status == "ended":
                return
            if obs.action_token:
                if specs_out is not None and seat_id not in specs_out:
                    specs_out[seat_id] = port.action_specs(seat_id)
                tool_name, payload = decide(view, port)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                if acks_out is not None:
                    acks_out.setdefault(seat_id, []).append(ack)
                if ack.status == "accepted":
                    view.calls_made.append((tool_name, dict(payload)))
                    view.turn_count += 1
                elif fallback_on_reject:
                    legal = view.board.get("legal_moves") or []
                    if legal:
                        fb = legal[0]
                        fb_ack = await port.act(seat_id, obs.action_token, fb["tool"], dict(fb["args"]))
                        if acks_out is not None:
                            acks_out.setdefault(seat_id, []).append(fb_ack)
                        if fb_ack.status == "accepted":
                            view.calls_made.append((fb["tool"], dict(fb["args"])))
                            view.turn_count += 1

    return _run


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


def make_engine(params: Mapping[str, Any] | None = None, seed: int = 1) -> contract.HanabiEngine:
    cfg = contract.parse_config(params)
    return contract.HanabiEngine(contract.resolve_config(cfg), seed=seed)


def _deck_multiset(engine: contract.HanabiEngine) -> Counter[tuple[str, int]]:
    counts: Counter[tuple[str, int]] = Counter()
    for card in engine.deck:
        counts[(card["color"], card["rank"])] += 1
    for hand in engine.hands.values():
        for card in hand:
            counts[(card["color"], card["rank"])] += 1
    for card in engine.discard_pile:
        counts[(card["color"], card["rank"])] += 1
    for color, top_rank in engine.fireworks.items():
        for rank in range(1, top_rank + 1):
            counts[(color, rank)] += 1
    return counts


def _assert_card_conservation(engine: contract.HanabiEngine, expected_counts: Counter[tuple[str, int]]) -> None:
    expected_total = sum(expected_counts.values())
    observed_total = (
        len(engine.deck)
        + sum(len(hand) for hand in engine.hands.values())
        + engine.fireworks_sum
        + len(engine.discard_pile)
    )
    assert observed_total == expected_total, (
        f"card total mismatch at turn {engine.turn}: {observed_total} != {expected_total}"
    )
    assert _deck_multiset(engine) == expected_counts, f"card multiset drift at turn {engine.turn}"


def _assert_valid_metrics(metrics: Mapping[str, float], seat_ids: tuple[str, ...]) -> None:
    assert EXPECTED_METRIC_KEYS <= set(metrics), f"missing metric keys: {EXPECTED_METRIC_KEYS - set(metrics)}"
    assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in metrics.values()), (
        f"non-finite metric in {metrics}"
    )
    assert 0.0 <= metrics["score_ratio"] <= 1.0
    assert 0.0 <= metrics["fuse_burn_rate"] <= 1.0
    assert metrics["points_per_hint_token"] >= 0.0
    assert metrics["bombed_out"] in (0.0, 1.0)
    assert metrics["completed_fireworks"] in (0.0, 1.0)
    for sid in seat_ids:
        key = f"score_{sid}"
        assert key in metrics, f"missing cooperative score {key}"
        assert metrics[key] == metrics["score_ratio"]
        assert 0.0 <= metrics[key] <= 1.0


# ============================================================================ 1. manifest, upstream & hygiene
def test_manifest_upstream_and_terminology_hygiene() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "classics/hanabi"
    assert contract.NAME == "hanabi"
    assert contract.ROLE == "player"
    assert int(meta["number"]) == 9
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"

    loaded_params = read_contract_params(HERE)
    assert loaded_params == params
    cfg = contract.parse_config(loaded_params)
    assert cfg == contract.Config()
    assert meta["seats"] == cfg.n_seats == 3

    specs = contract.HanabiContract().seats(loaded_params)
    assert tuple(s.seat_id for s in specs) == contract.seat_ids_for(cfg.n_seats)
    assert {s.role for s in specs} == {contract.ROLE}

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 9
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == cfg.n_seats
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["license"] == "Apache-2.0"
    assert entry["path"] == "contracts/classics/hanabi"

    # All 13 vendored upstream files must exist untouched.
    assert len(EXPECTED_UPSTREAM_FILES) == 13
    for rel in EXPECTED_UPSTREAM_FILES:
        assert (HERE / rel).is_file(), f"missing vendored upstream file {rel}"

    # TeamworkBench terminology hygiene across all non-upstream contract files.
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    for rel in ("contract.py", "contract.toml", "policies.py", "test_contract.py", "README.md"):
        path = HERE / rel
        assert path.is_file(), f"missing contract file {rel}"
        content = path.read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py only imports stdlib, loop, pydantic, and optional upstream.
    allowed = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic", "upstream"}
    tree = ast.parse((HERE / "contract.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            mods = []
        for mod in mods:
            assert mod.split(".")[0] in allowed, f"unexpected import {mod!r} in contract.py"


# ============================================================================ 2. config, presets & validation
def test_config_presets_and_custom_overrides() -> None:
    assert contract.PRESET_NAMES == EXPECTED_PRESETS
    assert set(contract.PRESETS) == set(EXPECTED_PRESETS)
    assert contract.ALL_COLORS == ("R", "Y", "G", "W", "B")
    assert set(contract.OBSERVATION_TYPES) == {"card_knowledge", "minimal", "seer"}
    assert contract.parse_config(None) == contract.Config()
    assert contract.parse_config({}) == contract.Config()

    expected_resolved = {
        "Hanabi-Full": (5, 5, 5, 8, 3, "card_knowledge"),
        "Hanabi-Full-Minimal": (5, 5, 5, 8, 3, "minimal"),
        "Hanabi-Compact": (3, 5, 5, 8, 3, "card_knowledge"),
        "Hanabi-Small": (2, 5, 2, 3, 1, "card_knowledge"),
        "Hanabi-Very-Small": (1, 5, 2, 3, 1, "card_knowledge"),
    }
    for preset_name, (colors, ranks, hand_size, info_toks, life_toks, obs_type) in expected_resolved.items():
        cfg = contract.parse_config({"preset": preset_name, "n_seats": 3})
        res = contract.resolve_config(cfg)
        assert (
            res.colors,
            res.ranks,
            res.hand_size,
            res.max_information_tokens,
            res.max_life_tokens,
            res.observation_type,
        ) == (colors, ranks, hand_size, info_toks, life_toks, obs_type)

    # Custom overrides across all valid seat, color, rank, and observation bounds.
    for n_seats in range(2, 6):
        cfg = contract.parse_config({"preset": "Hanabi-Full", "n_seats": n_seats})
        res = contract.resolve_config(cfg)
        assert res.n_seats == n_seats
        assert contract.seat_ids_for(n_seats) == tuple(f"seat_{i:02d}" for i in range(n_seats))

    for colors in range(1, 6):
        for ranks in range(2, 6):
            cfg = contract.parse_config(
                {
                    "preset": "Hanabi-Full",
                    "n_seats": 2,
                    "colors": colors,
                    "ranks": ranks,
                    "hand_size": 2,
                    "max_information_tokens": 4,
                    "max_life_tokens": 2,
                    "observation_type": "seer",
                    "random_start_player": True,
                }
            )
            res = contract.resolve_config(cfg)
            assert res.colors == colors
            assert res.ranks == ranks
            assert res.hand_size == 2
            assert res.max_information_tokens == 4
            assert res.max_life_tokens == 2
            assert res.observation_type == "seer"
            assert res.random_start_player is True

    # random_start_player=False always starts at seat_00; True varies across seeds.
    assert {make_engine({"n_seats": 4, "random_start_player": False}, seed=s).start_player for s in range(12)} == {
        "seat_00"
    }
    random_starts = {make_engine({"n_seats": 4, "random_start_player": True}, seed=s).start_player for s in range(20)}
    assert len(random_starts) >= 2

    # action_to_call covers all 4 action types and rejects unsupported models.
    sample_actions = (
        (contract.Play(card_index=0), "play", {"card_index": 0}),
        (contract.Discard(card_index=1), "discard", {"card_index": 1}),
        (
            contract.RevealColor(target_seat="seat_01", color="R"),
            "reveal_color",
            {"target_seat": "seat_01", "color": "R"},
        ),
        (contract.RevealRank(target_seat="seat_02", rank=1), "reveal_rank", {"target_seat": "seat_02", "rank": 1}),
    )
    for act, expected_name, expected_args in sample_actions:
        name, payload = contract.action_to_call(act)
        assert name == expected_name
        assert payload == expected_args
    with raises(TypeError):
        contract.action_to_call(contract.HanabiState())


def test_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"players": 3},
        {"preset": "Hanabi-Nonexistent"},
        {"preset": None},
        {"preset": 123},
        {"n_seats": 0},
        {"n_seats": 1},
        {"n_seats": 6},
        {"n_seats": -2},
        {"n_seats": True},
        {"n_seats": False},
        {"n_seats": "3"},
        {"colors": 0},
        {"colors": 6},
        {"colors": True},
        {"ranks": 0},
        {"ranks": 1},
        {"ranks": 6},
        {"ranks": False},
        {"hand_size": 1},
        {"hand_size": 6},
        {"hand_size": True},
        {"max_information_tokens": 0},
        {"max_information_tokens": 13},
        {"max_information_tokens": -1},
        {"max_information_tokens": True},
        {"max_life_tokens": 0},
        {"max_life_tokens": 6},
        {"max_life_tokens": -1},
        {"max_life_tokens": False},
        {"observation_type": "invalid"},
        {"observation_type": 1},
        {"observation_type": True},
        {"random_start_player": 1},
        {"random_start_player": "true"},
        # Deck capacity violations (hand_size * n_seats > total_deck_cards).
        {"preset": "Hanabi-Very-Small", "n_seats": 5, "hand_size": 3},  # 15 > 10
        {"preset": "Hanabi-Full", "colors": 1, "ranks": 5, "n_seats": 3},  # 5 * 3 = 15 > 10
        {"preset": "Hanabi-Full", "colors": 1, "ranks": 2, "n_seats": 2, "hand_size": 3},  # 6 > 4
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.parse_config("not-a-mapping")  # type: ignore[arg-type]

    with raises(ValueError):
        contract.HanabiContract().seats({"preset": "bad"})


# ============================================================================ 3. deck multiplicities & conservation
def test_exact_hle_deck_multiplicities_and_hand_sizes() -> None:
    # Exact hanabi_game.cc:NumberCardInstances multiplicities across all rank ranges.
    assert [contract.cards_per_rank(r, 5) for r in range(1, 6)] == [3, 2, 2, 2, 1]
    assert [contract.cards_per_rank(r, 4) for r in range(1, 5)] == [3, 2, 2, 1]
    assert [contract.cards_per_rank(r, 3) for r in range(1, 4)] == [3, 2, 1]
    assert [contract.cards_per_rank(r, 2) for r in range(1, 3)] == [3, 1]
    assert contract.cards_per_rank(0, 5) == 0
    assert contract.cards_per_rank(6, 5) == 0

    for preset_name, expected_colors, expected_total in (
        ("Hanabi-Full", ("R", "Y", "G", "W", "B"), 50),
        ("Hanabi-Compact", ("R", "Y", "G"), 30),
        ("Hanabi-Small", ("R", "Y"), 20),
        ("Hanabi-Very-Small", ("R",), 10),
    ):
        engine = make_engine({"preset": preset_name, "n_seats": 2}, seed=5)
        assert len(engine.initial_deck) == expected_total
        counts = Counter((c["color"], c["rank"]) for c in engine.initial_deck)
        assert {color for color, _ in counts} == set(expected_colors)
        for color in expected_colors:
            assert [counts[(color, r)] for r in range(1, 6)] == [3, 2, 2, 2, 1]

    # Exact hanabi_game.cc:HandSizeFromRules: 5 for 2-3 players, 4 for 4-5 players.
    for preset_name in ("Hanabi-Full", "Hanabi-Full-Minimal", "Hanabi-Compact"):
        for n_seats, expected_hand in ((2, 5), (3, 5), (4, 4), (5, 4)):
            res = contract.resolve_config(contract.parse_config({"preset": preset_name, "n_seats": n_seats}))
            assert res.hand_size == expected_hand
            engine = make_engine({"preset": preset_name, "n_seats": n_seats}, seed=7)
            assert all(len(hand) == expected_hand for hand in engine.hands.values())
            assert len(engine.deck) == len(engine.initial_deck) - n_seats * expected_hand


def test_total_card_conservation_every_tick() -> None:
    configs: tuple[tuple[dict[str, Any], int], ...] = (
        ({"preset": "Hanabi-Full", "n_seats": 3}, 11),
        ({"preset": "Hanabi-Compact", "n_seats": 4}, 12),
        ({"preset": "Hanabi-Small", "n_seats": 2}, 13),
    )
    for params, seed in configs:
        engine = make_engine(params, seed=seed)
        expected_counts = Counter((c["color"], c["rank"]) for c in engine.initial_deck)
        _assert_card_conservation(engine, expected_counts)

        # Exercise hints, scoring plays, discards, and misfires all the way to terminal state.
        step_idx = 0
        while not engine.is_terminal():
            cur = engine.current_seat
            hand = engine.hands[cur]
            playable_idx = next(
                (i for i, c in enumerate(hand) if c["rank"] == engine.fireworks[c["color"]] + 1),
                None,
            )
            if playable_idx is not None:
                engine.apply_move(cur, "play", {"card_index": playable_idx})
            elif step_idx % 3 == 0 and engine.information_tokens > 0:
                legal_hints = [m for m in engine.legal_moves_for(cur) if m["tool"].startswith("reveal_")]
                mv = legal_hints[0]
                engine.apply_move(cur, mv["tool"], mv["args"])
            elif engine.information_tokens < engine.resolved.max_information_tokens:
                engine.apply_move(cur, "discard", {"card_index": 0})
            else:
                engine.apply_move(cur, "play", {"card_index": 0})
            _assert_card_conservation(engine, expected_counts)
            step_idx += 1

        assert engine.is_terminal()
        assert step_idx > 0
        _assert_card_conservation(engine, expected_counts)


# ============================================================================ 4. legality rules & action schemas
def test_exact_hle_legality_rules_and_action_schemas() -> None:
    # Part A: direct engine legality checks.
    engine = make_engine(
        {
            "preset": "Hanabi-Compact",
            "n_seats": 3,
            "max_information_tokens": 2,
            "max_life_tokens": 3,
        },
        seed=17,
    )
    assert engine.current_seat == "seat_00"

    # Non-active seat rejected.
    assert engine.check_legal("seat_01", "play", {"card_index": 0}) is not None
    assert engine.legal_moves_for("seat_01") == []

    # Discard rejected when information_tokens == max_information_tokens.
    assert engine.information_tokens == 2
    assert engine.check_legal("seat_00", "discard", {"card_index": 0}) is not None

    # Play and discard out-of-bounds card_index rejected.
    assert engine.check_legal("seat_00", "play", {"card_index": -1}) is not None
    assert engine.check_legal("seat_00", "play", {"card_index": len(engine.hands["seat_00"])}) is not None
    assert engine.check_legal("seat_00", "play", {"card_index": True}) is not None

    # Self-hinting rejected.
    s0_first = engine.hands["seat_00"][0]
    assert engine.check_legal("seat_00", "reveal_color", {"target_seat": "seat_00", "color": s0_first["color"]})
    assert engine.check_legal("seat_00", "reveal_rank", {"target_seat": "seat_00", "rank": s0_first["rank"]})

    # Hinting absent color / absent rank rejected.
    s1_colors = {c["color"] for c in engine.hands["seat_01"]}
    s1_ranks = {c["rank"] for c in engine.hands["seat_01"]}
    # Ensure at least one missing color and one missing rank exist by swapping a deterministic test hand.
    engine.hands["seat_01"] = [
        {"color": "R", "rank": 1},
        {"color": "R", "rank": 2},
        {"color": "Y", "rank": 1},
        {"color": "Y", "rank": 2},
        {"color": "R", "rank": 3},
    ]
    assert "G" not in {c["color"] for c in engine.hands["seat_01"]}
    assert 5 not in {c["rank"] for c in engine.hands["seat_01"]}
    assert engine.check_legal("seat_00", "reveal_color", {"target_seat": "seat_01", "color": "G"}) is not None
    assert engine.check_legal("seat_00", "reveal_rank", {"target_seat": "seat_01", "rank": 5}) is not None
    assert s1_colors or s1_ranks  # keep sanity on original hand

    # Spend all 2 information tokens via legal hints, then verify hints rejected at 0 tokens.
    engine.apply_move("seat_00", "reveal_color", {"target_seat": "seat_01", "color": "R"})
    assert engine.information_tokens == 1
    # Now discard IS legal for seat_01 because info tokens < max (1 < 2), and another hint spends the last token.
    assert engine.check_legal("seat_01", "discard", {"card_index": 0}) is None
    assert engine.check_legal("seat_01", "discard", {"card_index": 99}) is not None
    s2_first = engine.hands["seat_02"][0]
    engine.apply_move("seat_01", "reveal_rank", {"target_seat": "seat_02", "rank": s2_first["rank"]})
    assert engine.information_tokens == 0

    # At 0 info tokens, both reveal_color and reveal_rank are rejected.
    s0_card = engine.hands["seat_00"][0]
    assert engine.check_legal("seat_02", "reveal_color", {"target_seat": "seat_00", "color": s0_card["color"]})
    assert engine.check_legal("seat_02", "reveal_rank", {"target_seat": "seat_00", "rank": s0_card["rank"]})

    # Discarding increments information tokens by +1 and re-enables hinting.
    engine.apply_move("seat_02", "discard", {"card_index": 0})
    assert engine.information_tokens == 1
    assert engine.check_legal("seat_00", "reveal_color", {"target_seat": "seat_01", "color": "Y"}) is None

    # Part B: ActionSpec schemas + live TickKit rejection acks through run_trial.
    for params, expected_colors, expected_ranks, expected_max_idx in (
        ({"preset": "Hanabi-Full", "n_seats": 3}, ["R", "Y", "G", "W", "B"], 5, 4),
        ({"preset": "Hanabi-Compact", "n_seats": 4, "ranks": 4}, ["R", "Y", "G"], 4, 3),
    ):
        env, _ = boot_env(params, seed=18)
        for sid in env.seat_ids:
            specs = env.action_specs(sid)
            by_name = {s.name: s for s in specs}
            assert set(by_name) == {"play", "discard", "reveal_color", "reveal_rank"}
            for spec in specs:
                assert spec.json_schema.get("additionalProperties") is False
            assert by_name["play"].json_schema["properties"]["card_index"]["minimum"] == 0
            assert by_name["play"].json_schema["properties"]["card_index"]["maximum"] == expected_max_idx
            assert by_name["discard"].json_schema["properties"]["card_index"]["minimum"] == 0
            assert by_name["discard"].json_schema["properties"]["card_index"]["maximum"] == expected_max_idx
            expected_teammates = [s for s in env.seat_ids if s != sid]
            assert by_name["reveal_color"].json_schema["properties"]["target_seat"]["enum"] == expected_teammates
            assert by_name["reveal_color"].json_schema["properties"]["color"]["enum"] == expected_colors
            assert by_name["reveal_rank"].json_schema["properties"]["target_seat"]["enum"] == expected_teammates
            assert by_name["reveal_rank"].json_schema["properties"]["rank"]["minimum"] == 1
            assert by_name["reveal_rank"].json_schema["properties"]["rank"]["maximum"] == expected_ranks

    # Live rejection test via port.act: seat_00 tries illegal discard at full tokens -> rejected -> fallback succeeds.
    acks_seen: dict[str, list[Any]] = {}
    tried_illegal = [False]

    def _probe_illegal(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and not tried_illegal[0]:
            tried_illegal[0] = True
            return "discard", {"card_index": 0}
        legal = view.board["legal_moves"]
        return legal[0]["tool"], dict(legal[0]["args"])

    out, _, _ = run_contract(
        {"preset": "Hanabi-Small", "n_seats": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_probe_illegal, acks_out=acks_seen, fallback_on_reject=True)),
        seed=19,
    )
    assert out.status == "completed"
    assert acks_seen["seat_00"][0].status == "rejected"
    assert acks_seen["seat_00"][1].status == "accepted"


# ============================================================================ 5. card knowledge & observation modes
def test_card_knowledge_positive_hints_and_negative_elimination() -> None:
    engine = make_engine({"preset": "Hanabi-Full", "n_seats": 3}, seed=21)
    # Set deterministic hand for seat_01 with mixed colors and ranks, matching knowledge slots.
    engine.hands["seat_01"] = [
        {"color": "R", "rank": 1},
        {"color": "Y", "rank": 1},
        {"color": "R", "rank": 3},
        {"color": "G", "rank": 2},
        {"color": "B", "rank": 5},
    ]
    engine.knowledge["seat_01"] = [engine._new_knowledge(c) for c in engine.hands["seat_01"]]

    # Positive color hint "R" hits slots 0 and 2, and negatively eliminates "R" from slots 1, 3, 4.
    mv_color = engine.apply_move("seat_00", "reveal_color", {"target_seat": "seat_01", "color": "R"})
    assert mv_color["matched_indices"] == [0, 2]
    obs_s1 = engine.observation_for("seat_01")
    assert "own_cards" not in obs_s1
    ck = obs_s1["own_card_knowledge"]
    for idx in (0, 2):
        assert ck[idx]["hinted_color"] == "R"
        assert ck[idx]["plausible_colors"] == ["R"]
    for idx in (1, 3, 4):
        assert ck[idx]["hinted_color"] is None
        assert "R" not in ck[idx]["plausible_colors"]
        assert ck[idx]["plausible_colors"] == ["Y", "G", "W", "B"]

    # Advance seat_01 -> seat_02 by giving a hint, then seat_02 hints rank 1 to seat_01.
    s2_first = engine.hands["seat_02"][0]
    engine.apply_move("seat_01", "reveal_color", {"target_seat": "seat_02", "color": s2_first["color"]})
    mv_rank = engine.apply_move("seat_02", "reveal_rank", {"target_seat": "seat_01", "rank": 1})
    assert mv_rank["matched_indices"] == [0, 1]
    ck2 = engine.observation_for("seat_01")["own_card_knowledge"]
    for idx in (0, 1):
        assert ck2[idx]["hinted_rank"] == 1
        assert ck2[idx]["plausible_ranks"] == [1]
    for idx in (2, 3, 4):
        assert ck2[idx]["hinted_rank"] is None
        assert 1 not in ck2[idx]["plausible_ranks"]
        assert ck2[idx]["plausible_ranks"] == [2, 3, 4, 5]

    # Exact HLE non-promotion rule (`hanabi_hand.h:43`): eliminating all colors except 1 leaves
    # `len(plausible_colors) == 1` while `hinted_color` stays `None`.
    ck_neg = contract.CardKnowledge(("R", "Y", "G"), (1, 2, 3))
    ck_neg.apply_is_not_color_hint("R")
    ck_neg.apply_is_not_color_hint("Y")
    assert ck_neg.plausible_colors == ["G"]
    assert ck_neg.hinted_color is None

    # Discarding slot 0 shifts knowledge left and newly drawn slot at right starts completely fresh.
    s0_first = engine.hands["seat_00"][0]
    engine.apply_move("seat_00", "reveal_color", {"target_seat": "seat_02", "color": s2_first["color"]})
    assert s0_first  # keep sanity
    engine.apply_move("seat_01", "discard", {"card_index": 0})
    ck_after = engine.observation_for("seat_01")["own_card_knowledge"]
    assert len(ck_after) == 5
    # Former slot 1 (rank 1, not R) shifted into slot 0; former slot 2 (R, not 1) shifted into slot 1.
    assert ck_after[0]["hinted_rank"] == 1 and "R" not in ck_after[0]["plausible_colors"]
    assert ck_after[1]["hinted_color"] == "R" and 1 not in ck_after[1]["plausible_ranks"]
    # Newly drawn card at index 4 has fresh blank knowledge.
    assert ck_after[4]["hinted_color"] is None
    assert ck_after[4]["hinted_rank"] is None
    assert ck_after[4]["plausible_colors"] == list(contract.ALL_COLORS)
    assert ck_after[4]["plausible_ranks"] == [1, 2, 3, 4, 5]


def test_observation_modes_card_knowledge_minimal_seer() -> None:
    seed = 23
    engines = {
        mode: make_engine({"preset": "Hanabi-Full", "n_seats": 3, "observation_type": mode}, seed=seed)
        for mode in ("card_knowledge", "minimal", "seer")
    }
    target_color = engines["card_knowledge"].hands["seat_01"][0]["color"]
    for eng in engines.values():
        eng.apply_move("seat_00", "reveal_color", {"target_seat": "seat_01", "color": target_color})

    obs_ck = engines["card_knowledge"].observation_for("seat_01")
    obs_min = engines["minimal"].observation_for("seat_01")
    obs_seer = engines["seer"].observation_for("seat_01")

    # `card_knowledge`: hides own cards, persists positive + negative knowledge.
    assert "own_cards" not in obs_ck
    assert "hidden from you" in obs_ck["screen"]
    assert any(k["hinted_color"] == target_color for k in obs_ck["own_card_knowledge"])
    assert any(
        k["hinted_color"] is None and target_color not in k["plausible_colors"]
        for k in obs_ck["own_card_knowledge"]
    ) or all(c["color"] == target_color for c in engines["card_knowledge"].hands["seat_01"])

    # `minimal`: hides own cards AND wipes all persisted card knowledge (own & teammate),
    # while still exposing the recent hint in `recent_moves`.
    assert "own_cards" not in obs_min
    assert all(
        k["hinted_color"] is None
        and k["hinted_rank"] is None
        and k["plausible_colors"] == list(contract.ALL_COLORS)
        and k["plausible_ranks"] == [1, 2, 3, 4, 5]
        for k in obs_min["own_card_knowledge"]
    )
    assert any(mv["tool"] == "reveal_color" and mv["target_seat"] == "seat_01" for mv in obs_min["recent_moves"])
    # Teammate view under `minimal` also hides persisted knowledge.
    obs_min_s0 = engines["minimal"].observation_for("seat_00")
    assert all(
        card["knowledge"]["hinted_color"] is None
        and card["knowledge"]["plausible_colors"] == list(contract.ALL_COLORS)
        for card in obs_min_s0["teammate_hands"]["seat_01"]
    )

    # `seer`: reveals own cards matching true hand and initializes exact card knowledge.
    assert "own_cards" in obs_seer
    assert "seer view" in obs_seer["screen"]
    true_hand = engines["seer"].hands["seat_01"]
    assert [(c["color"], c["rank"]) for c in obs_seer["own_cards"]] == [(c["color"], c["rank"]) for c in true_hand]
    assert [
        (k["hinted_color"], k["hinted_rank"]) for k in obs_seer["own_card_knowledge"]
    ] == [(c["color"], c["rank"]) for c in true_hand]


# ============================================================================ 6. stack bonus, bomb-out & final round
def test_stack_completion_info_token_bonus_and_cap() -> None:
    # Case A: completing a color stack below max_information_tokens regains +1 info token.
    eng_gain = make_engine(
        {
            "preset": "Hanabi-Compact",
            "n_seats": 2,
            "colors": 2,
            "ranks": 3,
            "hand_size": 3,
            "max_information_tokens": 3,
            "max_life_tokens": 3,
        },
        seed=25,
    )
    eng_gain.hands["seat_00"] = [
        {"color": "R", "rank": 1},
        {"color": "R", "rank": 3},
        {"color": "Y", "rank": 2},
    ]
    eng_gain.hands["seat_01"] = [
        {"color": "R", "rank": 2},
        {"color": "Y", "rank": 1},
        {"color": "Y", "rank": 3},
    ]
    eng_gain.knowledge["seat_00"] = [eng_gain._new_knowledge(c) for c in eng_gain.hands["seat_00"]]
    eng_gain.knowledge["seat_01"] = [eng_gain._new_knowledge(c) for c in eng_gain.hands["seat_01"]]
    eng_gain.information_tokens = 1

    m1 = eng_gain.apply_move("seat_00", "play", {"card_index": 0})  # R1
    assert m1["scored"] is True and m1["regained_info_token"] is False and eng_gain.information_tokens == 1
    m2 = eng_gain.apply_move("seat_01", "play", {"card_index": 0})  # R2
    assert m2["scored"] is True and m2["regained_info_token"] is False and eng_gain.information_tokens == 1
    m3 = eng_gain.apply_move("seat_00", "play", {"card_index": 0})  # R3 completes R stack!
    assert m3["scored"] is True
    assert m3["regained_info_token"] is True
    assert eng_gain.information_tokens == 2
    assert eng_gain.fireworks["R"] == 3
    assert not eng_gain.is_terminal()

    # Case B: completing a color stack AT max_information_tokens caps at max (regained_info_token == False)
    # and completing the final stack ends immediately with completed_fireworks.
    eng_gain.information_tokens = eng_gain.resolved.max_information_tokens
    m4 = eng_gain.apply_move("seat_01", "play", {"card_index": 0})  # Y1
    assert m4["scored"] is True
    m5 = eng_gain.apply_move("seat_00", "play", {"card_index": 0})  # Y2
    assert m5["scored"] is True
    m6 = eng_gain.apply_move("seat_01", "play", {"card_index": 0})  # Y3 completes final stack at max tokens!
    assert m6["scored"] is True
    assert m6["regained_info_token"] is False
    assert eng_gain.information_tokens == eng_gain.resolved.max_information_tokens
    assert eng_gain.end_status == "completed_fireworks"
    assert eng_gain.is_terminal()
    metrics = eng_gain.metrics()
    assert metrics["completed_fireworks"] == 1.0
    assert metrics["score"] == 6.0
    assert metrics["score_ratio"] == 1.0


def test_bomb_out_scores_zero_while_preserving_fireworks_sum() -> None:
    eng = make_engine(
        {"preset": "Hanabi-Full", "n_seats": 3, "max_life_tokens": 3},
        seed=29,
    )
    # Seed seat_00 with a playable R1, then force 3 consecutive misfires across the table.
    eng.hands["seat_00"] = [
        {"color": "R", "rank": 1},
        {"color": "R", "rank": 5},
        {"color": "Y", "rank": 5},
        {"color": "G", "rank": 5},
        {"color": "W", "rank": 5},
    ]
    eng.hands["seat_01"] = [
        {"color": "R", "rank": 1},  # duplicate R1 -> misfire once R1 is on fireworks!
        {"color": "Y", "rank": 4},
        {"color": "G", "rank": 4},
        {"color": "W", "rank": 4},
        {"color": "B", "rank": 4},
    ]
    eng.hands["seat_02"] = [
        {"color": "Y", "rank": 3},  # misfire
        {"color": "G", "rank": 3},
        {"color": "W", "rank": 3},
        {"color": "B", "rank": 3},
        {"color": "R", "rank": 3},
    ]
    for sid in eng.seat_ids:
        eng.knowledge[sid] = [eng._new_knowledge(c) for c in eng.hands[sid]]

    mv0 = eng.apply_move("seat_00", "play", {"card_index": 0})
    assert mv0["scored"] is True
    assert eng.fireworks_sum == 1 and eng.score == 1 and eng.life_tokens == 3

    mv1 = eng.apply_move("seat_01", "play", {"card_index": 0})
    assert mv1["scored"] is False and eng.life_tokens == 2 and not eng.is_terminal()

    mv2 = eng.apply_move("seat_02", "play", {"card_index": 0})
    assert mv2["scored"] is False and eng.life_tokens == 1 and not eng.is_terminal()

    mv3 = eng.apply_move("seat_00", "play", {"card_index": 0})  # R5 -> 3rd misfire -> bomb out!
    assert mv3["scored"] is False
    assert eng.life_tokens == 0
    assert eng.end_status == "out_of_life_tokens"
    assert eng.is_terminal()
    assert len(eng.deck) > 0  # ended immediately despite cards remaining in deck

    metrics = eng.metrics()
    assert metrics["bombed_out"] == 1.0
    assert metrics["score"] == 0.0
    assert metrics["score_ratio"] == 0.0
    assert metrics["fireworks_sum"] == 1.0
    assert metrics["fuse_tokens_burned"] == 3.0
    assert metrics["life_tokens_end"] == 0.0
    assert all(metrics[f"score_{sid}"] == 0.0 for sid in eng.seat_ids)


def test_empty_deck_triggers_exact_n_seats_final_round() -> None:
    for n_seats in (2, 3, 4):
        eng = make_engine(
            {
                "preset": "Hanabi-Small",
                "n_seats": n_seats,
                "max_information_tokens": 3,
                "max_life_tokens": 3,
            },
            seed=33 + n_seats,
        )
        # Drain the deck without bombing out by spending a hint when at max tokens, else discarding.
        while len(eng.deck) > 0:
            cur = eng.current_seat
            if eng.information_tokens < eng.resolved.max_information_tokens:
                eng.apply_move(cur, "discard", {"card_index": 0})
            else:
                hint = next(m for m in eng.legal_moves_for(cur) if m["tool"].startswith("reveal_"))
                eng.apply_move(cur, hint["tool"], hint["args"])
            assert not eng.is_terminal(), "must not terminate on the move that draws the last card"

        # Right after the deck hits 0, turns_to_play must be exactly n_seats.
        assert len(eng.deck) == 0
        assert eng.turns_to_play == n_seats
        assert eng.observation_for(eng.current_seat)["turns_remaining_after_empty_deck"] == n_seats

        final_round_actors: list[str] = []
        for remaining in range(n_seats, 0, -1):
            assert not eng.is_terminal()
            assert eng.turns_to_play == remaining
            cur = eng.current_seat
            final_round_actors.append(cur)
            if eng.information_tokens < eng.resolved.max_information_tokens:
                eng.apply_move(cur, "discard", {"card_index": 0})
            else:
                hint = next(m for m in eng.legal_moves_for(cur) if m["tool"].startswith("reveal_"))
                eng.apply_move(cur, hint["tool"], hint["args"])

        assert len(final_round_actors) == n_seats
        assert set(final_round_actors) == set(eng.seat_ids)
        assert eng.turns_to_play == 0
        assert eng.end_status == "out_of_cards"
        assert eng.is_terminal()
        assert eng.metrics()["deck_size_end"] == 0.0
        assert eng.metrics()["score"] == float(eng.fireworks_sum)


# ============================================================================ 7. strict privacy & zero hand leakage
def test_strict_privacy_and_zero_hidden_hand_leakage() -> None:
    forbidden_public_kinds = {
        "action",
        "board",
        "persona",
        "seat.absent",
        "tick",
        "world.audit",
        "trial.audit",
        "trial.meta",
    }
    forbidden_public_keys = {
        "initial_deck",
        "initial_hands",
        "final_hands",
        "remaining_deck",
        "teammate_hands",
        "own_cards",
        "own_card_knowledge",
        "hands",
        "deck",
        "resolved_config",
    }

    for params, seed in (
        ({"preset": "Hanabi-Full", "n_seats": 3}, 41),
        ({"preset": "Hanabi-Compact", "n_seats": 3}, 42),
    ):
        # Deterministic scripted mix of hints, discards, and plays so all move kinds occur.
        def _privacy_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
            board = view.board
            # If we have a hinted card, play it; else give a color/rank hint; else discard slot 0.
            for idx, know in enumerate(board["own_card_knowledge"]):
                if know["hinted_color"] is not None or know["hinted_rank"] is not None:
                    return "play", {"card_index": idx}
            hints = [m for m in board["legal_moves"] if m["tool"].startswith("reveal_")]
            if hints and board["turn"] % 2 == 0:
                mv = hints[0]
                return mv["tool"], dict(mv["args"])
            discards = [m for m in board["legal_moves"] if m["tool"] == "discard"]
            if discards:
                return "discard", dict(discards[0]["args"])
            if hints:
                return hints[0]["tool"], dict(hints[0]["args"])
            return "play", {"card_index": 0}

        out, events, _ = run_contract(
            params,
            lambda sids: dict.fromkeys(sids, make_runner(_privacy_decide)),
            seed=seed,
        )
        assert out.status == "completed"
        sids = contract.seat_ids_for(params["n_seats"])
        wa = world_audit_of(events)
        ta = trial_audit_of(events)

        # Replay engine alongside `move.public` to know exact ground-truth hands & hints at every turn!
        resolved = contract.resolve_config(contract.parse_config(params))
        ref = contract.HanabiEngine(resolved, seed=seed)
        hands_by_turn: dict[int, dict[str, list[dict[str, Any]]]] = {
            0: {s: [dict(c) for c in ref.hands[s]] for s in sids}
        }
        knowledge_by_turn: dict[int, dict[str, list[dict[str, Any]]]] = {
            0: {s: [ck.to_dict() for ck in ref.knowledge[s]] for s in sids}
        }
        for mv in ta["move_log"]:
            tool = mv["tool"]
            if tool in ("play", "discard"):
                args: dict[str, Any] = {"card_index": mv["card_index"]}
            elif tool == "reveal_color":
                args = {"target_seat": mv["target_seat"], "color": mv["color"]}
            else:
                args = {"target_seat": mv["target_seat"], "rank": mv["rank"]}
            ref.apply_move(mv["seat"], tool, args)
            hands_by_turn[ref.turn] = {s: [dict(c) for c in ref.hands[s]] for s in sids}
            knowledge_by_turn[ref.turn] = {s: [ck.to_dict() for ck in ref.knowledge[s]] for s in sids}

        # 1. Per-seat lens checks: zero own-card leakage and strict cross-seat isolation.
        for sid in sids:
            seat_events = redact(events, f"seat:{sid}")
            seat_kinds = {e.kind for e in seat_events}
            assert {"contract.open", "persona", "board", "move.public", "contract.settled"} <= seat_kinds
            assert seat_kinds.isdisjoint({"tick", "world.audit", "trial.audit", "trial.meta"})

            for ev in seat_events:
                assert ev.vis != "kernel"
                if ev.kind in {"action", "persona", "board", "seat.absent"}:
                    assert ev.vis == (sid,)
                    assert ev.seat == sid
                else:
                    assert ev.vis == "public"

                if ev.kind == "persona":
                    assert "hands" not in ev.data and "initial_deck" not in ev.data
                    assert "own_cards" not in ev.data
                elif ev.kind == "board":
                    turn = int(ev.data["turn"])
                    assert "own_cards" not in ev.data, f"own_cards leaked to {sid} at turn {turn}"
                    assert sid not in ev.data["teammate_hands"], f"{sid} saw own hand in teammate_hands"
                    assert ev.data["own_card_knowledge"] == knowledge_by_turn[turn][sid]

                    # Verify rendered screen `Your Hand` section NEVER prints own unplayed card labels.
                    screen = str(ev.data["screen"])
                    marker = f"Your Hand ({sid},"
                    assert marker in screen
                    own_section = screen.split(marker, 1)[1].split("Recent Moves:", 1)[0]
                    slot_lines = [ln.strip() for ln in own_section.splitlines() if ln.strip().startswith("[")]
                    assert len(slot_lines) == len(hands_by_turn[turn][sid])
                    for idx, line in enumerate(slot_lines):
                        ck = ev.data["own_card_knowledge"][idx]
                        c_ch = ck["hinted_color"] if ck["hinted_color"] is not None else "X"
                        r_ch = str(ck["hinted_rank"]) if ck["hinted_rank"] is not None else "X"
                        expected_know = (
                            f"{c_ch}{r_ch}|{''.join(ck['plausible_colors'])}"
                            f"{''.join(str(r) for r in ck['plausible_ranks'])}"
                        )
                        assert line == f"[{idx}] ?? ({expected_know})", (
                            f"own card identity leaked in screen: {line!r}"
                        )

        # 2. Public lens checks: zero hidden hands, zero deck, zero private/kernel events.
        pub = redact(events, "public")
        pub_kinds = {e.kind for e in pub}
        assert {"contract.open", "move.public", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint(forbidden_public_kinds)
        assert all(e.vis == "public" for e in pub)

        open_ev = next(e.data for e in pub if e.kind == "contract.open")
        assert set(open_ev) == {"contract", "n", "seats", "tick"}
        assert open_ev["contract"] == contract.CONTRACT_ID
        assert open_ev["n"] == params["n_seats"]

        for ev in pub:
            assert forbidden_public_keys.isdisjoint(ev.data.keys()), f"leaked key in {ev.kind}: {ev.data}"

        # Unplayed cards remaining in final_hands or remaining_deck whose (color, rank) was never
        # played/discarded must NEVER appear anywhere in the public lens!
        public_seen_cards = {
            (mv["played_card"]["color"], mv["played_card"]["rank"])
            for mv in ta["move_log"]
            if mv["tool"] == "play"
        } | {
            (mv["discarded_card"]["color"], mv["discarded_card"]["rank"])
            for mv in ta["move_log"]
            if mv["tool"] == "discard"
        }
        pub_blob = json.dumps([e.to_dict() for e in pub])
        for forbidden_str in (
            "initial_hands",
            "final_hands",
            "remaining_deck",
            "teammate_hands",
            "own_cards",
            "world.audit",
            "trial.audit",
        ):
            assert forbidden_str not in pub_blob, f"{forbidden_str!r} leaked into public lens"

        for hidden_card in [
            *[c for hand in ta["final_hands"].values() for c in hand],
            *ta["remaining_deck"],
        ]:
            key = (hidden_card["color"], hidden_card["rank"])
            if key not in public_seen_cards:
                assert f'"color": "{key[0]}", "rank": {key[1]}' not in pub_blob
        assert wa["initial_hands"] and isinstance(wa["initial_deck"], list)

        # 3. Kernel lens: redact rejects "kernel", while raw events carry kernel audits.
        with raises(ValueError):
            redact(events, "kernel")
        kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
        assert {"tick", "world.audit", "trial.audit"} <= kernel_kinds


def test_absent_seat_fallback_and_replay() -> None:
    env, collector = boot_env({"preset": "Hanabi-Small", "n_seats": 2}, seed=47)
    cur = env._engine.current_seat  # type: ignore[union-attr]
    expected_tool, expected_args = env._engine.fallback_move_for(cur)  # type: ignore[union-attr]

    outcome = env.step(env.state, {}, make_rng(47, "main", "tick", 0), collector)
    assert outcome is None
    env.state.tick += 1

    absent_evs = [e for e in collector.events if e["kind"] == "seat.absent"]
    assert len(absent_evs) == 1
    assert absent_evs[0]["vis"] == (cur,)
    assert absent_evs[0]["seat"] == cur
    assert absent_evs[0]["data"]["fallback_move"] == {"tool": expected_tool, "args": expected_args}
    assert env.state.history == [{"seat": cur, "tool": None, "args": {}}]

    # Restoring a snapshot with an absent-seat fallback replays the exact same engine state.
    snap = env.snapshot()
    restored = contract.HanabiContract()
    restored.restore(snap)
    assert restored._engine is not None and env._engine is not None
    assert restored._engine.move_log == env._engine.move_log
    assert restored._engine.hands == env._engine.hands
    assert restored._engine.deck == env._engine.deck


# ============================================================================ 8. policy separation & ad-hoc cross-play
def test_policy_separation_hanabi_full_and_compact() -> None:
    assert set(EXPECTED_POLICIES) <= set(policies.POLICY_REGISTRY)
    for name in EXPECTED_POLICIES:
        pol = policies.make_policy(name)
        assert callable(policies.make_seat_harness(pol))
        assert callable(getattr(policies, name))
    with raises(ValueError):
        policies.make_policy("nonexistent_policy")

    seeds = (1, 2, 3, 4)
    for preset_name in ("Hanabi-Full", "Hanabi-Compact"):
        params = {"preset": preset_name, "n_seats": 3}
        sids = contract.seat_ids_for(3)
        scores_by_policy: dict[str, list[float]] = {p: [] for p in EXPECTED_POLICIES}

        for policy_name in EXPECTED_POLICIES:
            for seed in seeds:
                out, _ = policies.run_policy_trial(params, seed=seed, policy_by_seat=policy_name)
                assert out.status == "completed", f"{preset_name}/{policy_name}/seed={seed}: {out}"
                _assert_valid_metrics(out.metrics, sids)
                scores_by_policy[policy_name].append(out.metrics["score"])

                if policy_name == "cautious_discarder":
                    assert out.metrics["fuse_tokens_burned"] == 0.0, (
                        f"cautious_discarder burned fuse on {preset_name}/seed={seed}"
                    )
                    assert out.metrics["bombed_out"] == 0.0
                elif policy_name == "reckless_player":
                    assert out.metrics["bombed_out"] == 1.0, (
                        f"reckless_player failed to bomb out on {preset_name}/seed={seed}"
                    )
                    assert out.metrics["score"] == 0.0

        avg_pragmatic = sum(scores_by_policy["pragmatic_hint"]) / len(seeds)
        avg_simple = sum(scores_by_policy["simple_agent"]) / len(seeds)
        avg_reckless = sum(scores_by_policy["reckless_player"]) / len(seeds)

        assert avg_pragmatic > 5.0, f"pragmatic_hint too weak on {preset_name}: {avg_pragmatic:.2f}"
        assert avg_pragmatic > avg_simple, (
            f"expected pragmatic_hint ({avg_pragmatic:.2f}) > simple_agent ({avg_simple:.2f}) on {preset_name}"
        )
        assert avg_pragmatic > avg_reckless


def test_adhoc_cross_play_invariants() -> None:
    mixed_team = {
        "seat_00": "pragmatic_hint",
        "seat_01": "simple_agent",
        "seat_02": "cautious_discarder",
    }
    sids = contract.seat_ids_for(3)

    for preset_name in ("Hanabi-Full", "Hanabi-Compact"):
        params = {"preset": preset_name, "n_seats": 3}
        for seed in (10, 11):
            out, raw_events = policies.run_policy_trial(params, seed=seed, policy_by_seat=mixed_team)
            assert out.status == "completed", f"cross-play {preset_name}/seed={seed}: {out}"
            _assert_valid_metrics(out.metrics, sids)
            assert math.isfinite(out.metrics["points_per_hint_token"])
            assert 0.0 <= out.metrics["fuse_burn_rate"] <= 1.0
            assert any(ev["kind"] == "move.public" for ev in raw_events)

    # Also exercise run_policy_trial_async with mixed policy instances + names.
    async_team = {
        "seat_00": policies.make_policy("pragmatic_hint"),
        "seat_01": "simple_agent",
        "seat_02": policies.make_policy("cautious_discarder"),
    }
    out_async, _ = asyncio.run(
        policies.run_policy_trial_async({"preset": "Hanabi-Compact", "n_seats": 3}, seed=10, policy_by_seat=async_team)
    )
    out_sync, _ = policies.run_policy_trial(
        {"preset": "Hanabi-Compact", "n_seats": 3}, seed=10, policy_by_seat=mixed_team
    )
    assert out_async.status == "completed"
    assert out_async.metrics == out_sync.metrics


# ============================================================================ 9. determinism & hot starts
def test_deterministic_replay_and_seed_sensitivity() -> None:
    params = {"preset": "Hanabi-Compact", "n_seats": 3}
    out1, ev1 = policies.run_policy_trial(params, seed=51, policy_by_seat="pragmatic_hint")
    out2, ev2 = policies.run_policy_trial(params, seed=51, policy_by_seat="pragmatic_hint")
    assert out1.status == "completed" and out2.status == "completed"
    assert out1.metrics == out2.metrics

    def _strip_ts(evs: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(e["kind"], e["vis"], e["seat"], e["data"]) for e in evs]

    assert _strip_ts(ev1) == _strip_ts(ev2)

    _, ev_other = policies.run_policy_trial(params, seed=52, policy_by_seat="pragmatic_hint")
    wa1 = next(e["data"] for e in ev1 if e["kind"] == "world.audit")
    wa2 = next(e["data"] for e in ev_other if e["kind"] == "world.audit")
    assert wa1["initial_hands"] != wa2["initial_hands"]
    assert wa1["initial_deck"] != wa2["initial_deck"]


def test_hot_start_pause_and_resume_bit_for_bit() -> None:
    params = {"preset": "Hanabi-Compact", "n_seats": 3}
    seed = 61
    sids = contract.seat_ids_for(3)

    # Record a full deterministic multi-turn `pragmatic_hint` trial, then cut at tick 5.
    recorded: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    def _make_recording_runners(seat_tuple: tuple[str, ...]) -> dict[str, SeatRunner]:
        out_runners: dict[str, SeatRunner] = {}
        for sid in seat_tuple:
            pol = policies.make_policy("pragmatic_hint")

            async def _run_pol(
                seat_id: str,
                port: ActionPort,
                _rng: Any,
                p: policies.BasePolicy = pol,
            ) -> None:
                cursor = 0
                while True:
                    obs = await port.observe(seat_id, cursor, 15.0)
                    cursor = obs.cursor
                    for ev in obs.events:
                        if ev.kind in ("persona", "board") and isinstance(ev.data, dict):
                            p.on_event(ev.kind, ev.data)
                    if obs.status == "ended":
                        return
                    if obs.action_token:
                        tool_name, payload = contract.action_to_call(p.choose(seat_id))
                        ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                        if ack.status == "rejected":
                            fb = p.fallback_call()
                            assert fb is not None
                            tool_name, payload = fb
                            ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                        assert ack.status == "accepted"
                        recorded.setdefault(seat_id, []).append((tool_name, dict(payload)))

            out_runners[sid] = _run_pol
        return out_runners

    full_out, full_events, _ = run_contract(
        params,
        _make_recording_runners,
        seed=seed,
    )
    assert full_out.status == "completed"
    assert full_out.metrics["turns_played"] > 8.0

    def _make_replay_runners(offsets: dict[str, int]) -> Callable[[tuple[str, ...]], dict[str, SeatRunner]]:
        def _build(seat_tuple: tuple[str, ...]) -> dict[str, SeatRunner]:
            cursors = {sid: offsets.get(sid, 0) for sid in seat_tuple}

            def _replay_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
                idx = cursors[view.seat_id]
                cursors[view.seat_id] = idx + 1
                tool_name, payload = recorded[view.seat_id][idx]
                return tool_name, dict(payload)

            return dict.fromkeys(seat_tuple, make_runner(_replay_decide))

        return _build

    cut_tick = 5
    paused: list[dict[str, Any]] = []
    pause_out, _, paused_env = run_contract(
        params,
        _make_replay_runners({}),
        seed=seed,
        stop_at=("tick", cut_tick),
        on_pause=paused.append,
    )
    assert pause_out.status == "paused"
    assert len(paused) == 1
    assert paused[0] == paused_env.save_state() == paused_env.snapshot()
    assert paused[0]["state"]["tick"] == cut_tick
    assert len(paused[0]["state"]["history"]) == cut_tick

    # Strict JSON roundtrip + direct restore() and restore_state() checks on fresh instances.
    snap = json.loads(json.dumps(paused[0], allow_nan=False))
    probe_restore = contract.HanabiContract()
    probe_restore.restore(snap)
    assert probe_restore.save_state() == snap

    probe_restore_state = contract.HanabiContract()
    probe_restore_state.restore_state(snap)

    offsets = {
        sid: sum(1 for row in snap["state"]["history"] if row["seat"] == sid)
        for sid in sids
    }
    resumed_out, resumed_events, _ = run_contract(
        params,
        _make_replay_runners(offsets),
        seed=seed,
        initial_state=snap,
    )
    assert resumed_out.status == "completed"
    assert resumed_out.metrics == full_out.metrics
    assert trial_audit_of(resumed_events) == trial_audit_of(full_events)


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"preset": "Hanabi-Compact", "n_seats": 3}, seed=71)
    good = env.save_state()
    assert json.loads(json.dumps(good, allow_nan=False)) == good

    # Bad preset in cfg.
    bad_preset = json.loads(json.dumps(good))
    bad_preset["state"]["cfg"]["preset"] = "Hanabi-Invalid"
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_preset)
    with raises(ValueError):
        contract.HanabiContract().restore(bad_preset)

    # Wrong seat_ids.
    bad_seats = json.loads(json.dumps(good))
    bad_seats["state"]["seat_ids"] = ["seat_00", "seat_01"]
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_seats)

    # Invalid seed type (non-integer string on restore_state, plus bool directly on validate_state).
    bad_seed = json.loads(json.dumps(good))
    bad_seed["state"]["seed"] = "not-an-int"
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_seed)
    bool_seed_state = contract.HanabiState.model_construct(
        tick=0,
        cfg=good["state"]["cfg"],
        seed=True,  # type: ignore[arg-type]
        seat_ids=good["state"]["seat_ids"],
        history=[],
    )
    with raises(ValueError):
        contract.validate_state(bool_seed_state)

    # History length mismatch vs tick.
    bad_len = json.loads(json.dumps(good))
    bad_len["state"]["tick"] = 4
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_len)

    # Illegal move in history (discard at max information tokens).
    bad_illegal_move = json.loads(json.dumps(good))
    bad_illegal_move["state"]["tick"] = 1
    bad_illegal_move["state"]["history"] = [{"seat": "seat_00", "tool": "discard", "args": {"card_index": 0}}]
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_illegal_move)

    # Wrong active seat in history.
    bad_turn_seat = json.loads(json.dumps(good))
    bad_turn_seat["state"]["tick"] = 1
    bad_turn_seat["state"]["history"] = [{"seat": "seat_01", "tool": "play", "args": {"card_index": 0}}]
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_turn_seat)

    # Malformed history entry.
    bad_row = json.loads(json.dumps(good))
    bad_row["state"]["tick"] = 1
    bad_row["state"]["history"] = [{"malformed": True}]
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_row)

    # History entry after terminal state (bomb-out with max_life_tokens=1, then extra move).
    term_env, _ = boot_env({"preset": "Hanabi-Small", "n_seats": 2, "max_life_tokens": 1}, seed=72)
    assert term_env._engine is not None
    misfire_idx = next(i for i, c in enumerate(term_env._engine.hands["seat_00"]) if c["rank"] != 1)
    bad_post_term = json.loads(json.dumps(term_env.save_state()))
    bad_post_term["state"]["tick"] = 2
    bad_post_term["state"]["history"] = [
        {"seat": "seat_00", "tool": "play", "args": {"card_index": misfire_idx}},
        {"seat": "seat_01", "tool": "play", "args": {"card_index": 0}},
    ]
    with raises(ValueError):
        contract.HanabiContract().restore_state(bad_post_term)

    # Missing top-level state key.
    with raises(ValueError):
        contract.HanabiContract().restore_state({})
    with raises(ValueError):
        contract.HanabiContract().restore({})

    # Direct validate_state check on invalid HanabiState.
    bad_state = contract.HanabiState.model_validate(bad_seats["state"])
    with raises(ValueError):
        contract.validate_state(bad_state)


# ============================================================================ 10. sealed trial store & live CLI smoke
def test_sealed_trial_store_and_live_loop_cli_smoke() -> None:
    real_params = read_contract_params(HERE)
    assert contract.parse_config(real_params) == contract.Config()

    small_params = {"preset": "Hanabi-Small", "n_seats": 2}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td) / "trial-000"
        tdir.mkdir()
        env = contract.HanabiContract()
        sids = tuple(s.seat_id for s in env.seats(small_params))
        trial = Trial(
            trial_id="trial-000",
            contract=contract.NAME,
            params=small_params,
            seed=1,
            branch="main",
            seats=tuple((sid, "policy:pragmatic_hint") for sid in sids),
        )
        runners = {sid: policies.make_seat_harness("pragmatic_hint") for sid in sids}
        with EventWriter(tdir / EVENTS_FILE) as writer:
            outcome = asyncio.run(run_trial(env, trial, runners, sink=writer.append))
        assert outcome.status == "completed"
        write_result(tdir, outcome)
        state_path = write_state(
            tdir,
            contract=contract.NAME,
            params=small_params,
            seed=1,
            env_state=env.save_state(),
        )

        stored_events = read_events(tdir / EVENTS_FILE)
        assert any(e.kind == "contract.settled" for e in stored_events)
        stored_result = read_result(tdir)
        assert stored_result is not None
        assert stored_result.status == "completed"
        assert stored_result.metrics == outcome.metrics
        stored_state = read_state(state_path)
        assert stored_state["env_state"]["state"]["seed"] == 1

        pub_view = trial_view(tdir, "public")
        assert pub_view["result"]["status"] == "completed"
        assert all(ev["vis"] == "public" for ev in pub_view["events"])
        assert all(
            ev["kind"] not in ("board", "persona", "tick", "world.audit", "trial.audit")
            for ev in pub_view["events"]
        )
        seat0_view = trial_view(tdir, "seat:seat_00")
        assert all(ev["vis"] != "kernel" for ev in seat0_view["events"])
        assert all(ev["seat"] in (None, "seat_00") for ev in seat0_view["events"])

        # Live `loop` CLI smoke on a fast `Hanabi-Small` manifest copy.
        mini_contract = Path(td) / "mini_hanabi"
        mini_contract.mkdir()
        for fname in ("contract.py", "policies.py"):
            shutil.copy(HERE / fname, mini_contract / fname)
        (mini_contract / "upstream").symlink_to(HERE / "upstream", target_is_directory=True)
        (mini_contract / "contract.toml").write_text(
            '[contract]\n'
            'id = "classics/hanabi"\n'
            'number = 9\n'
            'category = "Commons & Coordination"\n'
            'version = "0.1.0"\n'
            'status = "draft"\n'
            'review = "single_model_draft"\n'
            'seats = 2\n'
            'website = "https://teamworkbench.ai/#hanabi-cooperative-deduction"\n'
            'description = "Fast Hanabi-Small CLI smoke manifest."\n\n'
            '[params]\n'
            'preset = "Hanabi-Small"\n'
            'n_seats = 2\n'
            'random_start_player = false\n',
            encoding="utf-8",
        )

        def _cli(*args: str) -> subprocess.CompletedProcess[str]:
            proc = subprocess.run(
                [LOOP, *args],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
            return proc

        _cli("run", str(mini_contract), "-s", "2@py:policies:pragmatic_hint", "--seed", "1", "--quiet")

        pub_doc = json.loads(_cli("inspect", "latest", "--lens", "public", "--json").stdout)
        pub_events = pub_doc["trials"][0]["events"]
        pub_kinds = {e["kind"] for e in pub_events}
        assert {"contract.open", "move.public", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint({"board", "persona", "tick", "world.audit", "trial.audit"})

        kern_doc = json.loads(_cli("inspect", "latest", "--lens", "kernel", "--json").stdout)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "trial.audit"} <= kern_kinds

        html = _cli("view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html

        atif = json.loads(_cli("export", "atif", "latest", "--lens", "public").stdout)
        assert atif["schema_version"].startswith("ATIF-v1")

        # CLI `--stop-at` / `--from` pause and resume smoke.
        _cli(
            "run",
            str(mini_contract),
            "-s",
            "2@py:policies:cautious_discarder",
            "--seed",
            "2",
            "--stop-at",
            "tick=2",
            "--quiet",
        )
        state_file = next((Path(td) / "runs").rglob("state.json"))
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 2
        _cli(
            "run",
            str(mini_contract),
            "-s",
            "2@py:policies:cautious_discarder",
            "--seed",
            "2",
            "--from",
            str(state_file),
            "--quiet",
        )
        statuses = [
            json.loads(p.read_text(encoding="utf-8"))["status"]
            for p in sorted((Path(td) / "runs").rglob("trial-000/result.json"))
        ]
        assert statuses.count("paused") == 1
        assert statuses.count("completed") == 2


# ============================================================================ standalone runner
def _run_all(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    skip_policies = "--skip-policies" in args
    filters = [a for a in args if not a.startswith("-")]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    if skip_policies:
        tests = [(name, fn) for name, fn in tests if "policy" not in name]
    if filters:
        tests = [(name, fn) for name, fn in tests if any(f in name for f in filters)]

    passed = 0
    failed: list[tuple[str, Exception]] = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            failed.append((name, exc))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}")
    print(f"\n{passed} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
