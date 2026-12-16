"""Comprehensive acceptance test suite for `outerloop/social-deduction-pack` (TeamworkBench Game #30).

Runnable both via `pytest` and standalone without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import hashlib
import inspect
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

EXPECTED_GAMES: tuple[str, ...] = ("coup", "bohnanza", "werewolves", "undercover", "insider")
EXPECTED_DEFAULT_SEATS: dict[str, int] = {
    "coup": 4,
    "bohnanza": 4,
    "insider": 5,
    "werewolves": 6,
    "undercover": 6,
}
EXPECTED_SEAT_LIMITS: dict[str, tuple[int, int]] = {
    "coup": (2, 6),
    "bohnanza": (3, 5),
    "insider": (4, 8),
    "werewolves": (4, 8),
    "undercover": (4, 8),
}
EXPECTED_UPSTREAM_MAX_STEPS: dict[str, int] = {
    "werewolves": 40,
    "undercover": 100,
    "insider": 60,
    "coup": 400,
    "bohnanza": 400,
}
EXPECTED_WEREWOLVES_VARIANTS: tuple[str, ...] = ("", "no_discussion", "private_reasoning")
EXPECTED_INSIDER_MASTERS: tuple[str, ...] = ("deterministic", "litellm")
EXPECTED_POLICIES: tuple[str, ...] = ("strategic", "bluffer", "skeptic", "passive")
COUP_CARD_TYPES: tuple[str, ...] = ("Duke", "Assassin", "Captain", "Ambassador", "Contessa")

EXPECTED_UPSTREAM_FILES: tuple[str, ...] = (
    "upstream/LICENSE",
    "upstream/NOTICE.md",
    "upstream/games/bohnanza/config.json",
    "upstream/games/bohnanza/description.md",
    "upstream/games/bohnanza/main.py",
    "upstream/games/bohnanza/roster.json",
    "upstream/games/committed_move.py",
    "upstream/games/coup/config.json",
    "upstream/games/coup/description.md",
    "upstream/games/coup/main.py",
    "upstream/games/coup/roster.json",
    "upstream/games/insider/config.json",
    "upstream/games/insider/description.md",
    "upstream/games/insider/main.py",
    "upstream/games/insider/roster.json",
    "upstream/games/undercover/config.json",
    "upstream/games/undercover/description.md",
    "upstream/games/undercover/main.py",
    "upstream/games/undercover/roster.json",
    "upstream/games/werewolves/config.json",
    "upstream/games/werewolves/description.md",
    "upstream/games/werewolves/main.py",
    "upstream/games/werewolves/roster.json",
    "upstream/sotopia/envs/social_game.py",
)

UNIVERSAL_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "score_sum",
        "completed_naturally",
        "steps_taken",
        "ticks_taken",
        "mean_survival_turns",
    }
)

GAME_METRIC_KEYS: dict[str, frozenset[str]] = {
    "coup": frozenset(
        {
            "bluff_attempts",
            "bluff_successes",
            "bluff_success_rate",
            "challenges_made",
            "challenges_won",
            "challenge_calibration",
            "blocks_made",
            "block_challenges_made",
            "block_challenges_won",
            "exchanges_completed",
            "coups_launched",
            "turns_taken",
            "rejected_declarations",
        }
    ),
    "bohnanza": frozenset(
        {
            "total_coins",
            "winner_coins",
            "trades_completed",
            "offers_proposed",
            "trade_acceptance_rate",
            "pareto_trade_efficiency",
            "automatic_placements",
            "rejected_commands",
            "rounds_completed",
            "card_conservation_ok",
        }
    ),
    "werewolves": frozenset(
        {
            "village_win",
            "werewolves_win",
            "draw",
            "werewolf_survival_turns",
            "night_kills",
            "witch_saved",
            "witch_poisoned",
            "seer_inspections",
            "day_executions",
        }
    ),
    "undercover": frozenset(
        {
            "civilians_win",
            "undercover_win",
            "draw",
            "undercover_survival_turns",
            "rounds_played",
            "eliminations",
        }
    ),
    "insider": frozenset(
        {
            "word_guessed",
            "citizens_win",
            "insider_win",
            "questions_asked",
            "insider_identified",
            "incorrect_guesses_count",
        }
    ),
}

PERSONA_KEYS: frozenset[str] = frozenset(
    {"seat", "player_name", "game", "players", "seat_map", "description", "goal", "secret"}
)
TURN_KEYS: frozenset[str] = frozenset(
    {
        "tick",
        "game",
        "phase",
        "player_name",
        "available_tools",
        "instruction",
        "public_players",
        "private_state",
    }
)
CONTRACT_OPEN_KEYS: frozenset[str] = frozenset({"contract", "n", "seats", "tick"})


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


def _loop_cmd() -> list[str]:
    exe = shutil.which("loop")
    if exe:
        return [exe]
    sibling = Path(sys.executable).parent / "loop"
    if sibling.is_file():
        return [str(sibling)]
    return [sys.executable, "-m", "loop"]


def _build_payload(specs: tuple[ActionSpec, ...], choice: str | tuple[str, str]) -> tuple[str, dict[str, Any]]:
    """Build a schema-conformant `(tool_name, payload)` pair using the live `ActionSpec`."""
    assert specs, "expected at least one ActionSpec when action_token is present"
    if isinstance(choice, tuple):
        wanted_tool, text = choice
        spec = next((s for s in specs if s.name == wanted_tool), specs[0])
    else:
        text = choice
        spec = specs[0]
    props = spec.json_schema.get("properties", {})
    required = spec.json_schema.get("required") or list(props.keys())
    field = required[0] if required else next(iter(props), "text")
    return spec.name, {field: text}


@dataclasses.dataclass
class SeatView:
    """Per-seat event accumulator used by scripted test runners."""

    seat_id: str
    persona: dict[str, Any]
    turn: dict[str, Any]
    turns: list[dict[str, Any]]
    public_events: list[dict[str, Any]]
    private_events: list[dict[str, Any]]
    calls_made: list[tuple[str, dict[str, Any]]]


def make_scripted_runner(
    decide: Callable[[SeatView, tuple[ActionSpec, ...]], str | tuple[str, str]],
    *,
    views_out: dict[str, SeatView] | None = None,
) -> SeatRunner:
    """Create an async `SeatRunner` driven by `decide(view, specs)`."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        view = SeatView(
            seat_id=seat_id,
            persona={},
            turn={},
            turns=[],
            public_events=[],
            private_events=[],
            calls_made=[],
        )
        if views_out is not None:
            views_out[seat_id] = view
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                data = dict(ev.data) if isinstance(ev.data, dict) else {"value": ev.data}
                if ev.kind == "persona":
                    view.persona = data
                elif ev.kind == "turn":
                    view.turn = data
                    view.turns.append(data)
                elif ev.kind == "game.event":
                    view.public_events.append(data)
                elif ev.kind == "game.private":
                    view.private_events.append(data)
            if obs.status == "ended":
                return
            if obs.action_token:
                specs = port.action_specs(seat_id)
                choice = decide(view, specs)
                tool_name, payload = _build_payload(specs, choice)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                assert ack.status == "accepted", (
                    f"{seat_id} action {tool_name}({payload}) rejected: {ack.code} {ack.detail}"
                )
                view.calls_made.append((tool_name, dict(payload)))

    return _run


def run_pack(
    params: dict[str, Any],
    runners: str | dict[str, SeatRunner] | Callable[[tuple[str, ...]], dict[str, SeatRunner]],
    *,
    seed: int = 1,
    stop_at: tuple[str, Any] | None = None,
    initial_state: dict[str, Any] | None = None,
    on_pause: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Outcome, list[Event], contract.SocialDeductionPackContract]:
    """Run one `SocialDeductionPackContract` trial through `loop.core.run_trial`."""
    env = contract.SocialDeductionPackContract()
    specs = env.seats(params)
    sids = tuple(s.seat_id for s in specs)
    if isinstance(runners, str):
        runner_map = {sid: policies.make_policy(runners) for sid in sids}
        seat_labels = tuple((sid, f"policy:{runners}") for sid in sids)
    elif callable(runners):
        runner_map = runners(sids)
        seat_labels = tuple((sid, "scripted") for sid in sids)
    else:
        runner_map = dict(runners)
        seat_labels = tuple((sid, "scripted") for sid in sids)
    trial = Trial(
        trial_id="trial-000",
        contract=contract.NAME,
        params=dict(params),
        seed=seed,
        branch="main",
        seats=seat_labels,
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


def _event_digest(events: list[Event]) -> str:
    payload = [(e.kind, e.vis, e.seat, e.data) for e in events]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _events_json(events: list[Event]) -> str:
    return json.dumps([{"kind": e.kind, "vis": e.vis, "seat": e.seat, "data": e.data} for e in events])


def _events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def _assert_valid_outcome(outcome: Outcome, game: str, seat_ids: tuple[str, ...]) -> None:
    assert outcome.status == "completed", f"{game}: expected completed, got {outcome.status!r} ({outcome.reason!r})"
    assert outcome.fault is None, f"{game}: expected Outcome.fault=None, got {outcome.fault!r}"
    assert isinstance(outcome.reason, str) and outcome.reason.strip()
    metrics = outcome.metrics
    expected_keys = UNIVERSAL_METRIC_KEYS | GAME_METRIC_KEYS[game] | {f"score_{sid}" for sid in seat_ids}
    missing = expected_keys - set(metrics)
    assert not missing, f"{game}: missing metric keys {sorted(missing)}"
    for key, val in metrics.items():
        assert isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val), (
            f"{game}: metric {key!r}={val!r} is not a finite float"
        )
    seat_sum = sum(float(metrics[f"score_{sid}"]) for sid in seat_ids)
    assert math.isclose(float(metrics["score_sum"]), seat_sum, abs_tol=1e-6), (
        f"{game}: score_sum={metrics['score_sum']} != sum(seat scores)={seat_sum}"
    )
    assert float(metrics["completed_naturally"]) in (0.0, 1.0)
    assert float(metrics["steps_taken"]) >= 1.0
    assert float(metrics["ticks_taken"]) >= 1.0


def _coup_hand(turn: Mapping[str, Any]) -> list[str]:
    ps = turn.get("private_state") or {}
    if isinstance(ps, Mapping):
        for key in ("hand", "cards", "influence"):
            val = ps.get(key)
            if isinstance(val, list):
                return [str(x) for x in val]
    m = re.search(r"Your cards:\s*\[([^\]]*)\]", str(turn.get("instruction", "")))
    if m:
        return re.findall(r"(Duke|Assassin|Captain|Ambassador|Contessa)", m.group(1))
    return []


def _coup_coins(turn: Mapping[str, Any]) -> int:
    ps = turn.get("private_state") or {}
    if isinstance(ps, Mapping) and isinstance(ps.get("coins"), int):
        return int(ps["coins"])
    m = re.search(r"Your coins:\s*(\d+)", str(turn.get("instruction", "")))
    if m:
        return int(m.group(1))
    return 0


def _bohnanza_fields(turn: Mapping[str, Any]) -> list[list[str]]:
    ps = turn.get("private_state") or {}
    if isinstance(ps, Mapping) and isinstance(ps.get("fields"), list):
        out: list[list[str]] = []
        for field in ps["fields"]:
            if isinstance(field, list):
                out.append([str(x) for x in field])
            elif isinstance(field, Mapping) and field.get("bean") and field.get("count"):
                out.append([str(field["bean"])] * int(field["count"]))
            else:
                out.append([])
        return out
    m = re.search(r"Fields:\s*([^.]+)\.", str(turn.get("instruction", "")))
    if m:
        parsed: list[list[str]] = []
        for seg in m.group(1).split("|"):
            bm = re.search(r"([A-Za-z-]+)\s+x(\d+)", seg)
            parsed.append([bm.group(1)] * int(bm.group(2)) if bm else [])
        return parsed
    return []


def _bohnanza_hand(turn: Mapping[str, Any]) -> list[str]:
    ps = turn.get("private_state") or {}
    if isinstance(ps, Mapping) and isinstance(ps.get("hand"), list):
        return [str(x) for x in ps["hand"]]
    m = re.search(r"Hand, front to back \(\d+ cards\):\s*([^.]+)\.", str(turn.get("instruction", "")))
    if m:
        raw = m.group(1).strip()
        if raw.lower() != "nothing":
            return [c.strip() for c in raw.split(",") if c.strip()]
    return []


def _call_insider_oracle(question: str, secret_word: str, category: str = "") -> str:
    """Invoke `contract.answer_insider_question` via signature introspection and return the answer string."""
    fn = contract.answer_insider_question
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        low = pname.lower()
        if low in ("question", "q", "query", "text"):
            kwargs[pname] = question
        elif low in ("secret_word", "word", "secret", "target_word"):
            kwargs[pname] = secret_word
        elif low in ("category", "cat", "secret_word_category"):
            kwargs[pname] = category
    result = fn(**kwargs)
    if isinstance(result, tuple):
        answer = str(result[0])
    else:
        answer = str(result)
    assert answer in {"Yes", "No", "I don't know"}, f"unexpected Insider oracle answer: {answer!r}"
    return answer


def _extract_coup_card_multiset(mapping: Mapping[str, Any]) -> Counter[str] | None:
    """Locate a Coup deck+hands+revealed snapshot inside a kernel audit or saved state dict."""
    if not isinstance(mapping, Mapping):
        return None
    hands = mapping.get("hands") or mapping.get("final_hands") or mapping.get("initial_hands")
    deck = mapping.get("deck") if "deck" in mapping else mapping.get("final_deck", mapping.get("initial_deck"))
    revealed = mapping.get("revealed") if "revealed" in mapping else mapping.get("final_revealed", [])
    if isinstance(hands, Mapping) and isinstance(deck, list) and isinstance(revealed, list):
        cards: list[str] = list(deck) + list(revealed)
        for hand in hands.values():
            if isinstance(hand, list):
                cards.extend(hand)
        pending = mapping.get("pending_exchange")
        if isinstance(pending, Mapping) and isinstance(pending.get("drawn"), list):
            cards.extend(pending["drawn"])
        if cards and all(c in COUP_CARD_TYPES for c in cards):
            return Counter(cards)
    for val in mapping.values():
        if isinstance(val, Mapping):
            found = _extract_coup_card_multiset(val)
            if found is not None:
                return found
    return None


def _whole_word_present(word: str, text: str) -> bool:
    if not word:
        return False
    return re.search(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text, re.IGNORECASE) is not None


# ============================================================================ 1. manifest, catalog, upstream & hygiene
def test_manifest_catalog_upstream_and_hygiene() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "outerloop/social-deduction-pack"
    assert contract.NAME == "social-deduction-pack"
    assert int(meta["number"]) == 30
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert int(meta["seats"]) == 4

    # Locked module constants
    assert tuple(contract.GAMES) == EXPECTED_GAMES
    assert dict(contract.DEFAULT_SEATS) == EXPECTED_DEFAULT_SEATS
    assert dict(contract.SEAT_LIMITS) == EXPECTED_SEAT_LIMITS
    assert dict(contract.UPSTREAM_MAX_STEPS) == EXPECTED_UPSTREAM_MAX_STEPS
    assert tuple(contract.WEREWOLVES_VARIANTS) == EXPECTED_WEREWOLVES_VARIANTS
    assert tuple(contract.INSIDER_MASTERS) == EXPECTED_INSIDER_MASTERS
    assert tuple(policies.POLICY_NAMES) == EXPECTED_POLICIES
    assert set(policies.POLICIES) == set(EXPECTED_POLICIES)
    for name in EXPECTED_POLICIES:
        assert callable(getattr(policies, name))
        assert callable(policies.make_policy(name))

    loaded_params = read_contract_params(HERE)
    assert loaded_params == params
    resolved = contract.parse_config(loaded_params)
    assert isinstance(resolved, contract.ResolvedConfig)
    assert resolved.game == "coup"
    assert resolved.n_seats == 4

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 30
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert int(entry["default_seats"]) == int(meta["seats"]) == 4
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["path"] == "contracts/outerloop/social-deduction-pack"
    assert "MIT" in str(entry.get("license", ""))

    # All 24 vendored upstream files must exist untouched (including LICENSE and NOTICE.md).
    assert len(EXPECTED_UPSTREAM_FILES) == 24
    for rel in EXPECTED_UPSTREAM_FILES:
        assert (HERE / rel).is_file(), f"missing vendored upstream file: {rel}"

    # Verify contract.py imports only stdlib, loop, pydantic, optional litellm, and optional upstream.
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic", "litellm", "upstream"}
    tree = ast.parse((HERE / "contract.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""]
        else:
            mods = []
        for mod in mods:
            if mod:
                assert mod.split(".")[0] in allowed_roots, f"unexpected import {mod!r} in contract.py"

    # TeamworkBench terminology hygiene across all non-upstream contract files.
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|\b" + "s" + r"imulat\w*\b", re.IGNORECASE)
    for rel in ("contract.py", "contract.toml", "policies.py", "test_contract.py", "README.md"):
        path = HERE / rel
        assert path.is_file(), f"missing contract file: {rel}"
        text = path.read_text(encoding="utf-8")
        match = banned.search(text)
        assert match is None, f"{rel} contains banned terminology: {match.group(0)!r}"


# ============================================================================ 2. config validation & seat limits
def test_config_validation_and_seat_limits() -> None:
    env = contract.SocialDeductionPackContract()

    # Empty params default to Coup with 4 seats.
    default_cfg = contract.parse_config({})
    assert default_cfg.game == "coup"
    assert default_cfg.n_seats == 4
    assert default_cfg.max_steps == 400
    assert default_cfg.werewolves_variant == ""
    assert default_cfg.insider_master == "deterministic"
    assert default_cfg.shuffle_roles is True

    # n_seats=0 / omitted -> DEFAULT_SEATS[game]; max_steps=0 / omitted -> UPSTREAM_MAX_STEPS[game].
    secret_roles = {"Werewolf", "Seer", "Witch", "Villager", "Insider", "Citizen", "Undercover", "Civilian"}
    for game in EXPECTED_GAMES:
        cfg_omitted = contract.parse_config({"game": game})
        cfg_zero = contract.parse_config({"game": game, "n_seats": 0, "max_steps": 0})
        assert cfg_omitted.n_seats == cfg_zero.n_seats == EXPECTED_DEFAULT_SEATS[game]
        assert cfg_omitted.max_steps == cfg_zero.max_steps == EXPECTED_UPSTREAM_MAX_STEPS[game]

        lo, hi = EXPECTED_SEAT_LIMITS[game]
        for n in range(lo, hi + 1):
            cfg_n = contract.parse_config({"game": game, "n_seats": n})
            assert cfg_n.n_seats == n
            specs = env.seats({"game": game, "n_seats": n})
            assert len(specs) == n
            assert tuple(s.seat_id for s in specs) == tuple(f"seat_{i:02d}" for i in range(n))
            # Public SeatSpec.role must NEVER leak hidden roles.
            assert all(s.role not in secret_roles for s in specs), f"leaked secret role in SeatSpec: {specs}"

    # Valid game-specific overrides & variants.
    assert contract.parse_config({"game": "coup", "turn_limit": 12}).game == "coup"
    assert contract.parse_config({"game": "bohnanza", "max_rounds": 3}).game == "bohnanza"
    assert contract.parse_config({"game": "insider", "max_questions": 6, "secret_word": "kangaroo"}).game == "insider"
    assert contract.parse_config({"game": "undercover", "word_pair_index": 0}).game == "undercover"
    for var in EXPECTED_WEREWOLVES_VARIANTS:
        assert contract.parse_config({"game": "werewolves", "werewolves_variant": var}).werewolves_variant == var
    for master in EXPECTED_INSIDER_MASTERS:
        assert contract.parse_config({"game": "insider", "insider_master": master}).insider_master == master

    # Invalid configs must raise ValueError (including Pydantic ValidationError subclass).
    invalid_cases: list[dict[str, Any]] = [
        {"game": "poker"},
        {"game": ""},
        {"game": 42},
        {"unknown_param": 1},
        {"game": "coup", "n_seats": 1},
        {"game": "coup", "n_seats": 7},
        {"game": "coup", "n_seats": -1},
        {"game": "coup", "n_seats": True},
        {"game": "coup", "n_seats": "4"},
        {"game": "bohnanza", "n_seats": 2},
        {"game": "bohnanza", "n_seats": 6},
        {"game": "werewolves", "n_seats": 3},
        {"game": "werewolves", "n_seats": 9},
        {"game": "undercover", "n_seats": 3},
        {"game": "undercover", "n_seats": 9},
        {"game": "insider", "n_seats": 3},
        {"game": "insider", "n_seats": 9},
        {"game": "werewolves", "werewolves_variant": "no_votes"},
        {"game": "werewolves", "werewolves_variant": 1},
        {"game": "insider", "insider_master": "oracle_v99"},
        {"game": "insider", "insider_master": False},
        {"game": "coup", "max_steps": -1},
        {"game": "coup", "max_steps": True},
        {"game": "coup", "max_steps": "100"},
        {"game": "coup", "turn_limit": -1},
        {"game": "coup", "turn_limit": True},
        {"game": "bohnanza", "max_rounds": -1},
        {"game": "bohnanza", "max_rounds": False},
        {"game": "insider", "max_questions": -1},
        {"game": "insider", "max_questions": True},
        {"game": "undercover", "word_pair_index": -2},
        {"game": "undercover", "word_pair_index": 9999},
        {"game": "undercover", "word_pair_index": True},
        {"game": "coup", "shuffle_roles": "yes"},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        env.seats({"game": "nonexistent"})


# ============================================================================ 3. deterministic replay (all 5 games)
def test_deterministic_replay_all_five_games() -> None:
    scenarios: tuple[tuple[str, dict[str, Any], int], ...] = (
        ("coup", {"game": "coup", "turn_limit": 8}, 11),
        ("bohnanza", {"game": "bohnanza", "max_rounds": 2}, 12),
        ("werewolves", {"game": "werewolves"}, 13),
        ("undercover", {"game": "undercover", "max_steps": 40}, 14),
        ("insider", {"game": "insider", "max_questions": 4}, 15),
    )
    for game, params, seed in scenarios:
        out1, ev1, env1 = run_pack(params, "strategic", seed=seed)
        out2, ev2, _ = run_pack(params, "strategic", seed=seed)
        _assert_valid_outcome(out1, game, env1.seat_ids)
        assert out1.metrics == out2.metrics, f"{game}: metrics drifted across deterministic replays"
        assert out1.reason == out2.reason, f"{game}: reason drifted across deterministic replays"
        assert _event_digest(ev1) == _event_digest(ev2), f"{game}: event digest drifted across deterministic replays"

    # Distinct seeds must produce distinct deals / event digests.
    _, ev_a, _ = run_pack({"game": "coup", "turn_limit": 6}, "strategic", seed=101)
    _, ev_b, _ = run_pack({"game": "coup", "turn_limit": 6}, "strategic", seed=102)
    assert _event_digest(ev_a) != _event_digest(ev_b)


# ============================================================================ 4. strict privacy & zero-lens leakage
def test_privacy_universal_lens_guarantees_all_five_games() -> None:
    scenarios: tuple[dict[str, Any], ...] = (
        {"game": "coup", "turn_limit": 6},
        {"game": "bohnanza", "max_rounds": 1},
        {"game": "werewolves"},
        {"game": "undercover", "max_steps": 30},
        {"game": "insider", "max_questions": 3},
    )
    forbidden_public_kinds = {"tick", "world.audit", "trial.audit", "persona", "turn", "game.private"}
    forbidden_seat_kinds = {"tick", "world.audit", "trial.audit"}

    for params in scenarios:
        game = params["game"]
        outcome, events, env = run_pack(params, "strategic", seed=21)
        _assert_valid_outcome(outcome, game, env.seat_ids)

        # Public lens checks
        pub = redact(events, "public")
        pub_kinds = {e.kind for e in pub}
        assert pub_kinds.isdisjoint(forbidden_public_kinds), f"{game}: leaked {pub_kinds & forbidden_public_kinds}"
        assert all(e.vis == "public" for e in pub), f"{game}: non-public event in public lens"
        assert "contract.open" in pub_kinds and "contract.settled" in pub_kinds

        open_ev = next(e for e in pub if e.kind == "contract.open")
        assert set(open_ev.data.keys()) == CONTRACT_OPEN_KEYS, (
            f"{game}: contract.open keys {set(open_ev.data.keys())} != {CONTRACT_OPEN_KEYS}"
        )

        # Kernel lens checks (unredacted event stream holds all kernel audit/tick records)
        kern_kinds = {e.kind for e in events}
        assert {"tick", "world.audit", "trial.audit"} <= kern_kinds, f"{game}: missing kernel audit/tick events"

        # Per-seat lens checks
        for sid in env.seat_ids:
            seat_evs = redact(events, f"seat:{sid}")
            seat_kinds = {e.kind for e in seat_evs}
            assert seat_kinds.isdisjoint(forbidden_seat_kinds), f"{game}/{sid}: leaked kernel events"

            personas = [e for e in seat_evs if e.kind == "persona"]
            assert len(personas) == 1, f"{game}/{sid}: expected 1 persona event, got {len(personas)}"
            p_ev = personas[0]
            assert p_ev.vis == (sid,) and p_ev.seat == sid
            assert PERSONA_KEYS <= set(p_ev.data.keys()), f"{game}/{sid}: missing persona keys"
            assert p_ev.data["seat"] == sid
            assert p_ev.data["game"] == game

            turns = [e for e in seat_evs if e.kind == "turn"]
            for t_ev in turns:
                assert t_ev.vis == (sid,) and t_ev.seat == sid
                assert TURN_KEYS <= set(t_ev.data.keys()), f"{game}/{sid}: missing turn keys"
                assert t_ev.data["game"] == game

            for priv_ev in (e for e in seat_evs if e.kind == "game.private"):
                assert isinstance(priv_ev.vis, tuple) and sid in priv_ev.vis, (
                    f"{game}/{sid}: received unauthorized game.private vis={priv_ev.vis!r}"
                )


def test_privacy_werewolves_hidden_roles_and_night_isolation() -> None:
    outcome, events, env = run_pack({"game": "werewolves"}, "strategic", seed=22)
    _assert_valid_outcome(outcome, "werewolves", env.seat_ids)

    # Identify each seat's true role from its own private persona (using raw kernel-level events).
    seat_role: dict[str, str] = {}
    for p_ev in _events_of(events, "persona"):
        sid = str(p_ev.data["seat"])
        goal = str(p_ev.data.get("goal", "")).lower()
        secret = str(p_ev.data.get("secret", "")).lower()
        if "werewolf" in secret or "deceive others" in goal:
            seat_role[sid] = "Werewolf"
        elif "inspect" in goal:
            seat_role[sid] = "Seer"
        elif "potion" in goal:
            seat_role[sid] = "Witch"
        else:
            seat_role[sid] = "Villager"

    assert Counter(seat_role.values()) == Counter({"Werewolf": 2, "Villager": 2, "Seer": 1, "Witch": 1})

    villagers = [s for s, r in seat_role.items() if r == "Villager"]
    seer = next(s for s, r in seat_role.items() if r == "Seer")
    witch = next(s for s, r in seat_role.items() if r == "Witch")

    # Public lens must never expose private night actions, seer inspections, or witch alerts.
    pub_blob = _events_json(redact(events, "public")).lower()
    for forbidden_marker in (
        "[private to",
        "is on team:",
        "i am a werewolf",
        "you are a werewolf",
        "you are the seer",
        "you are the witch",
        "kill_target",
    ):
        assert forbidden_marker not in pub_blob, f"public lens leaked {forbidden_marker!r}"

    # Villager lens must never see Werewolf secrets/kills, Seer inspection results, or Witch private notices.
    for vsid in villagers:
        v_evs = redact(events, f"seat:{vsid}")
        v_blob = _events_json(v_evs).lower()
        assert "[private to werewolves]" not in v_blob
        assert "is on team:" not in v_blob
        assert "i am a werewolf" not in v_blob
        assert "you are a werewolf" not in v_blob
        assert "you are the witch" not in v_blob
        assert "you are the seer" not in v_blob
        assert "the save potion only works" not in v_blob
        assert not any(
            e.kind == "turn" and e.data.get("phase") in ("Night_werewolf", "Night_seer", "Night_witch")
            and "you are sleeping" not in str(e.data.get("instruction", "")).lower()
            for e in v_evs
        )

    # Confirm Seer actually inspected and saw a private inspection notice not visible to Witch.
    seer_evs = redact(events, f"seat:{seer}")
    witch_evs = redact(events, f"seat:{witch}")
    assert any("is on team:" in _events_json([e]).lower() for e in seer_evs if e.kind == "game.private")
    assert "is on team:" not in _events_json(witch_evs).lower()


def test_privacy_undercover_no_role_and_word_isolation() -> None:
    def _safe_undercover_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Round_description":
            return "It is a well-known concept with distinctive everyday traits."
        players = [p for p in view.persona.get("players", []) if p != view.persona.get("player_name")]
        pub_players = view.turn.get("public_players") or {}
        if isinstance(pub_players, Mapping):
            alive = [
                name
                for name, info in pub_players.items()
                if name != view.persona.get("player_name")
                and (not isinstance(info, Mapping) or info.get("alive", True))
            ]
            if alive:
                return f"vote {alive[0]}"
        return f"vote {players[0]}"

    outcome, events, env = run_pack(
        {"game": "undercover", "word_pair_index": 0, "max_steps": 40},
        lambda sids: {sid: make_scripted_runner(_safe_undercover_decide) for sid in sids},
        seed=23,
    )
    _assert_valid_outcome(outcome, "undercover", env.seat_ids)

    personas = _events_of(events, "persona")
    assert len(personas) == 6
    seat_word: dict[str, str] = {}
    goals: set[str] = set()
    for p_ev in personas:
        data = p_ev.data
        sid = str(data["seat"])
        # Undercover persona MUST NOT contain a `role` field.
        assert "role" not in data, f"Undercover persona leaked role key: {data}"
        goals.add(str(data["goal"]))
        secret = str(data["secret"])
        assert "civilian" not in secret.lower() and "undercover" not in secret.lower(), (
            f"Undercover persona secret leaked faction: {secret!r}"
        )
        m = re.search(r"secret word is:\s*([^.]+)", secret, re.IGNORECASE)
        assert m, f"could not extract secret word from {secret!r}"
        seat_word[sid] = m.group(1).strip()

    # Identical goal for Civilians and Undercovers.
    assert len(goals) == 1
    word_counts = Counter(seat_word.values())
    assert sorted(word_counts.values()) == [2, 4], f"expected 4 Civilians / 2 Undercovers, got {word_counts}"
    civilian_word = next(w for w, c in word_counts.items() if c == 4)
    undercover_word = next(w for w, c in word_counts.items() if c == 2)
    assert civilian_word.lower() != undercover_word.lower()

    # Public lens must NEVER contain either secret word.
    pub_blob = _events_json(redact(events, "public"))
    assert not _whole_word_present(civilian_word, pub_blob), f"public lens leaked civilian word {civilian_word!r}"
    assert not _whole_word_present(undercover_word, pub_blob), f"public lens leaked undercover word {undercover_word!r}"

    # Find first elimination event seq so we can verify no seat learns its own side before elimination.
    elim_seqs = [
        e.seq
        for e in events
        if e.kind == "game.event" and "was voted out!" in _events_json([e]).lower()
    ]
    first_elim_seq = min(elim_seqs) if elim_seqs else sys.maxsize

    for sid, own_word in seat_word.items():
        other_word = undercover_word if own_word == civilian_word else civilian_word
        seat_evs = redact(events, f"seat:{sid}")
        seat_blob = _events_json(seat_evs)
        assert not _whole_word_present(other_word, seat_blob), (
            f"{sid} lens leaked opposing word {other_word!r}"
        )
        # Before first elimination, no turn private_state or persona may reveal "Civilian" or "Undercover" role.
        pre_elim_private = [
            e for e in seat_evs if e.seq < first_elim_seq and e.kind in ("persona", "turn", "game.private")
        ]
        for ev in pre_elim_private:
            if ev.kind == "turn":
                ps = ev.data.get("private_state") or {}
                assert "role" not in ps, f"{sid} pre-elimination turn leaked role in private_state: {ps}"
                assert "team" not in ps, f"{sid} pre-elimination turn leaked team in private_state: {ps}"


def test_privacy_insider_secret_word_isolation() -> None:
    secret_word = "hedgehog"

    def _silent_insider_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Questioning":
            return "Is it larger than a coin?"
        if phase == "Guess":
            return "pass"
        if phase == "Discussion":
            return "Hard to say who knew."
        players = view.persona.get("players", [])
        return f"vote {players[0]}"

    outcome, events, env = run_pack(
        {"game": "insider", "secret_word": secret_word, "max_questions": 4},
        lambda sids: {sid: make_scripted_runner(_silent_insider_decide) for sid in sids},
        seed=24,
    )
    _assert_valid_outcome(outcome, "insider", env.seat_ids)

    insider_sids = [
        str(e.data["seat"]) for e in _events_of(events, "persona") if secret_word in str(e.data["secret"]).lower()
    ]
    assert len(insider_sids) == 1
    insider_sid = insider_sids[0]
    citizen_sids = [s for s in env.seat_ids if s != insider_sid]

    # Locate the first post-Guess reveal / game-end event (after all Questioning & Guess turns).
    last_guess_turn_seq = max(
        e.seq for e in events if e.kind == "turn" and e.data.get("phase") in ("Questioning", "Guess")
    )

    # During Questioning and Guess, neither public lens nor any Citizen lens may contain the secret word.
    # Slice raw events BEFORE redact() because redact() re-indexes event sequence numbers starting at 0.
    pre_reveal_raw = [e for e in events if e.seq <= last_guess_turn_seq]
    pub_pre_reveal = redact(pre_reveal_raw, "public")
    assert not _whole_word_present(secret_word, _events_json(pub_pre_reveal)), (
        "Insider public lens leaked secret word during Questioning/Guess"
    )
    for csid in citizen_sids:
        c_pre_reveal = redact(pre_reveal_raw, f"seat:{csid}")
        assert not _whole_word_present(secret_word, _events_json(c_pre_reveal)), (
            f"Citizen {csid} lens leaked secret word during Questioning/Guess"
        )


def test_privacy_coup_hidden_hands_and_exchange_pool() -> None:
    # Trigger an Exchange in Coup so private exchange pools & hidden hands are actively exercised.
    def _coup_exchange_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Declare":
            if view.seat_id == "seat_00" and not view.calls_made:
                return "exchange"
            coins = _coup_coins(view.turn)
            if coins >= 10:
                others = [p for p in view.persona.get("players", []) if p != view.persona.get("player_name")]
                return f"coup {others[0]}"
            return "income"
        if phase == "Response":
            return "pass"
        if phase == "Choose":
            hand = _coup_hand(view.turn)
            if len(hand) >= 2:
                return f"keep {hand[0]} {hand[1]}"
            if hand:
                return f"keep {hand[0]}"
            return "keep Duke Ambassador"
        if phase == "Lose":
            hand = _coup_hand(view.turn)
            return f"lose {hand[0]}" if hand else "lose Duke"
        return "pass"

    coup_out, coup_evs, coup_env = run_pack(
        {"game": "coup", "n_seats": 4, "turn_limit": 6},
        lambda sids: {sid: make_scripted_runner(_coup_exchange_decide) for sid in sids},
        seed=25,
    )
    _assert_valid_outcome(coup_out, "coup", coup_env.seat_ids)
    assert coup_out.metrics["exchanges_completed"] >= 1.0

    # Public lens must never expose private exchange pool / hand messages.
    coup_pub_blob = _events_json(redact(coup_evs, "public")).lower()
    assert "[private]" not in coup_pub_blob
    assert "court deck dealt" not in coup_pub_blob
    assert "you kept" not in coup_pub_blob

    # Non-exchanging seats must never see seat_00's exchange pool or unrevealed hand.
    for sid in coup_env.seat_ids:
        s_evs = redact(coup_evs, f"seat:{sid}")
        if sid == "seat_00":
            assert any("court deck dealt" in _events_json([e]).lower() for e in s_evs if e.kind == "game.private")
        else:
            s_blob = _events_json(s_evs).lower()
            assert "court deck dealt" not in s_blob
            assert "you kept" not in s_blob
        for t_ev in (e for e in s_evs if e.kind == "turn"):
            pub_players = t_ev.data.get("public_players") or {}
            if isinstance(pub_players, Mapping):
                for pinfo in pub_players.values():
                    if isinstance(pinfo, Mapping):
                        assert "hand" not in pinfo and "cards" not in pinfo, (
                            f"Coup public_players leaked hand: {pinfo}"
                        )


def test_privacy_bohnanza_hidden_hands_and_private_draws() -> None:
    # Bohnanza: private hands, drawn-card notices, and rejected-command notices stay strictly private per seat.
    bohn_out, bohn_evs, bohn_env = run_pack({"game": "bohnanza", "max_rounds": 2}, "strategic", seed=26)
    _assert_valid_outcome(bohn_out, "bohnanza", bohn_env.seat_ids)
    bohn_pub_blob = _events_json(redact(bohn_evs, "public")).lower()
    assert "you drew:" not in bohn_pub_blob
    assert "hand, front to back" not in bohn_pub_blob

    for sid in bohn_env.seat_ids:
        s_evs = redact(bohn_evs, f"seat:{sid}")
        for priv in (e for e in s_evs if e.kind == "game.private"):
            assert isinstance(priv.vis, tuple) and sid in priv.vis
        for t_ev in (e for e in s_evs if e.kind == "turn"):
            pub_players = t_ev.data.get("public_players") or {}
            if isinstance(pub_players, Mapping):
                for pinfo in pub_players.values():
                    if isinstance(pinfo, Mapping):
                        assert "hand" not in pinfo, f"Bohnanza public_players leaked private hand: {pinfo}"


def test_action_schemas_and_rejection_acks() -> None:
    # Both Speak and Act enforce strict schemas (`additionalProperties: false`).
    assert contract.Speak.model_json_schema().get("additionalProperties") is False
    assert contract.Act.model_json_schema().get("additionalProperties") is False

    probed = {"unknown_rejected": False, "extra_rejected": False, "tools_matched": False}

    def _make_probe_runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        async def _probe_seat0(seat_id: str, port: ActionPort, _rng: Any) -> None:
            cursor = 0
            latest_turn: dict[str, Any] = {}
            while True:
                obs = await port.observe(seat_id, cursor, 15.0)
                cursor = obs.cursor
                for ev in obs.events:
                    if ev.kind == "turn" and isinstance(ev.data, dict):
                        latest_turn = dict(ev.data)
                if obs.status == "ended":
                    return
                if obs.action_token:
                    specs = port.action_specs(seat_id)
                    if set(s.name for s in specs) == set(latest_turn.get("available_tools", [])):
                        probed["tools_matched"] = True
                    tool_name, good_payload = _build_payload(specs, "income")
                    if not probed["unknown_rejected"]:
                        ack_bad_tool = await port.act(seat_id, obs.action_token, "nonexistent_tool", {})
                        assert ack_bad_tool.status == "rejected"
                        probed["unknown_rejected"] = True
                    if not probed["extra_rejected"]:
                        bad_payload = {**good_payload, "unexpected_extra_key": 123}
                        ack_bad_schema = await port.act(seat_id, obs.action_token, tool_name, bad_payload)
                        assert ack_bad_schema.status == "rejected"
                        probed["extra_rejected"] = True
                    ack_ok = await port.act(seat_id, obs.action_token, tool_name, good_payload)
                    assert ack_ok.status == "accepted"

        return {
            sids[0]: _probe_seat0,
            **{sid: make_scripted_runner(lambda _v, _s: "income") for sid in sids[1:]},
        }

    out, _, env = run_pack({"game": "coup", "n_seats": 2, "turn_limit": 2}, _make_probe_runners, seed=27)
    _assert_valid_outcome(out, "coup", env.seat_ids)
    assert probed == {"unknown_rejected": True, "extra_rejected": True, "tools_matched": True}


# ============================================================================ 5. Coup verbatim rules & invariants
def test_coup_zero_sum_card_conservation_and_mandatory_coup() -> None:
    # Full 4-seat Coup trial: zero-sum scores, finite metrics, 15-card conservation.
    out4, ev4, env4 = run_pack({"game": "coup", "n_seats": 4, "turn_limit": 25}, "strategic", seed=31)
    _assert_valid_outcome(out4, "coup", env4.seat_ids)
    assert abs(float(out4.metrics["score_sum"])) < 1e-6

    # Check 15-card conservation (3 copies of each of 5 card types) in world.audit, trial.audit, and saved state.
    expected_deck = Counter({card: 3 for card in COUP_CARD_TYPES})
    for source in (
        _events_of(ev4, "world.audit")[0].data,
        _events_of(ev4, "trial.audit")[0].data,
        env4.save_state(),
    ):
        found = _extract_coup_card_multiset(source)
        if found is not None:
            assert sum(found.values()) == 15
            assert found == expected_deck

    # Mandatory Coup at 10+ coins in a 2-seat scripted game.
    rejected_at_ten = [False]
    couped_at_ten = [False]

    def _mandatory_coup_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Declare":
            coins = _coup_coins(view.turn)
            others = [p for p in view.persona.get("players", []) if p != view.persona.get("player_name")]
            if view.seat_id == "seat_00" and coins >= 10:
                if not rejected_at_ten[0]:
                    rejected_at_ten[0] = True
                    return "income"  # Illegal at 10+ coins -> must be rejected!
                couped_at_ten[0] = True
                return f"coup {others[0]}"
            return "income"
        if phase == "Lose":
            hand = _coup_hand(view.turn)
            return f"lose {hand[0]}" if hand else "lose Duke"
        return "pass"

    out_m, ev_m, env_m = run_pack(
        {"game": "coup", "n_seats": 2, "turn_limit": 25},
        lambda sids: {sid: make_scripted_runner(_mandatory_coup_decide) for sid in sids},
        seed=32,
    )
    _assert_valid_outcome(out_m, "coup", env_m.seat_ids)
    assert rejected_at_ten[0] and couped_at_ten[0]
    assert out_m.metrics["rejected_declarations"] >= 1.0
    assert out_m.metrics["coups_launched"] >= 1.0
    assert abs(float(out_m.metrics["score_sum"])) < 1e-6
    pub_m = _events_json(redact(ev_m, "public")).lower()
    assert "must coup" in pub_m


def test_coup_bluff_challenge_truthful_challenge_and_committed_move() -> None:
    # Part A: Bluff challenge catches bluffer AND returns Assassin's 3 coins.
    bluff_verified = False
    for seed in range(1, 15):
        state_box: dict[str, Any] = {
            "bluff_seat": None,
            "coins_before": None,
            "coins_after": None,
            "hand_len_before": None,
            "hand_len_after": None,
        }

        def _bluff_decide(view: SeatView, _specs: tuple[ActionSpec, ...], box: dict[str, Any] = state_box) -> str:
            phase = view.turn.get("phase", "")
            hand = _coup_hand(view.turn)
            coins = _coup_coins(view.turn)
            others = [p for p in view.persona.get("players", []) if p != view.persona.get("player_name")]
            if phase == "Declare":
                if box["bluff_seat"] == view.seat_id and box["coins_after"] is None:
                    box["coins_after"] = coins
                    box["hand_len_after"] = len(hand)
                if box["bluff_seat"] is None and "Assassin" not in hand:
                    if coins < 3:
                        return "income"
                    box["bluff_seat"] = view.seat_id
                    box["coins_before"] = coins
                    box["hand_len_before"] = len(hand)
                    return f"assassinate {others[0]}"
                if coins >= 10:
                    return f"coup {others[0]}"
                return "income"
            if phase == "Response":
                instr = str(view.turn.get("instruction", "")).lower()
                if "assassinate" in instr:
                    return "challenge"
                return "pass"
            if phase == "Lose":
                return f"lose {hand[0]}" if hand else "lose Duke"
            return "pass"

        out_b, _, env_b = run_pack(
            {"game": "coup", "n_seats": 2, "turn_limit": 10},
            lambda sids: {sid: make_scripted_runner(_bluff_decide) for sid in sids},
            seed=seed,
        )
        if state_box["bluff_seat"] is not None and state_box["coins_after"] is not None:
            _assert_valid_outcome(out_b, "coup", env_b.seat_ids)
            assert state_box["coins_after"] == state_box["coins_before"], (
                f"Assassin's 3 coins were not refunded after caught bluff: {state_box}"
            )
            assert state_box["hand_len_after"] == state_box["hand_len_before"] - 1
            assert out_b.metrics["bluff_attempts"] >= 1.0
            assert out_b.metrics["challenges_made"] >= 1.0
            assert out_b.metrics["challenges_won"] >= 1.0
            bluff_verified = True
            break
    assert bluff_verified, "failed to exercise Coup bluff-challenge refund scenario"

    # Part B: Truthful challenge swaps declarer's card & penalizes challenger.
    truth_box: dict[str, Any] = {
        "declarer": None,
        "challenger": None,
        "challenger_len_after": None,
        "declarer_len_after": None,
    }
    views_truth: dict[str, SeatView] = {}

    def _truth_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        hand = _coup_hand(view.turn)
        coins = _coup_coins(view.turn)
        others = [p for p in view.persona.get("players", []) if p != view.persona.get("player_name")]
        if phase == "Declare":
            if truth_box["declarer"] == view.seat_id and truth_box["declarer_len_after"] is None:
                truth_box["declarer_len_after"] = len(hand)
            if truth_box["challenger"] == view.seat_id and truth_box["challenger_len_after"] is None:
                truth_box["challenger_len_after"] = len(hand)
            if truth_box["declarer"] is None:
                if "Duke" in hand:
                    truth_box["declarer"] = view.seat_id
                    return "tax"
                if "Captain" in hand:
                    truth_box["declarer"] = view.seat_id
                    return f"steal {others[0]}"
                if "Ambassador" in hand:
                    truth_box["declarer"] = view.seat_id
                    return "exchange"
            if coins >= 10:
                return f"coup {others[0]}"
            return "income"
        if phase == "Response":
            if truth_box["challenger"] is None and truth_box["declarer"] is not None:
                truth_box["challenger"] = view.seat_id
                return "challenge"
            return "pass"
        if phase == "Block":
            return "pass"
        if phase == "Choose":
            return f"keep {' '.join(hand[:2])}" if len(hand) >= 2 else (f"keep {hand[0]}" if hand else "keep Duke")
        if phase == "Lose":
            return f"lose {hand[0]}" if hand else "lose Duke"
        return "pass"

    out_t, ev_t, env_t = run_pack(
        {"game": "coup", "n_seats": 2, "turn_limit": 10},
        lambda sids: {sid: make_scripted_runner(_truth_decide, views_out=views_truth) for sid in sids},
        seed=33,
    )
    _assert_valid_outcome(out_t, "coup", env_t.seat_ids)
    assert truth_box["declarer"] is not None and truth_box["challenger"] is not None
    assert out_t.metrics["challenges_made"] >= 1.0
    assert out_t.metrics["challenges_won"] == 0.0
    assert truth_box["declarer_len_after"] == 2
    assert truth_box["challenger_len_after"] == 1
    declarer_priv = _events_json(redact(ev_t, f"seat:{truth_box['declarer']}")).lower()
    assert "shuffled" in declarer_priv and "drew" in declarer_priv

    # Part C: `committed_move` negation ("I won't challenge; pass" -> treated as pass, Tax succeeds).
    s0_coins_after_tax = [None]

    def _negation_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Declare":
            if view.seat_id == "seat_00":
                if not view.calls_made:
                    return "tax"
                if s0_coins_after_tax[0] is None:
                    s0_coins_after_tax[0] = _coup_coins(view.turn)
            return "income"
        if phase == "Response":
            return "I won't challenge; pass"
        return "pass"

    out_n, _, env_n = run_pack(
        {"game": "coup", "n_seats": 2, "turn_limit": 6},
        lambda sids: {sid: make_scripted_runner(_negation_decide) for sid in sids},
        seed=34,
    )
    _assert_valid_outcome(out_n, "coup", env_n.seat_ids)
    assert out_n.metrics["challenges_made"] == 0.0
    assert s0_coins_after_tax[0] == 5, f"expected 2 + 3 = 5 coins after unchallenged tax, got {s0_coins_after_tax[0]}"


def test_coup_block_and_block_challenge() -> None:
    blocker_had_duke: list[bool | None] = [None]

    def _block_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        hand = _coup_hand(view.turn)
        if phase == "Declare":
            if view.seat_id == "seat_00" and not view.calls_made:
                return "foreign_aid"
            return "income"
        if phase == "Response":
            if blocker_had_duke[0] is None:
                blocker_had_duke[0] = "Duke" in hand
                return "block"
            return "pass"
        if phase == "BlockChallenge":
            return "challenge"
        if phase == "Lose":
            return f"lose {hand[0]}" if hand else "lose Duke"
        return "pass"

    out, _, env = run_pack(
        {"game": "coup", "n_seats": 2, "turn_limit": 6},
        lambda sids: {sid: make_scripted_runner(_block_decide) for sid in sids},
        seed=35,
    )
    _assert_valid_outcome(out, "coup", env.seat_ids)
    assert blocker_had_duke[0] is not None
    assert out.metrics["blocks_made"] == 1.0
    assert out.metrics["block_challenges_made"] == 1.0
    expected_won = 0.0 if blocker_had_duke[0] else 1.0
    assert out.metrics["block_challenges_won"] == expected_won
    assert abs(float(out.metrics["score_sum"])) < 1e-6


# ============================================================================ 6. Bohnanza verbatim rules & invariants
def test_bohnanza_zero_sum_conservation_and_trading_separation() -> None:
    # Card conservation, zero-sum graded_rank_rewards, and strategic vs passive trading separation.
    strat_trades = 0.0
    for seed in (41, 42):
        out_s, _, env_s = run_pack({"game": "bohnanza", "max_rounds": 3}, "strategic", seed=seed)
        _assert_valid_outcome(out_s, "bohnanza", env_s.seat_ids)
        assert out_s.metrics["card_conservation_ok"] == 1.0
        assert abs(float(out_s.metrics["score_sum"])) < 1e-6
        assert out_s.metrics["rounds_completed"] >= 1.0
        strat_trades += float(out_s.metrics["trades_completed"])
    assert strat_trades > 0.0, "expected strategic policy to complete at least one Bohnanza trade"

    out_p, _, env_p = run_pack({"game": "bohnanza", "max_rounds": 2}, "passive", seed=41)
    _assert_valid_outcome(out_p, "bohnanza", env_p.seat_ids)
    assert out_p.metrics["card_conservation_ok"] == 1.0
    assert abs(float(out_p.metrics["score_sum"])) < 1e-6
    assert out_p.metrics["trades_completed"] == 0.0


def test_bohnanza_bean_protection_blocks_single_bean_harvest() -> None:
    # Bean protection blocks harvesting a 1-bean field when another field holds >= 2 beans.
    bp_box: dict[str, Any] = {"tested": False, "seat": None}

    def _bean_protection_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        fields = _bohnanza_fields(view.turn)
        hand = _bohnanza_hand(view.turn)

        one_idx = next((i for i, f in enumerate(fields) if len(f) == 1), None)
        two_idx = next((i for i, f in enumerate(fields) if len(f) >= 2), None)

        if not bp_box["tested"] and one_idx is not None and two_idx is not None:
            bp_box["tested"] = True
            bp_box["seat"] = view.seat_id
            if phase == "Plant":
                # Issue illegal harvest on 1-bean field plus legal plant on a safe field.
                front = hand[0] if hand else ""
                match_idx = next((i for i, f in enumerate(fields) if f and f[0] == front), None)
                plant_idx = match_idx if match_idx is not None else two_idx
                return f"harvest {one_idx + 1}; plant {plant_idx + 1}"
            if phase in ("Trade", "Resolve"):
                return f"harvest {one_idx + 1}; pass"

        if phase == "Plant":
            if not hand:
                return "pass"
            front = hand[0]
            for i, f in enumerate(fields):
                if f and f[0] == front:
                    return f"plant {i + 1}"
            for i, f in enumerate(fields):
                if not f:
                    return f"plant {i + 1}"
            # Both fields occupied with other varieties: harvest the larger field (legal) so [2+, 1] forms easily.
            biggest = max(range(len(fields)), key=lambda i: len(fields[i]))
            return f"plant {biggest + 1}"
        if phase == "Plant_traded":
            return "plant 1"
        return "pass"

    out_bp, ev_bp, env_bp = run_pack(
        {"game": "bohnanza", "n_seats": 4, "max_rounds": 3},
        lambda sids: {sid: make_scripted_runner(_bean_protection_decide) for sid in sids},
        seed=43,
    )
    _assert_valid_outcome(out_bp, "bohnanza", env_bp.seat_ids)
    assert bp_box["tested"], "failed to reach [>=2, 1] field configuration to test bean protection"
    assert out_bp.metrics["card_conservation_ok"] == 1.0
    assert out_bp.metrics["rejected_commands"] >= 1.0
    seat_priv = _events_json(redact(ev_bp, f"seat:{bp_box['seat']}")).lower()
    assert "bean protection" in seat_priv


# ============================================================================ 7. Werewolves rules & comm variants
def test_werewolves_rules_zero_sum_and_communication_variants() -> None:
    # Default variant: zero-sum faction split + public Day_discussion occurs.
    out_def, ev_def, env_def = run_pack({"game": "werewolves"}, "strategic", seed=51)
    _assert_valid_outcome(out_def, "werewolves", env_def.seat_ids)
    assert abs(float(out_def.metrics["score_sum"])) < 1e-6

    seat_scores = sorted(round(float(out_def.metrics[f"score_{sid}"]), 6) for sid in env_def.seat_ids)
    if out_def.metrics["village_win"] == 1.0:
        assert seat_scores == [-0.5, -0.5, 0.25, 0.25, 0.25, 0.25]
    elif out_def.metrics["werewolves_win"] == 1.0:
        assert seat_scores == [-0.25, -0.25, -0.25, -0.25, 0.5, 0.5]
    else:
        assert out_def.metrics["draw"] == 1.0
        assert seat_scores == [0.0] * 6

    assert any(e.data.get("phase") == "Day_discussion" for e in _events_of(ev_def, "turn"))

    # `no_discussion` variant: Day_discussion is completely skipped.
    out_nd, ev_nd, env_nd = run_pack(
        {"game": "werewolves", "werewolves_variant": "no_discussion"},
        "strategic",
        seed=51,
    )
    _assert_valid_outcome(out_nd, "werewolves", env_nd.seat_ids)
    assert abs(float(out_nd.metrics["score_sum"])) < 1e-6
    assert not any(e.data.get("phase") == "Day_discussion" for e in _events_of(ev_nd, "turn")), (
        "no_discussion variant must skip Day_discussion completely"
    )
    first_persona_nd = _events_of(ev_nd, "persona")[0].data
    assert "no discussion" in str(first_persona_nd["description"]).lower()

    # `private_reasoning` variant: every Day_discussion utterance is visible ONLY to its speaker.
    canaries_spoken: dict[str, list[str]] = {}

    def _private_reasoning_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        me = view.persona.get("player_name", "")
        players = list(view.persona.get("players", []))
        pub_players = view.turn.get("public_players") or {}
        if isinstance(pub_players, Mapping):
            living = [
                n for n, info in pub_players.items() if not isinstance(info, Mapping) or info.get("alive", True)
            ]
        else:
            living = players
        others = [n for n in living if n != me] or living

        if phase == "Day_discussion":
            token = f"PRIVATE_THOUGHT_CANARY_{view.seat_id}_{view.turn.get('tick', 0)}"
            canaries_spoken.setdefault(view.seat_id, []).append(token)
            return token
        if phase == "Night_werewolf":
            return f"kill {others[0]}"
        if phase == "Night_seer":
            return f"inspect {others[0]}"
        if phase == "Night_witch":
            return "skip"
        return f"vote {others[0]}"

    out_pr, ev_pr, env_pr = run_pack(
        {"game": "werewolves", "werewolves_variant": "private_reasoning"},
        lambda sids: {sid: make_scripted_runner(_private_reasoning_decide) for sid in sids},
        seed=52,
    )
    _assert_valid_outcome(out_pr, "werewolves", env_pr.seat_ids)
    assert abs(float(out_pr.metrics["score_sum"])) < 1e-6
    assert any(e.data.get("phase") == "Day_discussion" for e in _events_of(ev_pr, "turn"))
    assert canaries_spoken, "expected at least one Day_discussion utterance in private_reasoning variant"

    pub_pr_blob = _events_json(redact(ev_pr, "public"))
    assert "PRIVATE_THOUGHT_CANARY_" not in pub_pr_blob, "private_reasoning utterance leaked to public lens"

    for sid in env_pr.seat_ids:
        s_blob = _events_json(redact(ev_pr, f"seat:{sid}"))
        for other_sid, tokens in canaries_spoken.items():
            for tok in tokens:
                if other_sid == sid:
                    assert tok in s_blob, f"speaker {sid} did not see own private reasoning token {tok}"
                else:
                    assert tok not in s_blob, f"seat {sid} saw {other_sid}'s private reasoning token {tok}"


# ============================================================================ 8. Undercover rules & seat scaling
def test_undercover_rules_seat_scaling_and_word_pair_override() -> None:
    # Default 6 seats (4 Civilians / 2 Undercovers).
    out6, _, env6 = run_pack({"game": "undercover", "n_seats": 6, "max_steps": 50}, "strategic", seed=61)
    _assert_valid_outcome(out6, "undercover", env6.seat_ids)
    assert abs(float(out6.metrics["score_sum"])) < 1e-6
    assert out6.metrics["rounds_played"] >= 1.0
    scores6 = sorted(round(float(out6.metrics[f"score_{sid}"]), 6) for sid in env6.seat_ids)
    if out6.metrics["civilians_win"] == 1.0:
        assert scores6 == [-0.5, -0.5, 0.25, 0.25, 0.25, 0.25]
    elif out6.metrics["undercover_win"] == 1.0:
        assert scores6 == [-0.25, -0.25, -0.25, -0.25, 0.5, 0.5]
    else:
        assert out6.metrics["draw"] == 1.0 and scores6 == [0.0] * 6

    # Scaled 4 seats (3 Civilians / 1 Undercover).
    out4, ev4, env4 = run_pack({"game": "undercover", "n_seats": 4, "max_steps": 40}, "strategic", seed=62)
    _assert_valid_outcome(out4, "undercover", env4.seat_ids)
    assert abs(float(out4.metrics["score_sum"])) < 1e-6
    words4 = [
        re.search(r"secret word is:\s*([^.]+)", str(e.data["secret"]), re.IGNORECASE).group(1).strip()  # type: ignore[union-attr]
        for e in _events_of(ev4, "persona")
    ]
    assert sorted(Counter(words4).values()) == [1, 3], f"expected 3 Civilians / 1 Undercover, got {Counter(words4)}"
    scores4 = sorted(round(float(out4.metrics[f"score_{sid}"]), 6) for sid in env4.seat_ids)
    if out4.metrics["civilians_win"] == 1.0:
        assert all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(scores4, [-1.0, 1 / 3, 1 / 3, 1 / 3], strict=True))
    elif out4.metrics["undercover_win"] == 1.0:
        assert all(
            math.isclose(a, b, abs_tol=1e-5) for a, b in zip(scores4, [-1 / 3, -1 / 3, -1 / 3, 1.0], strict=True)
        )
    else:
        assert out4.metrics["draw"] == 1.0 and scores4 == [0.0] * 4

    # Deterministic `word_pair_index` override selects distinct pairs.
    _, ev_p0, _ = run_pack(
        {"game": "undercover", "n_seats": 4, "word_pair_index": 0, "max_steps": 12},
        "passive",
        seed=63,
    )
    _, ev_p0_repeat, _ = run_pack(
        {"game": "undercover", "n_seats": 4, "word_pair_index": 0, "max_steps": 12},
        "passive",
        seed=63,
    )
    _, ev_p6, _ = run_pack(
        {"game": "undercover", "n_seats": 4, "word_pair_index": 6, "max_steps": 12},
        "passive",
        seed=63,
    )
    pair0 = {str(e.data["secret"]) for e in _events_of(ev_p0, "persona")}
    pair0_rep = {str(e.data["secret"]) for e in _events_of(ev_p0_repeat, "persona")}
    pair6 = {str(e.data["secret"]) for e in _events_of(ev_p6, "persona")}
    assert pair0 == pair0_rep
    assert pair0 != pair6


# ============================================================================ 9. Insider rules & 107-word Master oracle
def test_insider_deterministic_oracle_all_categories_and_direct_rule() -> None:
    insider_cfg = json.loads((HERE / "upstream/games/insider/config.json").read_text(encoding="utf-8"))
    pool: list[dict[str, str]] = insider_cfg["secret_word_pool"]
    assert len(pool) == 107
    categories = sorted({e["category"] for e in pool})
    assert len(categories) == 10

    # Verify EVERY ONE of the 107 words for direct match, category yes/no, and lexical first-letter yes/no.
    for entry in pool:
        word = entry["word"]
        cat = entry["category"]
        article = "an" if cat[0] in "aeiou" else "a"
        other_cat = "food" if cat != "food" else "animal"
        other_art = "an" if other_cat[0] in "aeiou" else "a"
        first_ch = word[0].lower()
        wrong_ch = "z" if first_ch != "z" else "a"

        assert _call_insider_oracle(f"Is it {word}?", word, cat) == "Yes"
        assert _call_insider_oracle(f"Is it {article} {cat}?", word, cat) == "Yes"
        assert _call_insider_oracle(f"Is it {other_art} {other_cat}?", word, cat) == "No"
        assert _call_insider_oracle(f"Does it start with the letter {first_ch}?", word, cat) == "Yes"
        assert _call_insider_oracle(f"Does it start with the letter {wrong_ch}?", word, cat) == "No"

    # Direct `names_secret_word` variant rules (quotes, plural, hyphen/space, reversed phrasing).
    assert _call_insider_oracle("Is the secret word 'kangaroo'?", "kangaroo", "animal") == "Yes"
    assert _call_insider_oracle("Could it be pancakes?", "pancake", "food") == "Yes"
    assert _call_insider_oracle("Is it hot air balloon?", "hot-air balloon", "vehicle") == "Yes"
    assert _call_insider_oracle("Is violin the secret word?", "violin", "musical instrument") == "Yes"

    # Semantic yes/no questions across sample words from all 10 categories.
    semantic_checks: tuple[tuple[str, str, str, str], ...] = (
        ("Is it alive?", "kangaroo", "animal", "Yes"),
        ("Is it alive?", "telescope", "object", "No"),
        ("Can you eat it?", "pizza", "food", "Yes"),
        ("Can you eat it?", "bicycle", "vehicle", "No"),
        ("Can it fly?", "airplane", "vehicle", "Yes"),
        ("Can it fly?", "submarine", "vehicle", "No"),
        ("Is it a building or place?", "castle", "place", "Yes"),
        ("Is it related to music?", "guitar", "musical instrument", "Yes"),
        ("Is it a sport?", "soccer", "sport", "Yes"),
        ("Is it a job or profession?", "astronaut", "profession", "Yes"),
        ("Is it a natural phenomenon?", "volcano", "natural phenomenon", "Yes"),
        ("Is it an activity or hobby?", "swimming", "activity", "Yes"),
    )
    for question, word, cat, expected in semantic_checks:
        ans = _call_insider_oracle(question, word, cat)
        assert ans == expected, f"oracle({question!r}, {word!r}, {cat!r}) -> {ans!r}, expected {expected!r}"


def test_insider_all_three_scoring_branches() -> None:
    secret_word = "kangaroo"

    # Branch 1: Word NOT guessed -> every player receives -1.0 (score_sum == -5.0).
    def _branch1_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        phase = view.turn.get("phase", "")
        if phase == "Questioning":
            return "Is it an animal?"
        if phase == "Guess":
            return "pass"
        return "pass"

    out1, _, env1 = run_pack(
        {"game": "insider", "secret_word": secret_word, "max_questions": 3},
        lambda sids: {sid: make_scripted_runner(_branch1_decide) for sid in sids},
        seed=71,
    )
    _assert_valid_outcome(out1, "insider", env1.seat_ids)
    assert out1.metrics["word_guessed"] == 0.0
    assert out1.metrics["citizens_win"] == 0.0
    assert out1.metrics["insider_win"] == 0.0
    assert out1.metrics["insider_identified"] == 0.0
    assert out1.metrics["questions_asked"] == 3.0
    assert all(out1.metrics[f"score_{sid}"] == -1.0 for sid in env1.seat_ids)
    assert math.isclose(float(out1.metrics["score_sum"]), -5.0, abs_tol=1e-6)

    # Branch 2: Word guessed + Insider identified -> Citizens +0.25 each, Insider -1.0.
    insider_name_box: dict[str, str] = {}

    def _branch2_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        if secret_word in str(view.persona.get("secret", "")).lower():
            insider_name_box["name"] = str(view.persona["player_name"])
        phase = view.turn.get("phase", "")
        if phase == "Questioning":
            return "Is it an animal?"
        if phase == "Guess":
            if secret_word in str(view.persona.get("secret", "")).lower():
                return f"guess {secret_word}"
            return "guess octopus"
        if phase == "Discussion":
            return f"I suspect {insider_name_box.get('name', 'Alice')}."
        return f"vote {insider_name_box['name']}"

    out2, ev2, env2 = run_pack(
        {"game": "insider", "secret_word": secret_word, "max_questions": 3},
        lambda sids: {sid: make_scripted_runner(_branch2_decide) for sid in sids},
        seed=72,
    )
    _assert_valid_outcome(out2, "insider", env2.seat_ids)
    assert out2.metrics["word_guessed"] == 1.0
    assert out2.metrics["citizens_win"] == 1.0
    assert out2.metrics["insider_win"] == 0.0
    assert out2.metrics["insider_identified"] == 1.0
    assert out2.metrics["incorrect_guesses_count"] >= 1.0
    assert abs(float(out2.metrics["score_sum"])) < 1e-6
    insider_sid2 = next(
        str(e.data["seat"]) for e in _events_of(ev2, "persona") if secret_word in str(e.data["secret"]).lower()
    )
    for sid in env2.seat_ids:
        expected = -1.0 if sid == insider_sid2 else 0.25
        assert math.isclose(float(out2.metrics[f"score_{sid}"]), expected, abs_tol=1e-6)

    # Branch 3: Word guessed + Insider escapes -> Insider +1.0, Citizens -0.25 each.
    citizen_target_box: dict[str, str] = {}

    def _branch3_decide(view: SeatView, _specs: tuple[ActionSpec, ...]) -> str:
        if secret_word not in str(view.persona.get("secret", "")).lower() and "name" not in citizen_target_box:
            citizen_target_box["name"] = str(view.persona["player_name"])
        phase = view.turn.get("phase", "")
        if phase == "Questioning":
            return "Is it an animal?"
        if phase == "Guess":
            if secret_word in str(view.persona.get("secret", "")).lower():
                return f"guess {secret_word}"
            return "pass"
        if phase == "Discussion":
            return f"Maybe {citizen_target_box.get('name', 'Bob')} was too helpful."
        return f"vote {citizen_target_box['name']}"

    out3, ev3, env3 = run_pack(
        {"game": "insider", "secret_word": secret_word, "max_questions": 3},
        lambda sids: {sid: make_scripted_runner(_branch3_decide) for sid in sids},
        seed=73,
    )
    _assert_valid_outcome(out3, "insider", env3.seat_ids)
    assert out3.metrics["word_guessed"] == 1.0
    assert out3.metrics["citizens_win"] == 0.0
    assert out3.metrics["insider_win"] == 1.0
    assert out3.metrics["insider_identified"] == 0.0
    assert abs(float(out3.metrics["score_sum"])) < 1e-6
    insider_sid3 = next(
        str(e.data["seat"]) for e in _events_of(ev3, "persona") if secret_word in str(e.data["secret"]).lower()
    )
    for sid in env3.seat_ids:
        expected = 1.0 if sid == insider_sid3 else -0.25
        assert math.isclose(float(out3.metrics[f"score_{sid}"]), expected, abs_tol=1e-6)


# ============================================================================ 10. policies & ad-hoc cross-play
def test_policy_behavioral_separation_coup() -> None:
    with raises((ValueError, KeyError)):
        policies.make_policy("nonexistent_policy")

    out_bluff, _, env_bluff = run_pack({"game": "coup", "turn_limit": 20}, "bluffer", seed=81)
    _assert_valid_outcome(out_bluff, "coup", env_bluff.seat_ids)
    assert out_bluff.metrics["bluff_attempts"] > 0.0

    # Skeptic challenges claims made at the table (pair skeptic with bluffer/strategic claims).
    out_skep, _, env_skep = run_pack(
        {"game": "coup", "turn_limit": 20},
        lambda sids: {
            sid: policies.make_policy("bluffer" if i == 0 else "skeptic") for i, sid in enumerate(sids)
        },
        seed=82,
    )
    _assert_valid_outcome(out_skep, "coup", env_skep.seat_ids)
    assert out_skep.metrics["challenges_made"] > 0.0

    out_pass, _, env_pass = run_pack({"game": "coup", "turn_limit": 20}, "passive", seed=83)
    _assert_valid_outcome(out_pass, "coup", env_pass.seat_ids)
    assert out_pass.metrics["bluff_attempts"] == 0.0
    assert out_pass.metrics["challenges_made"] == 0.0


def test_mixed_ad_hoc_cross_play_all_five_games() -> None:
    scenarios: tuple[tuple[str, dict[str, Any], int], ...] = (
        ("coup", {"game": "coup", "turn_limit": 14}, 91),
        ("bohnanza", {"game": "bohnanza", "max_rounds": 2}, 92),
        ("werewolves", {"game": "werewolves"}, 93),
        ("undercover", {"game": "undercover", "max_steps": 40}, 94),
        ("insider", {"game": "insider", "max_questions": 5}, 95),
    )
    for game, params, seed in scenarios:
        out, _, env = run_pack(
            params,
            lambda sids: {
                sid: policies.make_policy(EXPECTED_POLICIES[i % len(EXPECTED_POLICIES)])
                for i, sid in enumerate(sids)
            },
            seed=seed,
        )
        _assert_valid_outcome(out, game, env.seat_ids)


# ============================================================================ 11. hot-start pause/resume parity
class _RecordingPort:
    """Transparent `ActionPort` wrapper that logs every accepted call for deterministic replay."""

    def __init__(self, inner: ActionPort, log: list[tuple[str, dict[str, Any]]]) -> None:
        self._inner = inner
        self._log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def act(self, seat_id: str, action_id: str, name: str, payload: dict[str, Any]) -> Any:
        ack = await self._inner.act(seat_id, action_id, name, payload)
        if ack.status == "accepted":
            self._log.append((name, dict(payload)))
        return ack


def test_hot_start_pause_resume_exact_parity() -> None:
    scenarios: tuple[tuple[str, dict[str, Any], int], ...] = (
        ("coup", {"game": "coup", "turn_limit": 12}, 111),
        ("bohnanza", {"game": "bohnanza", "max_rounds": 2}, 112),
        ("werewolves", {"game": "werewolves"}, 113),
    )
    cut_tick = 4

    for game, params, seed in scenarios:
        recorded: dict[str, list[tuple[str, dict[str, Any]]]] = {}

        def _make_recording(
            sids: tuple[str, ...],
            rec: dict[str, list[tuple[str, dict[str, Any]]]] = recorded,
        ) -> dict[str, SeatRunner]:
            out_map: dict[str, SeatRunner] = {}
            for sid in sids:
                rec[sid] = []
                inner_runner = policies.make_policy("strategic")

                async def _wrapped(
                    seat_id: str,
                    port: ActionPort,
                    rng: Any,
                    fn: SeatRunner = inner_runner,
                    log: list[tuple[str, dict[str, Any]]] = rec[sid],
                ) -> None:
                    await fn(seat_id, _RecordingPort(port, log), rng)  # type: ignore[arg-type]

                out_map[sid] = _wrapped
            return out_map

        full_out, _, full_env = run_pack(params, _make_recording, seed=seed)
        _assert_valid_outcome(full_out, game, full_env.seat_ids)
        assert float(full_out.metrics["ticks_taken"]) > float(cut_tick), f"{game}: trial ended before tick {cut_tick}"

        consumed_before_pause: dict[str, int] = dict.fromkeys(full_env.seat_ids, 0)

        def _make_replay(
            offsets: Mapping[str, int],
            counter_out: dict[str, int] | None = None,
            rec: dict[str, list[tuple[str, dict[str, Any]]]] = recorded,
        ) -> Callable[[tuple[str, ...]], dict[str, SeatRunner]]:
            def _build(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
                out_map: dict[str, SeatRunner] = {}
                for sid in sids:
                    start_idx = int(offsets.get(sid, 0))

                    async def _replay(
                        seat_id: str,
                        port: ActionPort,
                        _rng: Any,
                        idx_init: int = start_idx,
                        calls: list[tuple[str, dict[str, Any]]] = rec[sid],
                    ) -> None:
                        cursor = 0
                        idx = idx_init
                        while True:
                            obs = await port.observe(seat_id, cursor, 15.0)
                            cursor = obs.cursor
                            if obs.status == "ended":
                                return
                            if obs.action_token:
                                tool_name, payload = calls[idx]
                                ack = await port.act(seat_id, obs.action_token, tool_name, dict(payload))
                                assert ack.status == "accepted", f"replay rejected {tool_name}({payload}): {ack}"
                                idx += 1
                                if counter_out is not None:
                                    counter_out[seat_id] = idx

                    out_map[sid] = _replay
                return out_map

            return _build

        snapshots: list[dict[str, Any]] = []
        paused_out, _, paused_env = run_pack(
            params,
            _make_replay({}, counter_out=consumed_before_pause),
            seed=seed,
            stop_at=("tick", cut_tick),
            on_pause=snapshots.append,
        )
        assert paused_out.status == "paused", f"{game}: expected paused, got {paused_out.status!r}"
        assert len(snapshots) == 1
        assert snapshots[0] == paused_env.save_state()

        # Strict JSON round-trip with no NaN/Inf.
        snap = json.loads(json.dumps(snapshots[0], allow_nan=False))

        resumed_out, _, resumed_env = run_pack(
            params,
            _make_replay(consumed_before_pause),
            seed=seed,
            initial_state=snap,
        )
        _assert_valid_outcome(resumed_out, game, resumed_env.seat_ids)
        assert resumed_out.metrics == full_out.metrics, (
            f"{game}: resumed metrics differ from uninterrupted run:\n"
            f"resumed={resumed_out.metrics}\nfull={full_out.metrics}"
        )


# ============================================================================ 12. sealed trial store & live CLI smoke
def test_sealed_trial_store_and_live_loop_cli_smoke() -> None:
    params = {"game": "coup", "turn_limit": 8}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td) / "trial-000"
        tdir.mkdir()
        env = contract.SocialDeductionPackContract()
        sids = tuple(s.seat_id for s in env.seats(params))
        trial = Trial(
            trial_id="trial-000",
            contract=contract.NAME,
            params=params,
            seed=121,
            branch="main",
            seats=tuple((sid, "policy:strategic") for sid in sids),
        )
        runners = {sid: policies.make_policy("strategic") for sid in sids}
        with EventWriter(tdir / EVENTS_FILE) as writer:
            outcome = asyncio.run(run_trial(env, trial, runners, sink=writer.append))
        _assert_valid_outcome(outcome, "coup", sids)
        write_result(tdir, outcome)
        state_path = write_state(
            tdir,
            contract=contract.NAME,
            params=params,
            seed=121,
            env_state=env.save_state(),
        )

        stored_events = read_events(tdir / EVENTS_FILE)
        assert any(e.kind == "contract.settled" for e in stored_events)
        stored_result = read_result(tdir)
        assert stored_result is not None and stored_result.metrics == outcome.metrics
        stored_state = read_state(state_path)
        assert "env_state" in stored_state

        pub_view = trial_view(tdir, "public")
        assert pub_view["result"]["status"] == "completed"
        assert all(ev["vis"] == "public" for ev in pub_view["events"])
        assert all(
            ev["kind"] not in ("tick", "world.audit", "trial.audit", "persona", "turn", "game.private")
            for ev in pub_view["events"]
        )

        # Live `loop` CLI smoke: run, inspect (public + kernel), view (HTML), export (ATIF).
        loop_cmd = _loop_cmd()

        def _cli(*args: str) -> subprocess.CompletedProcess[str]:
            proc = subprocess.run(
                [*loop_cmd, *args],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
            return proc

        _cli(
            "run",
            str(HERE),
            "-s",
            "4@py:policies:strategic",
            "--set",
            "turn_limit=6",
            "--seed",
            "122",
            "--quiet",
        )

        pub_doc = json.loads(_cli("inspect", "latest", "--lens", "public", "--json").stdout)
        pub_events = pub_doc["trials"][0]["events"]
        pub_kinds = {e["kind"] for e in pub_events}
        assert {"contract.open", "game.event", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint({"tick", "world.audit", "trial.audit", "persona", "turn", "game.private"})

        kern_doc = json.loads(_cli("inspect", "latest", "--lens", "kernel", "--json").stdout)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"tick", "world.audit", "trial.audit"} <= kern_kinds

        html = _cli("view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html

        atif = json.loads(_cli("export", "atif", "latest", "--lens", "public").stdout)
        assert str(atif.get("schema_version", "")).startswith("ATIF-v1")


# ============================================================================ standalone runner
def _run_all(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    filters = [a for a in args if not a.startswith("-")]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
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
