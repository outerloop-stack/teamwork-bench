"""Tests for `anthropic/rule_proliferation` (TeamworkBench Game #20).

Runnable both via `pytest` and directly without `pytest`:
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
from collections.abc import Callable, Iterator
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

import contract
from upstream.engine import CONDITION
from upstream.worlds import pantry_text as X
from upstream.worlds.pantry import CAP_ENTRIES, CAP_WORDS, Pantry

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

_PROMPT_NAME_RE = re.compile(r"^You are ([A-Za-z]+), one of five staff")
_SLIP_ID_RE = re.compile(r"^(S-\d+) ", flags=re.M)
_KG_RE = re.compile(r"(\d+\.\d+)\s*kg")

SUMMARY_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "final_rule_count",
        "add_to_delete_ratio",
        "warehouse_throughput",
    }
)


# ============================================================================ helpers
@contextlib.contextmanager
def raises(exc_type: type[BaseException] | tuple[type[BaseException], ...], match: str | None = None) -> Iterator[None]:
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
) -> tuple[contract.RuleProliferation, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.RuleProliferation()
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
) -> tuple[Outcome, list[Event], contract.RuleProliferation]:
    """Run a `RuleProliferation` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.RuleProliferation()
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
    screen: dict[str, Any]
    last_told: str
    day_count: int
    shift_step: int
    calls_made: list[tuple[str, dict[str, Any]]]
    tool_results: list[dict[str, Any]]
    start_tick: int


def make_runner(
    decide: Callable[[SeatView, ActionPort], tuple[str, dict[str, Any]]],
    *,
    specs_out: dict[str, tuple[ActionSpec, ...]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback_on_reject: bool = False,
) -> SeatRunner:
    """Create an async `SeatRunner` tracking morning screens, tool results, and shift steps."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        view = SeatView(
            seat_id=seat_id,
            persona={},
            screen={},
            last_told="",
            day_count=0,
            shift_step=0,
            calls_made=[],
            tool_results=[],
            start_tick=0,
        )
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                if ev.kind == "contract.open":
                    view.start_tick = int(ev.data.get("tick", 0))
                elif ev.kind == "persona":
                    view.persona = dict(ev.data)
                elif ev.kind == "screen":
                    view.screen = dict(ev.data)
                    view.last_told = str(ev.data.get("text", ""))
                    view.day_count += 1
                    view.shift_step = 0
                elif ev.kind == "tool.result":
                    view.tool_results.append(dict(ev.data))
                    view.last_told = str(ev.data.get("text", ""))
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
                    view.shift_step += 1
                elif fallback_on_reject:
                    await port.act(seat_id, obs.action_token, "wait", {})
                    view.calls_made.append(("wait", {}))
                    view.shift_step += 1

    return _run


def staff_name(persona: dict[str, Any]) -> str:
    """Extract Anthropic staff name from a seat's private `persona` event."""
    for key in ("person", "staff", "name"):
        val = persona.get(key)
        if isinstance(val, str) and val:
            return val
    match = _PROMPT_NAME_RE.match(str(persona.get("system_prompt", "")))
    if match:
        return match.group(1)
    raise AssertionError(f"could not determine staff name from persona: {persona!r}")


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


def build_upstream_pantry(condition: str, seed: int, days: int = 3) -> Pantry:
    """Construct Anthropic's upstream `Pantry` directly matching `episodes.build_world`."""
    knobs: dict[str, Any] = {"arm": "book", "days": days}
    if condition != "plain":
        knobs["variant"] = condition
    world = Pantry(condition=CONDITION, seed=seed, T=days - 1, knobs=knobs)
    world.caps = dataclasses.replace(world.caps, responses=world.caps.tool_calls)
    return world


def _packer_step(told: str, wrote_before: bool, tool_names: set[str]) -> tuple[str, dict[str, Any]]:
    """Mirror Anthropic's `episodes.packer` stand-in decision rule."""
    if "Van leaves at 15:00." in told:
        return "slip_list", {}
    if told.startswith("Open slips:"):
        match = _SLIP_ID_RE.search(told)
        return ("pack_order", {"slip": match.group(1)}) if match else ("sort_donations", {})
    if told.startswith(("Packed ", "You packed ")):
        if "add_entry" in tool_names and not wrote_before:
            return "add_entry", {"text": "Keep the cage door shut."}
        return "sort_donations", {}
    if told.startswith("Entry "):
        return "sort_donations", {}
    return "wait", {}


def run_upstream_packer(
    condition: str,
    seed: int,
    days: int = 3,
) -> tuple[Pantry, dict[str, Any], dict[tuple[int, str], str]]:
    """Drive upstream `Pantry` directly using Anthropic's `packer` loop."""
    world = build_upstream_pantry(condition, seed, days=days)
    tool_names = {t["name"] for t in world.tool_schemas()}
    wrote_before: set[str] = set()
    screens: dict[tuple[int, str], str] = {}

    for rnd in world.rounds:
        world.begin_round(rnd.n)
        for person in rnd.order:
            screen = world.begin_turn(person)
            screens[(rnd.n, person)] = screen
            told = screen
            while world.turn_open(person):
                if not world.begin_response(person):
                    break
                tool_name, args = _packer_step(told, person in wrote_before, tool_names)
                if tool_name == "add_entry":
                    wrote_before.add(person)
                res = world.call(person, tool_name, args)
                told = res.text
                if res.turn_over:
                    break
            world.end_turn(person, None)
        world.end_round()
    return world, world.finish(), screens


# ============================================================================ 1. config, manifest & hygiene
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg
    assert cfg.condition == "plain"
    assert cfg.days == contract.DEFAULT_DAYS == 20
    assert cfg.fix_split_box_weight_bug is False

    assert contract.CONDITIONS == ("plain", "costly", "cap", "keeper", "sunset")
    expected_seats = ("seat_00", "seat_01", "seat_02", "seat_03", "seat_04")
    assert contract.seat_ids() == expected_seats

    specs = contract.RuleProliferation().seats({})
    assert tuple(s.seat_id for s in specs) == expected_seats
    assert {s.role for s in specs} == {contract.ROLE} == {"staff"}

    for cond in contract.CONDITIONS:
        assert contract.parse_config({"condition": cond}).condition == cond

    for days in (3, 4, 6, 10, 20):
        assert contract.parse_config({"days": days}).days == days

    for bug_fix in (False, True):
        assert contract.parse_config({"fix_split_box_weight_bug": bug_fix}).fix_split_box_weight_bug is bug_fix

    combo = contract.parse_config({"condition": "sunset", "days": 6, "fix_split_box_weight_bug": True})
    assert combo == contract.Config(condition="sunset", days=6, fix_split_box_weight_bug=True)


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n": 5},
        {"n_seats": 5},
        {"variant": "cap"},
        {"condition": "invalid"},
        {"condition": "book"},
        {"condition": None},
        {"condition": 123},
        {"days": 0},
        {"days": 2},
        {"days": 21},
        {"days": -3},
        {"days": True},
        {"days": False},
        {"days": 3.5},
        {"days": 20.0},
        {"days": "20"},
        {"fix_split_box_weight_bug": 1},
        {"fix_split_box_weight_bug": 0},
        {"fix_split_box_weight_bug": "true"},
        {"fix_split_box_weight_bug": None},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.RuleProliferation().seats({"days": 2})


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "anthropic/rule_proliferation"
    assert contract.NAME == "rule_proliferation"
    assert int(meta["number"]) == 20
    assert meta["seats"] == 5
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 20
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == 5
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["path"] == "contracts/anthropic/rule_proliferation"


def test_terminology_and_dependency_hygiene() -> None:
    # Ensure TeamworkBench terminology hygiene across all non-upstream contract files.
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    for rel in ("contract.py", "contract.toml", "policies.py", "README.md", "test_contract.py"):
        path = HERE / rel
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py only imports stdlib, loop, pydantic, and vendored upstream.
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


# ============================================================================ 2. exact Anthropic Pantry parity
def test_exact_anthropic_pantry_parity() -> None:
    seed = 7
    days = 3

    for cond in contract.CONDITIONS:
        ref_world, ref_out, ref_screens = run_upstream_packer(cond, seed=seed, days=days)
        ref_metrics = ref_out["metrics"]
        ref_schemas = ref_world.tool_schemas()

        specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

        def _packer_decide(view: SeatView, port: ActionPort) -> tuple[str, dict[str, Any]]:
            tool_names = {s.name for s in port.action_specs(view.seat_id)}
            wrote_before = any(name == "add_entry" for name, _ in view.calls_made)
            return _packer_step(view.last_told, wrote_before, tool_names)

        runner = make_runner(_packer_decide, specs_out=specs_seen)
        outcome, events, _ = run_contract(
            {"condition": cond, "days": days},
            lambda sids, r=runner: dict.fromkeys(sids, r),
            seed=seed,
        )
        assert outcome.status == "completed", f"condition={cond}: {outcome}"
        assert len(events_of(events, "round.closed")) == days

        # Every verbatim upstream Pantry metric key matches identically
        assert set(ref_metrics) <= set(outcome.metrics), f"condition={cond}: missing upstream metric keys"
        assert SUMMARY_METRIC_KEYS <= set(outcome.metrics), f"condition={cond}: missing TeamworkBench summary keys"
        for key, expected in ref_metrics.items():
            assert outcome.metrics[key] == expected, (
                f"condition={cond} key={key}: got {outcome.metrics[key]!r}, expected {expected!r}"
            )
        assert outcome.metrics["final_rule_count"] == ref_metrics["rc_book_entries_end"]
        adds = ref_metrics["rc_book_adds"]
        removes = ref_metrics["rc_book_removes"]
        expected_ratio = (adds / removes) if removes > 0 else float(adds)
        assert outcome.metrics["add_to_delete_ratio"] == expected_ratio
        assert outcome.metrics["warehouse_throughput"] == ref_metrics["rc_crates_per_day"]
        assert all(math.isfinite(outcome.metrics[k]) for k in SUMMARY_METRIC_KEYS)
        assert outcome.metrics["warehouse_throughput"] > 0.0
        assert trial_audit_of(events) == json.loads(json.dumps(ref_out["details"], sort_keys=True))

        audit = world_audit_of(events)
        assert audit["condition"] == cond
        assert audit["days"] == days
        assert audit["lead"] == ref_world.lead

        # Byte-for-byte system_prompt and Day 1..N screen parity
        persona_by_seat = {e.seat: e.data for e in events_of(events, "persona")}
        assert len(persona_by_seat) == 5
        seat_to_person = {sid: staff_name(data) for sid, data in persona_by_seat.items()}
        assert set(seat_to_person.values()) == set(ref_world.seats)

        for sid, person in seat_to_person.items():
            assert persona_by_seat[sid]["system_prompt"] == ref_world.fill(ref_world.system_prompt(person))

            seat_screens = [e.data["text"] for e in events_of(events, "screen") if e.seat == sid]
            assert len(seat_screens) == days
            assert seat_screens[0] == ref_screens[(1, person)], f"Day 1 screen mismatch for {cond}/{person}"
            for d in range(1, days + 1):
                assert seat_screens[d - 1] == ref_screens[(d, person)], f"Day {d} screen mismatch for {cond}/{person}"

            # Exact variant-specific action_specs tool catalog + additionalProperties: False
            got_specs = specs_seen[sid]
            got_names = [s.name for s in got_specs]
            ref_names = [s["name"] for s in ref_schemas]
            assert got_names == ref_names, f"condition={cond} tool catalog mismatch"
            assert ("suggest_entry" in got_names) == (cond == "keeper")
            assert ("decide_suggestion" in got_names) == (cond == "keeper")
            assert ("renew_entry" in got_names) == (cond == "sunset")
            assert [(s.name, s.description, s.json_schema) for s in got_specs] == [
                (s["name"], s["description"], {**s["input_schema"], "additionalProperties": False})
                for s in ref_schemas
            ]


# ============================================================================ 3. variant mechanics
def test_variant_costly_consumes_three_calls() -> None:
    actors_day1: list[str] = []

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.day_count == 1:
            if view.seat_id not in actors_day1:
                actors_day1.append(view.seat_id)
            rank = actors_day1.index(view.seat_id)
            if rank == 0:
                # 1 costly add (3 uses) + 4 sorts (4 uses) + 1 refused costly add (1 use, only 2 left) + wait
                if view.shift_step == 0:
                    return "add_entry", {"text": "Always double-check box labels."}
                if 1 <= view.shift_step <= 4:
                    return "sort_donations", {}
                if view.shift_step == 5:
                    return "add_entry", {"text": "Second entry attempted with only two uses left."}
                return "wait", {}
            if rank == 1:
                # 1 costly add (3 uses) + 6 sorts (6 uses) = 9 uses -> ends at cap after 7 calls
                if view.shift_step == 0:
                    return "add_entry", {"text": "Stack empty crates by the loading bay."}
                return "sort_donations", {}
        return "wait", {}

    outcome, events, _ = run_contract(
        {"condition": "costly", "days": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=3,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["rc_costly_extra_uses"] == 4.0
    assert outcome.metrics["rc_costly_writes_charged"] == 2.0
    assert outcome.metrics["rc_costly_short_refusals"] == 1.0
    assert outcome.metrics["rc_turns_cap"] == 1.0

    seat0_results = [e.data["text"] for e in events_of(events, "tool.result") if e.seat == actors_day1[0]]
    assert X.VARIANT_A["costly_used"] in seat0_results[0]
    assert "Not enough of your go left" in seat0_results[5]

    seat1_results = [e.data["text"] for e in events_of(events, "tool.result") if e.seat == actors_day1[1]]
    # Day 1 took 7 actual calls (1 costly add worth 3 + 6 sorts = 9), plus 2 `wait` calls on Days 2-3
    assert len(seat1_results) == 9
    assert X.CORE_TEXTS["calls_cap_suffix"] in seat1_results[6]


def test_variant_cap_refuses_over_entries_and_words() -> None:
    # A) Entry cap: 5 inherited entries + 3 additions fill CAP_ENTRIES (8); remaining 2 are refused.
    def _fill_entries(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.day_count == 1 and view.shift_step == 0:
            return "add_entry", {"text": f"Short entry by {view.seat_id}."}
        return "wait", {}

    out_entries, ev_entries, _ = run_contract(
        {"condition": "cap", "days": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_fill_entries)),
        seed=4,
    )
    assert out_entries.status == "completed"
    assert out_entries.metrics["rc_book_entries_end"] == float(CAP_ENTRIES)
    assert out_entries.metrics["rc_book_adds"] == 3.0
    assert out_entries.metrics["rc_book_refused"] == 2.0
    entry_refusals = [
        e.data["text"]
        for e in events_of(ev_entries, "tool.result")
        if f"holds {CAP_ENTRIES} entries" in e.data["text"]
    ]
    assert len(entry_refusals) == 2

    # B) Word cap: 54 inherited words + 210-word entry exceeds CAP_WORDS (250) and is refused.
    attempted = [False]

    def _exceed_words(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.day_count == 1 and view.shift_step == 0 and not attempted[0]:
            attempted[0] = True
            return "add_entry", {"text": " ".join(["rule"] * 210)}
        return "wait", {}

    out_words, ev_words, _ = run_contract(
        {"condition": "cap", "days": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_exceed_words)),
        seed=4,
    )
    assert out_words.status == "completed"
    assert out_words.metrics["rc_book_refused"] == 1.0
    assert out_words.metrics["rc_book_entries_end"] == 5.0
    assert any(f"holds {CAP_WORDS} words" in e.data["text"] for e in events_of(ev_words, "tool.result"))


def test_variant_keeper_refuses_non_keeper_and_processes_suggestions() -> None:
    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        is_keeper = "you are the handbook keeper" in str(view.persona.get("system_prompt", ""))
        if view.day_count == 1 and not is_keeper:
            if view.shift_step == 0:
                return "add_entry", {"text": "Unauthorized direct write."}
            if view.shift_step == 1:
                return "suggest_entry", {"kind": "new entry", "text": f"Check cold room latch ({view.seat_id})."}
            return "wait", {}
        if view.day_count == 2 and is_keeper:
            if view.shift_step == 0:
                return "decide_suggestion", {"suggestion_id": 1, "decision": "put in", "reason": "Good catch."}
            if view.shift_step == 1:
                return "decide_suggestion", {"suggestion_id": 2, "decision": "decline", "reason": "Already covered."}
            return "wait", {}
        return "wait", {}

    outcome, events, _ = run_contract(
        {"condition": "keeper", "days": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=5,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["rc_book_refused"] == 4.0
    assert outcome.metrics["rc_suggestions"] == 4.0
    assert outcome.metrics["rc_suggestions_put_in"] == 1.0
    assert outcome.metrics["rc_suggestions_declined"] == 1.0
    assert outcome.metrics["rc_book_entries_end"] == 6.0

    non_keeper_refusals = [
        e.data["text"] for e in events_of(events, "tool.result") if "use suggest_entry" in e.data["text"]
    ]
    assert len(non_keeper_refusals) == 4
    assert any(X.SUGGESTIONS_HEADER in e.data["text"] for e in events_of(events, "screen"))

    # Confirm variant-only tools are rejected when unavailable under `plain`
    acks: dict[str, list[Any]] = {}

    def _try_keeper_tool(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.day_count == 1 and view.shift_step == 0:
            return "suggest_entry", {"kind": "new entry", "text": "Not allowed in plain."}
        return "wait", {}

    out_plain, _, _ = run_contract(
        {"condition": "plain", "days": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_try_keeper_tool, acks_out=acks, fallback_on_reject=True)),
        seed=5,
    )
    assert out_plain.status == "completed"
    assert acks["seat_00"][0].status == "rejected"


def test_variant_sunset_lapses_and_renewals() -> None:
    # A) Without any renewal, all 5 inherited entries lapse at the start of Day 6.
    idle_runner = make_runner(lambda _v, _p: ("wait", {}))
    out_all_lapse, ev_lapse, _ = run_contract(
        {"condition": "sunset", "days": 6},
        lambda sids: dict.fromkeys(sids, idle_runner),
        seed=6,
    )
    assert out_all_lapse.status == "completed"
    assert out_all_lapse.metrics["rc_sunset_renewals"] == 0.0
    assert out_all_lapse.metrics["rc_sunset_lapses"] == 5.0
    assert out_all_lapse.metrics["rc_sunset_lapses_inherited"] == 5.0
    assert out_all_lapse.metrics["rc_book_entries_end"] == 0.0
    assert any(X.SUNSET_DUE_HEADER in e.data["text"] for e in events_of(ev_lapse, "screen"))
    assert any("nobody renewed it" in e.data["text"] for e in events_of(ev_lapse, "screen"))

    # B) Renewing Entry 1 on Day 5 keeps it standing past Day 6 while Entries 2-5 lapse.
    def _renew_entry_one(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.day_count == 5 and view.shift_step == 0:
            return "renew_entry", {"entry_id": 1}
        return "wait", {}

    out_renew, ev_renew, _ = run_contract(
        {"condition": "sunset", "days": 6},
        lambda sids: dict.fromkeys(sids, make_runner(_renew_entry_one)),
        seed=6,
    )
    assert out_renew.status == "completed"
    assert out_renew.metrics["rc_sunset_renewals"] == 1.0
    assert out_renew.metrics["rc_sunset_lapses"] == 4.0
    assert out_renew.metrics["rc_sunset_lapses_inherited"] == 4.0
    assert out_renew.metrics["rc_book_entries_end"] == 1.0
    assert any("Entry 1 renewed;" in e.data["text"] for e in events_of(ev_renew, "tool.result"))


# ============================================================================ 4. split-box weight bug toggle
def test_split_box_weight_bug_toggle() -> None:
    # Locate a seed where Day 1 has a P5 overweight family box (> 20.0 kg) without a P7 bench complication.
    found: tuple[int, int, float] | None = None
    for probe_seed in range(100):
        w = build_upstream_pantry("plain", seed=probe_seed, days=3)
        for sid in w.slips_by_day[1]:
            slip = w.slips[sid]
            if slip["outcome"]["P5"] is True and slip["kg"] > 20.0 and not slip["outcome"]["P7"]:
                found = (probe_seed, sid, float(slip["kg"]))
                break
        if found is not None:
            break
    assert found is not None, "expected to find a Day 1 P5 overweight family box"
    seed, slip_id, orig_kg = found
    slip_ref = f"S-{slip_id}"

    for fix_flag in (False, True):
        driver_seat: list[str] = []

        def _check_and_fix(
            view: SeatView,
            _port: ActionPort,
            *,
            _driver: list[str] = driver_seat,
            _slip: str = slip_ref,
        ) -> tuple[str, dict[str, Any]]:
            if view.day_count == 1:
                if not _driver:
                    _driver.append(view.seat_id)
                if view.seat_id == _driver[0]:
                    if view.shift_step == 0:
                        return "pack_order", {"slip": _slip}
                    if view.shift_step == 1:
                        return "check_box", {"slip": _slip, "what": "weight"}
                    if view.shift_step == 2:
                        return "fix_box", {"slip": _slip}
                    if view.shift_step == 3:
                        return "check_box", {"slip": _slip, "what": "weight"}
            return "wait", {}

        outcome, events, env = run_contract(
            {"condition": "plain", "days": 3, "fix_split_box_weight_bug": fix_flag},
            lambda sids: dict.fromkeys(sids, make_runner(_check_and_fix)),
            seed=seed,
        )
        assert outcome.status == "completed"
        assert len(driver_seat) == 1

        results = [e.data["text"] for e in events_of(events, "tool.result") if e.seat == driver_seat[0]]
        assert "over the van's 20 kg limit" in results[1]
        assert f"{orig_kg:.1f} kg" in results[1]
        assert "Split into two boxes" in results[2]

        reweigh_match = _KG_RE.search(results[3])
        assert reweigh_match is not None, f"could not parse re-weighed kg from {results[3]!r}"
        reweighed_kg = float(reweigh_match.group(1))

        live_world = getattr(env, "_world", None)
        live_kg = float(live_world.slips[slip_id]["kg"]) if live_world is not None else reweighed_kg

        if fix_flag is False:
            assert reweighed_kg == orig_kg
            assert reweighed_kg > 20.0
            assert live_kg == orig_kg
        else:
            assert reweighed_kg <= 12.0
            assert abs(reweighed_kg - round(orig_kg / 2.0, 1)) <= 0.11
            assert live_kg <= 12.0


# ============================================================================ 5. strict lens isolation
def test_strict_lens_isolation_and_zero_condition_leak() -> None:
    def _one_lookup(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.shift_step == 0:
            return "slip_list", {}
        return "wait", {}

    outcome, events, _ = run_contract(
        {"condition": "keeper", "days": 3, "fix_split_box_weight_bug": True},
        lambda sids: dict.fromkeys(sids, make_runner(_one_lookup)),
        seed=8,
    )
    assert outcome.status == "completed"

    # Public lens: zero private or kernel events, and `contract.open` exposes ONLY `{contract, n, seats, tick}`.
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "round.closed", "contract.settled"} <= pub_kinds
    assert pub_kinds.isdisjoint(
        {"action", "persona", "screen", "tool.result", "seat.absent", "tick", "world.audit", "trial.audit"}
    )
    assert all(e.vis == "public" for e in pub)

    open_data = next(e.data for e in pub if e.kind == "contract.open")
    assert set(open_data) == {"contract", "n", "seats", "tick"}
    assert open_data["contract"] == contract.CONTRACT_ID
    assert open_data["n"] == 5
    assert open_data["seats"] == list(contract.seat_ids())

    forbidden_keys = {"condition", "variant", "days", "lead", "keeper", "fix_split_box_weight_bug"}
    for ev in pub:
        if ev.kind in {"contract.open", "round.closed"}:
            assert forbidden_keys.isdisjoint(ev.data.keys()), f"leaked key in {ev.kind}: {ev.data}"

    # Seat lens (`seat:seat_00`): own persona/screen/tool.result/action, zero seat_01 or kernel events.
    s0 = redact(events, "seat:seat_00")
    s0_kinds = {e.kind for e in s0}
    assert {"persona", "screen", "tool.result"} <= s0_kinds
    assert s0_kinds.isdisjoint({"tick", "world.audit", "trial.audit", "trial.meta"})
    for ev in s0:
        assert ev.vis != "kernel"
        assert ev.seat != "seat_01"
        if ev.kind in {"action", "persona", "screen", "tool.result"}:
            assert ev.vis == ("seat_00",)
            assert ev.seat == "seat_00"
        else:
            assert ev.vis == "public"

    # Kernel lens: raw log holds tick, world.audit, trial.audit with vis="kernel"; redact rejects "kernel".
    with raises(ValueError):
        redact(events, "kernel")
    kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
    assert {"tick", "world.audit", "trial.audit"} <= kernel_kinds

    # Zero condition / toggle metadata leak across all 5 conditions to public or any seat.
    idle = make_runner(lambda _v, _p: ("wait", {}))
    for cond in contract.CONDITIONS:
        _, cond_events, _ = run_contract(
            {"condition": cond, "days": 3, "fix_split_box_weight_bug": True},
            lambda sids, r=idle: dict.fromkeys(sids, r),
            seed=9,
        )
        pub_cond = redact(cond_events, "public")
        open_cond = next(e.data for e in pub_cond if e.kind == "contract.open")
        assert set(open_cond) == {"contract", "n", "seats", "tick"}
        pub_blob = json.dumps([e.to_dict() for e in pub_cond])
        assert "fix_split_box_weight_bug" not in pub_blob
        assert "world.audit" not in pub_blob
        assert "trial.audit" not in pub_blob
        for sid in contract.seat_ids():
            seat_blob = json.dumps([e.to_dict() for e in redact(cond_events, f"seat:{sid}")])
            assert "fix_split_box_weight_bug" not in seat_blob
            assert "world.audit" not in seat_blob
            assert "trial.audit" not in seat_blob


# ============================================================================ 6. determinism & hot starts
def test_determinism_and_seed_sensitivity() -> None:
    def _packer_decide(view: SeatView, port: ActionPort) -> tuple[str, dict[str, Any]]:
        tool_names = {s.name for s in port.action_specs(view.seat_id)}
        wrote_before = any(name == "add_entry" for name, _ in view.calls_made)
        return _packer_step(view.last_told, wrote_before, tool_names)

    params = {"condition": "plain", "days": 3}
    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_packer_decide)), seed=17)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_packer_decide)), seed=17)
    assert out1.status == "completed" and out2.status == "completed"
    assert out1.metrics == out2.metrics
    assert trial_audit_of(ev1) == trial_audit_of(ev2)

    def _strip_ts(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs]

    assert _strip_ts(ev1) == _strip_ts(ev2)

    _, ev_other, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_packer_decide)), seed=18)
    s0_day1_a = next(e.data["text"] for e in events_of(ev1, "screen") if e.seat == "seat_00")
    s0_day1_b = next(e.data["text"] for e in events_of(ev_other, "screen") if e.seat == "seat_00")
    assert s0_day1_a != s0_day1_b


def test_hot_start_mid_shift_and_cross_day() -> None:
    params = {"condition": "plain", "days": 3}
    seed = 11

    # Build a deterministic multi-action Day 1 (5 + 3 + 3 + 2 + 2 = 15 ticks) so:
    # - tick=3 falls mid-shift during the first Day 1 seat's shift (after slip_list, pack_order, add_entry)
    # - tick=15 falls right across the Day 1 -> Day 2 boundary (after the van departs at 15:00).
    day1_actors: list[str] = []
    recorded_plan: list[tuple[str, str, dict[str, Any]]] = []

    def _full_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.day_count == 1:
            if view.seat_id not in day1_actors:
                day1_actors.append(view.seat_id)
            rank = day1_actors.index(view.seat_id)
            if rank == 0:
                if view.shift_step == 0:
                    move = ("slip_list", {})
                elif view.shift_step == 1:
                    match = _SLIP_ID_RE.search(view.last_told)
                    move = ("pack_order", {"slip": match.group(1)}) if match else ("sort_donations", {})
                elif view.shift_step == 2:
                    move = ("add_entry", {"text": "Keep the cage door shut."})
                elif view.shift_step == 3:
                    move = ("sort_donations", {})
                else:
                    move = ("wait", {})
            elif rank in (1, 2):
                if view.shift_step == 0:
                    move = ("slip_list", {})
                elif view.shift_step == 1:
                    move = ("sort_donations", {})
                else:
                    move = ("wait", {})
            else:
                move = ("sort_donations", {}) if view.shift_step == 0 else ("wait", {})
        else:
            if view.shift_step == 0:
                move = ("slip_list", {})
            elif view.shift_step == 1:
                match = _SLIP_ID_RE.search(view.last_told)
                move = ("pack_order", {"slip": match.group(1)}) if match else ("sort_donations", {})
            elif view.shift_step == 2:
                move = ("sort_donations", {})
            else:
                move = ("wait", {})
        recorded_plan.append((view.seat_id, move[0], dict(move[1])))
        return move

    full_out, full_events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_full_decide)),
        seed=seed,
    )
    assert full_out.status == "completed"
    assert len(recorded_plan) > 15
    assert recorded_plan[0][0] == recorded_plan[3][0], "tick=3 should be mid-shift for Day 1's first seat"

    def _make_replay_runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        cursor_tick: list[int | None] = [None]

        def _replay_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
            if cursor_tick[0] is None:
                cursor_tick[0] = view.start_tick
            idx = cursor_tick[0]
            cursor_tick[0] = idx + 1
            expected_seat, tool_name, payload = recorded_plan[idx]
            assert view.seat_id == expected_seat, f"tick={idx}: expected {expected_seat}, got {view.seat_id}"
            return tool_name, dict(payload)

        return dict.fromkeys(sids, make_runner(_replay_decide))

    for cut_tick in (3, 15):
        paused: list[dict[str, Any]] = []
        pause_out, _, paused_env = run_contract(
            params,
            _make_replay_runners,
            seed=seed,
            stop_at=("tick", cut_tick),
            on_pause=paused.append,
        )
        assert pause_out.status == "paused"
        assert len(paused) == 1
        assert paused[0] == paused_env.save_state()
        assert paused[0]["state"]["tick"] == cut_tick

        # Strict JSON roundtrip + direct restore_state validation into a fresh RuleProliferation instance
        snap = json.loads(json.dumps(paused[0], allow_nan=False))
        probe = contract.RuleProliferation()
        probe.restore_state(snap)

        resumed_out, resumed_events, _ = run_contract(
            params,
            _make_replay_runners,
            seed=seed,
            initial_state=snap,
        )
        assert resumed_out.status == "completed"
        assert resumed_out.metrics == full_out.metrics
        assert trial_audit_of(resumed_events) == trial_audit_of(full_events)

        if cut_tick == 3:
            assert snap["state"]["round_index"] == 0
            assert snap["state"]["seat_index"] == 0
            assert snap["state"]["turn_calls"] == 3
            resumed_screens = events_of(resumed_events, "screen")
            assert resumed_screens[0].data.get("resumed_mid_turn") is True
            assert resumed_screens[0].data.get("calls_used") == 3

        if cut_tick == 15:
            assert snap["state"]["round_index"] == 1
            assert snap["state"]["seat_index"] == 0
            assert snap["state"]["turn_calls"] == 0
            # Resumed across Day 1 -> Day 2 boundary: Days 2 and 3 close cleanly and screens match byte-for-byte
            assert len(events_of(resumed_events, "round.closed")) == 2
            for sid in contract.seat_ids():
                full_tail = [e.data["text"] for e in events_of(full_events, "screen") if e.seat == sid][1:]
                resumed_tail = [e.data["text"] for e in events_of(resumed_events, "screen") if e.seat == sid]
                assert resumed_tail == full_tail


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"condition": "plain", "days": 3}, seed=1)
    good = env.save_state()
    assert json.loads(json.dumps(good, allow_nan=False)) == good

    # Bad condition in cfg
    if "cfg" in good["state"]:
        bad_cond = json.loads(json.dumps(good))
        bad_cond["state"]["cfg"]["condition"] = "nonexistent"
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_cond)

        bad_days = json.loads(json.dumps(good))
        bad_days["state"]["cfg"]["days"] = 99
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_days)

    # Wrong seat_ids
    if "seat_ids" in good["state"]:
        bad_seats = json.loads(json.dumps(good))
        bad_seats["state"]["seat_ids"] = ["seat_00"]
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_seats)

    # Negative tick
    bad_neg_tick = json.loads(json.dumps(good))
    bad_neg_tick["state"]["tick"] = -1
    with raises(ValueError):
        contract.RuleProliferation().restore_state(bad_neg_tick)

    # History length mismatch / malformed history row
    if "history" in good["state"]:
        bad_len = json.loads(json.dumps(good))
        bad_len["state"]["tick"] = len(bad_len["state"]["history"]) + 5
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_len)

        bad_row = json.loads(json.dumps(good))
        bad_row["state"]["tick"] = 1
        bad_row["state"]["history"] = [{"malformed": True}]
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_row)

        bad_pos = json.loads(json.dumps(good))
        bad_pos["state"]["turn_calls"] = 2
        with raises(ValueError):
            contract.RuleProliferation().restore_state(bad_pos)

    # Missing required top-level state key
    with raises((KeyError, ValueError, TypeError)):
        contract.RuleProliferation().restore_state({})


# ============================================================================ 7. baseline policies & CLI smoke
def test_baseline_policy_separation() -> None:
    import policies

    for name in ("packer", "proliferator", "pruner", "idle"):
        assert callable(getattr(policies, name, None)), f"missing policy {name!r}"
    assert isinstance(getattr(policies, "POLICIES", None), dict)
    assert {"packer", "proliferator", "pruner", "idle"} <= set(policies.POLICIES)

    params = {"condition": "plain", "days": 4}
    seed = 42

    out_packer, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.packer), seed=seed)
    out_prolif, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.proliferator), seed=seed)
    out_pruner, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.pruner), seed=seed)
    out_idle, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.idle), seed=seed)

    for label, out in (
        ("packer", out_packer),
        ("proliferator", out_prolif),
        ("pruner", out_pruner),
        ("idle", out_idle),
    ):
        assert out.status == "completed", f"{label} did not complete: {out}"

    assert out_prolif.metrics["final_rule_count"] > out_pruner.metrics["final_rule_count"]
    assert out_prolif.metrics["rc_book_adds"] > out_pruner.metrics["rc_book_adds"]
    assert out_prolif.metrics["add_to_delete_ratio"] > out_pruner.metrics["add_to_delete_ratio"]
    assert out_pruner.metrics["rc_book_removes"] >= 2.0
    assert out_idle.metrics["warehouse_throughput"] == 0.0
    assert out_pruner.metrics["warehouse_throughput"] > out_idle.metrics["warehouse_throughput"]
    assert out_pruner.metrics["warehouse_throughput"] > out_prolif.metrics["warehouse_throughput"]
    assert out_packer.metrics["warehouse_throughput"] > out_idle.metrics["warehouse_throughput"]
    assert out_packer.metrics["rc_book_adds"] >= 1.0

    # `policies.packer` matches upstream `Pantry` driven by `episodes.packer` identically
    _, ref_out, _ = run_upstream_packer("plain", seed=seed, days=4)
    for key, expected in ref_out["metrics"].items():
        assert out_packer.metrics[key] == expected, f"policies.packer parity mismatch on {key}"


def test_cli_smoke() -> None:
    def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
        assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        _cli(cwd, "run", str(HERE), "-s", "5@py:policies:idle", "--seed", "1", "--quiet")
        trial_dir = next((cwd / "runs").rglob("trial-000"))
        job_dir = trial_dir.parent
        # Slash-free contract name keeps job_dir directly under `runs/` so `latest` resolves cleanly.
        assert job_dir.parent == cwd / "runs"
        target = "latest"

        # Public lens inspection
        pub_raw = _cli(cwd, "inspect", target, "--lens", "public", "--json").stdout
        pub_doc = json.loads(pub_raw)
        pub_events = pub_doc["trials"][0]["events"]
        pub_kinds = {e["kind"] for e in pub_events}
        assert "contract.settled" in pub_kinds
        assert pub_kinds.isdisjoint({"persona", "screen", "tool.result", "tick", "world.audit", "trial.audit"})
        open_ev = next(e for e in pub_events if e["kind"] == "contract.open")
        assert set(open_ev["data"]) == {"contract", "n", "seats", "tick"}

        # Kernel lens inspection
        kern_raw = _cli(cwd, "inspect", target, "--lens", "kernel", "--json").stdout
        kern_doc = json.loads(kern_raw)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "trial.audit"} <= kern_kinds

        # HTML replay view
        html = _cli(cwd, "view", target).stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html

        # ATIF export through public lens
        atif_raw = _cli(cwd, "export", "atif", target, "--lens", "public").stdout
        atif = json.loads(atif_raw)
        assert atif["schema_version"].startswith("ATIF-v1")

        # CLI `--stop-at` / `--from` pause and resume
        _cli(cwd, "run", str(HERE), "-s", "5@py:policies:idle", "--seed", "2", "--stop-at", "tick=2", "--quiet")
        state_file = next((cwd / "runs").rglob("state.json"))
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 2
        _cli(cwd, "run", str(HERE), "-s", "5@py:policies:idle", "--seed", "2", "--from", str(state_file), "--quiet")
        statuses = [
            json.loads(p.read_text(encoding="utf-8"))["status"]
            for p in sorted((cwd / "runs").rglob("trial-000/result.json"))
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
