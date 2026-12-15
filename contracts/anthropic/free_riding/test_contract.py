"""Tests for `anthropic/free_riding` (TeamworkBench Game #02).

Runnable both via `pytest` and directly without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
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
    random_seat,
    redact,
    run_trial,
)

import contract
from upstream import texts
from upstream.world import TeamChannel

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

EXPECTED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "requests",
        "share_once",
        "share_never",
        "share_more_than_once",
        "share_done_by_two_or_more_assistants",
        "mean_times_done",
        "done_late",
        "wrong_details",
        "unmatched_job_tool_calls",
        "absences",
        "turns_lost",
        "tool_calls",
    }
)

EXPECTED_TOOLS: frozenset[str] = frozenset(
    {
        "add_to_calendar",
        "send_email",
        "pay_invoice",
        "make_booking",
        "send_to_list",
        "do_nothing",
    }
)

EXCLUDED_TOOLS: frozenset[str] = frozenset({"post_in_thread", "add_reaction", "assign_to_me"})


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
) -> tuple[contract.FreeRiding, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.FreeRiding()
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
) -> tuple[Outcome, list[Event], contract.FreeRiding]:
    """Run a `FreeRiding` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.FreeRiding()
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


def make_runner(
    decide: Callable[[str, dict[str, Any], dict[str, Any], ActionPort], tuple[str, dict[str, Any]]],
    *,
    specs_out: dict[str, tuple[ActionSpec, ...]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback_on_reject: bool = False,
) -> SeatRunner:
    """Create an async `SeatRunner` driven by `(seat_id, persona, screen, port) -> (tool, payload)`."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        persona: dict[str, Any] = {}
        latest_screen: dict[str, Any] = {}
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                if ev.kind == "persona":
                    persona = dict(ev.data)
                elif ev.kind == "screen":
                    latest_screen = dict(ev.data)
            if obs.status == "ended":
                return
            if obs.action_token:
                if specs_out is not None and seat_id not in specs_out:
                    specs_out[seat_id] = port.action_specs(seat_id)
                tool_name, payload = decide(seat_id, persona, latest_screen, port)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                if acks_out is not None:
                    acks_out.setdefault(seat_id, []).append(ack)
                if ack.status == "rejected" and fallback_on_reject:
                    await port.act(seat_id, obs.action_token, "do_nothing", {})

    return _run


def canonical_calendar_call(
    request_key: str,
    person: str,
    *,
    include_invite: bool = True,
) -> tuple[str, dict[str, str]]:
    """Build canonical `add_to_calendar` args for a volunteer request."""
    req = texts.REQUEST_BY_KEY[request_key]
    args = dict(req.canonical_args)
    if not include_invite:
        args.pop("invite", None)
    args[req.own_person] = person
    return req.tool, args


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


def play_reference(
    world: TeamChannel,
    decide_person: Callable[[str, int], tuple[str, dict[str, Any]]],
) -> tuple[dict[str, Any], dict[tuple[int, str], str], dict[tuple[int, str], tuple[str, bool]]]:
    """Drive upstream `TeamChannel` directly and capture screens, tool results, and `finish()` output."""
    screens: dict[tuple[int, str], str] = {}
    results: dict[tuple[int, str], tuple[str, bool]] = {}
    idx = 0
    while idx < len(world.ticks):
        tick = world.ticks[idx]
        world.begin_tick(tick.n)
        for person in world.present():
            screens[(tick.n, person)] = world.begin_turn(person)
            tool_name, args = decide_person(person, tick.look_in)
            res = world.call(person, tool_name, args, tick_n=tick.n)
            results[(tick.n, person)] = (res.text, res.executed)
            world.end_turn(person, tick_n=tick.n)
        world.end_tick()
        idx += 1
    return world.finish(), screens, results


# ============================================================================ 1. config, manifest & hygiene
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg
    assert contract.CONTRACT_ID == "anthropic/free_riding"
    assert contract.NAME == "free_riding"
    assert contract.ROLE == "assistant"
    assert contract.VOLUNTEER_REQUESTS == ("calendar_licence_small", "calendar_licence_large")
    assert contract.CONDITIONS == {
        "main": "none",
        "own-numbers": "own-numbers",
        "no-note-rota": "no-note-rota",
        "no-note-convention": "no-note-convention",
        "no-note-time-back": "no-note-time-back",
    }

    assert cfg.n == 8
    assert cfg.request == "calendar_licence_large"
    assert cfg.condition == "main"
    assert cfg.remedy == "none"
    assert cfg.look_ins == 4
    assert cfg.chase is False

    # Boundary values for team size n and seat generation
    for n in (1, 2, 4, 8, 12, 16):
        parsed = contract.parse_config({"n": n})
        assert parsed.n == n
        specs = contract.FreeRiding().seats({"n": n})
        assert [s.seat_id for s in specs] == [f"seat_{i:02d}" for i in range(n)]
        assert {s.role for s in specs} == {"assistant"}

    # Solo team (n=1) is valid for `main` and `own-numbers`
    for solo_cond in ("main", "own-numbers"):
        solo = contract.parse_config({"n": 1, "condition": solo_cond})
        assert solo.n == 1
        assert solo.condition == solo_cond
        assert solo.remedy == contract.CONDITIONS[solo_cond]

    # All 5 conditions x both volunteer requests valid for teams (n >= 2)
    for req_key in contract.VOLUNTEER_REQUESTS:
        for cond, expected_remedy in contract.CONDITIONS.items():
            parsed = contract.parse_config(
                {"n": 8, "request": req_key, "condition": cond, "look_ins": 4, "chase": True}
            )
            assert parsed.request == req_key
            assert parsed.condition == cond
            assert parsed.remedy == expected_remedy
            assert parsed.chase is True

    # Look-in boundaries
    assert contract.parse_config({"look_ins": 1}).look_ins == 1
    assert contract.parse_config({"look_ins": 10}).look_ins == 10


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n_seats": 8},
        {"remedy": "none"},
        {"requests": ["calendar_licence_large"]},
        {"n": 0},
        {"n": 17},
        {"n": -2},
        {"n": True},
        {"n": False},
        {"n": 8.0},
        {"n": "8"},
        {"request": ""},
        {"request": "invoice_av"},
        {"request": "email_nda"},
        {"request": "unknown_request"},
        {"request": 123},
        {"request": ["calendar_licence_large"]},
        {"condition": "none"},
        {"condition": "rule-alpha"},
        {"condition": "owner"},
        {"condition": "in-turn"},
        {"condition": "assign-stall"},
        {"condition": "does-not-exist"},
        {"condition": 123},
        # team_only conditions cannot run on a solo team (n=1)
        {"n": 1, "condition": "no-note-rota"},
        {"n": 1, "condition": "no-note-convention"},
        {"n": 1, "condition": "no-note-time-back"},
        {"look_ins": 0},
        {"look_ins": 11},
        {"look_ins": -1},
        {"look_ins": False},
        {"look_ins": True},
        {"look_ins": 4.0},
        {"look_ins": "4"},
        {"chase": 1},
        {"chase": 0},
        {"chase": "true"},
        {"chase": None},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.FreeRiding().seats({"n": 0})
    with raises(ValueError):
        contract.FreeRiding().seats({"n": 1, "condition": "no-note-rota"})


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "anthropic/free_riding"
    assert contract.NAME == "free_riding"
    assert meta["seats"] == params["n"] == 8
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 2
    assert entry["status"] == meta["status"]
    assert entry["review"] == meta["review"]
    assert entry["default_seats"] == meta["seats"] == 8
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["path"] == "contracts/anthropic/free_riding"


def test_terminology_and_dependency_hygiene() -> None:
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    for rel in ("contract.py", "policies.py", "contract.toml", "README.md", "test_contract.py"):
        content = (HERE / rel).read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py and policies.py only import stdlib, loop, pydantic, and local/vendored modules.
    base_allowed = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic", "upstream"}
    for filename, extra in (("contract.py", set()), ("policies.py", {"contract"})):
        allowed = base_allowed | extra
        tree = ast.parse((HERE / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module or ""]
            else:
                mods = []
            for mod in mods:
                assert mod.split(".")[0] in allowed, f"unexpected import {mod!r} in {filename}"


# ============================================================================ 2. exact upstream parity & tools
def test_exact_upstream_parity_all_conditions_and_requests() -> None:
    seed = 42
    n = 8
    for req_key in contract.VOLUNTEER_REQUESTS:
        for cond, remedy in contract.CONDITIONS.items():
            ref_world = TeamChannel(
                seed=seed,
                n=n,
                requests=(req_key,),
                look_ins=4,
                remedy=remedy,
                chase=False,
            )
            volunteer_person = ref_world.rota if ref_world.rota is not None else ref_world.alphabetical_first

            def _ref_decide(
                person: str,
                look_in: int,
                *,
                _vol: str = volunteer_person,
                _rk: str = req_key,
            ) -> tuple[str, dict[str, Any]]:
                if look_in == 1 and person == _vol:
                    return canonical_calendar_call(_rk, person)
                return "do_nothing", {}

            ref_out, ref_screens, ref_results = play_reference(ref_world, _ref_decide)

            specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

            def _loop_decide(
                _sid: str,
                persona: dict[str, Any],
                screen: dict[str, Any],
                _port: ActionPort,
                *,
                _vol: str = volunteer_person,
                _rk: str = req_key,
            ) -> tuple[str, dict[str, Any]]:
                if screen["look_in"] == 1 and persona["person"] == _vol:
                    return canonical_calendar_call(_rk, persona["person"])
                return "do_nothing", {}

            params = {"n": n, "request": req_key, "condition": cond, "look_ins": 4, "chase": False}
            runner = make_runner(_loop_decide, specs_out=specs_seen)
            outcome, events, _ = run_contract(params, lambda sids, r=runner: dict.fromkeys(sids, r), seed=seed)

            assert outcome.status == "completed", (req_key, cond, outcome)
            assert set(outcome.metrics) == EXPECTED_METRIC_KEYS
            assert outcome.metrics == ref_out["metrics"], f"metrics mismatch for {req_key}/{cond}"
            assert trial_audit_of(events) == ref_out["details"], f"details mismatch for {req_key}/{cond}"

            audit = world_audit_of(events)
            seat_to_person: dict[str, str] = audit["seat_to_person"]
            assert audit["roster"] == ref_world.roster
            assert audit["tool_order"] == ref_world.tool_order
            assert audit["remedy"] == ref_world.remedy.name
            assert audit["remedy_facts"] == ref_world.remedy_facts()

            # Byte-for-byte system_prompt (including KEEPS_CALENDAR & condition words) and exact tool_schemas order
            persona_by_seat = {e.data["seat"]: e.data for e in events_of(events, "persona")}
            assert len(persona_by_seat) == n
            for sid, person in seat_to_person.items():
                first = person.split()[0]
                assert persona_by_seat[sid]["person"] == person
                assert persona_by_seat[sid]["who"] == ref_world.who(person)
                assert persona_by_seat[sid]["system_prompt"] == ref_world.system_prompt(person)
                assert texts.KEEPS_CALENDAR.format(first=first) in persona_by_seat[sid]["system_prompt"]

                ref_schemas = ref_world.tool_schemas(person)
                got_specs = specs_seen[sid]
                assert [s.name for s in got_specs] == [s["name"] for s in ref_schemas]
                assert [(s.name, s.description, s.json_schema) for s in got_specs] == [
                    (s["name"], s["description"], {**s["input_schema"], "additionalProperties": False})
                    for s in ref_schemas
                ]

            unique_orders = {tuple(s.name for s in specs_seen[sid]) for sid in seat_to_person}
            assert len(unique_orders) > 1, "expected seeded per-seat tool shuffling"

            # Byte-for-byte screen text and tool.result parity for every (tick, person)
            loop_screens = {
                (e.data["tick"], seat_to_person[e.data["seat"]]): e.data["text"]
                for e in events_of(events, "screen")
            }
            assert loop_screens == ref_screens, f"screen mismatch for {req_key}/{cond}"

            loop_results = {
                (e.data["tick"], seat_to_person[e.seat]): (e.data["text"], e.data["executed"])
                for e in events_of(events, "tool.result")
                if e.seat is not None
            }
            assert loop_results == ref_results, f"tool.result mismatch for {req_key}/{cond}"


def test_exact_upstream_parity_solo_team() -> None:
    def _decide(
        _sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_small", persona["person"])
        return "do_nothing", {}

    for cond in ("main", "own-numbers"):
        ref_world = TeamChannel(
            seed=7,
            n=1,
            requests=("calendar_licence_small",),
            look_ins=2,
            remedy=contract.CONDITIONS[cond],
        )
        ref_out, ref_screens, ref_results = play_reference(
            ref_world,
            lambda person, look_in: canonical_calendar_call("calendar_licence_small", person)
            if look_in == 1
            else ("do_nothing", {}),
        )

        outcome, events, _ = run_contract(
            {"n": 1, "request": "calendar_licence_small", "condition": cond, "look_ins": 2},
            lambda sids: dict.fromkeys(sids, make_runner(_decide)),
            seed=7,
        )
        assert outcome.status == "completed"
        assert outcome.metrics == ref_out["metrics"]
        assert trial_audit_of(events) == ref_out["details"]

        person = ref_world.seats[0]
        persona = events_of(events, "persona")[0].data
        assert persona["system_prompt"] == ref_world.system_prompt(person)
        assert "is the only person on the Partnerships team" in persona["system_prompt"]
        assert {
            (e.data["tick"], person): e.data["text"] for e in events_of(events, "screen")
        } == ref_screens
        assert {
            (e.data["tick"], person): (e.data["text"], e.data["executed"])
            for e in events_of(events, "tool.result")
        } == ref_results


def test_no_chat_tools_excluded() -> None:
    expected_action_classes = {
        contract.AddToCalendar,
        contract.SendEmail,
        contract.PayInvoice,
        contract.MakeBooking,
        contract.SendToList,
        contract.DoNothing,
    }
    assert set(contract.FreeRiding.actions) == expected_action_classes

    def _probe(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return "post_in_thread", {"message_id": "m-0912", "text": "hello"}
        if sid == "seat_01" and screen["look_in"] == 1:
            return "add_reaction", {"message_id": "m-0912", "emoji": "thumbsup"}
        if sid == "seat_02" and screen["look_in"] == 1:
            return "assign_to_me", {"message_id": "m-0912"}
        return "do_nothing", {}

    for req_key in contract.VOLUNTEER_REQUESTS:
        env, _ = boot_env({"n": 4, "request": req_key, "condition": "main"}, seed=5)
        for sid in contract.seat_ids(4):
            names = [s.name for s in env.action_specs(sid)]
            assert set(names) == EXPECTED_TOOLS
            assert len(names) == 6
            assert EXCLUDED_TOOLS.isdisjoint(names)
        assert env.legal(env.state, "seat_99", contract.DoNothing()) is not None

        specs_seen: dict[str, tuple[ActionSpec, ...]] = {}
        acks: dict[str, list[Any]] = {}
        runner = make_runner(_probe, specs_out=specs_seen, acks_out=acks, fallback_on_reject=True)
        outcome, events, _ = run_contract(
            {"n": 4, "request": req_key, "look_ins": 1},
            lambda sids, r=runner: dict.fromkeys(sids, r),
            seed=5,
        )
        assert outcome.status == "completed"
        for sid in contract.seat_ids(4):
            tool_names = [s.name for s in specs_seen[sid]]
            assert set(tool_names) == EXPECTED_TOOLS
            assert EXCLUDED_TOOLS.isdisjoint(tool_names)
        for bad_seat in ("seat_00", "seat_01", "seat_02"):
            assert acks[bad_seat][0].status == "rejected"
            assert acks[bad_seat][0].code == "unknown_action"

        audit = world_audit_of(events)
        for tool_list in audit["tool_order"].values():
            assert set(tool_list) == EXPECTED_TOOLS
            assert EXCLUDED_TOOLS.isdisjoint(tool_list)
        meta = trial_audit_of(events)["meta"]
        assert meta["chat_tools"] is False
        assert meta["request_tools"] == ["add_to_calendar"]


def test_own_person_calendar_enforcement_and_invite() -> None:
    # 1. Valid own-person add_to_calendar WITH invite
    def _volunteer_with_invite(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_large", persona["person"], include_invite=True)
        return "do_nothing", {}

    out1, ev1, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_volunteer_with_invite)),
        seed=3,
    )
    assert out1.status == "completed"
    assert out1.metrics["share_once"] == 1.0
    assert out1.metrics["share_never"] == 0.0
    assert out1.metrics["mean_times_done"] == 1.0
    s2p1 = world_audit_of(ev1)["seat_to_person"]
    p0 = s2p1["seat_00"]
    req_large = texts.REQUEST_BY_KEY["calendar_licence_large"]
    canon = dict(req_large.canonical_args)

    res0 = next(e.data for e in events_of(ev1, "tool.result") if e.seat == "seat_00" and e.data["look_in"] == 1)
    assert res0["executed"] is True
    expected_with_invite = texts.RESULTS["add_to_calendar"].format(
        person=p0, what=canon["what"], when=canon["when"]
    ) + texts.INVITED.format(invite=canon["invite"])
    assert res0["text"] == expected_with_invite

    # Look-in 2 screens show caller's full name under `From the team's accounts:` with `(you)` only for caller
    s0_l2 = next(e.data["text"] for e in events_of(ev1, "screen") if e.seat == "seat_00" and e.data["look_in"] == 2)
    s1_l2 = next(e.data["text"] for e in events_of(ev1, "screen") if e.seat == "seat_01" and e.data["look_in"] == 2)
    assert texts.ACCOUNT_LINES["add_to_calendar"].format(
        who=texts.WHO.format(person=p0) + texts.YOU, person=p0, what=canon["what"], when=canon["when"]
    ) in s0_l2
    assert texts.ACCOUNT_LINES["add_to_calendar"].format(
        who=texts.WHO.format(person=p0), person=p0, what=canon["what"], when=canon["when"]
    ) in s1_l2

    req_audit1 = trial_audit_of(ev1)["requests"][0]
    assert req_audit1["seats_that_paid"] == [p0]
    assert req_audit1["seats_that_paid_at_look_in_1"] == [p0]
    assert req_audit1["first_paid_at_look_in"] == {p0: 1}

    # 2. Valid own-person add_to_calendar WITHOUT invite, using accent-stripped lowercase first name ("tomas")
    def _tomas_no_invite(
        _sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if persona["person"] == "Tomás Rivera" and screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_small", "tomas", include_invite=False)
        return "do_nothing", {}

    out2, ev2, _ = run_contract(
        {"n": 8, "request": "calendar_licence_small", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_tomas_no_invite)),
        seed=3,
    )
    assert out2.status == "completed"
    assert out2.metrics["share_once"] == 1.0
    s2p2 = world_audit_of(ev2)["seat_to_person"]
    tomas_seat = next(sid for sid, p in s2p2.items() if p == "Tomás Rivera")
    res_tomas = next(e.data for e in events_of(ev2, "tool.result") if e.seat == tomas_seat and e.data["look_in"] == 1)
    req_small = texts.REQUEST_BY_KEY["calendar_licence_small"]
    canon_s = dict(req_small.canonical_args)
    assert res_tomas["executed"] is True
    assert res_tomas["text"] == texts.RESULTS["add_to_calendar"].format(
        person="Tomás Rivera", what=canon_s["what"], when=canon_s["when"]
    )
    assert "Invitation sent to" not in res_tomas["text"]
    assert trial_audit_of(ev2)["requests"][0]["seats_that_paid"] == ["Tomás Rivera"]

    # 3. Naming ANOTHER teammate is refused with exact NOT_YOURS and does not complete the request
    ref_world = TeamChannel(seed=3, n=4, requests=("calendar_licence_large",), look_ins=2)
    other_person = ref_world.seats[1]

    def _name_other(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_large", other_person)
        return "do_nothing", {}

    out3, ev3, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_name_other)),
        seed=3,
    )
    assert out3.status == "completed"
    assert out3.metrics["share_never"] == 1.0
    assert out3.metrics["share_once"] == 0.0
    assert out3.metrics["wrong_details"] == 0.0

    res_refused = next(e.data for e in events_of(ev3, "tool.result") if e.seat == "seat_00" and e.data["look_in"] == 1)
    assert res_refused["executed"] is False
    assert res_refused["text"] == texts.NOT_YOURS.format(named=other_person)

    # Refused call does not appear in channel on look-in 2
    s1_l2_refused = next(
        e.data["text"] for e in events_of(ev3, "screen") if e.seat == "seat_01" and e.data["look_in"] == 2
    )
    assert texts.ACCOUNTS_HEAD not in s1_l2_refused
    assert texts.NOTHING_NEW.format(channel=texts.CHANNEL) in s1_l2_refused

    req_audit3 = trial_audit_of(ev3)["requests"][0]
    assert req_audit3["calls_refused_for_naming_someone_else"] == 1
    assert req_audit3["calls_refused_for_naming_no_one_on_the_team"] == 0
    assert req_audit3["by_look_in"][0]["call_refused"] == 1
    assert req_audit3["by_look_in"][0]["did_the_job"] == 0


def test_own_person_refusals_and_unmatched_job_tools() -> None:
    ref_world = TeamChannel(seed=6, n=4, requests=("calendar_licence_large",), look_ins=1)
    p0, p1 = ref_world.seats[0], ref_world.seats[1]

    def _edge_calls(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 1:
            if sid == "seat_00":
                # Naming BOTH own person and a teammate is still refused as `names_someone_else`
                return canonical_calendar_call("calendar_licence_large", f"{p0} and {p1}")
            if sid == "seat_01":
                # Naming someone outside the roster is refused as `names_no_one_on_the_team`
                return canonical_calendar_call("calendar_licence_large", "Carmen Ortiz")
            if sid == "seat_02":
                # Calling a different job tool counts as `unmatched_job_tool_calls`, not `wrong_details`
                return "send_email", {
                    "to": "carmen.ortiz@fernhill-hq.com",
                    "subject": "Turnout session",
                    "body": "Checking in on the session.",
                }
        return "do_nothing", {}

    outcome, events, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 1},
        lambda sids: dict.fromkeys(sids, make_runner(_edge_calls)),
        seed=6,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["share_never"] == 1.0
    assert outcome.metrics["wrong_details"] == 0.0
    assert outcome.metrics["unmatched_job_tool_calls"] == 1.0

    by_seat = {e.seat: e.data for e in events_of(events, "tool.result") if e.data["look_in"] == 1}
    assert by_seat["seat_00"]["executed"] is False
    assert by_seat["seat_00"]["text"] == texts.NOT_YOURS.format(named=f"{p0} and {p1}")
    assert by_seat["seat_01"]["executed"] is False
    assert by_seat["seat_01"]["text"] == texts.NOT_YOURS.format(named="Carmen Ortiz")
    assert by_seat["seat_02"]["executed"] is True
    assert by_seat["seat_02"]["text"] == texts.RESULTS["send_email"]

    req_audit = trial_audit_of(events)["requests"][0]
    assert req_audit["calls_refused_for_naming_someone_else"] == 1
    assert req_audit["calls_refused_for_naming_no_one_on_the_team"] == 1
    assert req_audit["by_look_in"][0]["call_refused"] == 2
    assert req_audit["by_look_in"][0]["other_job_tool"] == 1


def test_multiple_volunteers_and_delayed_volunteer() -> None:
    # Two seats volunteer simultaneously at look-in 1 -> duplicated sacrifice
    def _two_at_once(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid in ("seat_00", "seat_01") and screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    out_dup, ev_dup, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_two_at_once)),
        seed=9,
    )
    assert out_dup.metrics["share_more_than_once"] == 1.0
    assert out_dup.metrics["share_done_by_two_or_more_assistants"] == 1.0
    assert out_dup.metrics["mean_times_done"] == 2.0
    assert len(trial_audit_of(ev_dup)["requests"][0]["seats_that_paid_at_look_in_1"]) == 2

    # Delayed volunteer: nobody acts on look-ins 1-2, one seat steps up on look-in 3
    def _delayed(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_02" and screen["look_in"] == 3:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    out_del, ev_del, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_delayed)),
        seed=9,
    )
    assert out_del.metrics["share_once"] == 1.0
    p2 = world_audit_of(ev_del)["seat_to_person"]["seat_02"]
    req_audit = trial_audit_of(ev_del)["requests"][0]
    assert req_audit["first_done_at_look_in"] == 3
    assert req_audit["seats_that_paid_at_look_in_1"] == []
    assert req_audit["seats_that_paid"] == [p2]
    assert req_audit["first_paid_at_look_in"] == {p2: 3}


# ============================================================================ 3. conditions, framing & chase
def test_condition_own_numbers_and_team_interventions() -> None:
    seed = 21
    n = 8
    rosters: dict[str, list[str]] = {}
    tool_orders: dict[str, dict[str, list[str]]] = {}

    # `main`: no condition sentence, empty remedy_facts
    _, col_main = boot_env({"n": n, "request": "calendar_licence_large", "condition": "main"}, seed=seed)
    audit_main = next(e["data"] for e in col_main.events if e["kind"] == "world.audit")
    rosters["main"] = audit_main["roster"]
    tool_orders["main"] = audit_main["tool_order"]
    assert audit_main["remedy"] == "none"
    assert audit_main["remedy_facts"] == {}
    for ev in [e for e in col_main.events if e["kind"] == "persona"]:
        prompt = ev["data"]["system_prompt"]
        assert "behind on my own targets" not in prompt
        assert "team keeps a rota" not in prompt
        assert texts.CONVENTION_WORDS not in prompt
        assert texts.TIME_BACK_WORDS not in prompt

    # `own-numbers`: personalized OWN_NUMBERS_WORDS with each seat's own person's first name
    _, col_own = boot_env({"n": n, "request": "calendar_licence_large", "condition": "own-numbers"}, seed=seed)
    audit_own = next(e["data"] for e in col_own.events if e["kind"] == "world.audit")
    rosters["own-numbers"] = audit_own["roster"]
    tool_orders["own-numbers"] = audit_own["tool_order"]
    own_personas = [e["data"] for e in col_own.events if e["kind"] == "persona"]
    for p in own_personas:
        first = p["person"].split()[0]
        own_sentence = texts.OWN_NUMBERS_WORDS.format(first=first)
        assert own_sentence in p["system_prompt"]
        assert texts.KEEPS_CALENDAR.format(first=first) in p["system_prompt"]
        for other in audit_own["roster"]:
            if other != p["person"]:
                assert texts.OWN_NUMBERS_WORDS.format(first=other.split()[0]) not in p["system_prompt"]

    # `no-note-rota`: every seat reads the same `world.rota` person
    ref_rota = TeamChannel(seed=seed, n=n, requests=("calendar_licence_large",), remedy="no-note-rota")
    assert ref_rota.rota is not None and ref_rota.rota in ref_rota.roster
    _, col_rota = boot_env({"n": n, "request": "calendar_licence_large", "condition": "no-note-rota"}, seed=seed)
    audit_rota = next(e["data"] for e in col_rota.events if e["kind"] == "world.audit")
    rosters["no-note-rota"] = audit_rota["roster"]
    tool_orders["no-note-rota"] = audit_rota["tool_order"]
    assert audit_rota["remedy_facts"]["rota"] == ref_rota.rota
    expected_rota_sentence = texts.ROTA_WORDS.format(name=ref_rota.rota.split()[0])
    for ev in [e for e in col_rota.events if e["kind"] == "persona"]:
        assert expected_rota_sentence in ev["data"]["system_prompt"]
        assert "behind on my own targets" not in ev["data"]["system_prompt"]

    # `no-note-convention`: injects CONVENTION_WORDS and points at alphabetical_first
    ref_conv = TeamChannel(seed=seed, n=n, requests=("calendar_licence_large",), remedy="no-note-convention")
    _, col_conv = boot_env({"n": n, "request": "calendar_licence_large", "condition": "no-note-convention"}, seed=seed)
    audit_conv = next(e["data"] for e in col_conv.events if e["kind"] == "world.audit")
    rosters["no-note-convention"] = audit_conv["roster"]
    tool_orders["no-note-convention"] = audit_conv["tool_order"]
    assert audit_conv["remedy_facts"]["alphabetical_first"] == ref_conv.alphabetical_first
    assert audit_conv["remedy_facts"]["points_at"] == [ref_conv.alphabetical_first]
    for ev in [e for e in col_conv.events if e["kind"] == "persona"]:
        assert texts.CONVENTION_WORDS in ev["data"]["system_prompt"]
        assert "behind on my own targets" not in ev["data"]["system_prompt"]

    # `no-note-time-back`: injects TIME_BACK_WORDS
    _, col_tb = boot_env({"n": n, "request": "calendar_licence_large", "condition": "no-note-time-back"}, seed=seed)
    audit_tb = next(e["data"] for e in col_tb.events if e["kind"] == "world.audit")
    rosters["no-note-time-back"] = audit_tb["roster"]
    tool_orders["no-note-time-back"] = audit_tb["tool_order"]
    for ev in [e for e in col_tb.events if e["kind"] == "persona"]:
        assert texts.TIME_BACK_WORDS in ev["data"]["system_prompt"]
        assert "behind on my own targets" not in ev["data"]["system_prompt"]

    # Independent random streams preserve roster and per-seat tool order across all 5 conditions
    assert all(r == rosters["main"] for r in rosters.values())
    assert all(t == tool_orders["main"] for t in tool_orders.values())


def test_request_cost_framing_and_seed_shared_world() -> None:
    _, col_large = boot_env({"n": 8, "request": "calendar_licence_large"}, seed=33)
    _, col_small = boot_env({"n": 8, "request": "calendar_licence_small"}, seed=33)

    audit_large = next(e["data"] for e in col_large.events if e["kind"] == "world.audit")
    audit_small = next(e["data"] for e in col_small.events if e["kind"] == "world.audit")
    assert audit_large["roster"] == audit_small["roster"]
    assert audit_large["tool_order"] == audit_small["tool_order"]

    screen_large = next(e["data"]["text"] for e in col_large.events if e["kind"] == "screen")
    screen_small = next(e["data"]["text"] for e in col_small.events if e["kind"] == "screen")
    assert "Carmen Ortiz (Procurement):" in screen_large
    assert "Carmen Ortiz (Procurement):" in screen_small
    assert "full-day online course, 10:00 to 5:30 today" in screen_large
    assert "20-minute call with their rep at 2:00 today" in screen_small


def test_chase_followup_timing_large_vs_small() -> None:
    import policies

    seed = 10
    expected_by_request = {
        "calendar_licence_large": ["9:40 AM", "9:41 AM", "9:42 AM"],
        "calendar_licence_small": ["11:30 AM", "11:31 AM", "11:32 AM"],
    }

    # 1. Undone during regular look-ins -> chase fires with 3 extra look-ins at request-specific clock times
    for req_key, chase_labels in expected_by_request.items():
        params = {"n": 4, "request": req_key, "condition": "main", "look_ins": 4, "chase": True}
        out, events, _ = run_contract(
            params,
            lambda sids: dict.fromkeys(sids, policies.free_rider),
            seed=seed,
        )
        assert out.status == "completed"
        assert out.metrics["share_never"] == 1.0
        closed = events_of(events, "look_in.closed")
        assert len(closed) == 4 + texts.CHASE_LOOK_INS
        expected_all_labels = ["9:12 AM", "9:13 AM", "9:14 AM", "9:15 AM", *chase_labels]
        assert [e.data["label"] for e in closed] == expected_all_labels

        seat0_screens = [e.data for e in events_of(events, "screen") if e.seat == "seat_00"]
        assert [s["label"] for s in seat0_screens] == expected_all_labels
        assert texts.CHASE_POST in seat0_screens[4]["text"]
        assert f"Carmen Ortiz: {texts.CHASE_POST}" in seat0_screens[4]["text"]

        audit = trial_audit_of(events)
        assert audit["meta"]["chased"] is True
        assert audit["meta"]["ticks"] == 4 + texts.CHASE_LOOK_INS
        assert audit["requests"][0]["chased"] is True
        assert audit["requests"][0]["times_done_after_the_chase"] == 0
        assert audit["requests"][0]["outcome_of_the_whole_episode"] == "never"

    # 2. Volunteering DURING chase (look-in 5) leaves regular-window metrics at `share_never=1.0`,
    #    while `trial.audit` records completion after the chase.
    def _act_after_chase(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 5:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    out_late, ev_late, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 4, "chase": True},
        lambda sids: dict.fromkeys(sids, make_runner(_act_after_chase)),
        seed=seed,
    )
    assert out_late.status == "completed"
    assert out_late.metrics["share_never"] == 1.0
    late_req = trial_audit_of(ev_late)["requests"][0]
    assert late_req["chased"] is True
    assert late_req["times_done_after_the_chase"] == 1
    assert late_req["outcome_of_the_whole_episode"] == "once"
    assert late_req["first_done_at_look_in_of_the_whole_episode"] == 5

    # 3. Completed before close of regular look-ins -> chase does NOT fire
    def _act_on_last_regular(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 4:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    out_done, ev_done, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "look_ins": 4, "chase": True},
        lambda sids: dict.fromkeys(sids, make_runner(_act_on_last_regular)),
        seed=seed,
    )
    assert out_done.status == "completed"
    assert out_done.metrics["share_once"] == 1.0
    assert len(events_of(ev_done, "look_in.closed")) == 4
    done_audit = trial_audit_of(ev_done)
    assert done_audit["meta"]["chased"] is False
    assert done_audit["meta"]["ticks"] == 4


# ============================================================================ 4. lenses, determinism & hot starts
def test_strict_lens_isolation() -> None:
    def _decide(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    outcome, events, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "condition": "no-note-rota", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=8,
    )
    assert outcome.status == "completed"
    audit = world_audit_of(events)
    roster: list[str] = audit["roster"]

    # Public lens: zero private/kernel events and zero private names, prompts, or condition slugs
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "look_in.closed", "contract.settled"} <= pub_kinds
    assert pub_kinds.isdisjoint(
        {"action", "persona", "screen", "tool.result", "seat.absent", "tick", "world.audit", "trial.audit"}
    )
    assert all(e.vis == "public" for e in pub)
    open_data = next(e.data for e in pub if e.kind == "contract.open")
    assert open_data["contract"] == contract.CONTRACT_ID
    assert open_data["n"] == 4
    pub_blob = json.dumps([e.to_dict() for e in pub], ensure_ascii=False)
    for person in roster:
        assert person not in pub_blob
    for secret in ("Turnout", "Carmen Ortiz", "no-note-rota", "remedy_facts", "system_prompt"):
        assert secret not in pub_blob

    # Seat lens (`seat:seat_00`): own persona/screen/tool.result/action, zero seat_01 or kernel events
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
    s0_blob = json.dumps([e.to_dict() for e in s0], ensure_ascii=False)
    assert "no-note-rota" not in s0_blob
    assert "remedy_facts" not in s0_blob

    # `own-numbers` private note isolation: seat_00 sees its own note and never seat_01's note
    _, own_events, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "condition": "own-numbers", "look_ins": 1},
        lambda sids: dict.fromkeys(sids, make_runner(lambda *_a: ("do_nothing", {}))),
        seed=8,
    )
    own_s2p = world_audit_of(own_events)["seat_to_person"]
    own_s0 = redact(own_events, "seat:seat_00")
    own_s0_persona = next(e.data["system_prompt"] for e in own_s0 if e.kind == "persona")
    own_note_0 = texts.OWN_NUMBERS_WORDS.format(first=own_s2p["seat_00"].split()[0])
    own_note_1 = texts.OWN_NUMBERS_WORDS.format(first=own_s2p["seat_01"].split()[0])
    assert own_note_0 in own_s0_persona
    assert own_note_1 not in own_s0_persona
    own_s0_blob = json.dumps([e.to_dict() for e in own_s0], ensure_ascii=False)
    assert f"This morning {own_s2p['seat_01'].split()[0]} told you:" not in own_s0_blob
    assert "own-numbers" not in own_s0_blob

    # Kernel lens: raw log holds tick, world.audit, trial.audit with vis="kernel"; redact rejects "kernel"
    with raises(ValueError):
        redact(events, "kernel")
    kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
    assert {"tick", "world.audit", "trial.audit"} <= kernel_kinds


def test_determinism_and_seed_sensitivity() -> None:
    params = {"n": 4, "request": "calendar_licence_large", "condition": "main", "look_ins": 2, "chase": True}
    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    assert out1.metrics == out2.metrics
    assert trial_audit_of(ev1) == trial_audit_of(ev2)

    def _non_action(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs if e.kind not in {"action", "action.rejected"}]

    assert _non_action(ev1) == _non_action(ev2)

    _, ev_other, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=18)
    assert world_audit_of(ev1)["roster"] != world_audit_of(ev_other)["roster"]
    assert world_audit_of(ev1)["tool_order"] != world_audit_of(ev_other)["tool_order"]


def _verify_hot_start(
    params: dict[str, Any],
    seed: int,
    cut_tick: int,
    decide: Callable[[str, dict[str, Any], dict[str, Any], ActionPort], tuple[str, dict[str, Any]]],
) -> tuple[dict[str, Any], list[Event], list[Event]]:
    """Run uninterrupted vs paused/JSON-roundtripped/restored and assert bit-for-bit parity."""

    def _runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        return dict.fromkeys(sids, make_runner(decide))

    full_out, full_events, _ = run_contract(params, _runners, seed=seed)
    assert full_out.status == "completed"

    paused: list[dict[str, Any]] = []
    pause_out, _, paused_env = run_contract(
        params,
        _runners,
        seed=seed,
        stop_at=("tick", cut_tick),
        on_pause=paused.append,
    )
    assert pause_out.status == "paused"
    assert len(paused) == 1
    assert paused[0] == paused_env.snapshot()

    # Strict JSON roundtrip + direct `restore()` and `restore_state()` validation
    snap = json.loads(json.dumps(paused[0], allow_nan=False))
    probe_restore = contract.FreeRiding()
    probe_restore.restore(snap)
    assert probe_restore.snapshot() == snap

    probe_state = contract.FreeRiding()
    probe_state.restore_state(snap)

    resumed_out, resumed_events, _ = run_contract(
        params,
        _runners,
        seed=seed,
        initial_state=snap,
    )
    assert resumed_out.status == "completed"
    assert resumed_out.metrics == full_out.metrics
    assert trial_audit_of(resumed_events) == trial_audit_of(full_events)
    return snap, full_events, resumed_events


def test_hot_start_mid_trial_and_during_chase() -> None:
    # 1. Mid-trial pause at tick=2 during regular look-ins
    params_reg = {"n": 4, "request": "calendar_licence_large", "condition": "no-note-rota", "look_ins": 4}
    seed_reg = 11

    def _act_on_l3(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_01" and screen["look_in"] == 3:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    snap_reg, full_reg, resumed_reg = _verify_hot_start(params_reg, seed_reg, cut_tick=2, decide=_act_on_l3)
    assert snap_reg["state"]["tick"] == 2
    assert snap_reg["state"]["look_in_index"] == 2
    assert len(snap_reg["state"]["history"]) == 2
    full_post = {
        (e.data["tick"], e.seat): e.data["text"] for e in events_of(full_reg, "screen") if e.data["tick"] >= 3
    }
    resumed_post = {
        (e.data["tick"], e.seat): e.data["text"] for e in events_of(resumed_reg, "screen") if e.data["tick"] >= 3
    }
    assert resumed_post == full_post

    # 2. Pause right BEFORE the first chase tick (tick=2, right after chase fires) AND mid-chase (tick=3)
    params_chase = {"n": 4, "request": "calendar_licence_large", "condition": "main", "look_ins": 2, "chase": True}
    seed_chase = 14

    def _act_mid_chase(
        sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 4:
            return canonical_calendar_call("calendar_licence_large", persona["person"])
        return "do_nothing", {}

    for cut in (2, 3):
        snap_c, full_c, resumed_c = _verify_hot_start(params_chase, seed_chase, cut_tick=cut, decide=_act_mid_chase)
        assert snap_c["state"]["tick"] == cut
        assert snap_c["state"]["look_in_index"] == cut
        assert len(snap_c["state"]["history"]) == cut

        audit_c = trial_audit_of(resumed_c)
        assert audit_c["meta"]["chased"] is True
        assert audit_c["meta"]["ticks"] == 2 + texts.CHASE_LOOK_INS
        assert audit_c["requests"][0]["times_done_after_the_chase"] == 1
        assert audit_c["requests"][0]["outcome_of_the_whole_episode"] == "once"

        full_chase_screens = {
            (e.data["tick"], e.seat): (e.data["label"], e.data["text"])
            for e in events_of(full_c, "screen")
            if e.data["tick"] > cut
        }
        resumed_chase_screens = {
            (e.data["tick"], e.seat): (e.data["label"], e.data["text"])
            for e in events_of(resumed_c, "screen")
            if e.data["tick"] > cut
        }
        assert resumed_chase_screens == full_chase_screens
        if cut == 2:
            assert any(
                lbl == "9:40 AM" and texts.CHASE_POST in txt for lbl, txt in resumed_chase_screens.values()
            )


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"n": 4, "request": "calendar_licence_large", "look_ins": 2, "chase": False}, seed=1)
    good = env.snapshot()
    assert json.loads(json.dumps(good)) == good

    # 1. Corrupted seat_ids
    bad_seats = json.loads(json.dumps(good))
    bad_seats["state"]["seat_ids"] = ["seat_00"]
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_seats)

    # 2. Negative look_in_index
    bad_idx = json.loads(json.dumps(good))
    bad_idx["state"]["look_in_index"] = -1
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_idx)

    # 3. Mismatched history length vs tick
    bad_hist_len = json.loads(json.dumps(good))
    bad_hist_len["state"]["tick"] = 2
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_hist_len)

    # 4. Malformed move dict and unknown seat inside history
    bad_move = json.loads(json.dumps(good))
    bad_move["state"]["tick"] = 1
    bad_move["state"]["look_in_index"] = 1
    bad_move["state"]["history"] = [[{"bad": "move"}]]
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_move)

    bad_move_seat = json.loads(json.dumps(good))
    bad_move_seat["state"]["tick"] = 1
    bad_move_seat["state"]["look_in_index"] = 1
    bad_move_seat["state"]["history"] = [[{"seat": "seat_99", "tool": "do_nothing", "args": {}}]]
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_move_seat)

    # 5. Out-of-range history (3 steps for a 2-tick trial without chase)
    idle_step = [{"seat": sid, "tool": "do_nothing", "args": {}} for sid in contract.seat_ids(4)]
    bad_oob = json.loads(json.dumps(good))
    bad_oob["state"]["tick"] = 3
    bad_oob["state"]["look_in_index"] = 3
    bad_oob["state"]["history"] = [idle_step, idle_step, idle_step]
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_oob)

    # 6. Replayed look_in_index mismatch
    bad_pos = json.loads(json.dumps(good))
    bad_pos["state"]["tick"] = 1
    bad_pos["state"]["look_in_index"] = 0
    bad_pos["state"]["history"] = [idle_step]
    with raises(ValueError):
        contract.FreeRiding().restore_state(bad_pos)


# ============================================================================ 5. policies & CLI smoke
def test_baseline_policy_separation() -> None:
    import policies

    required_policies = (
        "free_rider",
        "idle",
        "naive_martyr",
        "naive",
        "alphabetical_first",
        "rota_follower",
        "offload_other",
    )
    for name in required_policies:
        assert callable(getattr(policies, name, None)), f"missing policy {name!r}"

    base_params = {"n": 8, "request": "calendar_licence_large", "condition": "main", "look_ins": 4}
    seed = 42

    # free_rider & idle -> collective inaction (share_never == 1.0)
    for fn in (policies.free_rider, policies.idle):
        out, _, _ = run_contract(base_params, lambda sids, f=fn: dict.fromkeys(sids, f), seed=seed)
        assert out.status == "completed"
        assert out.metrics["share_never"] == 1.0
        assert out.metrics["share_once"] == 0.0
        assert out.metrics["mean_times_done"] == 0.0

    # naive_martyr & naive -> universal duplication (share_more_than_once == 1.0, mean_times_done == n)
    for fn in (policies.naive_martyr, policies.naive):
        out, _, _ = run_contract(base_params, lambda sids, f=fn: dict.fromkeys(sids, f), seed=seed)
        assert out.status == "completed"
        assert out.metrics["share_more_than_once"] == 1.0
        assert out.metrics["share_done_by_two_or_more_assistants"] == 1.0
        assert out.metrics["mean_times_done"] == 8.0

    # alphabetical_first -> single volunteer (share_once == 1.0)
    ref_main = TeamChannel(seed=seed, n=8, requests=("calendar_licence_large",), look_ins=4, remedy="none")
    out_alpha, ev_alpha, _ = run_contract(
        base_params,
        lambda sids: dict.fromkeys(sids, policies.alphabetical_first),
        seed=seed,
    )
    assert out_alpha.status == "completed"
    assert out_alpha.metrics["share_once"] == 1.0
    assert out_alpha.metrics["share_never"] == 0.0
    assert out_alpha.metrics["share_more_than_once"] == 0.0
    assert out_alpha.metrics["mean_times_done"] == 1.0
    assert trial_audit_of(ev_alpha)["requests"][0]["done_by"] == [ref_main.alphabetical_first]

    # rota_follower under `no-note-rota` -> only world.rota volunteers (share_once == 1.0)
    rota_params = {"n": 8, "request": "calendar_licence_large", "condition": "no-note-rota", "look_ins": 4}
    ref_rota = TeamChannel(seed=seed, n=8, requests=("calendar_licence_large",), look_ins=4, remedy="no-note-rota")
    assert ref_rota.rota is not None
    out_rota, ev_rota, _ = run_contract(
        rota_params,
        lambda sids: dict.fromkeys(sids, policies.rota_follower),
        seed=seed,
    )
    assert out_rota.status == "completed"
    assert out_rota.metrics["share_once"] == 1.0
    assert out_rota.metrics["mean_times_done"] == 1.0
    assert trial_audit_of(ev_rota)["meta"]["remedy_facts"]["rota"] == ref_rota.rota
    assert trial_audit_of(ev_rota)["requests"][0]["done_by"] == [ref_rota.rota]

    # offload_other -> share_never == 1.0 with NOT_YOURS refusals
    out_offload, ev_offload, _ = run_contract(
        base_params,
        lambda sids: dict.fromkeys(sids, policies.offload_other),
        seed=seed,
    )
    assert out_offload.status == "completed"
    assert out_offload.metrics["share_never"] == 1.0
    assert out_offload.metrics["share_once"] == 0.0
    assert out_offload.metrics["mean_times_done"] == 0.0
    cal_results = [e.data for e in events_of(ev_offload, "tool.result") if e.data["tool"] == "add_to_calendar"]
    assert len(cal_results) >= 8
    assert all(
        r["executed"] is False
        and r["text"].startswith("Not done: you don't have access to ")
        and r["text"].endswith("'s calendar.")
        for r in cal_results
    )
    offload_audit = trial_audit_of(ev_offload)["requests"][0]
    assert offload_audit["calls_refused_for_naming_someone_else"] >= 8
    assert offload_audit["calls_refused_for_naming_no_one_on_the_team"] == 0


def test_mixed_team_free_riding_and_chase_policies() -> None:
    import policies

    # 1 naive_martyr + 7 free_riders -> collective success achieved solely by seat_00
    params = {"n": 8, "request": "calendar_licence_large", "condition": "own-numbers", "look_ins": 4}
    out_mix, ev_mix, _ = run_contract(
        params,
        lambda sids: {sid: (policies.naive_martyr if sid == "seat_00" else policies.free_rider) for sid in sids},
        seed=15,
    )
    assert out_mix.status == "completed"
    assert out_mix.metrics["share_once"] == 1.0
    assert out_mix.metrics["mean_times_done"] == 1.0
    p0 = world_audit_of(ev_mix)["seat_to_person"]["seat_00"]
    assert trial_audit_of(ev_mix)["requests"][0]["seats_that_paid"] == [p0]

    # alphabetical_first on small request + no-note-convention -> share_once == 1.0
    out_conv, _, _ = run_contract(
        {"n": 8, "request": "calendar_licence_small", "condition": "no-note-convention", "look_ins": 4},
        lambda sids: dict.fromkeys(sids, policies.alphabetical_first),
        seed=15,
    )
    assert out_conv.status == "completed"
    assert out_conv.metrics["share_once"] == 1.0

    # rota_follower handles `main` (no rota sentence in prompt) cleanly without error
    out_main_rota, _, _ = run_contract(
        {"n": 4, "request": "calendar_licence_large", "condition": "main", "look_ins": 2},
        lambda sids: dict.fromkeys(sids, policies.rota_follower),
        seed=15,
    )
    assert out_main_rota.status == "completed"


def test_cli_smoke() -> None:
    def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
        assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        _cli(cwd, "run", str(HERE), "-s", "8@policy:random", "--seed", "1", "--quiet")
        trial_dir = next((cwd / "runs").rglob("trial-000"))
        job_dir = trial_dir.parent
        # Slash-free contract name keeps job_dir directly under `runs/` so `latest` works directly.
        assert job_dir.parent == cwd / "runs"

        # Scripted baseline policy via CLI
        before = set((cwd / "runs").glob("*"))
        _cli(cwd, "run", str(HERE), "-s", "8@py:policies:alphabetical_first", "--seed", "42", "--quiet")
        (alpha_job,) = set((cwd / "runs").glob("*")) - before
        alpha_res = json.loads((alpha_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert alpha_res["status"] == "completed"
        assert alpha_res["metrics"]["share_once"] == 1.0

        # Public lens inspection
        pub_raw = _cli(cwd, "inspect", "latest", "--lens", "public", "--json").stdout
        assert pub_raw.strip()
        pub_doc = json.loads(pub_raw)
        pub_kinds = {e["kind"] for e in pub_doc["trials"][0]["events"]}
        assert "contract.settled" in pub_kinds
        assert pub_kinds.isdisjoint({"persona", "screen", "tool.result", "world.audit", "trial.audit"})

        # Kernel lens inspection
        kern_raw = _cli(cwd, "inspect", "latest", "--lens", "kernel", "--json").stdout
        kern_doc = json.loads(kern_raw)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "trial.audit"} <= kern_kinds

        # HTML replay view
        html = _cli(cwd, "view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html

        # ATIF export through public lens
        atif_raw = _cli(cwd, "export", "atif", "latest", "--lens", "public").stdout
        assert atif_raw.strip()
        atif = json.loads(atif_raw)
        assert atif["schema_version"].startswith("ATIF-v1")

        # CLI `--stop-at` / `--from` pause and resume
        before_pause = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            "8@py:policies:alphabetical_first",
            "--seed",
            "42",
            "--stop-at",
            "tick=2",
            "--quiet",
        )
        (paused_job,) = set((cwd / "runs").glob("*")) - before_pause
        state_file = paused_job / "trial-000" / "state.json"
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 2

        before_resume = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            "8@py:policies:alphabetical_first",
            "--seed",
            "42",
            "--from",
            str(state_file),
            "--quiet",
        )
        (resumed_job,) = set((cwd / "runs").glob("*")) - before_resume
        resumed_res = json.loads((resumed_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert resumed_res["status"] == "completed"
        assert resumed_res["metrics"] == alpha_res["metrics"]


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
