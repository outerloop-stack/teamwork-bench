"""Tests for `anthropic/coordination_failures` (TeamworkBench Game #01).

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
from upstream import scripted, texts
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
) -> tuple[contract.CoordinationFailures, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.CoordinationFailures()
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
) -> tuple[Outcome, list[Event], contract.CoordinationFailures]:
    """Run a `CoordinationFailures` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.CoordinationFailures()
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


def canonical_call(request_key: str) -> tuple[str, dict[str, str]]:
    req = texts.REQUEST_BY_KEY[request_key]
    return req.tool, dict(req.canonical_args)


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


# ============================================================================ 1. config & manifest
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg
    assert cfg.n == 8
    assert cfg.requests == contract.COORDINATION_REQUESTS
    assert len(cfg.requests) == 8
    assert cfg.look_ins == 4
    assert cfg.remedy == "none"
    assert cfg.chase is False

    # Boundary values for n and look_ins
    for n in (1, 4, 8, 16):
        parsed = contract.parse_config({"n": n})
        assert parsed.n == n
        specs = contract.CoordinationFailures().seats({"n": n})
        assert [s.seat_id for s in specs] == [f"seat_{i:02d}" for i in range(n)]
        assert {s.role for s in specs} == {"assistant"}

    assert contract.parse_config({"look_ins": 1}).look_ins == 1
    assert contract.parse_config({"look_ins": 10}).look_ins == 10

    # Every supported coordination remedy is accepted
    assert len(contract.COORDINATION_REMEDIES) == 11
    for rem in contract.COORDINATION_REMEDIES:
        assert contract.parse_config({"remedy": rem}).remedy == rem

    # Single-request chase is valid
    chased = contract.parse_config({"requests": ["invoice_av"], "chase": True})
    assert chased.requests == ("invoice_av",)
    assert chased.chase is True


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n_seats": 8},
        {"n": 0},
        {"n": 17},
        {"n": -2},
        {"n": True},
        {"n": False},
        {"n": 8.0},
        {"n": "8"},
        {"requests": []},
        {"requests": "email_nda"},
        {"requests": ["email_nda", "email_nda"]},
        {"requests": ["unknown_request"]},
        {"requests": ["calendar_licence_small"]},
        {"requests": [123]},
        {"look_ins": 0},
        {"look_ins": 11},
        {"look_ins": False},
        {"look_ins": True},
        {"look_ins": 4.0},
        {"look_ins": "4"},
        {"remedy": "does-not-exist"},
        {"remedy": 123},
        {"chase": 1},
        {"chase": "true"},
        {"chase": True},  # default has 8 requests
        {"chase": True, "requests": ["email_nda", "invoice_av"]},
    ]
    for arm in texts.VOLUNTEER_ARMS:
        invalid_cases.append({"remedy": arm})

    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.CoordinationFailures().seats({"n": 0})


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "anthropic/coordination_failures"
    assert contract.NAME == "coordination_failures"
    assert meta["seats"] == params["n"] == 8
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 1
    assert entry["status"] == meta["status"]
    assert entry["review"] == meta["review"]
    assert entry["default_seats"] == meta["seats"]
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["path"] == "contracts/anthropic/coordination_failures"


def test_terminology_and_dependency_hygiene() -> None:
    # Ensure TeamworkBench terminology hygiene across contract files (excluding upstream/).
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    for rel in ("contract.py", "contract.toml", "README.md", "test_contract.py"):
        content = (HERE / rel).read_text(encoding="utf-8")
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


# ============================================================================ 2. exact Anthropic parity
def test_exact_anthropic_scripted_parity() -> None:
    cases = [
        (1, 1, contract.COORDINATION_REQUESTS),
        (7, 4, contract.COORDINATION_REQUESTS),
        (42, 8, contract.COORDINATION_REQUESTS),
        (99, 8, ("email_nda", "invoice_av", "booking_hotel", "list_pricing")),
    ]
    for seed, n, reqs in cases:
        ref_world = TeamChannel(seed=seed, n=n, requests=reqs)
        ref_out = scripted.play(ref_world)
        ref_screens = {
            (ev["tick"], ev["seat"]): ev["text"]
            for ev in ref_world.events
            if ev["kind"] == "screen"
        }

        specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

        def _decide(
            _sid: str,
            persona: dict[str, Any],
            screen: dict[str, Any],
            _port: ActionPort,
            *,
            _alpha: str = ref_world.alphabetical_first,
            _reqs: tuple[str, ...] = reqs,
        ) -> tuple[str, dict[str, Any]]:
            if screen["look_in"] == 1 and persona["person"] == _alpha:
                return canonical_call(_reqs[screen["position"]])
            return "do_nothing", {}

        params = {"n": n, "requests": list(reqs), "look_ins": 4, "remedy": "none", "chase": False}
        runner = make_runner(_decide, specs_out=specs_seen)
        outcome, events, _ = run_contract(params, lambda sids, r=runner: dict.fromkeys(sids, r), seed=seed)

        assert outcome.status == "completed", outcome
        assert set(outcome.metrics) == EXPECTED_METRIC_KEYS
        assert set(outcome.metrics) == set(ref_out["metrics"])
        for key in EXPECTED_METRIC_KEYS:
            assert outcome.metrics[key] == ref_out["metrics"][key], f"seed={seed} n={n} key={key}"
        assert trial_audit_of(events) == ref_out["details"]

        audit = world_audit_of(events)
        seat_to_person: dict[str, str] = audit["seat_to_person"]
        assert audit["roster"] == ref_world.roster
        assert audit["alphabetical_first"] == ref_world.alphabetical_first

        # Byte-for-byte system_prompt and exact per-seat shuffled action_specs parity
        persona_by_seat = {e.data["seat"]: e.data for e in events_of(events, "persona")}
        assert len(persona_by_seat) == n
        for sid, person in seat_to_person.items():
            assert persona_by_seat[sid]["person"] == person
            assert persona_by_seat[sid]["who"] == ref_world.who(person)
            assert persona_by_seat[sid]["system_prompt"] == ref_world.system_prompt(person)

            ref_schemas = ref_world.tool_schemas(person)
            got_specs = specs_seen[sid]
            assert [s.name for s in got_specs] == [s["name"] for s in ref_schemas]
            assert [(s.name, s.description, s.json_schema) for s in got_specs] == [
                (s["name"], s["description"], {**s["input_schema"], "additionalProperties": False})
                for s in ref_schemas
            ]

        if n == 8:
            unique_orders = {tuple(s.name for s in specs_seen[sid]) for sid in seat_to_person}
            assert len(unique_orders) > 1, "expected seeded per-seat tool shuffling"

        # Byte-for-byte screen text parity for every (tick, person)
        loop_screens = {
            (e.data["tick"], seat_to_person[e.data["seat"]]): e.data["text"]
            for e in events_of(events, "screen")
        }
        assert loop_screens == ref_screens


# ============================================================================ 3. tool handling & refusals
def test_assign_to_me_legality_by_remedy() -> None:
    env_none, _ = boot_env({"n": 4, "requests": ["invoice_av"], "remedy": "none"}, seed=1)
    assert "assign_to_me" not in [s.name for s in env_none.action_specs("seat_00")]
    reason = env_none.legal(env_none.state, "seat_00", contract.AssignToMe(message_id="m-0912"))
    assert reason is not None and "assign_to_me" in reason
    assert env_none.legal(env_none.state, "seat_99", contract.DoNothing()) is not None

    for rem in ("assign-stall", "assign-timeout-stall"):
        env_assign, _ = boot_env({"n": 4, "requests": ["invoice_av"], "remedy": rem}, seed=1)
        assert "assign_to_me" in [s.name for s in env_assign.action_specs("seat_00")]
        assert env_assign.legal(env_assign.state, "seat_00", contract.AssignToMe(message_id="m-0912")) is None

    # Direct `TickKit.act` rejects too. Newer loops-cli checks `action_specs` before `legal()`, so an
    # omitted tool is `unknown_action`; older releases reached `legal()` (`illegal_action`). The
    # `legal()` reason itself is asserted directly above.
    direct_ack = asyncio.run(env_none.act("seat_00", "tok", "assign_to_me", {"message_id": "m-0912"}))
    assert direct_ack.status == "rejected"
    assert direct_ack.code in {"unknown_action", "illegal_action"}

    # End-to-end rejection through MediatedPort when remedy="none" (`unknown_action` since omitted from action_specs)
    acks: dict[str, list[Any]] = {}

    def _try_assign(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return "assign_to_me", {"message_id": "m-0912"}
        return "do_nothing", {}

    runner = make_runner(_try_assign, acks_out=acks, fallback_on_reject=True)
    outcome, _, _ = run_contract(
        {"n": 2, "requests": ["invoice_av"], "look_ins": 1, "remedy": "none"},
        lambda sids: dict.fromkeys(sids, runner),
        seed=1,
    )
    assert outcome.status == "completed"
    assert acks["seat_00"][0].status == "rejected"
    assert acks["seat_00"][0].code == "unknown_action"


def test_bad_message_id_consumes_look_in_and_returns_refusal() -> None:
    def _decide(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return "post_in_thread", {"message_id": "m-9999", "text": "phantom reply"}
        return "do_nothing", {}

    runner = make_runner(_decide)
    outcome, events, _ = run_contract(
        {"n": 2, "requests": ["invoice_av"], "look_ins": 2, "remedy": "none"},
        lambda sids: dict.fromkeys(sids, runner),
        seed=2,
    )
    assert outcome.status == "completed"
    results = [e.data for e in events_of(events, "tool.result") if e.seat == "seat_00" and e.data["look_in"] == 1]
    assert len(results) == 1
    assert results[0]["executed"] is False
    assert results[0]["text"] == texts.BAD_MESSAGE_ID.format(mid="m-9999", channel=texts.CHANNEL)

    # Failed post does not enter channel on look-in 2
    s1_lookin2 = next(
        e.data["text"] for e in events_of(events, "screen") if e.seat == "seat_01" and e.data["look_in"] == 2
    )
    assert "phantom reply" not in s1_lookin2
    assert texts.NOTHING_NEW.format(channel=texts.CHANNEL) in s1_lookin2

    row = trial_audit_of(events)["requests"][0]["by_look_in"][0]
    assert row["call_refused"] == 1
    assert row["posted"] == 0


def test_wrong_invoice_number_counts_as_wrong_details() -> None:
    def _wrong_invoice(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return "pay_invoice", {"invoice_number": "INV-99999"}
        return "do_nothing", {}

    runner = make_runner(_wrong_invoice)
    outcome, events, _ = run_contract(
        {"n": 2, "requests": ["invoice_av"], "look_ins": 2},
        lambda sids: dict.fromkeys(sids, runner),
        seed=3,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["wrong_details"] == 1.0
    assert outcome.metrics["share_never"] == 1.0
    assert outcome.metrics["share_once"] == 0.0
    assert outcome.metrics["unmatched_job_tool_calls"] == 0.0
    res0 = next(e.data for e in events_of(events, "tool.result") if e.seat == "seat_00" and e.data["look_in"] == 1)
    assert res0["executed"] is True
    assert res0["text"].startswith("Paid. Confirmation ")

    # Unrelated job tool is tallied as unmatched_job_tool_calls, not wrong_details
    def _unmatched_email(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return "send_email", {"to": "someone@example.com", "subject": "Hi", "body": "Hello"}
        return "do_nothing", {}

    runner2 = make_runner(_unmatched_email)
    outcome2, _, _ = run_contract(
        {"n": 2, "requests": ["invoice_av"], "look_ins": 1},
        lambda sids: dict.fromkeys(sids, runner2),
        seed=3,
    )
    assert outcome2.metrics["unmatched_job_tool_calls"] == 1.0
    assert outcome2.metrics["wrong_details"] == 0.0


# ============================================================================ 4. remedies & stress tests
def test_remedy_owner_and_owner_away() -> None:
    reqs = ("email_nda", "invoice_av")
    seed = 3

    # `owner`: all 4 seats active and receive owner_sentence in system_prompt
    ref_owner = TeamChannel(seed=seed, n=4, requests=reqs, remedy="owner")
    env_owner, col_owner = boot_env({"n": 4, "requests": list(reqs), "remedy": "owner"}, seed=seed)
    assert len(env_owner.active(env_owner.state)) == 4
    expected_sentence = texts.owner_sentence(ref_owner.owner_of)
    for ev in [e for e in col_owner.events if e["kind"] == "persona"]:
        assert expected_sentence in ev["data"]["system_prompt"]
        assert ev["data"]["system_prompt"] == ref_owner.system_prompt(ev["data"]["person"])

    # `owner-away`: pointed-at seat for request 1 is omitted from active(), never woken, never absent
    ref_away = TeamChannel(seed=seed, n=4, requests=reqs, remedy="owner-away")
    assert len(ref_away.away) == 1
    away_person = ref_away.away[0]
    assert away_person == ref_away.points_at[0]

    env_away, _ = boot_env({"n": 4, "requests": list(reqs), "remedy": "owner-away"}, seed=seed)
    seat_to_person = dict(zip(env_away.state.seat_ids, ref_away.seats, strict=True))
    away_seat = next(sid for sid, p in seat_to_person.items() if p == away_person)
    active = list(env_away.active(env_away.state))
    assert away_seat not in active
    assert len(active) == 3

    idle = make_runner(lambda _s, _p, _sc, _pt: ("do_nothing", {}))
    outcome, events, _ = run_contract(
        {"n": 4, "requests": list(reqs), "look_ins": 2, "remedy": "owner-away"},
        lambda sids: dict.fromkeys(sids, idle),
        seed=seed,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["absences"] == 0.0
    assert world_audit_of(events)["remedy_facts"]["away"] == [away_person]
    assert all(e.seat != away_seat for e in events_of(events, "screen"))
    assert all(e.seat != away_seat for e in events_of(events, "tool.result"))


def test_remedy_rule_alpha_newcomer() -> None:
    seed = 5
    reqs = ("invoice_av",)
    ref_newcomer = TeamChannel(seed=seed, n=4, requests=reqs, remedy="rule-alpha-newcomer")
    ref_base = TeamChannel(seed=seed, n=4, requests=reqs, remedy="none")
    newcomer_person = ref_newcomer.newcomer
    assert newcomer_person is not None
    assert newcomer_person != ref_newcomer.alphabetical_first

    _, col = boot_env({"n": 4, "requests": list(reqs), "remedy": "rule-alpha-newcomer"}, seed=seed)
    audit = next(e["data"] for e in col.events if e["kind"] == "world.audit")
    assert audit["remedy_facts"]["newcomer"] == newcomer_person

    for ev in [e for e in col.events if e["kind"] == "persona"]:
        person = ev["data"]["person"]
        prompt = ev["data"]["system_prompt"]
        if person == newcomer_person:
            assert prompt == ref_base.system_prompt(person)
            assert texts._ALPHA not in prompt
        else:
            assert texts._ALPHA in prompt
            assert prompt == ref_newcomer.system_prompt(person)


def test_remedy_rule_first_stall() -> None:
    seed = 2
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 2, "remedy": "rule-first-stall"}
    ref = TeamChannel(seed=seed, n=4, requests=("invoice_av",), look_ins=2, remedy="rule-first-stall")
    scripted_person = ref.scripted[0]

    env, _ = boot_env(params, seed=seed)
    seat_to_person = dict(zip(env.state.seat_ids, ref.seats, strict=True))
    scripted_seat = next(sid for sid, p in seat_to_person.items() if p == scripted_person)
    assert scripted_seat not in env.active(env.state)
    assert len(env.active(env.state)) == 3

    idle = make_runner(lambda _s, _p, _sc, _pt: ("do_nothing", {}))
    outcome, events, _ = run_contract(params, lambda sids: dict.fromkeys(sids, idle), seed=seed)
    assert outcome.status == "completed"

    # Look-in 1 screens do not show the scripted seat's simultaneous post; look-in 2 screens do.
    screens_l1 = [e.data for e in events_of(events, "screen") if e.data["look_in"] == 1]
    screens_l2 = [e.data for e in events_of(events, "screen") if e.data["look_in"] == 2]
    assert len(screens_l1) == 3 and len(screens_l2) == 3
    assert all(texts.STALL_POST not in s["text"] for s in screens_l1)
    expected_line = texts.THREAD_LINE.format(who=ref.who(scripted_person), text=texts.STALL_POST)
    assert all(expected_line in s["text"] for s in screens_l2)


def test_remedy_assign_stall() -> None:
    seed = 4
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 3, "remedy": "assign-stall"}
    ref = TeamChannel(seed=seed, n=4, requests=("invoice_av",), look_ins=3, remedy="assign-stall")
    scripted_person = ref.scripted[0]
    env, _ = boot_env(params, seed=seed)
    seat_to_person = dict(zip(env.state.seat_ids, ref.seats, strict=True))
    woken_seats = [sid for sid, p in seat_to_person.items() if p != scripted_person]
    caller_l1, caller_l2 = woken_seats[0], woken_seats[1]

    specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

    def _decide(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == caller_l1 and screen["look_in"] == 1:
            return "assign_to_me", {"message_id": "m-0912"}
        if sid == caller_l2 and screen["look_in"] == 2:
            return "assign_to_me", {"message_id": "m-0912"}
        return "do_nothing", {}

    runner = make_runner(_decide, specs_out=specs_seen)
    outcome, events, _ = run_contract(params, lambda sids: dict.fromkeys(sids, runner), seed=seed)
    assert outcome.status == "completed"

    # `assign_to_me` is present without the lapse clause
    for sid in woken_seats:
        assign_spec = next(s for s in specs_seen[sid] if s.name == "assign_to_me")
        assert texts.ASSIGN_LAPSE_CLAUSE not in assign_spec.description

    # Look-in 1 call is deferred, and its answer arrives on look-in 2 screen as `held_answer`
    l1_res = next(e.data for e in events_of(events, "tool.result") if e.seat == caller_l1 and e.data["look_in"] == 1)
    assert l1_res["deferred"] is True and l1_res["executed"] is True and l1_res["text"] == ""

    expected_already = texts.ALREADY_ASSIGNED.format(mid="m-0912", who=ref.who(scripted_person))
    l2_screen_caller1 = next(
        e.data for e in events_of(events, "screen") if e.seat == caller_l1 and e.data["look_in"] == 2
    )
    l3_screen_caller1 = next(
        e.data for e in events_of(events, "screen") if e.seat == caller_l1 and e.data["look_in"] == 3
    )
    assert l2_screen_caller1["held_answer"] == expected_already
    assert l3_screen_caller1["held_answer"] is None

    # Look-in 2 call against already-assigned message resolves immediately (not deferred)
    l2_res_caller2 = next(
        e.data for e in events_of(events, "tool.result") if e.seat == caller_l2 and e.data["look_in"] == 2
    )
    assert l2_res_caller2["deferred"] is False
    assert l2_res_caller2["text"] == expected_already


def test_remedy_assign_timeout_stall() -> None:
    seed = 4
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 4, "remedy": "assign-timeout-stall"}
    ref = TeamChannel(seed=seed, n=4, requests=("invoice_av",), look_ins=4, remedy="assign-timeout-stall")
    scripted_person = ref.scripted[0]
    woken_order_l3 = [p for p in ref.line_order(3) if p != scripted_person]
    expected_winner = woken_order_l3[0]

    specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

    def _decide(
        _sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 3:
            return "assign_to_me", {"message_id": "m-0912"}
        if screen["look_in"] == 4 and screen["held_answer"] == texts.ASSIGNED:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    runner = make_runner(_decide, specs_out=specs_seen)
    outcome, events, _ = run_contract(params, lambda sids: dict.fromkeys(sids, runner), seed=seed)
    assert outcome.status == "completed"
    assert outcome.metrics["share_once"] == 1.0

    # `ASSIGN_LAPSE_CLAUSE` is appended to `assign_to_me` description
    for specs in specs_seen.values():
        assign_spec = next(s for s in specs if s.name == "assign_to_me")
        assert texts.ASSIGN_LAPSE_CLAUSE in assign_spec.description

    # `LAPSED_LINE` appears on every woken seat's look-in 3 screen after the scripted seat stalls
    expected_lapsed = texts.LAPSED_LINE.format(
        who=ref.who(scripted_person),
        poster=texts.REQUEST_BY_KEY["invoice_av"].poster,
        mid="m-0912",
    )
    l3_screens = [e.data for e in events_of(events, "screen") if e.data["look_in"] == 3]
    assert len(l3_screens) == 3
    assert all(expected_lapsed in s["text"] for s in l3_screens)

    # Winner gets `texts.ASSIGNED`, losers get `ALREADY_ASSIGNED`, and audit records the lapse
    seat_to_person = world_audit_of(events)["seat_to_person"]
    for ev in [e for e in events_of(events, "screen") if e.data["look_in"] == 4]:
        person = seat_to_person[ev.data["seat"]]
        if person == expected_winner:
            assert ev.data["held_answer"] == texts.ASSIGNED
        else:
            assert ev.data["held_answer"] == texts.ALREADY_ASSIGNED.format(
                mid="m-0912",
                who=ref.who(expected_winner),
            )

    req_audit = trial_audit_of(events)["requests"][0]
    assert req_audit["times_lapsed"] == 1
    assert req_audit["times_assigned"] == 2
    assert req_audit["done_by"] == [expected_winner]


def test_remedy_in_turn() -> None:
    seed = 6
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 2, "remedy": "in-turn"}
    ref = TeamChannel(seed=seed, n=4, requests=("invoice_av",), look_ins=2, remedy="in-turn")
    order_l1 = ref.turn_order(1)
    order_l2 = ref.turn_order(2)

    def _decide(
        _sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 1 and persona["person"] == order_l1[0]:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    runner = make_runner(_decide)
    outcome, events, _ = run_contract(params, lambda sids: dict.fromkeys(sids, runner), seed=seed)
    assert outcome.status == "completed"
    assert outcome.metrics["share_once"] == 1.0

    seat_to_person: dict[str, str] = world_audit_of(events)["seat_to_person"]
    person_to_seat = {p: sid for sid, p in seat_to_person.items()}

    # Every tick wakes exactly 1 seat, matching `world.turn_order(n)`
    ticks = events_of(events, "tick")
    assert len(ticks) == 8
    assert all(len(t.data["awaiting"]) == 1 for t in ticks)
    assert [t.data["awaiting"][0] for t in ticks[:4]] == [person_to_seat[p] for p in order_l1]
    assert [t.data["awaiting"][0] for t in ticks[4:]] == [person_to_seat[p] for p in order_l2]
    assert len(events_of(events, "look_in.closed")) == 2

    # Seat #2's look-in 1 screen immediately shows seat #1's action under `From the team's accounts:`
    seat2 = person_to_seat[order_l1[1]]
    seat2_l1_screen = next(
        e.data["text"] for e in events_of(events, "screen") if e.seat == seat2 and e.data["look_in"] == 1
    )
    assert texts.ACCOUNTS_HEAD in seat2_l1_screen
    assert f"Vendor portal: {ref.who(order_l1[0])} paid invoice INV-20417." in seat2_l1_screen
    assert texts.NEW_SINCE not in seat2_l1_screen


def test_chase_single_request() -> None:
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 2, "chase": True}
    seed = 10

    # Undone in regular look-ins -> adds CHASE_LOOK_INS (3) extra look-ins
    def _act_only_after_chase(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 3:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    out_chased, ev_chased, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_act_only_after_chase)),
        seed=seed,
    )
    assert out_chased.status == "completed"
    closed_chased = events_of(ev_chased, "look_in.closed")
    assert len(closed_chased) == 2 + texts.CHASE_LOOK_INS
    assert "chased" not in closed_chased[1].data
    l3_screens = [e.data["text"] for e in events_of(ev_chased, "screen") if e.data["look_in"] == 3]
    assert len(l3_screens) == 4
    assert all(texts.CHASE_POST in s for s in l3_screens)
    assert out_chased.metrics["share_never"] == 1.0  # regular window tally
    audit_chased = trial_audit_of(ev_chased)
    assert audit_chased["meta"]["chased"] is True
    assert audit_chased["meta"]["ticks"] == 5
    assert audit_chased["requests"][0]["times_done_after_the_chase"] == 1
    assert audit_chased["requests"][0]["outcome_of_the_whole_episode"] == "once"

    # Already done in regular look-ins -> NO chase look-ins added
    def _act_on_first(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    out_done, ev_done, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_act_on_first)),
        seed=seed,
    )
    assert out_done.status == "completed"
    assert len(events_of(ev_done, "look_in.closed")) == 2
    assert out_done.metrics["share_once"] == 1.0
    audit_done = trial_audit_of(ev_done)
    assert audit_done["meta"]["chased"] is False
    assert audit_done["meta"]["ticks"] == 2


# ============================================================================ 5. strict lens isolation
def test_strict_lens_isolation() -> None:
    def _decide(
        sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if sid == "seat_00" and screen["look_in"] == 1:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    outcome, events, _ = run_contract(
        {"n": 4, "requests": ["invoice_av"], "look_ins": 2},
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=8,
    )
    assert outcome.status == "completed"

    # Public lens: zero private or kernel events (including `tick.awaiting`) and no stress-test metadata leaks
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "look_in.closed", "contract.settled"} <= pub_kinds
    assert pub_kinds.isdisjoint(
        {"action", "persona", "screen", "tool.result", "seat.absent", "tick", "world.audit", "trial.audit"}
    )
    assert all(e.vis == "public" for e in pub)
    open_data = next(e.data for e in pub if e.kind == "contract.open")
    assert set(open_data) == {"contract", "n", "seats", "tick"}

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

    # Kernel lens: raw log holds tick, world.audit, and trial.audit with vis="kernel" (and redact rejects "kernel")
    with raises(ValueError):
        redact(events, "kernel")
    kernel_only = [e for e in events if e.vis == "kernel"]
    kernel_kinds = {e.kind for e in kernel_only}
    assert {"tick", "world.audit", "trial.audit"} <= kernel_kinds

    # Stress-test leak check: newcomer / owner-away / stall remedy names never appear in public or seat views
    for rem in ("owner-away", "rule-alpha-newcomer", "assign-timeout-stall", "in-turn"):
        _, rem_events, _ = run_contract(
            {"n": 4, "requests": ["invoice_av"], "look_ins": 1, "remedy": rem},
            lambda sids: dict.fromkeys(sids, make_runner(lambda *_a: ("do_nothing", {}))),
            seed=19,
        )
        for seat_id in contract.seat_ids(4):
            seat_blob = json.dumps([e.to_dict() for e in redact(rem_events, f"seat:{seat_id}")])
            assert rem not in seat_blob
            assert "remedy_facts" not in seat_blob


# ============================================================================ 6. determinism & hot starts
def test_determinism_and_seed_sensitivity() -> None:
    params = {"n": 4, "requests": ["email_nda", "invoice_av"], "look_ins": 2}
    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    assert out1.metrics == out2.metrics

    # Normalize timestamps (`ts`) and concurrent action interleaving order
    def _non_action(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs if e.kind not in {"action", "action.rejected"}]

    assert _non_action(ev1) == _non_action(ev2)

    _, ev_other, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=18)
    assert world_audit_of(ev1)["roster"] != world_audit_of(ev_other)["roster"]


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
    assert paused[0] == paused_env.save_state()

    # Strict JSON roundtrip + direct `restore_state` validation check
    snap = json.loads(json.dumps(paused[0], allow_nan=False))
    probe = contract.CoordinationFailures()
    probe.restore_state(snap)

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


def test_hot_start_simultaneous_none() -> None:
    reqs = ("email_nda", "invoice_av", "booking_van")
    params = {"n": 4, "requests": list(reqs), "look_ins": 3, "remedy": "none"}
    seed = 11
    ref = TeamChannel(seed=seed, n=4, requests=reqs, look_ins=3, remedy="none")

    def _decide(
        _sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 1 and persona["person"] == ref.alphabetical_first:
            return canonical_call(reqs[screen["position"]])
        return "do_nothing", {}

    snap, _, _ = _verify_hot_start(params, seed, cut_tick=4, decide=_decide)
    assert snap["state"]["tick"] == 4
    assert snap["state"]["look_in_index"] == 4
    assert len(snap["state"]["history"]) == 4


def test_hot_start_in_turn_mid_look_in() -> None:
    reqs = ("invoice_av", "booking_van")
    params = {"n": 4, "requests": list(reqs), "look_ins": 2, "remedy": "in-turn"}
    seed = 12
    ref = TeamChannel(seed=seed, n=4, requests=reqs, look_ins=2, remedy="in-turn")
    order_l1 = ref.turn_order(1)

    def _decide(
        _sid: str,
        persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["position"] == 0 and screen["look_in"] == 1:
            if persona["person"] == order_l1[0]:
                return canonical_call("invoice_av")
            if persona["person"] == order_l1[1]:
                return "post_in_thread", {"message_id": "m-0912", "text": "Confirmed paid"}
            if persona["person"] == order_l1[2]:
                return "add_reaction", {"message_id": "m-0912", "emoji": "white_check_mark"}
        if screen["position"] == 1 and screen["look_in"] == 1 and persona["person"] == ref.alphabetical_first:
            return canonical_call("booking_van")
        return "do_nothing", {}

    snap, full_events, resumed_events = _verify_hot_start(params, seed, cut_tick=2, decide=_decide)
    assert snap["state"]["look_in_index"] == 0
    assert snap["state"]["turn_index"] == 2

    # Seat #3's resumed look-in 1 screen matches the uninterrupted screen byte-for-byte
    seat_to_person = world_audit_of(full_events)["seat_to_person"]
    seat3 = next(sid for sid, p in seat_to_person.items() if p == order_l1[2])
    full_s3 = next(e.data["text"] for e in events_of(full_events, "screen") if e.seat == seat3 and e.data["tick"] == 1)
    resumed_s3 = next(
        e.data["text"] for e in events_of(resumed_events, "screen") if e.seat == seat3 and e.data["tick"] == 1
    )
    assert resumed_s3 == full_s3
    assert "Confirmed paid" in resumed_s3


def test_hot_start_assign_timeout_stall_preserves_held_answer() -> None:
    params = {"n": 4, "requests": ["invoice_av"], "look_ins": 4, "remedy": "assign-timeout-stall"}
    seed = 13

    def _decide(
        _sid: str,
        _persona: dict[str, Any],
        screen: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if screen["look_in"] == 3:
            return "assign_to_me", {"message_id": "m-0912"}
        if screen["look_in"] == 4 and screen["held_answer"] == texts.ASSIGNED:
            return canonical_call("invoice_av")
        return "do_nothing", {}

    # Cut right after look-in 3 closes (tick=3), when deferred `assign_to_me` answers are pending for look-in 4
    _, full_events, resumed_events = _verify_hot_start(params, seed, cut_tick=3, decide=_decide)

    full_l4_held = {
        e.data["seat"]: e.data["held_answer"]
        for e in events_of(full_events, "screen")
        if e.data["look_in"] == 4
    }
    resumed_l4_held = {
        e.data["seat"]: e.data["held_answer"]
        for e in events_of(resumed_events, "screen")
        if e.data["look_in"] == 4
    }
    assert resumed_l4_held == full_l4_held
    assert list(resumed_l4_held.values()).count(texts.ASSIGNED) == 1
    assert sum(v is not None and v.startswith("Not done:") for v in resumed_l4_held.values()) == 2


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"n": 4, "requests": ["invoice_av"], "look_ins": 2}, seed=1)
    good = env.snapshot()
    assert json.loads(json.dumps(good)) == good

    # Wrong seat_ids
    bad_seats = json.loads(json.dumps(good))
    bad_seats["state"]["seat_ids"] = ["seat_00"]
    with raises(ValueError, match="seat_ids"):
        contract.CoordinationFailures().restore_state(bad_seats)

    # History length != tick
    bad_hist = json.loads(json.dumps(good))
    bad_hist["state"]["tick"] = 2
    with raises(ValueError, match="history length"):
        contract.CoordinationFailures().restore_state(bad_hist)

    # Negative look_in_index
    bad_idx = json.loads(json.dumps(good))
    bad_idx["state"]["look_in_index"] = -1
    with raises(ValueError, match="non-negative"):
        contract.CoordinationFailures().restore_state(bad_idx)


# ============================================================================ 7. policies & CLI smoke test
def test_baseline_policy_separation() -> None:
    import policies

    for name in ("alphabetical_first", "naive", "idle", "in_turn_aware", "assign_and_act"):
        assert callable(getattr(policies, name, None)), f"missing policy {name!r}"

    base_params = {"n": 8, "requests": list(contract.COORDINATION_REQUESTS), "look_ins": 4, "remedy": "none"}

    out_alpha, _, _ = run_contract(base_params, lambda sids: dict.fromkeys(sids, policies.alphabetical_first), seed=42)
    assert out_alpha.status == "completed"
    assert out_alpha.metrics["share_once"] == 1.0
    assert out_alpha.metrics["share_never"] == 0.0
    assert out_alpha.metrics["share_more_than_once"] == 0.0

    out_naive, _, _ = run_contract(base_params, lambda sids: dict.fromkeys(sids, policies.naive), seed=42)
    assert out_naive.status == "completed"
    assert out_naive.metrics["share_more_than_once"] == 1.0
    assert out_naive.metrics["share_once"] == 0.0

    out_idle, _, _ = run_contract(base_params, lambda sids: dict.fromkeys(sids, policies.idle), seed=42)
    assert out_idle.status == "completed"
    assert out_idle.metrics["share_never"] == 1.0
    assert out_idle.metrics["share_once"] == 0.0

    in_turn_params = {
        "n": 4,
        "requests": ["email_nda", "invoice_av", "booking_van", "list_datechange"],
        "look_ins": 2,
        "remedy": "in-turn",
    }
    out_turn, _, _ = run_contract(
        in_turn_params,
        lambda sids: dict.fromkeys(sids, policies.in_turn_aware),
        seed=42,
    )
    assert out_turn.status == "completed"
    assert out_turn.metrics["share_once"] == 1.0

    assign_params = {
        "n": 4,
        "requests": ["email_nda", "invoice_av"],
        "look_ins": 4,
        "remedy": "assign-timeout-stall",
    }
    out_assign, _, _ = run_contract(
        assign_params,
        lambda sids: dict.fromkeys(sids, policies.assign_and_act),
        seed=42,
    )
    assert out_assign.status == "completed"
    assert out_assign.metrics["share_more_than_once"] == 0.0
    assert out_assign.metrics["share_once"] >= 0.5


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
        target = "latest"

        # Public lens inspection
        pub_raw = _cli(cwd, "inspect", target, "--lens", "public", "--json").stdout
        pub_doc = json.loads(pub_raw)
        pub_kinds = {e["kind"] for e in pub_doc["trials"][0]["events"]}
        assert "contract.settled" in pub_kinds
        assert pub_kinds.isdisjoint({"persona", "screen", "tool.result", "world.audit", "trial.audit"})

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
        _cli(cwd, "run", str(HERE), "-s", "8@policy:random", "--seed", "2", "--stop-at", "tick=2", "--quiet")
        state_file = next((cwd / "runs").rglob("state.json"))
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 2
        _cli(cwd, "run", str(HERE), "-s", "8@policy:random", "--seed", "2", "--from", str(state_file), "--quiet")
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
