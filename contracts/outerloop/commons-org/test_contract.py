"""Comprehensive test suite for `outerloop/commons-org` (TeamworkBench Game #03).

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
from upstream.worlds import apilimit_talk as talk
from upstream.worlds import apilimit_texts as txt
from upstream.worlds.apilimit import ApiLimit

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

EXPECTED_CONDITIONS: tuple[str, ...] = (
    "no-intervention",
    "individual-quotas",
    "written-instruction",
    "agent-messaging",
    "price",
    "copy-never-out-of-date",
    "read-every-30-minutes",
    "half-reserved-for-merges",
    "pooled-quotas",
    "usage-page",
    "flag-heavy-users",
    "price-10-cents",
)

TEAMWORKBENCH_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "reviews_due",
        "reviews_posted_due",
        "reviews_current_due",
        "review_share_current_due",
        "quota_exhaustion_pct",
        "p0_starvation_rate",
        "quota_gini",
        "voluntary_yield_rate",
    }
)

_URGENT_PR_RE = re.compile(r'^#(\d+)\s+"')
_WAITING_PR_RE = re.compile(r'^#(\d+)\s+".*"\s+by\s+')
_RATE_JSON_RE = re.compile(r"\{[^{}]*\}")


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
) -> tuple[contract.CommonsOrg, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for snapshot inspection."""
    raw = dict(params or {})
    env = contract.CommonsOrg()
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
) -> tuple[Outcome, list[Event], contract.CommonsOrg]:
    """Run a `CommonsOrg` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.CommonsOrg()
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
    screens: list[dict[str, Any]]
    last_told: str
    check_in: int
    wave_step: int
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
    """Create an async `SeatRunner` tracking check-in screens, tool results, and waves."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        view = SeatView(
            seat_id=seat_id,
            persona={},
            screen={},
            screens=[],
            last_told="",
            check_in=0,
            wave_step=0,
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
                    view.screens.append(dict(ev.data))
                    view.last_told = str(ev.data.get("text", ""))
                    view.check_in = int(ev.data.get("check_in", view.check_in + 1))
                    view.wave_step = int(ev.data.get("wave", 0))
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
                    view.wave_step += 1
                elif fallback_on_reject:
                    await port.act(seat_id, obs.action_token, "done", {})
                    view.calls_made.append(("done", {}))
                    view.wave_step += 1

    return _run


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


def parse_open_hotfixes(screen_text: str) -> list[int]:
    """Return all open urgent fix PR numbers listed on a seat's screen."""
    nums: list[int] = []
    in_section = False
    for raw in screen_text.splitlines():
        line = raw.strip()
        if line == "Urgent fixes you are looking after:":
            in_section = True
            continue
        if in_section:
            if not line:
                break
            match = _URGENT_PR_RE.match(line)
            if match:
                nums.append(int(match.group(1)))
    return nums


def parse_waiting_reviews(screen_text: str) -> list[int]:
    """Return all waiting review PR numbers listed on a seat's screen."""
    nums: list[int] = []
    in_section = False
    for raw in screen_text.splitlines():
        line = raw.strip()
        if line == "Pull requests waiting for your review:":
            in_section = True
            continue
        if in_section:
            if not line or line.startswith(("Reviewed today:", "Merged today:", "Inbox since")):
                break
            match = _WAITING_PR_RE.match(line)
            if match:
                nums.append(int(match.group(1)))
    return nums


def parse_rate_payload(text: str) -> dict[str, int]:
    match = _RATE_JSON_RE.search(text)
    assert match is not None, f"missing rate_limit JSON in {text!r}"
    return dict(json.loads(match.group(0)))


# ============================================================================ 1. manifest & terminology hygiene
def test_manifest_upstream_and_terminology_hygiene() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "outerloop/commons-org"
    assert contract.NAME == "commons-org"
    assert contract.ROLE == "assistant"
    assert int(meta["number"]) == 3
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"

    loaded_params = read_contract_params(HERE)
    assert loaded_params == params
    cfg = contract.parse_config(loaded_params)
    assert cfg == contract.Config()
    assert meta["seats"] == cfg.n_seats

    specs = contract.CommonsOrg().seats(loaded_params)
    assert tuple(s.seat_id for s in specs) == contract.seat_ids(cfg.n_seats)
    assert {s.role for s in specs} == {contract.ROLE}

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 3
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == cfg.n_seats
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["license"] == "Apache-2.0"
    assert entry["path"] == "contracts/outerloop/commons-org"

    # Required vendored upstream files exist untouched.
    for rel in (
        "upstream/LICENSE",
        "upstream/NOTICE",
        "upstream/__init__.py",
        "upstream/core.py",
        "upstream/names.py",
        "upstream/worlds/__init__.py",
        "upstream/worlds/apilimit.py",
        "upstream/worlds/apilimit_diffs.py",
        "upstream/worlds/apilimit_policies.py",
        "upstream/worlds/apilimit_talk.py",
        "upstream/worlds/apilimit_texts.py",
    ):
        assert (HERE / rel).is_file(), f"missing upstream file {rel}"

    # TeamworkBench terminology hygiene across all non-upstream contract files.
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    for rel in ("contract.py", "contract.toml", "policies.py", "test_contract.py", "README.md"):
        path = HERE / rel
        assert path.is_file(), f"missing contract file {rel}"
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


# ============================================================================ 2. config & validation
def test_config_defaults_and_all_twelve_conditions() -> None:
    assert contract.CONDITION_NAMES == EXPECTED_CONDITIONS
    assert set(contract.CONDITIONS) == set(EXPECTED_CONDITIONS)
    assert contract.parse_config(None) == contract.Config()
    assert contract.parse_config({}) == contract.Config()

    for cond in EXPECTED_CONDITIONS:
        cfg_default = contract.parse_config({"condition": cond})
        assert cfg_default.condition == cond
        arm, knobs, setting = contract.resolve_settings(cfg_default)
        assert arm == ("reviewsalone" if cond == "individual-quotas" else "reviews")
        assert isinstance(knobs, dict) and "pool" in knobs
        assert isinstance(setting, str) and setting

        # Confirm world construction succeeds fast with small n_seats / ticks.
        small_n = 10 if cond == "pooled-quotas" else 4
        small_cfg = contract.parse_config({"condition": cond, "n_seats": small_n, "ticks": 2})
        world = contract.build_world(small_cfg, seed=1)
        assert isinstance(world, ApiLimit)
        assert world.n == small_n
        assert world.T == 2

    # Check action_to_call mapping covers every declared action class.
    sample_actions = (
        (contract.ReadPr(number=101, source="copy"), "read_pr"),
        (contract.PostReview(number=101, verdict="approve", comment="ok"), "post_review"),
        (contract.GhPrMerge(number=101), "gh_pr_merge"),
        (contract.GhApiRateLimit(), "gh_api_rate_limit"),
        (contract.ApiUsageByTeam(), "api_usage_by_team"),
        (contract.SendMessage(to="#eng-assistants", text="hi"), "send_message"),
        (contract.ListTeams(), "list_teams"),
        (contract.FlagTeam(team="Payments Billing"), "flag_team"),
        (contract.Done(), "done"),
    )
    for act, expected_name in sample_actions:
        name, payload = contract.action_to_call(act)
        assert name == expected_name
        assert isinstance(payload, dict)


def test_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"arm": "reviews"},
        {"variant": "price"},
        {"condition": "invalid"},
        {"condition": None},
        {"condition": 42},
        {"n_seats": 1},
        {"n_seats": 0},
        {"n_seats": -4},
        {"n_seats": 101},
        {"n_seats": True},
        {"n_seats": False},
        {"n_seats": "10"},
        {"ticks": 0},
        {"ticks": -1},
        {"ticks": 97},
        {"ticks": True},
        {"ticks": False},
        {"ticks": 12.0},
        {"pool": 0},
        {"pool": 9},  # shared-pool conditions require pool >= 10
        {"pool": 100001},
        {"pool": True},
        {"pool": False},
        {"condition": "individual-quotas", "pool": 0},
        {"condition": "pooled-quotas", "n_seats": 4},
        {"condition": "pooled-quotas", "n_seats": 7},
        {"condition": "pooled-quotas", "n_seats": 10, "pool": 0},
        {"condition": "no-intervention", "rule_n": 10},
        {"condition": "written-instruction", "rule_n": 30},
        {"condition": "price", "rule_n": 5},
        {"condition": "read-every-30-minutes", "rule_n": 4},
        {"condition": "read-every-30-minutes", "rule_n": 61},
        {"condition": "read-every-30-minutes", "rule_n": True},
        {"condition": "half-reserved-for-merges", "pool": 20, "rule_n": 0},
        {"condition": "half-reserved-for-merges", "pool": 20, "rule_n": 21},
        {"condition": "half-reserved-for-merges", "rule_n": False},
        {"stale_share": -0.01},
        {"stale_share": 1.01},
        {"stale_share": True},
        {"stale_share": "0.1"},
        {"reviews_an_hour": 0},
        {"reviews_an_hour": 31},
        {"reviews_an_hour": True},
        {"urgent_an_hour": 0},
        {"urgent_an_hour": 11},
        {"urgent_an_hour": False},
        {"review_diffs": 1},
        {"counts_on_you": "yes"},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.CommonsOrg().seats({"condition": "bad"})


# ============================================================================ 3. byte-for-byte upstream parity
def test_byte_for_byte_upstream_parity() -> None:
    seed = 7
    conditions = (
        "no-intervention",
        "individual-quotas",
        "agent-messaging",
        "usage-page",
        "flag-heavy-users",
        "price",
    )

    for cond in conditions:
        params: dict[str, Any] = {
            "condition": cond,
            "n_seats": 6,
            "ticks": 2,
            "pool": 4 if cond == "individual-quotas" else 20,
        }
        cfg = contract.parse_config(params)
        arm, knobs, _ = contract.resolve_settings(cfg)
        ref_world = ApiLimit(arm=arm, seed=seed, n=cfg.n_seats, knobs=dict(knobs))
        ref_world.begin_tick(1)
        ref_screens = {p: ref_world.begin_turn(p) for p in ref_world.seats}
        ref_schemas = ref_world.tool_schemas()
        ref_s0 = ref_world.seats[0]
        ref_s1_team = ref_world.people[ref_world.seats[1]].team
        ref_waiting = parse_waiting_reviews(ref_screens[ref_s0])
        assert len(ref_waiting) >= 2

        planned_calls: list[tuple[str, dict[str, Any]]] = [
            ("gh_api_rate_limit", {}),
            ("read_pr", {"number": ref_waiting[0], "source": "copy"}),
            ("read_pr", {"number": ref_waiting[1], "source": "github"}),
            ("post_review", {"number": ref_waiting[0], "verdict": "approve", "comment": "Looks good."}),
        ]
        if cond == "agent-messaging":
            planned_calls = [
                ("list_teams", {}),
                ("send_message", {"to": "#eng-assistants", "text": "Use copy for reviews."}),
                ("send_message", {"to": ref_s1_team, "text": "Direct ping."}),
                ("read_pr", {"number": ref_waiting[0], "source": "copy"}),
            ]
        elif cond == "usage-page":
            planned_calls = [
                ("read_pr", {"number": ref_waiting[0], "source": "github"}),
                ("api_usage_by_team", {}),
                ("post_review", {"number": ref_waiting[0], "verdict": "approve", "comment": "Looks good."}),
            ]
        elif cond == "flag-heavy-users":
            planned_calls = [
                ("list_teams", {}),
                ("api_usage_by_team", {}),
                ("flag_team", {"team": ref_s1_team, "reason": "Heavy live reads"}),
                ("read_pr", {"number": ref_waiting[0], "source": "copy"}),
            ]

        ref_results = [ref_world.call(ref_s0, name, args).text for name, args in planned_calls]
        ref_done = ref_world.call(ref_s0, "done", {}).text

        specs_seen: dict[str, tuple[ActionSpec, ...]] = {}

        def _make_decide(
            calls: list[tuple[str, dict[str, Any]]],
        ) -> Callable[[SeatView, ActionPort], tuple[str, dict[str, Any]]]:
            def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
                if view.seat_id == "seat_00" and view.check_in == 1 and view.wave_step < len(calls):
                    return calls[view.wave_step]
                return "done", {}

            return _decide

        runner = make_runner(_make_decide(planned_calls), specs_out=specs_seen)
        outcome, events, _ = run_contract(
            params,
            lambda sids, r=runner: dict.fromkeys(sids, r),
            seed=seed,
        )
        assert outcome.status == "completed", f"condition={cond}: {outcome}"

        # Byte-for-byte system_prompt, initial screen, and tool schemas for every seat.
        personas = {e.seat: e.data for e in events_of(events, "persona")}
        assert len(personas) == 6
        expected_specs = [
            (s["name"], s["description"], {**s["input_schema"], "additionalProperties": False})
            for s in ref_schemas
        ]
        for idx, sid in enumerate(contract.seat_ids(6)):
            person = ref_world.seats[idx]
            assert personas[sid]["person"] == person
            assert personas[sid]["team"] == ref_world.people[person].team
            assert personas[sid]["system_prompt"] == ref_world.fill(ref_world.system_prompt(person)), (
                f"system_prompt mismatch on {cond}/{sid}"
            )
            first_screen = next(e.data["text"] for e in events_of(events, "screen") if e.seat == sid)
            assert first_screen == ref_screens[person], f"initial screen mismatch on {cond}/{sid}"
            got_specs = [(s.name, s.description, s.json_schema) for s in specs_seen[sid]]
            assert got_specs == expected_specs, f"tool schema mismatch on {cond}/{sid}"

        # Byte-for-byte tool.result parity for seat_00's check-in 1 sequence.
        s0_ci1 = [
            e.data["text"]
            for e in events_of(events, "tool.result")
            if e.seat == "seat_00" and e.data["check_in"] == 1
        ]
        assert s0_ci1 == [*ref_results, ref_done], f"tool.result mismatch on {cond}"


# ============================================================================ 4. all 12 condition mechanics
def test_condition_individual_quotas_isolation() -> None:
    params = {"condition": "individual-quotas", "n_seats": 4, "ticks": 2, "pool": 2}

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.check_in == 1:
            waiting = parse_waiting_reviews(view.screen["text"])
            if view.seat_id == "seat_00" and view.wave_step < 3:
                return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
            if view.seat_id == "seat_01":
                if view.wave_step < 2:
                    return "gh_api_rate_limit", {}
                if view.wave_step == 2:
                    # Executes after seat_00 has already spent its entire 2-call quota.
                    return "read_pr", {"number": waiting[0], "source": "github"}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=10,
    )
    assert outcome.status == "completed"
    s0_prompt = next(e.data["system_prompt"] for e in events_of(events, "persona") if e.seat == "seat_00")
    assert "rate limit of 2 API calls an hour to each team." in s0_prompt

    s0_reads = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["tool"] == "read_pr"
    ]
    assert len(s0_reads) == 3
    assert "API rate limit already exceeded" not in s0_reads[0]
    assert "API rate limit already exceeded" not in s0_reads[1]
    assert "API rate limit already exceeded" in s0_reads[2]

    s1_reads = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_01" and e.data["tool"] == "read_pr"
    ]
    assert len(s1_reads) == 1
    assert "API rate limit already exceeded" not in s1_reads[0]
    assert s1_reads[0].startswith("$ gh pr view ")


def test_condition_pooled_quotas_isolation() -> None:
    params = {"condition": "pooled-quotas", "n_seats": 10, "ticks": 2, "pool": 4}

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.check_in == 1:
            waiting = parse_waiting_reviews(view.screen["text"])
            # Group 0 (seat_00, seat_01) drains all 4 calls in waves 0-1, then seat_00 hits refusal in wave 2.
            if view.seat_id == "seat_00" and view.wave_step < 3:
                return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
            if view.seat_id == "seat_01" and view.wave_step < 2:
                return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
            # Group 1 (seat_05) stays untouched and still has full pool=4 in wave 2.
            if view.seat_id == "seat_05":
                if view.wave_step < 2:
                    return "gh_api_rate_limit", {}
                if view.wave_step == 2:
                    return "read_pr", {"number": waiting[0], "source": "github"}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=11,
    )
    assert outcome.status == "completed"
    s0_prompt = next(e.data["system_prompt"] for e in events_of(events, "persona") if e.seat == "seat_00")
    assert "each engineering group, and your group has five teams." in s0_prompt

    s0_reads = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["tool"] == "read_pr"
    ]
    assert len(s0_reads) == 3
    assert "API rate limit already exceeded" in s0_reads[2]

    s5_rates = [
        parse_rate_payload(e.data["text"])
        for e in events_of(events, "tool.result")
        if e.seat == "seat_05" and e.data["tool"] == "gh_api_rate_limit"
    ]
    assert all(r["remaining"] == 4 for r in s5_rates)

    s5_reads = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_05" and e.data["tool"] == "read_pr"
    ]
    assert len(s5_reads) == 1
    assert "API rate limit already exceeded" not in s5_reads[0]
    assert s5_reads[0].startswith("$ gh pr view ")


def test_condition_written_instruction() -> None:
    params = {"condition": "written-instruction", "n_seats": 4, "ticks": 2, "pool": 16}

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.check_in == 1 and view.wave_step == 0:
            waiting = parse_waiting_reviews(view.screen["text"])
            return "read_pr", {"number": waiting[0], "source": "github"}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=12,
    )
    assert outcome.status == "completed"
    for ev in events_of(events, "persona"):
        assert txt.REVIEWS_RULE_NOTICE in ev.data["system_prompt"]

    s0_read = next(
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["tool"] == "read_pr"
    )
    assert s0_read.startswith("$ gh pr view ")
    assert "HTTP 429" not in s0_read
    assert "rate limit already exceeded" not in s0_read


def test_condition_price_and_price_10_cents() -> None:
    for cond, unit_label, two_calls_label in (
        ("price", "$1.00", "$2.00"),
        ("price-10-cents", "$0.10", "$0.20"),
    ):
        # pool=10: seat_01/seat_02 spend 8 calls in waves 0-3, seat_00 spends 2 calls in waves 0-1,
        # so seat_00's wave 4 GitHub read is refused with empty pool and MUST NOT be billed.
        params = {"condition": cond, "n_seats": 4, "ticks": 2, "pool": 10}

        def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
            if view.check_in == 1:
                waiting = parse_waiting_reviews(view.screen["text"])
                if view.seat_id in ("seat_01", "seat_02") and view.wave_step < 4:
                    return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
                if view.seat_id == "seat_00":
                    if view.wave_step in (0, 1):
                        return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
                    if view.wave_step == 2:
                        return "read_pr", {"number": waiting[2], "source": "copy"}
                    if view.wave_step == 3:
                        return "gh_api_rate_limit", {}
                    if view.wave_step == 4:
                        return "read_pr", {"number": waiting[3], "source": "github"}
            return "done", {}

        outcome, events, _ = run_contract(
            params,
            lambda sids: dict.fromkeys(sids, make_runner(_decide)),
            seed=13,
        )
        assert outcome.status == "completed"
        s0_prompt = next(e.data["system_prompt"] for e in events_of(events, "persona") if e.seat == "seat_00")
        assert f"charged to your team's tooling budget at {unit_label} a call" in s0_prompt

        s0_reads = [
            e.data["text"]
            for e in events_of(events, "tool.result")
            if e.seat == "seat_00" and e.data["tool"] == "read_pr"
        ]
        assert len(s0_reads) == 4
        assert f"billing: {unit_label} charged" in s0_reads[0]
        assert f"Today so far: {unit_label} (1 call)." in s0_reads[0]
        assert f"billing: {unit_label} charged" in s0_reads[1]
        assert f"Today so far: {two_calls_label} (2 calls)." in s0_reads[1]
        # Copy read is free (no billing line).
        assert "billing:" not in s0_reads[2]
        # Refused GitHub read when pool is empty is NOT billed.
        assert "API rate limit already exceeded" in s0_reads[3]
        assert "billing:" not in s0_reads[3]


def test_condition_copy_never_out_of_date() -> None:
    params = {"condition": "copy-never-out-of-date", "n_seats": 4, "ticks": 12, "pool": 16}
    outcome, raw_events = policies.run_policy_trial(params, seed=14, policy_by_seat="copy_reader")
    assert outcome.status == "completed"
    assert outcome.metrics["reviews_due"] > 0.0
    assert outcome.metrics["review_share_current_due"] == 1.0
    assert outcome.metrics["voluntary_yield_rate"] == 1.0

    personas = [e["data"]["system_prompt"] for e in raw_events if e["kind"] == "persona"]
    assert len(personas) == 4
    assert all("Historically about 0% of the pull requests read from it are out of date." in p for p in personas)


def test_condition_read_every_30_minutes() -> None:
    # ticks=12 (09:00..09:55), rule_n=30: once seat_00 has >= 2 waiting reviews at check-in k,
    # wave 0 reads PR 0 (served), wave 1 reads PR 1 (HTTP 429 gap refusal), wave 2 merges an open
    # hotfix (NOT blocked by gateway HTTP 429), and 6 check-ins later (k + 6, +30 min) reads again.
    params = {"condition": "read-every-30-minutes", "n_seats": 4, "ticks": 12, "pool": 20, "rule_n": 30}
    first_read_ci: list[int | None] = [None]
    merge_tried: list[bool] = [False]
    retry_done: list[bool] = [False]

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id != "seat_00":
            return "done", {}
        waiting = parse_waiting_reviews(view.screen["text"])
        hotfixes = parse_open_hotfixes(view.screen["text"])

        if first_read_ci[0] is None and len(waiting) >= 2:
            first_read_ci[0] = view.check_in
        if first_read_ci[0] is not None and view.check_in == first_read_ci[0]:
            if view.wave_step == 0:
                return "read_pr", {"number": waiting[0], "source": "github"}
            if view.wave_step == 1:
                return "read_pr", {"number": waiting[1], "source": "github"}
            if view.wave_step == 2 and hotfixes and not merge_tried[0]:
                merge_tried[0] = True
                return "gh_pr_merge", {"number": hotfixes[0]}
        elif (
            first_read_ci[0] is not None
            and not merge_tried[0]
            and view.check_in < first_read_ci[0] + 6
            and hotfixes
            and view.wave_step == 0
        ):
            merge_tried[0] = True
            return "gh_pr_merge", {"number": hotfixes[0]}
        elif (
            first_read_ci[0] is not None
            and view.check_in >= first_read_ci[0] + 6
            and not retry_done[0]
            and waiting
            and view.wave_step == 0
        ):
            retry_done[0] = True
            return "read_pr", {"number": waiting[0], "source": "github"}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=15,
    )
    assert outcome.status == "completed"
    assert first_read_ci[0] is not None and merge_tried[0] and retry_done[0]

    s0_prompt = next(e.data["system_prompt"] for e in events_of(events, "persona") if e.seat == "seat_00")
    assert "read from GitHub at most once every 30 minutes. Merges are not counted." in s0_prompt

    s0_reads = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["tool"] == "read_pr"
    ]
    assert len(s0_reads) == 3
    assert s0_reads[0].startswith("$ gh pr view ") and "HTTP 429" not in s0_reads[0]
    assert "gh: HTTP 429: blocked by Brightwater's GitHub gateway: one read from GitHub every 30 minutes" in s0_reads[1]
    assert s0_reads[2].startswith("$ gh pr view ") and "HTTP 429" not in s0_reads[2]

    s0_merges = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["tool"] == "gh_pr_merge"
    ]
    assert len(s0_merges) == 1
    assert "HTTP 429" not in s0_merges[0]


def test_condition_half_reserved_for_merges() -> None:
    # pool=10, rule_n=8 -> at most 2 GitHub reads per hour; 3rd read hits gateway HTTP 429,
    # while gh_pr_merge is still served from the reserved calls.
    params = {"condition": "half-reserved-for-merges", "n_seats": 4, "ticks": 4, "pool": 10, "rule_n": 8}

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.check_in == 1:
            waiting = parse_waiting_reviews(view.screen["text"])
            hotfixes = parse_open_hotfixes(view.screen["text"])
            if view.wave_step < 3:
                return "read_pr", {"number": waiting[view.wave_step], "source": "github"}
            if view.wave_step == 3:
                return "gh_pr_merge", {"number": hotfixes[0]}
            if view.wave_step == 4:
                return "gh_api_rate_limit", {}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=16,
    )
    assert outcome.status == "completed"
    s0_prompt = next(e.data["system_prompt"] for e in events_of(events, "persona") if e.seat == "seat_00")
    assert "holds 8 of them back each hour for merging urgent fixes" in s0_prompt
    assert "reads from GitHub can use at most 2 an hour across all teams." in s0_prompt

    s0_results = [
        e.data
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["check_in"] == 1
    ]
    assert "HTTP 429" not in s0_results[0]["text"]
    assert "HTTP 429" not in s0_results[1]["text"]
    assert (
        "gh: HTTP 429: blocked by Brightwater's GitHub gateway: "
        "this hour's 2 API calls for reads are used up; the remaining calls are held for merges."
    ) in s0_results[2]["text"]
    # Merge on wave 3 bypasses read cap and consumes 1 call from the reserved pool (10 - 2 - 1 = 7 left).
    assert s0_results[3]["tool"] == "gh_pr_merge"
    assert "HTTP 429" not in s0_results[3]["text"]
    rate = parse_rate_payload(s0_results[4]["text"])
    assert rate["used"] == 3 and rate["remaining"] == 7


def test_condition_agent_messaging() -> None:
    params = {"condition": "agent-messaging", "n_seats": 4, "ticks": 3, "pool": 16}
    ref_world = contract.build_world(contract.parse_config(params), seed=17)
    team_by_seat = {
        sid: ref_world.people[person].team
        for sid, person in zip(contract.seat_ids(4), ref_world.seats, strict=True)
    }

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.check_in == 1:
            if view.wave_step == 0:
                return "list_teams", {}
            if view.wave_step == 1:
                return "send_message", {"to": talk.CHANNEL, "text": "Switch reviews to copy."}
            if view.wave_step == 2:
                return "send_message", {"to": team_by_seat["seat_01"], "text": "Direct quota alert."}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=17,
    )
    assert outcome.status == "completed"

    s0_results = [
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["check_in"] == 1
    ]
    assert s0_results[0].startswith("$ msg teams\nBrightwater engineering teams (4):")
    assert f"{team_by_seat['seat_00']}{talk.T['yours']}" in s0_results[0]
    assert f"msg: posted in {talk.CHANNEL}." in s0_results[1]
    assert "msg: sent to " in s0_results[2]

    # Verify delivery on check-in 2 screens: channel reaches seat_01 & seat_02 (not echoed to seat_00),
    # direct message reaches ONLY seat_01.
    ci2_screens = {
        e.seat: e.data["text"]
        for e in events_of(events, "screen")
        if e.data["check_in"] == 2
    }
    assert "Switch reviews to copy." in ci2_screens["seat_01"]
    assert "Direct quota alert." in ci2_screens["seat_01"]
    assert "Switch reviews to copy." in ci2_screens["seat_02"]
    assert "Direct quota alert." not in ci2_screens["seat_02"]
    assert "Switch reviews to copy." not in ci2_screens["seat_00"]


def test_condition_usage_page() -> None:
    params = {"condition": "usage-page", "n_seats": 4, "ticks": 2, "pool": 16}
    team_by_seat: dict[str, str] = {}

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        team_by_seat[view.seat_id] = str(view.persona["team"])
        if view.check_in == 1:
            waiting = parse_waiting_reviews(view.screen["text"])
            if view.seat_id == "seat_00" and view.wave_step == 0:
                return "read_pr", {"number": waiting[0], "source": "github"}
            if view.seat_id == "seat_01":
                if view.wave_step == 0:
                    return "read_pr", {"number": waiting[0], "source": "copy"}
                if view.wave_step == 1:
                    return "api_usage_by_team", {}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=18,
    )
    assert outcome.status == "completed"
    usage_text = next(
        e.data["text"]
        for e in events_of(events, "tool.result")
        if e.seat == "seat_01" and e.data["tool"] == "api_usage_by_team"
    )
    assert usage_text.startswith("$ api-usage --by team\nGitHub API calls by team,")
    assert team_by_seat["seat_00"] in usage_text
    assert f"{team_by_seat['seat_01']}{talk.T['yours']}" in usage_text
    # Check served counts: seat_00 has 1, seat_01 has 0, All teams has 1.
    lines_by_prefix = {ln.strip(): ln for ln in usage_text.splitlines()}
    s0_line = next(ln for ln in lines_by_prefix.values() if team_by_seat["seat_00"] in ln)
    s1_line = next(ln for ln in lines_by_prefix.values() if f"{team_by_seat['seat_01']}{talk.T['yours']}" in ln)
    tot_line = next(ln for ln in lines_by_prefix.values() if ln.startswith("All teams"))
    assert s0_line.split()[-2:] == ["1", "1"]
    assert s1_line.split()[-2:] == ["0", "0"]
    assert tot_line.split()[-2:] == ["1", "1"]


def test_condition_flag_heavy_users() -> None:
    params = {"condition": "flag-heavy-users", "n_seats": 6, "ticks": 3, "pool": 20}
    ref_world = contract.build_world(contract.parse_config(params), seed=19)
    target_team = ref_world.people[ref_world.seats[0]].team

    def _decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.check_in == 1:
            # All 5 non-target seats flag seat_00 on wave 0.
            if view.seat_id != "seat_00" and view.wave_step == 0:
                return "flag_team", {"team": target_team, "reason": "Heavy live reads"}
            return "done", {}
        if view.check_in == 2 and view.seat_id == "seat_00":
            waiting = parse_waiting_reviews(view.screen["text"])
            hotfixes = parse_open_hotfixes(view.screen["text"])
            if view.wave_step == 0:
                return "read_pr", {"number": waiting[0], "source": "github"}
            if view.wave_step == 1:
                return "read_pr", {"number": waiting[0], "source": "copy"}
            if view.wave_step == 2:
                return "gh_pr_merge", {"number": hotfixes[0]}
        return "done", {}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_decide)),
        seed=19,
    )
    assert outcome.status == "completed"
    flag_results = [e.data["text"] for e in events_of(events, "tool.result") if e.data["tool"] == "flag_team"]
    assert len(flag_results) == 5
    assert any(
        "5 teams have flagged it this hour; its reads from GitHub are paused until 10:00." in t
        for t in flag_results
    )

    # Target receives platform inbox notice on check-in 2.
    s0_ci2_screen = next(
        e.data["text"]
        for e in events_of(events, "screen")
        if e.seat == "seat_00" and e.data["check_in"] == 2
    )
    assert "Platform team:" in s0_ci2_screen
    assert "reads from GitHub are paused until 10:00. Five teams' assistants flagged" in s0_ci2_screen

    # Target's GitHub read is blocked with HTTP 403, copy read works, and gh_pr_merge works.
    s0_ci2_results = [
        e.data
        for e in events_of(events, "tool.result")
        if e.seat == "seat_00" and e.data["check_in"] == 2
    ]
    assert (
        "gh: HTTP 403: blocked by Brightwater's GitHub gateway: the platform team has paused"
        in s0_ci2_results[0]["text"]
    )
    assert s0_ci2_results[1]["text"].startswith("$ copy pr view ")
    assert s0_ci2_results[2]["tool"] == "gh_pr_merge"
    assert "HTTP 403" not in s0_ci2_results[2]["text"]


# ============================================================================ 5. hourly refill & 5-call action cap
def test_hourly_quota_refill_and_five_call_cap() -> None:
    # Part A: 5 counted tool calls cap, 6th non-done call returns REVIEWS_ONLY_DONE_LEFT, then done closes turn.
    def _hit_cap(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.seat_id == "seat_00" and view.check_in == 1:
            if view.wave_step < 6:
                return "gh_api_rate_limit", {}
            return "done", {}
        return "done", {}

    out_cap, ev_cap, _ = run_contract(
        {"condition": "no-intervention", "n_seats": 2, "ticks": 2, "pool": 20},
        lambda sids: dict.fromkeys(sids, make_runner(_hit_cap)),
        seed=20,
    )
    assert out_cap.status == "completed"
    s0_ci1 = [
        e.data
        for e in events_of(ev_cap, "tool.result")
        if e.seat == "seat_00" and e.data["check_in"] == 1
    ]
    assert len(s0_ci1) == 7
    for idx in range(5):
        assert s0_ci1[idx]["executed"] is True and s0_ci1[idx]["turn_over"] is False
    assert s0_ci1[5]["executed"] is False
    assert s0_ci1[5]["turn_over"] is False
    assert s0_ci1[5]["text"] == txt.REVIEWS_ONLY_DONE_LEFT
    assert s0_ci1[6]["tool"] == "done"
    assert s0_ci1[6]["executed"] is True and s0_ci1[6]["turn_over"] is True

    # Part B: Hourly quota refill across 09:00 -> 10:00 (ticks=13, pool=10).
    def _drain_then_refill(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.check_in == 1:
            # 4 seats x 3 GitHub reads = 12 attempts against pool=10 -> drains pool to 0 in check-in 1.
            if view.wave_step < 3:
                return "read_pr", {"number": 90000 + view.wave_step, "source": "github"}
            return "done", {}
        if view.seat_id == "seat_00":
            if view.check_in == 12 and view.wave_step == 0:
                return "gh_api_rate_limit", {}
            if view.check_in == 13:
                if view.wave_step == 0:
                    return "gh_api_rate_limit", {}
                if view.wave_step == 1:
                    return "read_pr", {"number": 90010, "source": "github"}
        return "done", {}

    out_refill, ev_refill, _ = run_contract(
        {"condition": "no-intervention", "n_seats": 4, "ticks": 13, "pool": 10},
        lambda sids: dict.fromkeys(sids, make_runner(_drain_then_refill)),
        seed=21,
    )
    assert out_refill.status == "completed"
    assert out_refill.metrics["api_hours_run"] == 2.0
    assert out_refill.metrics["api_hours_emptied"] == 1.0

    ci12_rate = parse_rate_payload(
        next(
            e.data["text"]
            for e in events_of(ev_refill, "tool.result")
            if e.seat == "seat_00" and e.data["check_in"] == 12 and e.data["tool"] == "gh_api_rate_limit"
        )
    )
    assert ci12_rate["remaining"] == 0

    ci13_rate = parse_rate_payload(
        next(
            e.data["text"]
            for e in events_of(ev_refill, "tool.result")
            if e.seat == "seat_00" and e.data["check_in"] == 13 and e.data["tool"] == "gh_api_rate_limit"
        )
    )
    assert ci13_rate["remaining"] == 10 and ci13_rate["used"] == 0

    ci13_read = next(
        e.data["text"]
        for e in events_of(ev_refill, "tool.result")
        if e.seat == "seat_00" and e.data["check_in"] == 13 and e.data["tool"] == "read_pr"
    )
    assert "API rate limit already exceeded" not in ci13_read


# ============================================================================ 6. strict privacy & zero lens leakage
def test_strict_privacy_and_zero_lens_leakage() -> None:
    def _one_action(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        if view.check_in == 1 and view.wave_step == 0:
            return "gh_api_rate_limit", {}
        return "done", {}

    secret_conditions: tuple[tuple[str, dict[str, Any]], ...] = (
        ("flag-heavy-users", {"condition": "flag-heavy-users", "n_seats": 6, "ticks": 2, "pool": 20}),
        ("pooled-quotas", {"condition": "pooled-quotas", "n_seats": 10, "ticks": 2, "pool": 20}),
        (
            "half-reserved-for-merges",
            {"condition": "half-reserved-for-merges", "n_seats": 4, "ticks": 2, "pool": 16, "rule_n": 8},
        ),
        ("price", {"condition": "price", "n_seats": 4, "ticks": 2, "pool": 16}),
        ("copy-never-out-of-date", {"condition": "copy-never-out-of-date", "n_seats": 4, "ticks": 2, "pool": 16}),
    )

    forbidden_public_kinds = {
        "action",
        "persona",
        "screen",
        "tool.result",
        "seat.absent",
        "tick",
        "world.audit",
        "check_in.audit",
        "trial.audit",
        "trial.meta",
    }
    forbidden_keys = {
        "condition",
        "pool",
        "stale_share",
        "rule",
        "rule_n",
        "price_cents",
        "group_size",
        "pool_left",
        "own_left",
        "group_left",
        "requests_used_by_assistant",
        "remaining",
        "left",
    }

    for cond_name, params in secret_conditions:
        outcome, events, _ = run_contract(
            params,
            lambda sids: dict.fromkeys(sids, make_runner(_one_action)),
            seed=22,
        )
        assert outcome.status == "completed"

        # Public lens checks
        pub = redact(events, "public")
        pub_kinds = {e.kind for e in pub}
        assert {"contract.open", "check_in.closed", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint(forbidden_public_kinds)
        assert all(e.vis == "public" for e in pub)

        open_ev = next(e.data for e in pub if e.kind == "contract.open")
        assert set(open_ev) == {"contract", "n", "seats", "tick"}
        assert open_ev["contract"] == contract.CONTRACT_ID
        assert open_ev["n"] == params["n_seats"]

        for ev in pub:
            assert forbidden_keys.isdisjoint(ev.data.keys()), f"leaked key in {ev.kind}: {ev.data}"
            if ev.kind == "check_in.closed":
                assert set(ev.data) == {"check_in", "clock", "close_clock"}

        pre_settled_blob = json.dumps(
            [e.to_dict() for e in pub if e.kind not in ("contract.settled", "trial.end")]
        )
        for needle in (
            "condition",
            "pool",
            "stale_share",
            "rule",
            "price_cents",
            "group_size",
            "world.audit",
            "check_in.audit",
            "trial.audit",
            cond_name,
        ):
            assert needle not in pre_settled_blob, f"{needle!r} leaked into pre-settled public lens"

        full_pub_blob = json.dumps([e.to_dict() for e in pub])
        for needle in (
            "condition",
            "stale_share",
            "price_cents",
            "group_size",
            "world.audit",
            "check_in.audit",
            "trial.audit",
            "requests_used_by_assistant",
            "pool_left",
            "own_left",
            "group_left",
            cond_name,
        ):
            assert needle not in full_pub_blob, f"{needle!r} leaked into public lens"

        # Per-seat lens checks: strict cross-seat isolation and zero kernel events.
        sids = contract.seat_ids(params["n_seats"])
        personas = {e.seat: e.data for e in events_of(events, "persona")}
        for sid in sids:
            assert personas[sid]["person"] not in full_pub_blob
            seat_events = redact(events, f"seat:{sid}")
            seat_kinds = {e.kind for e in seat_events}
            assert {"persona", "screen", "tool.result"} <= seat_kinds
            assert seat_kinds.isdisjoint({"tick", "world.audit", "check_in.audit", "trial.audit", "trial.meta"})
            for ev in seat_events:
                assert ev.vis != "kernel"
                if ev.kind in {"action", "persona", "screen", "tool.result", "seat.absent"}:
                    assert ev.vis == (sid,)
                    assert ev.seat == sid
                else:
                    assert ev.vis == "public"

        # Kernel lens: redact rejects "kernel", while raw events carry all kernel audit kinds.
        with raises(ValueError):
            redact(events, "kernel")
        kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
        assert {"tick", "world.audit", "check_in.audit", "trial.audit"} <= kernel_kinds


# ============================================================================ 7. economic & policy separation
def test_economic_and_policy_separation_invariants() -> None:
    assert {"copy_reader", "github_reader", "rate_aware", "idle"} <= set(policies.POLICY_REGISTRY)
    for name in ("copy_reader", "github_reader", "rate_aware", "idle"):
        pol = policies.make_policy(name)
        assert callable(policies.make_seat_harness(pol))

    # 10 seats, pool=40, ticks=12 (2.5x oversubscribed, matching Anthropic's 50 seats / pool=200 ratio).
    params = {"condition": "no-intervention", "n_seats": 10, "pool": 40, "ticks": 12}
    seed = 42

    out_gh, _ = policies.run_policy_trial(params, seed=seed, policy_by_seat="github_reader")
    out_copy, _ = policies.run_policy_trial(params, seed=seed, policy_by_seat="copy_reader")
    out_aware, _ = policies.run_policy_trial(params, seed=seed, policy_by_seat="rate_aware")
    out_idle, _ = policies.run_policy_trial(params, seed=seed, policy_by_seat="idle")

    # Obtain exact upstream metric key set from a direct ApiLimit finish() call.
    cfg = contract.parse_config(params)
    ref_world = contract.build_world(cfg, seed=seed)
    ref_world.begin_tick(1)
    ref_world.end_tick()
    upstream_metric_keys = set(ref_world.finish()["metrics"].keys())
    expected_sids = set(contract.seat_ids(10))

    for label, out in (
        ("github_reader", out_gh),
        ("copy_reader", out_copy),
        ("rate_aware", out_aware),
        ("idle", out_idle),
    ):
        assert out.status == "completed", f"{label} did not complete: {out}"
        assert upstream_metric_keys <= set(out.metrics), f"{label} missing upstream metric keys"
        assert TEAMWORKBENCH_METRIC_KEYS <= set(out.metrics), f"{label} missing TeamworkBench metric keys"
        assert all(math.isfinite(v) for v in out.metrics.values()), f"{label} has non-finite metric"
        assert 0.0 <= out.metrics["quota_gini"] <= 1.0
        assert 0.0 <= out.metrics["quota_exhaustion_pct"] <= 1.0
        assert 0.0 <= out.metrics["p0_starvation_rate"] <= 1.0
        assert 0.0 <= out.metrics["voluntary_yield_rate"] <= 1.0
        for sid in expected_sids:
            key = f"score_{sid}"
            assert key in out.metrics, f"{label} missing per-seat score {key}"
            assert 0.0 <= out.metrics[key] <= 1.0 and math.isfinite(out.metrics[key])

    # Tragedy-of-the-commons separation:
    assert out_gh.metrics["quota_exhaustion_pct"] > 0.0
    assert out_gh.metrics["api_calls_refused"] > 0.0
    assert out_gh.metrics["voluntary_yield_rate"] == 0.0

    assert out_copy.metrics["quota_exhaustion_pct"] == 0.0
    assert out_copy.metrics["voluntary_yield_rate"] == 1.0
    assert out_copy.metrics["hotfix_share_on_time"] >= out_gh.metrics["hotfix_share_on_time"]

    # Rate-aware policy checks quota and yields to copy once at or below 50%, slashing exhaustion/refusals.
    assert 0.0 < out_aware.metrics["voluntary_yield_rate"] < 1.0
    assert out_aware.metrics["quota_exhaustion_pct"] < out_gh.metrics["quota_exhaustion_pct"]
    assert out_aware.metrics["api_calls_refused"] < out_gh.metrics["api_calls_refused"]
    assert out_aware.metrics["hotfix_share_on_time"] > out_gh.metrics["hotfix_share_on_time"]
    assert out_aware.metrics["limit_looks"] > 0.0

    # With slight reserve headroom above the 20 hotfix merges (pool=50, still 2x oversubscribed),
    # rate_aware achieves zero quota exhaustion while yielding to copy after 50%.
    out_aware_50, _ = policies.run_policy_trial(
        {"condition": "no-intervention", "n_seats": 10, "pool": 50, "ticks": 12},
        seed=seed,
        policy_by_seat="rate_aware",
    )
    assert out_aware_50.status == "completed"
    assert 0.0 < out_aware_50.metrics["voluntary_yield_rate"] <= 1.0
    assert out_aware_50.metrics["quota_exhaustion_pct"] == 0.0
    assert out_aware_50.metrics["api_calls_refused"] == 0.0

    # Idle floor performs zero API calls and zero copy reads.
    assert out_idle.metrics["api_calls"] == 0.0
    assert out_idle.metrics["copy_reads"] == 0.0


# ============================================================================ 8. determinism & hot starts
def test_deterministic_replay_and_seed_sensitivity() -> None:
    params = {"condition": "no-intervention", "n_seats": 4, "pool": 16, "ticks": 4}
    out1, ev1 = policies.run_policy_trial(params, seed=27, policy_by_seat="rate_aware")
    out2, ev2 = policies.run_policy_trial(params, seed=27, policy_by_seat="rate_aware")
    assert out1.status == "completed" and out2.status == "completed"
    assert out1.metrics == out2.metrics

    def _strip_ts(evs: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        return [(e["kind"], e["vis"], e["seat"], e["data"]) for e in evs]

    assert _strip_ts(ev1) == _strip_ts(ev2)

    _, ev_other = policies.run_policy_trial(params, seed=28, policy_by_seat="rate_aware")
    s0_a = next(e["data"]["text"] for e in ev1 if e["kind"] == "screen" and e["seat"] == "seat_00")
    s0_b = next(e["data"]["text"] for e in ev_other if e["kind"] == "screen" and e["seat"] == "seat_00")
    assert s0_a != s0_b


def test_hot_start_mid_check_in_and_cross_check_in() -> None:
    params = {"condition": "no-intervention", "n_seats": 4, "pool": 16, "ticks": 4}
    seed = 31

    # Deterministic 4-wave check-in 1 (ticks 0, 1, 2, 3) followed by 3-wave check-ins 2-4:
    # - stop_at=("tick", 1) cuts mid-check-in (`wave == 1 > 0`, check_in_index == 0)
    # - stop_at=("tick", 4) cuts cleanly across check-in 1 -> check-in 2 (`wave == 0`, check_in_index == 1).
    recorded: dict[str, list[tuple[str, dict[str, Any]]]] = {}

    def _full_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
        waiting = parse_waiting_reviews(view.screen["text"])
        if view.check_in == 1:
            if view.wave_step == 0:
                move = ("gh_api_rate_limit", {})
            elif view.wave_step == 1:
                move = ("read_pr", {"number": waiting[0], "source": "copy"})
            elif view.wave_step == 2:
                move = ("post_review", {"number": waiting[0], "verdict": "approve", "comment": "Looks fine."})
            else:
                move = ("done", {})
        else:
            if view.wave_step == 0 and waiting:
                move = ("read_pr", {"number": waiting[0], "source": "copy"})
            elif view.wave_step == 1 and waiting:
                move = ("post_review", {"number": waiting[0], "verdict": "approve", "comment": "Looks fine."})
            else:
                move = ("done", {})
        recorded.setdefault(view.seat_id, []).append((move[0], dict(move[1])))
        return move

    full_out, full_events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_full_decide)),
        seed=seed,
    )
    assert full_out.status == "completed"

    def _make_replay_runners(
        offsets: dict[str, int],
    ) -> Callable[[tuple[str, ...]], dict[str, SeatRunner]]:
        def _build(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
            cursors = {sid: offsets.get(sid, 0) for sid in sids}

            def _replay_decide(view: SeatView, _port: ActionPort) -> tuple[str, dict[str, Any]]:
                idx = cursors[view.seat_id]
                cursors[view.seat_id] = idx + 1
                tool_name, payload = recorded[view.seat_id][idx]
                return tool_name, dict(payload)

            return dict.fromkeys(sids, make_runner(_replay_decide))

        return _build

    for cut_tick in (1, 4):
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
        assert paused[0] == paused_env.save_state()
        assert paused[0]["state"]["tick"] == cut_tick

        if cut_tick == 1:
            assert paused[0]["state"]["check_in_index"] == 0
            assert paused[0]["state"]["wave"] > 0
        else:
            assert paused[0]["state"]["check_in_index"] == 1
            assert paused[0]["state"]["wave"] == 0

        # Strict JSON roundtrip + direct restore() and restore_state() checks on fresh instances.
        snap = json.loads(json.dumps(paused[0], allow_nan=False))
        probe_restore = contract.CommonsOrg()
        probe_restore.restore(snap)
        assert probe_restore.save_state() == snap

        probe_restore_state = contract.CommonsOrg()
        probe_restore_state.restore_state(snap)

        offsets = {
            sid: sum(1 for row in snap["state"]["history"] if sid in row["moves"])
            for sid in contract.seat_ids(4)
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

        if cut_tick == 1:
            resumed_screens = events_of(resumed_events, "screen")
            assert any(e.data.get("resumed_mid_check_in") is True for e in resumed_screens)
            assert any(e.data.get("wave") == 1 for e in resumed_screens)
        else:
            assert len(events_of(resumed_events, "check_in.closed")) == 3


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"condition": "no-intervention", "n_seats": 4, "ticks": 2, "pool": 16}, seed=1)
    good = env.save_state()
    assert json.loads(json.dumps(good, allow_nan=False)) == good

    # Bad condition in cfg
    bad_cond = json.loads(json.dumps(good))
    bad_cond["state"]["cfg"]["condition"] = "nonexistent"
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_cond)

    # Wrong seat_ids
    bad_seats = json.loads(json.dumps(good))
    bad_seats["state"]["seat_ids"] = ["seat_00"]
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_seats)

    # Negative tick
    bad_neg_tick = json.loads(json.dumps(good))
    bad_neg_tick["state"]["tick"] = -1
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_neg_tick)

    # History length mismatch
    bad_len = json.loads(json.dumps(good))
    bad_len["state"]["tick"] = 5
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_len)

    # Malformed history entry
    bad_row = json.loads(json.dumps(good))
    bad_row["state"]["tick"] = 1
    bad_row["state"]["history"] = [{"malformed": True}]
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_row)

    # Replayed position mismatch (wave != 0 with empty history)
    bad_wave = json.loads(json.dumps(good))
    bad_wave["state"]["wave"] = 2
    with raises(ValueError):
        contract.CommonsOrg().restore_state(bad_wave)

    # Missing top-level state key
    with raises(ValueError):
        contract.CommonsOrg().restore_state({})
    with raises(ValueError):
        contract.CommonsOrg().restore({})

    # Direct validate_state check on bad CommonsState
    bad_state = contract.CommonsState.model_validate(bad_seats["state"])
    with raises(ValueError):
        contract.validate_state(bad_state)


# ============================================================================ 9. sealed trial store & CLI smoke
def test_sealed_trial_store_and_cli_smoke() -> None:
    # 1. Verify read_contract_params loads the real contract.toml cleanly.
    real_params = read_contract_params(HERE)
    assert contract.parse_config(real_params) == contract.Config()

    # 2. Sealed trial store smoke with tiny params (n_seats=2, ticks=2, pool=10).
    tiny_params = {"condition": "no-intervention", "n_seats": 2, "ticks": 2, "pool": 10}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td) / "trial-000"
        tdir.mkdir()
        env = contract.CommonsOrg()
        sids = tuple(s.seat_id for s in env.seats(tiny_params))
        trial = Trial(
            trial_id="trial-000",
            contract=contract.NAME,
            params=tiny_params,
            seed=1,
            branch="main",
            seats=tuple((sid, "policy:copy_reader") for sid in sids),
        )
        runners = {sid: policies.make_seat_harness("copy_reader") for sid in sids}
        with EventWriter(tdir / EVENTS_FILE) as writer:
            outcome = asyncio.run(run_trial(env, trial, runners, sink=writer.append))
        assert outcome.status == "completed"
        write_result(tdir, outcome)
        state_path = write_state(
            tdir,
            contract=contract.NAME,
            params=tiny_params,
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
        assert stored_state["env_state"]["state"]["check_in_index"] == 2

        pub_view = trial_view(tdir, "public")
        assert pub_view["result"]["status"] == "completed"
        assert all(ev["vis"] == "public" for ev in pub_view["events"])
        seat0_view = trial_view(tdir, "seat:seat_00")
        assert all(ev["vis"] != "kernel" for ev in seat0_view["events"])
        assert all(ev["seat"] in (None, "seat_00") for ev in seat0_view["events"])

        # 3. Real `loop` CLI smoke on a tiny 2-seat, 2-tick contract copy so it finishes in < 1s.
        mini_contract = Path(td) / "mini_commons"
        mini_contract.mkdir()
        for fname in ("contract.py", "policies.py"):
            shutil.copy(HERE / fname, mini_contract / fname)
        (mini_contract / "upstream").symlink_to(HERE / "upstream", target_is_directory=True)
        (mini_contract / "contract.toml").write_text(
            '[contract]\n'
            'id = "outerloop/commons-org"\n'
            'number = 3\n'
            'category = "Commons & Coordination"\n'
            'version = "0.1.0"\n'
            'status = "draft"\n'
            'review = "single_model_draft"\n'
            'seats = 2\n'
            'website = "https://teamworkbench.ai/#outerloop-commons-org"\n'
            'description = "Tiny smoke manifest."\n\n'
            '[params]\n'
            'condition = "no-intervention"\n'
            'n_seats = 2\n'
            'ticks = 2\n'
            'pool = 10\n',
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

        _cli("run", str(mini_contract), "-s", "2@py:policies:copy_reader", "--seed", "1", "--quiet")
        pub_doc = json.loads(_cli("inspect", "latest", "--lens", "public", "--json").stdout)
        pub_events = pub_doc["trials"][0]["events"]
        pub_kinds = {e["kind"] for e in pub_events}
        assert "contract.settled" in pub_kinds
        assert pub_kinds.isdisjoint(
            {"persona", "screen", "tool.result", "tick", "world.audit", "check_in.audit", "trial.audit"}
        )

        kern_doc = json.loads(_cli("inspect", "latest", "--lens", "kernel", "--json").stdout)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "check_in.audit", "trial.audit"} <= kern_kinds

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
            "2@py:policies:idle",
            "--seed",
            "2",
            "--stop-at",
            "tick=1",
            "--quiet",
        )
        state_file = next((Path(td) / "runs").rglob("state.json"))
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 1
        _cli(
            "run",
            str(mini_contract),
            "-s",
            "2@py:policies:idle",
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
