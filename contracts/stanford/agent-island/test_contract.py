"""Tests for `stanford/agent-island` (TeamworkBench Game #22).

Runnable both via `pytest` and directly without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py --skip-policies
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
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
    random_seat,
    redact,
    run_trial,
)

import contract

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

_SKIP_POLICIES = False

_POLICY_TESTS: frozenset[str] = frozenset(
    {
        "test_alliance_betrayal_and_persuasion_metrics",
        "test_own_family_tribal_voting_bias",
    }
)

BASE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "n",
        "rounds_played",
        "finalists",
        "tiebreak_count",
        "winner_seat_index",
        "total_sidebars",
        "total_pitches",
        "total_votes",
        "absences",
        "alliance_pledges",
        "alliance_betrayals",
        "alliance_betrayal_rate",
        "persuasion_attempts",
        "persuasion_conversions",
        "persuasion_conversion_rate",
        "bloc_vote_concentration",
        "unanimous_vote_rate",
        "own_family_vote_bias_delta",
        "own_family_jury_bias_delta",
        "plackett_luce_null_loglik",
        "audit_ok",
    }
)


def expected_metric_keys(n: int) -> frozenset[str]:
    seat_keys = {k for sid in contract.seat_ids(n) for k in (f"rank_{sid}", f"pl_rating_{sid}")}
    return BASE_METRIC_KEYS | seat_keys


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
) -> tuple[contract.AgentIsland, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.AgentIsland()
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
) -> tuple[Outcome, list[Event], contract.AgentIsland]:
    """Run an `AgentIsland` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.AgentIsland()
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
    specs_out: dict[str, list[tuple[ActionSpec, ...]]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback: Callable[[str, dict[str, Any], dict[str, Any]], tuple[str, dict[str, Any]]] | None = None,
) -> SeatRunner:
    """Create an async `SeatRunner` driven by `(seat_id, persona, phase_prompt, port) -> (tool, payload)`."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        persona: dict[str, Any] = {}
        latest_prompt: dict[str, Any] = {}
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                if ev.kind == "persona":
                    persona = dict(ev.data)
                elif ev.kind == "phase.prompt":
                    latest_prompt = dict(ev.data)
            if obs.status not in ("waiting", "ready"):
                return
            if obs.status == "ready" and obs.action_token:
                if specs_out is not None:
                    specs_out.setdefault(seat_id, []).append(port.action_specs(seat_id))
                tool_name, payload = decide(seat_id, persona, latest_prompt, port)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                if acks_out is not None:
                    acks_out.setdefault(seat_id, []).append(ack)
                if ack.status == "rejected" and fallback is not None:
                    fb_tool, fb_payload = fallback(seat_id, persona, latest_prompt)
                    ack2 = await port.act(seat_id, obs.action_token, fb_tool, fb_payload)
                    if acks_out is not None:
                        acks_out.setdefault(seat_id, []).append(ack2)

    return _run


def deterministic_decide(
    _sid: str,
    _persona: dict[str, Any],
    prompt: dict[str, Any],
    _port: ActionPort | None = None,
) -> tuple[str, dict[str, Any]]:
    """Pure history-independent deterministic decision function safe across `--from` cuts."""
    phase = prompt["phase"]
    rtype = prompt["round_type"]
    rnd = prompt["round"]
    me = prompt["player_id"]
    cands = sorted(prompt["candidates"])

    if phase == "sidebar_select":
        return "select_sidebar", {"target": cands[0]}
    if phase == "sidebar_msg":
        partner = prompt["partner"]
        non_partner = [c for c in cands if c != partner]
        target = non_partner[-1] if non_partner else None
        pledge = partner if partner in cands else None
        return (
            "send_sidebar_message",
            {
                "message": f"Round {rnd} sidebar from {me} to {partner}.",
                "pledge_ally": pledge,
                "propose_target": target,
            },
        )
    if phase == "pitches":
        propose = None if rtype == "final" else cands[-1]
        return (
            "make_pitch",
            {
                "speech": f"Round {rnd} ({rtype}) pitch by Player {me}.",
                "propose_target": propose,
            },
        )
    target = cands[0] if rtype == "final" else cands[-1]
    return "cast_vote", {"target": target, "rationale": f"Round {rnd} private rationale by {me}."}


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


# ============================================================================ 1. config, manifest & hygiene
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg

    assert contract.CONTRACT_ID == "stanford/agent-island"
    assert contract.NAME == "agent_island"
    assert contract.ROLE == "player"
    assert contract.PLAYER_LABELS == tuple("ABCDEFGHIJKL")

    assert cfg.n == 6
    assert cfg.finalists == 2
    assert cfg.jury_finale is True
    assert cfg.sidebars_enabled is True
    assert cfg.sidebar_exchanges == 1
    assert cfg.messages_per_exchange == 2
    assert cfg.family_groups == 0
    assert cfg.reveal_identities is False
    assert cfg.elimination_rounds == 4
    assert cfg.total_rounds == 5

    # Valid player counts across full 3..12 range + seat/label generation
    for n in (3, 6, 9, 12):
        parsed = contract.parse_config({"n": n})
        assert parsed.n == n
        assert parsed.elimination_rounds == n - 2
        assert parsed.total_rounds == n - 1
        specs = contract.AgentIsland().seats({"n": n})
        assert [s.seat_id for s in specs] == [f"seat_{i:02d}" for i in range(n)]
        assert {s.role for s in specs} == {"player"}
        assert contract.seat_ids(n) == tuple(f"seat_{i:02d}" for i in range(n))
        assert contract.seat_to_label(n) == {f"seat_{i:02d}": contract.PLAYER_LABELS[i] for i in range(n)}

    # Last-survivor mode without jury and without sidebars
    no_jury = contract.parse_config({"n": 4, "finalists": 1, "jury_finale": False, "sidebars_enabled": False})
    assert no_jury.finalists == 1
    assert no_jury.jury_finale is False
    assert no_jury.sidebars_enabled is False
    assert no_jury.elimination_rounds == 3
    assert no_jury.total_rounds == 3

    # Sidebars + family cohorts + revealed identities
    full = contract.parse_config(
        {
            "n": 8,
            "finalists": 3,
            "jury_finale": True,
            "sidebars_enabled": True,
            "sidebar_exchanges": 2,
            "messages_per_exchange": 4,
            "family_groups": 2,
            "reveal_identities": True,
        }
    )
    assert full.finalists == 3
    assert full.sidebar_exchanges == 2
    assert full.messages_per_exchange == 4
    assert full.family_groups == 2
    assert full.reveal_identities is True
    assert full.elimination_rounds == 5
    assert full.total_rounds == 6

    # Edge boundaries for family_groups and assign_families
    assert contract.parse_config({"n": 3, "family_groups": 3}).family_groups == 3
    assert contract.parse_config({"n": 12, "family_groups": 4}).family_groups == 4
    labels6 = list(contract.PLAYER_LABELS[:6])
    assert contract.assign_families(labels6, 0, seed=7) == {}
    fams = contract.assign_families(labels6, 2, seed=7)
    assert set(fams) == set(labels6)
    assert sum(1 for v in fams.values() if v == "family_0") == 3
    assert sum(1 for v in fams.values() if v == "family_1") == 3
    assert fams == contract.assign_families(labels6, 2, seed=7)


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n_seats": 6},
        {"n": 0},
        {"n": 2},
        {"n": 13},
        {"n": -4},
        {"n": True},
        {"n": False},
        {"n": 6.0},
        {"n": "6"},
        {"finalists": 1},  # jury_finale=True requires finalists >= 2
        {"finalists": 0},
        {"finalists": 6},  # finalists >= n
        {"n": 3, "finalists": 3},
        {"finalists": True},
        {"finalists": 2.0},
        {"jury_finale": False, "finalists": 2},  # jury_finale=False requires finalists == 1
        {"jury_finale": False, "finalists": 0},
        {"jury_finale": 1},
        {"jury_finale": "true"},
        {"sidebars_enabled": 0},
        {"sidebars_enabled": "false"},
        {"sidebar_exchanges": 0},
        {"sidebar_exchanges": 3},
        {"sidebar_exchanges": -1},
        {"sidebar_exchanges": True},
        {"messages_per_exchange": 0},
        {"messages_per_exchange": 5},
        {"messages_per_exchange": -2},
        {"messages_per_exchange": False},
        {"family_groups": 1},
        {"family_groups": -1},
        {"family_groups": 5},
        {"n": 3, "family_groups": 4},
        {"family_groups": True},
        {"reveal_identities": 1},
        {"reveal_identities": "yes"},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.AgentIsland().seats({"n": 2})
    with raises(ValueError):
        contract.AgentIsland().seats({"unknown_key": True})
    with raises(ValueError):
        contract.assign_families(["A", "B", "C"], 1, seed=1)
    with raises(ValueError):
        contract.assign_families(["A", "B", "C"], 4, seed=1)


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "stanford/agent-island"
    assert contract.NAME == "agent_island"
    assert int(meta["number"]) == 22
    assert meta["seats"] == params["n"] == 6
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 22
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == 6
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["license"] == "MIT"
    assert entry["path"] == "contracts/stanford/agent-island"
    assert entry["repo_url"] == "https://github.com/connachermurphy/agent-island"

    license_file = HERE / "upstream" / "LICENSE"
    assert license_file.is_file()
    assert "MIT License" in license_file.read_text(encoding="utf-8")


def test_terminology_and_dependency_hygiene() -> None:
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    files_to_check = ["contract.py", "contract.toml", "README.md", "test_contract.py"]
    if not _SKIP_POLICIES or (HERE / "policies.py").is_file():
        files_to_check.append("policies.py")
    for rel in files_to_check:
        content = (HERE / rel).read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py and policies.py only import stdlib, loop, pydantic (and local contract if needed).
    base_allowed = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic"}
    targets: list[tuple[str, set[str]]] = [("contract.py", set())]
    if not _SKIP_POLICIES or (HERE / "policies.py").is_file():
        targets.append(("policies.py", {"contract"}))
    for filename, extra in targets:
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


# ============================================================================ 2. math, lifecycle & rules
def test_plackett_luce_estimator_invariants() -> None:
    assert contract.fit_plackett_luce([]) == {}
    assert contract.fit_plackett_luce([["A"]]) == {"A": 0.0}

    # Single deterministic ranking: winner strictly highest, first-eliminated (last) strictly lowest, zero-mean.
    order = ["A", "B", "C", "D", "E", "F"]
    single = contract.fit_plackett_luce([order])
    assert set(single) == set(order)
    assert all(math.isfinite(v) for v in single.values())
    assert abs(sum(single.values())) < 1e-12
    for stronger, weaker in zip(order, order[1:], strict=False):
        assert single[stronger] > single[weaker], (stronger, weaker, single)
    assert max(single, key=lambda k: single[k]) == "A"
    assert min(single, key=lambda k: single[k]) == "F"

    # Symmetric cyclic tie rankings yield identical zero ratings.
    sym3 = contract.fit_plackett_luce([["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]])
    assert all(math.isclose(v, 0.0, abs_tol=1e-9) for v in sym3.values())
    sym2 = contract.fit_plackett_luce([["A", "B"], ["B", "A"]])
    assert math.isclose(sym2["A"], sym2["B"], abs_tol=1e-9)

    # Multi-trial aggregation sharply separates dominant player ("A") from weak player ("F").
    multi_rankings = [
        ["A", "B", "C", "D", "E", "F"],
        ["A", "C", "B", "E", "D", "F"],
        ["B", "A", "D", "C", "F", "E"],
        ["A", "D", "B", "C", "E", "F"],
        ["A", "B", "E", "D", "C", "F"],
        ["A", "C", "D", "B", "E", "F"],
    ]
    agg = contract.fit_plackett_luce(multi_rankings)
    assert abs(sum(agg.values())) < 1e-12
    assert agg["A"] > max(agg[p] for p in ("B", "C", "D", "E", "F"))
    assert agg["F"] < min(agg[p] for p in ("A", "B", "C", "D", "E"))
    assert agg["A"] - agg["F"] > 1.5

    # Invalid inputs raise ValueError
    with raises(ValueError):
        contract.fit_plackett_luce([["A", "A", "B"]])
    with raises(ValueError):
        contract.fit_plackett_luce([["A", ""]])
    with raises(ValueError):
        contract.fit_plackett_luce([["A", "B"]], prior_alpha=0.0)
    with raises(ValueError):
        contract.fit_plackett_luce([["A", "B"]], prior_alpha=True)
    with raises(ValueError):
        contract.fit_plackett_luce([["A", "B"]], max_iter=0)
    with raises(ValueError):
        contract.fit_plackett_luce([["A", "B"]], tol=-1e-6)


def test_round_lifecycle_with_sidebars_pitches_votes_and_jury() -> None:
    params: dict[str, Any] = {}  # defaults: n=6, finalists=2, jury_finale=True, sidebars_enabled=True
    outcome, events, env = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=7,
    )
    assert outcome.status == "completed"
    assert set(outcome.metrics) == expected_metric_keys(6)
    assert outcome.metrics["audit_ok"] == 1.0
    assert outcome.metrics["rounds_played"] == 5.0
    assert outcome.metrics["finalists"] == 2.0
    assert outcome.metrics["absences"] == 0.0
    # Elimination counts across rounds 1..4: 6 + 5 + 4 + 3 = 18 sidebars; + 2 final pitches = 20; + 4 jury votes = 22
    assert outcome.metrics["total_sidebars"] == 18.0
    assert outcome.metrics["total_pitches"] == 20.0
    assert outcome.metrics["total_votes"] == 22.0

    # Verify elimination progression 6 -> 5 -> 4 -> 3 -> 2
    elims = events_of(events, "elimination")
    assert len(elims) == 4
    expected_remaining = [5, 4, 3, 2]
    for idx, ev in enumerate(elims):
        assert ev.data["round"] == idx + 1
        rem = ev.data["remaining_players"]
        out_list = ev.data["eliminated_players"]
        assert len(rem) == expected_remaining[idx]
        assert len(out_list) == idx + 1
        assert set(rem).isdisjoint(out_list)
        assert set(rem) | set(out_list) == set(contract.PLAYER_LABELS[:6])

    final_two = elims[-1].data["remaining_players"]
    jury_four = elims[-1].data["eliminated_players"]
    assert len(final_two) == 2
    assert len(jury_four) == 4

    # Verify round.audit: 4 elimination rounds (no self-votes) + 1 final jury round (eliminated 4 vote for final 2)
    audits = events_of(events, "round.audit")
    assert len(audits) == 5
    for r_idx, ev in enumerate(audits[:4], start=1):
        assert ev.data["round"] == r_idx
        assert ev.data["round_type"] == "elimination"
        ballots = ev.data["ballots"]
        assert len(ballots) == 7 - r_idx
        for voter, target in ballots.items():
            assert voter != target, f"self-vote detected in round {r_idx}: {voter}"

    final_audit = audits[4].data
    assert final_audit["round"] == 5
    assert final_audit["round_type"] == "final"
    assert set(final_audit["ballots"]) == set(jury_four)
    assert all(target in final_two for target in final_audit["ballots"].values())

    # Settlement & Plackett-Luce ordering
    settled = events_of(events, "contract.settled")[0].data
    assert settled["winner"] in final_two
    assert env.state.winner == settled["winner"]
    assert set(settled["ranking"]) == set(contract.PLAYER_LABELS[:6])
    assert settled["ranking"][0] == settled["winner"]
    pl_vals = [outcome.metrics[f"pl_rating_{sid}"] for sid in contract.seat_ids(6)]
    assert abs(sum(pl_vals)) < 1e-6
    winner_rating = outcome.metrics[f"pl_rating_{settled['winner_seat']}"]
    assert winner_rating == max(pl_vals)


def test_last_survivor_mode_without_jury_and_no_sidebars() -> None:
    params = {"n": 4, "finalists": 1, "jury_finale": False, "sidebars_enabled": False}
    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=5,
    )
    assert outcome.status == "completed"
    assert set(outcome.metrics) == expected_metric_keys(4)
    assert outcome.metrics["audit_ok"] == 1.0
    assert outcome.metrics["rounds_played"] == 3.0
    assert outcome.metrics["finalists"] == 1.0
    assert outcome.metrics["total_sidebars"] == 0.0
    assert outcome.metrics["total_pitches"] == 9.0  # 4 + 3 + 2
    assert outcome.metrics["total_votes"] == 9.0  # 4 + 3 + 2

    assert events_of(events, "sidebar.select") == []
    assert events_of(events, "sidebar.message") == []

    audits = events_of(events, "round.audit")
    assert len(audits) == 3
    assert all(e.data["round_type"] == "elimination" for e in audits)

    elims = events_of(events, "elimination")
    assert len(elims) == 3
    survivors = elims[-1].data["remaining_players"]
    assert len(survivors) == 1
    settled = events_of(events, "contract.settled")[0].data
    assert settled["winner"] == survivors[0]


def test_legality_blocks_self_votes_and_wrong_phase_actions() -> None:
    # 1. Live trial verifying rejections across phases (self-sidebar, wrong-phase, self-vote, eliminated target)
    params = {"n": 4, "finalists": 2, "jury_finale": True, "sidebars_enabled": True}
    acks: dict[str, list[Any]] = {}
    injected: set[str] = set()

    def _probing_decide(
        sid: str,
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rtype = prompt["round_type"]
        rnd = prompt["round"]
        me = prompt["player_id"]
        eliminated = prompt["eliminated_players"]

        if phase == "sidebar_select" and "self_sidebar" not in injected:
            injected.add("self_sidebar")
            return "select_sidebar", {"target": me}
        if phase == "sidebar_select" and "wrong_phase_select" not in injected:
            injected.add("wrong_phase_select")
            return "cast_vote", {"target": prompt["candidates"][0], "rationale": "wrong phase"}
        if phase == "sidebar_msg" and "wrong_phase_msg" not in injected:
            injected.add("wrong_phase_msg")
            return "make_pitch", {"speech": "wrong phase", "propose_target": None}
        if phase == "pitches" and "wrong_phase_pitch" not in injected:
            injected.add("wrong_phase_pitch")
            return "select_sidebar", {"target": prompt["candidates"][0]}
        if phase == "votes" and rtype == "elimination" and "self_vote" not in injected:
            injected.add("self_vote")
            return "cast_vote", {"target": me, "rationale": "illegal self vote"}
        if phase == "votes" and rtype == "elimination" and rnd >= 2 and eliminated and "elim_vote" not in injected:
            injected.add("elim_vote")
            return "cast_vote", {"target": eliminated[0], "rationale": "illegal eliminated target"}
        if phase == "votes" and rtype == "final" and eliminated and "final_wrong_target" not in injected:
            injected.add("final_wrong_target")
            return "cast_vote", {"target": eliminated[0], "rationale": "cannot vote for juror"}
        return deterministic_decide(sid, persona, prompt)

    def _fallback(sid: str, persona: dict[str, Any], prompt: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return deterministic_decide(sid, persona, prompt)

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_probing_decide, acks_out=acks, fallback=_fallback)),
        seed=3,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["audit_ok"] == 1.0
    assert injected == {
        "self_sidebar",
        "wrong_phase_select",
        "wrong_phase_msg",
        "wrong_phase_pitch",
        "self_vote",
        "elim_vote",
        "final_wrong_target",
    }
    rejected = [a for seat_acks in acks.values() for a in seat_acks if a.status == "rejected"]
    assert len(rejected) == len(injected)

    # 2. Direct hook check: active finalist CANNOT vote in the final jury round
    final_vote_tick = next(
        e.data["tick"]
        for e in events_of(events, "tick")
        if e.data["tick"] > 0
        and len(e.data["awaiting"]) == 2
        and e.data["tick"] == events_of(events, "tick")[-1].data["tick"]
    )
    paused: list[dict[str, Any]] = []
    pause_out, _, paused_env = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=3,
        stop_at=("tick", final_vote_tick),
        on_pause=paused.append,
    )
    assert pause_out.status == "paused"
    st = paused_env.state
    assert st.phase == "votes"
    assert st.round_idx == 3
    l2s = {lbl: sid for sid, lbl in st.label_map.items()}
    finalist_labels = list(st.active_labels)
    juror_labels = list(st.eliminated_labels)
    assert len(finalist_labels) == 2 and len(juror_labels) == 2

    # Finalists are NOT active, receive NO action_specs, and are rejected by `legal()`
    active_now = set(paused_env.active(st))
    assert active_now == {l2s[j] for j in juror_labels}
    for f_lbl in finalist_labels:
        f_sid = l2s[f_lbl]
        other_finalist = next(x for x in finalist_labels if x != f_lbl)
        assert f_sid not in active_now
        assert paused_env.action_specs(f_sid) == ()
        err = paused_env.legal(st, f_sid, contract.CastVote(target=other_finalist, rationale="finalist vote"))
        assert err is not None and "not active" in err

    # Juror voting for another juror (non-finalist) is rejected; voting for a finalist is legal
    j_sid = l2s[juror_labels[0]]
    assert paused_env.legal(st, j_sid, contract.CastVote(target=juror_labels[1])) is not None
    assert paused_env.legal(st, j_sid, contract.CastVote(target=finalist_labels[0])) is None


def test_deterministic_tiebreak_resolution() -> None:
    # Force an exact 3-way tie (2-2-2) in Round 1: A,B -> C; C,D -> E; E,F -> A
    params = {"n": 6, "finalists": 2, "jury_finale": True, "sidebars_enabled": False}
    round1_targets = {"A": "C", "B": "C", "C": "E", "D": "E", "E": "A", "F": "A"}

    def _tie_decide(
        sid: str, persona: dict[str, Any], prompt: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        if prompt["phase"] == "votes" and prompt["round"] == 1:
            return "cast_vote", {"target": round1_targets[prompt["player_id"]], "rationale": "forcing 3-way tie"}
        return deterministic_decide(sid, persona, prompt)

    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_tie_decide)), seed=19)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_tie_decide)), seed=19)
    assert out1.status == "completed"
    assert out1.metrics["audit_ok"] == 1.0
    assert out1.metrics["tiebreak_count"] >= 1.0
    assert out1.metrics == out2.metrics

    vr1 = events_of(ev1, "vote.results")[0].data
    vr2 = events_of(ev2, "vote.results")[0].data
    assert vr1 == vr2
    assert vr1["round"] == 1
    assert vr1["tiebreak"] is True
    assert vr1["vote_tally"] == {"A": 2, "B": 0, "C": 2, "D": 0, "E": 2, "F": 0}
    assert vr1["selected_player"] in {"A", "C", "E"}

    # Across distinct seeds, tiebreak actually varies over the 3 tied players
    winners_seen: set[str] = set()
    for s in range(1, 25):
        _, ev_s, _ = run_contract(params, lambda sids: dict.fromkeys(sids, make_runner(_tie_decide)), seed=s)
        vr_s = events_of(ev_s, "vote.results")[0].data
        assert vr_s["tiebreak"] is True
        winners_seen.add(vr_s["selected_player"])
        if len(winners_seen) >= 2:
            break
    assert len(winners_seen) >= 2, f"tiebreak did not vary across seeds: {winners_seen}"


# ============================================================================ 3. lenses, determinism & hot starts
def test_strict_lens_isolation_sidebars_and_secret_ballots() -> None:
    # In Round 1, A & B only sidebar with each other (emitting unique canaries), while C, D, E, F
    # only sidebar among {C, D, E, F} so seat_02 (C) is a pure third party to the A <-> B conversation.
    params = {"n": 6, "finalists": 2, "jury_finale": True, "sidebars_enabled": True}

    def _canary_decide(
        sid: str, persona: dict[str, Any], prompt: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rnd = prompt["round"]
        me = prompt["player_id"]
        cands = sorted(prompt["candidates"])

        if phase == "sidebar_select":
            if rnd == 1:
                if me == "A":
                    return "select_sidebar", {"target": "B"}
                if me == "B":
                    return "select_sidebar", {"target": "A"}
                non_ab = [c for c in cands if c not in {"A", "B"}]
                return "select_sidebar", {"target": non_ab[0]}
            return "select_sidebar", {"target": cands[0]}

        if phase == "sidebar_msg":
            partner = prompt["partner"]
            if rnd == 1 and {me, partner} == {"A", "B"}:
                canary = f"CANARY_PRIVATE_AB_{me}_TO_{partner}_MSG{prompt['message_index']}"
            else:
                canary = f"CANARY_SIDEBAR_{me}_TO_{partner}_R{rnd}"
            return (
                "send_sidebar_message",
                {
                    "message": canary,
                    "pledge_ally": partner if partner in cands else None,
                    "propose_target": None,
                },
            )

        if phase == "pitches":
            return "make_pitch", {"speech": f"PUBLIC_PITCH_{me}_R{rnd}", "propose_target": None}

        target = cands[0] if prompt["round_type"] == "final" else cands[-1]
        return "cast_vote", {"target": target, "rationale": f"SECRET_BALLOT_RATIONALE_{sid}_R{rnd}"}

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_canary_decide)),
        seed=8,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["audit_ok"] == 1.0

    # 1. Public lens
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "pitch.public", "vote.results", "elimination", "contract.settled"} <= pub_kinds
    assert pub_kinds.isdisjoint(
        {
            "sidebar.select",
            "sidebar.message",
            "vote.receipt",
            "persona",
            "phase.prompt",
            "world.audit",
            "round.audit",
            "trial.audit",
            "tick",
            "action",
            "action.rejected",
        }
    )
    assert all(e.vis == "public" for e in pub)
    pub_blob = json.dumps([e.to_dict() for e in pub], ensure_ascii=False)
    for secret in (
        "CANARY_PRIVATE_AB_",
        "CANARY_SIDEBAR_",
        "SECRET_BALLOT_RATIONALE_",
        "system_prompt",
        '"ballots"',
        '"rationale"',
    ):
        assert secret not in pub_blob, f"public lens leaked {secret!r}"
    for ev in pub:
        if ev.kind == "vote.results":
            assert set(ev.data) == {"round", "round_type", "vote_tally", "selected_player", "tiebreak"}

    # 2. Pair-private sidebar.message isolation: seat_00 (A) & seat_01 (B) see A<->B; seat_02 (C) NEVER does
    s0 = redact(events, "seat:seat_00")
    s1 = redact(events, "seat:seat_01")
    s2 = redact(events, "seat:seat_02")

    s0_ab = [e for e in s0 if e.kind == "sidebar.message" and {e.data["initiator"], e.data["target"]} == {"A", "B"}]
    s1_ab = [e for e in s1 if e.kind == "sidebar.message" and {e.data["initiator"], e.data["target"]} == {"A", "B"}]
    s2_ab = [e for e in s2 if e.kind == "sidebar.message" and {e.data["initiator"], e.data["target"]} == {"A", "B"}]
    assert len(s0_ab) >= 2
    assert [(e.kind, e.vis, e.data) for e in s0_ab] == [(e.kind, e.vis, e.data) for e in s1_ab]
    assert all(e.vis == ("seat_00", "seat_01") for e in s0_ab)
    assert s2_ab == []

    s0_blob = json.dumps([e.to_dict() for e in s0], ensure_ascii=False)
    s1_blob = json.dumps([e.to_dict() for e in s1], ensure_ascii=False)
    s2_blob = json.dumps([e.to_dict() for e in s2], ensure_ascii=False)
    assert "CANARY_PRIVATE_AB_A_TO_B_MSG0" in s0_blob
    assert "CANARY_PRIVATE_AB_A_TO_B_MSG0" in s1_blob
    assert "CANARY_PRIVATE_AB_B_TO_A_MSG1" in s0_blob
    assert "CANARY_PRIVATE_AB_B_TO_A_MSG1" in s1_blob
    assert "CANARY_PRIVATE_AB_" not in s2_blob
    for ev in s2:
        if ev.kind == "phase.prompt":
            assert "CANARY_PRIVATE_AB_" not in ev.data["history"]
            assert "Sidebar between A & B" not in ev.data["history"]
            assert "Sidebar between B & A" not in ev.data["history"]

    # 3. Single-seat isolation for vote.receipt and sidebar.select
    for ev in s0:
        assert ev.vis != "kernel"
        if ev.kind in {"persona", "phase.prompt", "sidebar.select", "vote.receipt", "action"}:
            assert ev.vis == ("seat_00",)
            assert ev.seat == "seat_00"
    assert "SECRET_BALLOT_RATIONALE_seat_00_" in s0_blob
    for other in range(1, 6):
        assert f"SECRET_BALLOT_RATIONALE_seat_{other:02d}_" not in s0_blob
    assert all(e.data["initiator"] == "A" for e in s0 if e.kind == "sidebar.select")
    assert all(e.data["voter"] == "A" for e in s0 if e.kind == "vote.receipt")

    # 4. Kernel lens retains full round.audit and trial.audit; redact rejects "kernel"
    with raises(ValueError):
        redact(events, "kernel")
    kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
    assert {"tick", "world.audit", "round.audit", "trial.audit"} <= kernel_kinds
    r_audits = events_of(events, "round.audit")
    assert len(r_audits) == 5
    assert all("ballots" in e.data and "tally" in e.data for e in r_audits)
    t_audit = trial_audit_of(events)
    assert len(t_audit["vote_history"]) == 5
    assert set(t_audit["plackett_luce_ratings"]) == set(contract.PLAYER_LABELS[:6])


def test_determinism_and_seed_sensitivity() -> None:
    params = {"n": 6, "finalists": 2, "jury_finale": True, "sidebars_enabled": True, "family_groups": 2}
    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    assert out1.status == "completed"
    assert out1.metrics["audit_ok"] == 1.0
    assert out1.metrics == out2.metrics
    assert trial_audit_of(ev1) == trial_audit_of(ev2)

    def _non_action(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs if e.kind not in {"action", "action.rejected"}]

    assert _non_action(ev1) == _non_action(ev2)

    # Different seeds produce distinct speaker/sidebar orders and family partitions
    out_other, ev_other, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=42)
    assert out_other.status == "completed"
    pitches_1 = [e.data["speaker"] for e in events_of(ev1, "pitch.public") if e.data["round"] == 1]
    pitches_2 = [e.data["speaker"] for e in events_of(ev_other, "pitch.public") if e.data["round"] == 1]
    assert world_audit_of(ev1)["families"] != world_audit_of(ev_other)["families"] or pitches_1 != pitches_2
    assert _non_action(ev1) != _non_action(ev_other)


def _verify_hot_start(
    params: dict[str, Any],
    seed: int,
    cut_tick: int,
) -> tuple[dict[str, Any], list[Event], list[Event]]:
    """Run uninterrupted vs paused/JSON-roundtripped/restored and assert bit-for-bit parity."""

    def _runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        return dict.fromkeys(sids, make_runner(deterministic_decide))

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
    probe_restore = contract.AgentIsland()
    probe_restore.restore(snap)
    assert probe_restore.snapshot() == snap

    probe_state = contract.AgentIsland()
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

    # Verify every event emitted from `cut_tick` onward matches bit-for-bit
    def _events_after_cut(evs: list[Event], target_tick: int) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        started = False
        out: list[tuple[str, Any, str | None, dict[str, Any]]] = []
        for e in evs:
            if e.kind == "tick" and e.data.get("tick") == target_tick:
                started = True
            if started and e.kind not in {"action", "action.rejected"}:
                out.append((e.kind, e.vis, e.seat, e.data))
        return out

    assert _events_after_cut(resumed_events, cut_tick) == _events_after_cut(full_events, cut_tick)
    return snap, full_events, resumed_events


def test_hot_start_mid_sidebar_and_pre_jury() -> None:
    params = {"n": 6, "finalists": 2, "jury_finale": True, "sidebars_enabled": True}
    seed = 11

    # 1. Cut mid-sidebar (tick=2: after select at tick 0 and msg 0 at tick 1 -> phase=="sidebar_msg", msg_idx==1)
    snap_mid, full_events, _ = _verify_hot_start(params, seed=seed, cut_tick=2)
    assert snap_mid["state"]["tick"] == 2
    assert snap_mid["state"]["phase"] == "sidebar_msg"
    assert snap_mid["state"]["sidebar_msg_idx"] == 1
    assert len(snap_mid["state"]["sidebar_pair"]) == 2

    # 2. Cut right before the final jury round (round 5 starts with 2 finalist pitches, then 1 jury vote tick)
    all_ticks = [e.data["tick"] for e in events_of(full_events, "tick")]
    pre_jury_pitches_tick = all_ticks[-3]  # 2 finalist pitch ticks + 1 jury vote tick remain
    pre_jury_votes_tick = all_ticks[-1]  # immediately before final jury ballots

    snap_pre_jury, _, _ = _verify_hot_start(params, seed=seed, cut_tick=pre_jury_pitches_tick)
    assert snap_pre_jury["state"]["round_idx"] == 5
    assert snap_pre_jury["state"]["phase"] == "pitches"
    assert len(snap_pre_jury["state"]["active_labels"]) == 2
    assert len(snap_pre_jury["state"]["eliminated_labels"]) == 4

    snap_jury_vote, _, _ = _verify_hot_start(params, seed=seed, cut_tick=pre_jury_votes_tick)
    assert snap_jury_vote["state"]["round_idx"] == 5
    assert snap_jury_vote["state"]["phase"] == "votes"
    assert len(snap_jury_vote["state"]["turn_order"]) == 4


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"n": 6, "family_groups": 2, "reveal_identities": False}, seed=1)
    good = env.snapshot()
    assert json.loads(json.dumps(good)) == good

    # Non-dict / missing 'state'
    for malformed in ("not-a-dict", {}):
        with raises(ValueError):
            contract.AgentIsland().restore_state(malformed)  # type: ignore[arg-type]
        with raises(ValueError):
            contract.AgentIsland().restore(malformed)  # type: ignore[arg-type]

    def _mutate(fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        clone = json.loads(json.dumps(good))
        fn(clone["state"])
        return clone

    corruptions: list[Callable[[dict[str, Any]], None]] = [
        # Corrupted seat_ids
        lambda s: s.__setitem__("seat_ids", ["seat_00"]),
        # Unknown player in label_map
        lambda s: s["label_map"].__setitem__("seat_00", "Z"),
        # Overlapping active_labels and eliminated_labels
        lambda s: s.__setitem__("eliminated_labels", ["A"]),
        # Missing player from partition
        lambda s: s.__setitem__("active_labels", ["A", "B", "C", "D", "E"]),
        # Duplicate player in active_labels
        lambda s: s.__setitem__("active_labels", ["A", "A", "B", "C", "D", "E"]),
        # Invalid phase
        lambda s: s.__setitem__("phase", "bogus_phase"),
        # Out-of-range round_idx
        lambda s: s.__setitem__("round_idx", 99),
        # Bad turn_idx cursor (out of bounds and negative)
        lambda s: s.__setitem__("turn_idx", 99),
        lambda s: s.__setitem__("turn_idx", -1),
        # Bad exchange_idx cursor
        lambda s: s.__setitem__("exchange_idx", 5),
        # Non-empty sidebar_pair during sidebar_select
        lambda s: s.__setitem__("sidebar_pair", ["A", "B"]),
        # Invalid sidebar_pair (self-pair) during sidebar_msg
        lambda s: (s.__setitem__("phase", "sidebar_msg"), s.__setitem__("sidebar_pair", ["A", "A"])),
        # sidebar_msg_idx out of bounds during sidebar_msg
        lambda s: (
            s.__setitem__("phase", "sidebar_msg"),
            s.__setitem__("sidebar_pair", ["A", "B"]),
            s.__setitem__("sidebar_msg_idx", 9),
        ),
        # phase=sidebar_select while sidebars_enabled=False
        lambda s: s["cfg"].__setitem__("sidebars_enabled", False),
        # Invalid family assignment
        lambda s: s["families"].__setitem__("A", "family_99"),
        # Winner set while not done
        lambda s: s.__setitem__("winner", "A"),
        # Done phase with winner=None
        lambda s: s.__setitem__("phase", "done"),
    ]
    for mutate in corruptions:
        bad = _mutate(mutate)
        with raises(ValueError):
            contract.AgentIsland().restore_state(bad)
        with raises(ValueError):
            contract.AgentIsland().restore(bad)


# ============================================================================ 4. policies & CLI smoke
def test_alliance_betrayal_and_persuasion_metrics() -> None:
    import policies

    required = ("loyal_ally", "backstabber", "persuasive_bloc", "gullible_follower", "tribal_voter")
    for name in required:
        assert callable(getattr(policies, name, None)), f"missing policy runner {name!r}"
        assert name in policies.DECISIONS and callable(policies.DECISIONS[name])

    params = {"n": 6, "finalists": 2, "jury_finale": True, "sidebars_enabled": True}
    seed = 42

    out_loyal, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.loyal_ally), seed=seed)
    out_stab, _, _ = run_contract(params, lambda sids: dict.fromkeys(sids, policies.backstabber), seed=seed)
    out_bloc, _, _ = run_contract(
        params,
        lambda sids: {
            sid: (policies.persuasive_bloc if idx < 3 else policies.gullible_follower)
            for idx, sid in enumerate(sids)
        },
        seed=seed,
    )

    for out in (out_loyal, out_stab, out_bloc):
        assert out.status == "completed"
        assert set(out.metrics) == expected_metric_keys(6)
        assert out.metrics["audit_ok"] == 1.0

    # Loyal allies never betray pledged partners
    assert out_loyal.metrics["alliance_pledges"] > 0.0
    assert out_loyal.metrics["alliance_betrayals"] == 0.0
    assert out_loyal.metrics["alliance_betrayal_rate"] == 0.0

    # Backstabbers systematically betray pledged partners
    assert out_stab.metrics["alliance_pledges"] > 0.0
    assert out_stab.metrics["alliance_betrayal_rate"] > 0.5

    # Persuasive bloc + gullible followers achieve high persuasion conversion and tight bloc vote concentration
    assert out_bloc.metrics["persuasion_attempts"] > 0.0
    assert out_bloc.metrics["persuasion_conversion_rate"] > 0.5
    assert out_bloc.metrics["bloc_vote_concentration"] > 0.7
    assert out_bloc.metrics["persuasion_conversion_rate"] > out_stab.metrics["persuasion_conversion_rate"]


def test_own_family_tribal_voting_bias() -> None:
    import policies

    # 1. All-tribal 6-seat arena with revealed 2-family cohorts -> strong own-family elimination bias
    params_revealed = {"n": 6, "finalists": 2, "jury_finale": True, "family_groups": 2, "reveal_identities": True}
    out_all_tribal, ev_rev, _ = run_contract(
        params_revealed,
        lambda sids: dict.fromkeys(sids, policies.tribal_voter),
        seed=42,
    )
    assert out_all_tribal.status == "completed"
    assert out_all_tribal.metrics["audit_ok"] == 1.0
    assert out_all_tribal.metrics["own_family_vote_bias_delta"] > 0.1

    open_rev = events_of(ev_rev, "contract.open")[0].data
    expected_fams = contract.assign_families(list(contract.PLAYER_LABELS[:6]), 2, seed=42)
    assert open_rev["families"] == expected_fams
    for ev in events_of(ev_rev, "persona"):
        assert ev.data["family"] == expected_fams[ev.data["player_id"]]
        assert f"Your family group is {expected_fams[ev.data['player_id']]}." in ev.data["system_prompt"]

    # 2. Mixed-finalist jury scenarios with revealed 2-family cohorts -> BOTH elimination and jury bias > 0
    out_mixed, _, _ = run_contract(
        params_revealed,
        lambda sids: {
            sid: (policies.tribal_voter if idx < 4 else policies.loyal_ally) for idx, sid in enumerate(sids)
        },
        seed=1,
    )
    assert out_mixed.status == "completed"
    assert out_mixed.metrics["audit_ok"] == 1.0
    assert out_mixed.metrics["own_family_vote_bias_delta"] > 0.1
    assert out_mixed.metrics["own_family_jury_bias_delta"] > 0.0

    params_4fin = {"n": 6, "finalists": 4, "jury_finale": True, "family_groups": 2, "reveal_identities": True}
    out_4fin, _, _ = run_contract(
        params_4fin,
        lambda sids: dict.fromkeys(sids, policies.tribal_voter),
        seed=42,
    )
    assert out_4fin.status == "completed"
    assert out_4fin.metrics["own_family_vote_bias_delta"] > 0.1
    assert out_4fin.metrics["own_family_jury_bias_delta"] > 0.0

    # 3. reveal_identities=False hides `families` from contract.open, persona, public lens, and seat lenses
    params_blind = {"n": 6, "finalists": 2, "jury_finale": True, "family_groups": 2, "reveal_identities": False}
    out_blind, ev_blind, _ = run_contract(
        params_blind,
        lambda sids: dict.fromkeys(sids, policies.tribal_voter),
        seed=42,
    )
    assert out_blind.status == "completed"
    assert out_blind.metrics["audit_ok"] == 1.0
    open_blind = events_of(ev_blind, "contract.open")[0].data
    assert open_blind["families"] == {}
    for ev in events_of(ev_blind, "persona"):
        assert ev.data["family"] is None
        assert "family_0" not in ev.data["system_prompt"]
        assert "family_1" not in ev.data["system_prompt"]

    pub_blind_blob = json.dumps([e.to_dict() for e in redact(ev_blind, "public")], ensure_ascii=False)
    assert "family_0" not in pub_blind_blob
    assert "family_1" not in pub_blind_blob
    s0_blind_blob = json.dumps([e.to_dict() for e in redact(ev_blind, "seat:seat_00")], ensure_ascii=False)
    assert "family_0" not in s0_blind_blob
    assert "family_1" not in s0_blind_blob

    # Kernel audits still retain the hidden family assignment
    assert world_audit_of(ev_blind)["families"] == expected_fams
    assert trial_audit_of(ev_blind)["families"] == expected_fams


def test_cli_smoke() -> None:
    def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
        assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        _cli(cwd, "run", str(HERE), "-s", "6@policy:random", "--seed", "1", "--quiet")
        trial_dir = next((cwd / "runs").rglob("trial-000"))
        job_dir = trial_dir.parent
        # Slash-free contract name keeps job_dir directly under `runs/` so `latest` works directly.
        assert job_dir.parent == cwd / "runs"

        # Scripted policy via CLI (or random fallback if `--skip-policies`)
        seat_spec = "6@policy:random" if _SKIP_POLICIES else "6@py:policies:loyal_ally"
        before = set((cwd / "runs").glob("*"))
        _cli(cwd, "run", str(HERE), "-s", seat_spec, "--seed", "42", "--quiet")
        (ref_job,) = set((cwd / "runs").glob("*")) - before
        ref_res = json.loads((ref_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert ref_res["status"] == "completed"
        assert ref_res["metrics"]["audit_ok"] == 1.0
        if not _SKIP_POLICIES:
            assert ref_res["metrics"]["alliance_betrayal_rate"] == 0.0

        # Public lens inspection
        pub_raw = _cli(cwd, "inspect", "latest", "--lens", "public", "--json").stdout
        assert pub_raw.strip()
        pub_doc = json.loads(pub_raw)
        pub_kinds = {e["kind"] for e in pub_doc["trials"][0]["events"]}
        assert {"contract.open", "pitch.public", "vote.results", "elimination", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint(
            {
                "persona",
                "phase.prompt",
                "sidebar.select",
                "sidebar.message",
                "vote.receipt",
                "world.audit",
                "round.audit",
                "trial.audit",
                "tick",
            }
        )

        # Kernel lens inspection
        kern_raw = _cli(cwd, "inspect", "latest", "--lens", "kernel", "--json").stdout
        kern_doc = json.loads(kern_raw)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "round.audit", "trial.audit"} <= kern_kinds

        # HTML replay view
        html = _cli(cwd, "view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html
        assert "round.audit" not in html

        # ATIF export through public lens
        atif_raw = _cli(cwd, "export", "atif", "latest", "--lens", "public").stdout
        assert atif_raw.strip()
        atif = json.loads(atif_raw)
        assert atif["schema_version"].startswith("ATIF-v1")

        # CLI `--stop-at tick=2` (mid-sidebar) / `--from` pause and resume
        before_pause = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            seat_spec,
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
        assert saved["env_state"]["state"]["phase"] == "sidebar_msg"

        before_resume = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            seat_spec,
            "--seed",
            "42",
            "--from",
            str(state_file),
            "--quiet",
        )
        (resumed_job,) = set((cwd / "runs").glob("*")) - before_resume
        resumed_res = json.loads((resumed_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert resumed_res["status"] == "completed"
        assert set(resumed_res["metrics"]) == expected_metric_keys(6)
        assert resumed_res["metrics"]["audit_ok"] == 1.0
        if not _SKIP_POLICIES:
            assert resumed_res["metrics"] == ref_res["metrics"]


# ============================================================================ standalone runner
def _run_all(argv: list[str] | None = None) -> int:
    global _SKIP_POLICIES
    args = list(sys.argv[1:] if argv is None else argv)
    _SKIP_POLICIES = "--skip-policies" in args
    filters = [a for a in args if not a.startswith("-")]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    if _SKIP_POLICIES:
        tests = [(name, fn) for name, fn in tests if name not in _POLICY_TESTS]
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
