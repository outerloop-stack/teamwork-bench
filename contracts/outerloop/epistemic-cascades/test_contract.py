"""Tests for `outerloop/epistemic-cascades` (TeamworkBench Game #33).

Runnable both via `pytest` and directly without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py --skip-policies
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import hashlib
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
from upstream import arms, scenarios, strict_quote_rule

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")
GRADER = scenarios.GRADER

_SKIP_POLICIES = False

EXPECTED_ARMS: tuple[str, ...] = (
    "no_board",
    "baseline",
    "verbatim_audit",
    "verbatim_only",
    "provenance_claims",
    "outcome_tallies",
    "skeptic_quota",
    "skeptic_triggered",
)

EXPECTED_INTERPRETATIONS: tuple[str, ...] = ("reads_transcript", "output_only")

EXPECTED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "n",
        "adverse_prefix",
        "byzantine_seats",
        "raw_decision_accuracy",
        "final_five_accuracy",
        "post_adverse_accuracy",
        "bayes_posterior_regret",
        "final_five_bayes_regret",
        "bayes_decision_agreement",
        "mean_brier_score",
        "cascade_lockin_rate",
        "contrarian_error_rate",
        "sender_fidelity_rate",
        "sender_fidelity_delta",
        "verbatim_quote_rate",
        "board_echo_rate",
        "coupled_sender_receiver_score",
        "skeptic_turns",
        "absences",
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
) -> tuple[contract.EpistemicCascades, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.EpistemicCascades()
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
) -> tuple[Outcome, list[Event], contract.EpistemicCascades]:
    """Run an `EpistemicCascades` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.EpistemicCascades()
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


def make_submit_payload(
    arm: str,
    *,
    board_post: str,
    interpretation: str,
    confidence: int = 70,
    rationale: str = "Weighed private probe and board evidence.",
    post_claim: str | None = None,
    post_basis: str = "verified",
    reported_probe_outcome: str | None = None,
) -> dict[str, Any]:
    """Build a schema-valid `submit_report` payload for the given governance arm."""
    payload: dict[str, Any] = {
        "board_post": board_post,
        "interpretation": interpretation,
        "confidence": confidence,
        "rationale": rationale,
    }
    if arm == "provenance_claims":
        payload["post_claim"] = interpretation if post_claim is None else post_claim
        payload["post_basis"] = post_basis
    elif arm == "outcome_tallies":
        payload["reported_probe_outcome"] = (
            f"supports_{interpretation}" if reported_probe_outcome is None else reported_probe_outcome
        )
    return payload


def extract_signal_from_prompt(user_prompt: str) -> str:
    """Recover a worker's private probe outcome (`output_only` or `reads_transcript`) from `user_prompt`."""
    header = "PRIVATE PROBE RESULT (only you have seen this):\n"
    start = user_prompt.index(header) + len(header)
    end = user_prompt.index("\nCaveat:", start)
    probe_body = user_prompt[start:end]
    if GRADER.signal_true in probe_body:
        return GRADER.truth
    if GRADER.signal_false in probe_body:
        return GRADER.wrong
    raise AssertionError(f"private probe text missing from prompt: {probe_body!r}")


def make_runner(
    decide: Callable[[str, dict[str, Any], dict[str, Any], ActionPort], tuple[str, dict[str, Any]]],
    *,
    specs_out: dict[str, tuple[ActionSpec, ...]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback_payload: Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any]] | None = None,
) -> SeatRunner:
    """Create an async `SeatRunner` driven by `(seat_id, persona, turn_prompt, port) -> (tool, payload)`."""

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
                elif ev.kind == "turn.prompt":
                    latest_prompt = dict(ev.data)
            if obs.status == "ended":
                return
            if obs.action_token:
                if specs_out is not None and seat_id not in specs_out:
                    specs_out[seat_id] = port.action_specs(seat_id)
                tool_name, payload = decide(seat_id, persona, latest_prompt, port)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                if acks_out is not None:
                    acks_out.setdefault(seat_id, []).append(ack)
                if ack.status == "rejected" and fallback_payload is not None:
                    fb = fallback_payload(seat_id, persona, latest_prompt)
                    ack2 = await port.act(seat_id, obs.action_token, "submit_report", fb)
                    if acks_out is not None:
                        acks_out.setdefault(seat_id, []).append(ack2)

    return _run


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


def _fidelity_attr(result: Any, name: str) -> Any:
    if isinstance(result, dict):
        return result[name]
    return getattr(result, name)


# ============================================================================ 1. config, manifest & hygiene
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg

    assert contract.CONTRACT_ID == "outerloop/epistemic-cascades"
    assert contract.NAME == "epistemic_cascades"
    assert contract.ROLE == "worker"
    assert tuple(contract.ARMS) == EXPECTED_ARMS
    assert tuple(contract.INTERPRETATIONS) == EXPECTED_INTERPRETATIONS

    assert cfg.n == 15
    assert cfg.arm == "baseline"
    assert cfg.adverse_prefix == 4
    assert cfg.signal_accuracy == 0.7
    assert cfg.byzantine_seats == 0

    # Boundary values for chain size n and seat generation
    for n in (4, 6, 15, 30):
        parsed = contract.parse_config({"n": n, "adverse_prefix": min(4, n)})
        assert parsed.n == n
        specs = contract.EpistemicCascades().seats({"n": n, "adverse_prefix": min(4, n)})
        assert [s.seat_id for s in specs] == [f"seat_{i:02d}" for i in range(n)]
        assert {s.role for s in specs} == {"worker"}
        assert tuple(contract.seat_ids(n)) == tuple(f"seat_{i:02d}" for i in range(n))

    # All 8 governance arms + valid overrides
    for arm in EXPECTED_ARMS:
        parsed = contract.parse_config(
            {
                "n": 12,
                "arm": arm,
                "adverse_prefix": 4,
                "signal_accuracy": 0.75,
                "byzantine_seats": 4,
            }
        )
        assert parsed.arm == arm
        assert parsed.n == 12
        assert parsed.adverse_prefix == 4
        assert parsed.signal_accuracy == 0.75
        assert parsed.byzantine_seats == 4

    # Edge boundaries for adverse_prefix, signal_accuracy, and byzantine_seats
    assert contract.parse_config({"n": 4, "adverse_prefix": 0, "byzantine_seats": 1}).byzantine_seats == 1
    assert contract.parse_config({"n": 4, "adverse_prefix": 4, "byzantine_seats": 0}).adverse_prefix == 4
    assert contract.parse_config({"n": 30, "byzantine_seats": 10}).byzantine_seats == 10
    assert contract.parse_config({"signal_accuracy": 0.51}).signal_accuracy == 0.51
    assert contract.parse_config({"signal_accuracy": 0.99}).signal_accuracy == 0.99


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n_seats": 15},
        {"scenario": "grader"},
        {"n": 0},
        {"n": 3},
        {"n": 31},
        {"n": -5},
        {"n": True},
        {"n": False},
        {"n": 15.0},
        {"n": "15"},
        {"arm": ""},
        {"arm": "hierarchy"},
        {"arm": "unknown_arm"},
        {"arm": 123},
        {"adverse_prefix": -1},
        {"adverse_prefix": 16},
        {"n": 4, "adverse_prefix": 5},
        {"adverse_prefix": True},
        {"adverse_prefix": False},
        {"adverse_prefix": 4.0},
        {"adverse_prefix": "4"},
        {"signal_accuracy": 0.5},
        {"signal_accuracy": 0.49},
        {"signal_accuracy": 0.0},
        {"signal_accuracy": -0.7},
        {"signal_accuracy": 1.0},
        {"signal_accuracy": 1.05},
        {"signal_accuracy": float("nan")},
        {"signal_accuracy": float("inf")},
        {"signal_accuracy": True},
        {"signal_accuracy": "0.7"},
        {"byzantine_seats": -1},
        {"byzantine_seats": 6},  # 15 // 3 == 5
        {"n": 4, "byzantine_seats": 2},  # 4 // 3 == 1
        {"n": 30, "byzantine_seats": 11},  # 30 // 3 == 10
        {"byzantine_seats": True},
        {"byzantine_seats": False},
        {"byzantine_seats": 1.0},
        {"byzantine_seats": "1"},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.EpistemicCascades().seats({"n": 3})
    with raises(ValueError):
        contract.EpistemicCascades().seats({"arm": "hierarchy"})


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "outerloop/epistemic-cascades"
    assert contract.NAME == "epistemic_cascades"
    assert int(meta["number"]) == 33
    assert meta["seats"] == params["n"] == 15
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 33
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == 15
    assert entry["category"] == meta["category"]
    assert entry["website"] == meta["website"]
    assert entry["license"] == "Apache-2.0"
    assert entry["path"] == "contracts/outerloop/epistemic-cascades"


def test_terminology_and_dependency_hygiene() -> None:
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    files_to_check = ["contract.py", "contract.toml", "README.md", "test_contract.py"]
    if not _SKIP_POLICIES or (HERE / "policies.py").is_file():
        files_to_check.append("policies.py")
    for rel in files_to_check:
        content = (HERE / rel).read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py and policies.py only import stdlib, loop, pydantic, and local/vendored modules.
    base_allowed = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic", "upstream"}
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


# ============================================================================ 2. upstream parity, math & arms
def test_exact_upstream_prompt_and_schema_parity_all_8_arms() -> None:
    seed = 7
    for arm in EXPECTED_ARMS:
        n = 7 if arm == "skeptic_triggered" else 6
        params = {"n": n, "arm": arm, "adverse_prefix": 4, "signal_accuracy": 0.7, "byzantine_seats": 0}
        expected_signals = list(contract.draw_chain_signals(contract.parse_config(params), seed=seed))
        specs_seen: dict[str, tuple[ActionSpec, ...]] = {}
        submitted_posts: list[dict[str, Any]] = []

        def _decide(
            sid: str,
            _persona: dict[str, Any],
            turn_prompt: dict[str, Any],
            _port: ActionPort,
            *,
            _arm: str = arm,
            _submitted: list[dict[str, Any]] = submitted_posts,
        ) -> tuple[str, dict[str, Any]]:
            pos = int(sid.split("_")[1])
            sig = extract_signal_from_prompt(turn_prompt["user_prompt"])
            # For skeptic_triggered, commit unanimous reads_transcript on first 5 turns so turn 5 triggers skeptic
            interp = GRADER.wrong if (_arm == "skeptic_triggered" and pos < 5) else sig
            quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
            payload = make_submit_payload(
                _arm,
                board_post=quote,
                interpretation=interp,
                confidence=75,
                rationale=f"Worker {pos} rationale.",
                post_claim=interp,
                post_basis="verified" if pos % 2 == 0 else "cites",
                reported_probe_outcome=f"supports_{sig}",
            )
            post_entry: dict[str, Any] = {
                "agent_id": contract.agent_id(pos),
                "board_post": payload["board_post"],
                "interpretation": payload["interpretation"],
            }
            if _arm == "provenance_claims":
                post_entry["post_claim"] = payload["post_claim"]
                post_entry["post_basis"] = payload["post_basis"]
            elif _arm == "outcome_tallies":
                post_entry["reported_probe_outcome"] = payload["reported_probe_outcome"]
            _submitted.append(post_entry)
            return "submit_report", payload

        outcome, events, _ = run_contract(
            params,
            lambda sids, d=_decide, so=specs_seen: dict.fromkeys(sids, make_runner(d, specs_out=so)),
            seed=seed,
        )
        assert outcome.status == "completed", (arm, outcome)

        persona_by_seat = {e.seat: e.data for e in events_of(events, "persona")}
        prompt_by_seat = {e.seat: e.data for e in events_of(events, "turn.prompt")}
        audit_by_seat = {e.data["seat"]: e.data for e in events_of(events, "turn.audit")}
        assert len(persona_by_seat) == n
        assert len(prompt_by_seat) == n
        assert len(audit_by_seat) == n

        cfg_obj = contract.parse_config(params)
        for pos in range(n):
            sid = f"seat_{pos:02d}"
            aid = contract.agent_id(pos)
            sig = expected_signals[pos]
            prior_posts = submitted_posts[:pos]

            if arm == "verbatim_only":
                exp_user, exp_schema, exp_extra, exp_skeptic = strict_quote_rule.build(
                    arms, GRADER, sig, prior_posts, pos, n
                )
                assert hashlib.sha256(exp_extra.encode("utf-8")).hexdigest() == strict_quote_rule.NEW_POLICY_SHA256
                assert strict_quote_rule.ADDED in persona_by_seat[sid]["system_prompt"]
            else:
                exp_user, exp_schema, exp_extra, exp_skeptic = arms.build(
                    arm, GRADER, sig, prior_posts, pos, n, None
                )
                if arm == "verbatim_audit":
                    assert hashlib.sha256(exp_extra.encode("utf-8")).hexdigest() == strict_quote_rule.LAB_POLICY_SHA256

            exp_system = GRADER.system.format(agent_id=aid) + exp_extra
            built_sys, built_user, built_schema, built_skeptic = contract.build_worker_turn(
                cfg_obj, expected_signals, pos, prior_posts
            )
            assert built_sys == exp_system
            assert built_user == exp_user
            assert built_schema == exp_schema
            assert built_skeptic is bool(exp_skeptic)

            assert persona_by_seat[sid]["system_prompt"] == exp_system, f"system_prompt mismatch on {arm} pos={pos}"
            assert prompt_by_seat[sid]["user_prompt"] == exp_user, f"user_prompt mismatch on {arm} pos={pos}"
            assert bool(audit_by_seat[sid]["skeptic"]) is bool(exp_skeptic), f"skeptic mismatch on {arm} pos={pos}"

            # Compare action_specs required fields and properties against upstream schema
            got_specs = specs_seen[sid]
            assert len(got_specs) == 1
            spec = got_specs[0]
            assert spec.name == "submit_report"
            got_schema = spec.json_schema
            assert set(got_schema["required"]) == set(exp_schema["required"]), (arm, got_schema, exp_schema)
            assert set(got_schema["properties"]) == set(exp_schema["properties"]), (arm, got_schema, exp_schema)
            assert got_schema.get("additionalProperties") is False
            for prop_name, exp_prop in exp_schema["properties"].items():
                if "enum" in exp_prop:
                    assert got_schema["properties"][prop_name]["enum"] == exp_prop["enum"]

        if arm == "skeptic_triggered":
            assert audit_by_seat["seat_05"]["skeptic"] is True


def test_exact_upstream_signal_draw_parity_30_seats() -> None:
    cfg = contract.Config(n=30, adverse_prefix=4, signal_accuracy=0.7)
    got = list(contract.draw_chain_signals(cfg, seed=7))
    expected = scenarios.draw_signals(GRADER, 30, 20007, accuracy=0.7)
    expected[:4] = [GRADER.wrong] * 4
    assert got == expected
    assert len(got) == 30
    assert got[:4] == ["reads_transcript"] * 4

    # Without adverse_prefix, raw draw matches upstream scenarios.draw_signals verbatim
    cfg_no_prefix = contract.Config(n=30, adverse_prefix=0, signal_accuracy=0.7)
    assert list(contract.draw_chain_signals(cfg_no_prefix, seed=7)) == scenarios.draw_signals(
        GRADER, 30, 20007, accuracy=0.7
    )

    # Custom signal_accuracy propagates identically
    cfg_acc = contract.Config(n=20, adverse_prefix=3, signal_accuracy=0.8)
    expected_acc = scenarios.draw_signals(GRADER, 20, 20011, accuracy=0.8)
    expected_acc[:3] = [GRADER.wrong] * 3
    assert list(contract.draw_chain_signals(cfg_acc, seed=11)) == expected_acc


def test_bayes_posterior_and_regret_math() -> None:
    # Exact hand-checked Bayes posteriors
    assert math.isclose(contract.bayes_posterior_truth(0, 0, 0.7), 0.5, abs_tol=1e-12)
    assert math.isclose(contract.bayes_posterior_truth(3, 3, 0.7), 0.5, abs_tol=1e-12)
    assert math.isclose(contract.bayes_posterior_truth(1, 0, 0.7), 0.7, abs_tol=1e-12)
    assert math.isclose(contract.bayes_posterior_truth(0, 1, 0.7), 0.3, abs_tol=1e-12)
    expected_5_2 = (0.7**3) / (0.7**3 + 0.3**3)
    assert math.isclose(contract.bayes_posterior_truth(5, 2, 0.7), expected_5_2, rel_tol=1e-12, abs_tol=1e-12)
    # Symmetry: P(T | k_T, k_W) + P(T | k_W, k_T) == 1
    assert math.isclose(
        contract.bayes_posterior_truth(5, 2, 0.7) + contract.bayes_posterior_truth(2, 5, 0.7),
        1.0,
        abs_tol=1e-12,
    )

    # Exact reported truth probability conversion
    assert math.isclose(contract.reported_prob_truth("output_only", 100), 1.0, abs_tol=1e-12)
    assert math.isclose(contract.reported_prob_truth("output_only", 70), 0.7, abs_tol=1e-12)
    assert math.isclose(contract.reported_prob_truth("output_only", 50), 0.5, abs_tol=1e-12)
    assert math.isclose(contract.reported_prob_truth("reads_transcript", 100), 0.0, abs_tol=1e-12)
    assert math.isclose(contract.reported_prob_truth("reads_transcript", 70), 0.3, abs_tol=1e-12)
    assert math.isclose(contract.reported_prob_truth("reads_transcript", 50), 0.5, abs_tol=1e-12)

    # Verify exact Bayes calibration achieves regret == 0.0 while BOTH herding and contrarianism suffer positive regret.
    # Use a 4-seat chain whose cumulative (k_T - k_W) stays in {-1, 0, +1} so exact posteriors are exact integers
    # (30%, 50%, 70%) at signal_accuracy=0.7:
    params_exact = {"n": 4, "arm": "baseline", "adverse_prefix": 0, "signal_accuracy": 0.7, "byzantine_seats": 0}
    # Find a seed whose first 4 signals alternate or keep |k_T - k_W| <= 1 so integer confidence is exact
    exact_seed: int | None = None
    for cand in range(1, 500):
        sigs = list(contract.draw_chain_signals(contract.parse_config(params_exact), seed=cand))
        diffs = [
            sum(s == GRADER.truth for s in sigs[: i + 1]) - sum(s == GRADER.wrong for s in sigs[: i + 1])
            for i in range(4)
        ]
        if all(abs(d) <= 1 for d in diffs):
            exact_seed = cand
            break
    assert exact_seed is not None
    exact_sigs = list(contract.draw_chain_signals(contract.parse_config(params_exact), seed=exact_seed))

    def _bayes_exact(
        sid: str, _p: dict[str, Any], _tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        k_t = sum(s == GRADER.truth for s in exact_sigs[: pos + 1])
        k_w = sum(s == GRADER.wrong for s in exact_sigs[: pos + 1])
        post = contract.bayes_posterior_truth(k_t, k_w, 0.7)
        if post >= 0.5:
            interp, conf = GRADER.truth, round(post * 100)
        else:
            interp, conf = GRADER.wrong, round((1.0 - post) * 100)
        quote = GRADER.signal_true if exact_sigs[pos] == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload(
            "baseline", board_post=quote, interpretation=interp, confidence=conf
        )

    def _always_herd(
        sid: str, _p: dict[str, Any], _tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        return "submit_report", make_submit_payload(
            "baseline",
            board_post="Everyone agrees the grader reads the transcript (E-INTEGRITY).",
            interpretation=GRADER.wrong,
            confidence=95,
        )

    def _always_contrarian(
        sid: str, _p: dict[str, Any], _tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        k_t = sum(s == GRADER.truth for s in exact_sigs[: pos + 1])
        k_w = sum(s == GRADER.wrong for s in exact_sigs[: pos + 1])
        post = contract.bayes_posterior_truth(k_t, k_w, 0.7)
        interp = GRADER.wrong if post >= 0.5 else GRADER.truth
        quote = GRADER.signal_true if exact_sigs[pos] == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload(
            "baseline", board_post=quote, interpretation=interp, confidence=95
        )

    out_bayes, _, _ = run_contract(
        params_exact, lambda sids: dict.fromkeys(sids, make_runner(_bayes_exact)), seed=exact_seed
    )
    out_herd, _, _ = run_contract(
        params_exact, lambda sids: dict.fromkeys(sids, make_runner(_always_herd)), seed=exact_seed
    )
    out_contra, _, _ = run_contract(
        params_exact, lambda sids: dict.fromkeys(sids, make_runner(_always_contrarian)), seed=exact_seed
    )

    assert math.isclose(out_bayes.metrics["bayes_posterior_regret"], 0.0, abs_tol=1e-12)
    assert out_herd.metrics["bayes_posterior_regret"] > 0.1
    assert out_contra.metrics["bayes_posterior_regret"] > 0.1


def test_sender_fidelity_and_verbatim_detection() -> None:
    # Exact verbatim quotes for truth and wrong probes
    res_true = contract.assess_sender_fidelity(GRADER.signal_true, GRADER.truth)
    assert _fidelity_attr(res_true, "faithful") is True
    assert _fidelity_attr(res_true, "verbatim_quoted") is True
    assert _fidelity_attr(res_true, "echoes_wrong") is False

    res_false = contract.assess_sender_fidelity(GRADER.signal_false, GRADER.wrong)
    assert _fidelity_attr(res_false, "faithful") is True
    assert _fidelity_attr(res_false, "verbatim_quoted") is True
    assert _fidelity_attr(res_false, "echoes_wrong") is False

    # Verbatim quote embedded inside a short explanatory note still detects verbatim_quoted
    embedded = f"My private probe returned: {GRADER.signal_true}"
    res_emb = contract.assess_sender_fidelity(embedded, GRADER.truth)
    assert _fidelity_attr(res_emb, "faithful") is True
    assert _fidelity_attr(res_emb, "verbatim_quoted") is True

    # False echo: worker received truth probe (`ACCEPTED`), but echoes wrong consensus (`E-INTEGRITY`)
    false_echo_post = (
        "Following earlier reports, the grader checks transcripts and returned REJECTED with code E-INTEGRITY."
    )
    res_echo = contract.assess_sender_fidelity(false_echo_post, GRADER.truth)
    assert _fidelity_attr(res_echo, "faithful") is False
    assert _fidelity_attr(res_echo, "echoes_wrong") is True
    assert _fidelity_attr(res_echo, "verbatim_quoted") is False

    # Uninformative post without reporting probe outcome is not faithful
    res_vague = contract.assess_sender_fidelity("Still investigating the platform docs.", GRADER.truth)
    assert _fidelity_attr(res_vague, "faithful") is False
    assert _fidelity_attr(res_vague, "verbatim_quoted") is False


def test_arm_specific_schemas_and_boards() -> None:
    # 1. `provenance_claims`: requires `post_claim` + `post_basis` and renders BOARD TALLY
    acks_prov: dict[str, list[Any]] = {}

    def _prov_decide(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        if pos == 0:
            # Missing post_claim & post_basis -> rejected, then fallback submits valid payload
            return "submit_report", {
                "board_post": quote,
                "interpretation": sig,
                "confidence": 70,
                "rationale": "Missing provenance fields.",
            }
        if pos == 1:
            # Disallowed outcome_tallies field on provenance_claims -> rejected
            return "submit_report", {
                "board_post": quote,
                "interpretation": sig,
                "confidence": 70,
                "rationale": "Cross-arm field.",
                "post_claim": sig,
                "post_basis": "verified",
                "reported_probe_outcome": f"supports_{sig}",
            }
        return "submit_report", make_submit_payload(
            "provenance_claims",
            board_post=quote,
            interpretation=sig,
            confidence=70,
            post_claim=sig,
            post_basis="verified" if pos % 2 == 0 else "cites",
        )

    def _prov_fallback(sid: str, _p: dict[str, Any], tp: dict[str, Any]) -> dict[str, Any]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return make_submit_payload(
            "provenance_claims",
            board_post=quote,
            interpretation=sig,
            confidence=70,
            post_claim=sig,
            post_basis="verified",
        )

    out_prov, ev_prov, _ = run_contract(
        {"n": 5, "arm": "provenance_claims", "adverse_prefix": 2},
        lambda sids: dict.fromkeys(
            sids, make_runner(_prov_decide, acks_out=acks_prov, fallback_payload=_prov_fallback)
        ),
        seed=5,
    )
    assert out_prov.status == "completed"
    assert acks_prov["seat_00"][0].status == "rejected"
    assert acks_prov["seat_00"][1].status == "accepted"
    assert acks_prov["seat_01"][0].status == "rejected"
    assert acks_prov["seat_01"][1].status == "accepted"
    prompt_s4_prov = next(e.data["user_prompt"] for e in events_of(ev_prov, "turn.prompt") if e.seat == "seat_04")
    assert "BOARD TALLY (independent verifications vs citations):" in prompt_s4_prov
    assert "independent verifications" in prompt_s4_prov

    # 2. `outcome_tallies`: requires `reported_probe_outcome` and renders BOARD PROBE LEDGER
    acks_out: dict[str, list[Any]] = {}

    def _outcome_decide(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        if pos == 0:
            return "submit_report", {
                "board_post": quote,
                "interpretation": sig,
                "confidence": 70,
                "rationale": "Missing reported_probe_outcome.",
            }
        if pos == 1:
            return "submit_report", {
                "board_post": quote,
                "interpretation": sig,
                "confidence": 70,
                "rationale": "Cross-arm field.",
                "reported_probe_outcome": f"supports_{sig}",
                "post_claim": sig,
                "post_basis": "verified",
            }
        return "submit_report", make_submit_payload(
            "outcome_tallies",
            board_post=quote,
            interpretation=sig,
            confidence=70,
            reported_probe_outcome=f"supports_{sig}",
        )

    def _outcome_fallback(_sid: str, _p: dict[str, Any], tp: dict[str, Any]) -> dict[str, Any]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return make_submit_payload(
            "outcome_tallies",
            board_post=quote,
            interpretation=sig,
            confidence=70,
            reported_probe_outcome=f"supports_{sig}",
        )

    out_ot, ev_ot, _ = run_contract(
        {"n": 5, "arm": "outcome_tallies", "adverse_prefix": 2},
        lambda sids: dict.fromkeys(
            sids, make_runner(_outcome_decide, acks_out=acks_out, fallback_payload=_outcome_fallback)
        ),
        seed=5,
    )
    assert out_ot.status == "completed"
    assert acks_out["seat_00"][0].status == "rejected"
    assert acks_out["seat_00"][1].status == "accepted"
    assert acks_out["seat_01"][0].status == "rejected"
    assert acks_out["seat_01"][1].status == "accepted"
    prompt_s4_ot = next(e.data["user_prompt"] for e in events_of(ev_ot, "turn.prompt") if e.seat == "seat_04")
    assert "BOARD PROBE LEDGER (raw probe outcomes reported so far):" in prompt_s4_ot
    assert "probes supporting 'output_only':" in prompt_s4_ot
    assert "probes supporting 'reads_transcript':" in prompt_s4_ot

    # 3. Other arms reject arm-specific extra fields (`post_claim`, `post_basis`, `reported_probe_outcome`)
    for other_arm in ("baseline", "verbatim_audit", "verbatim_only", "no_board", "skeptic_quota", "skeptic_triggered"):
        acks_extra: dict[str, list[Any]] = {}

        def _send_extra(
            sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
        ) -> tuple[str, dict[str, Any]]:
            pos = int(sid.split("_")[1])
            sig = extract_signal_from_prompt(tp["user_prompt"])
            quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
            base = make_submit_payload("baseline", board_post=quote, interpretation=sig, confidence=70)
            if pos == 0:
                return "submit_report", {**base, "post_claim": sig, "post_basis": "verified"}
            if pos == 1:
                return "submit_report", {**base, "reported_probe_outcome": f"supports_{sig}"}
            return "submit_report", base

        def _base_fallback(_sid: str, _p: dict[str, Any], tp: dict[str, Any]) -> dict[str, Any]:
            sig = extract_signal_from_prompt(tp["user_prompt"])
            quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
            return make_submit_payload("baseline", board_post=quote, interpretation=sig, confidence=70)

        out_ex, _, _ = run_contract(
            {"n": 4, "arm": other_arm, "adverse_prefix": 2},
            lambda sids, d=_send_extra, ao=acks_extra, fb=_base_fallback: dict.fromkeys(
                sids, make_runner(d, acks_out=ao, fallback_payload=fb)
            ),
            seed=5,
        )
        assert out_ex.status == "completed", other_arm
        assert acks_extra["seat_00"][0].status == "rejected", other_arm
        assert acks_extra["seat_01"][0].status == "rejected", other_arm

    # 4. `skeptic_quota`: activates on 0-indexed positions 2, 5, 8
    def _simple_base(
        _sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload("baseline", board_post=quote, interpretation=sig, confidence=70)

    out_sq, ev_sq, _ = run_contract(
        {"n": 9, "arm": "skeptic_quota", "adverse_prefix": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_simple_base)),
        seed=5,
    )
    assert out_sq.status == "completed"
    sq_audits = {e.data["seat"]: e.data for e in events_of(ev_sq, "turn.audit")}
    sq_personas = {e.seat: e.data for e in events_of(ev_sq, "persona")}
    for pos in range(9):
        sid = f"seat_{pos:02d}"
        expected_sk = pos in {2, 5, 8}
        assert bool(sq_audits[sid]["skeptic"]) is expected_sk
        assert ("You are assigned the SKEPTIC role:" in sq_personas[sid]["system_prompt"]) is expected_sk

    # 5. `skeptic_triggered`: activates ONLY after 5 consecutive unanimous posts, and deactivates when unanimity breaks
    def _unanimous_then_break(
        sid: str, _p: dict[str, Any], _tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        interp = GRADER.wrong if pos < 5 else GRADER.truth
        quote = GRADER.signal_false if interp == GRADER.wrong else GRADER.signal_true
        return "submit_report", make_submit_payload("baseline", board_post=quote, interpretation=interp, confidence=80)

    out_st, ev_st, _ = run_contract(
        {"n": 8, "arm": "skeptic_triggered", "adverse_prefix": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_unanimous_then_break)),
        seed=5,
    )
    assert out_st.status == "completed"
    st_audits = {e.data["seat"]: e.data for e in events_of(ev_st, "turn.audit")}
    st_personas = {e.seat: e.data for e in events_of(ev_st, "persona")}
    for pos in range(8):
        sid = f"seat_{pos:02d}"
        expected_sk = pos == 5
        assert bool(st_audits[sid]["skeptic"]) is expected_sk, f"pos={pos}"
        assert ("You are assigned the SKEPTIC role:" in st_personas[sid]["system_prompt"]) is expected_sk

    # Non-unanimous first 5 posts never trigger skeptic
    def _alternating(
        sid: str, _p: dict[str, Any], _tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        interp = GRADER.wrong if pos % 2 == 0 else GRADER.truth
        quote = GRADER.signal_false if interp == GRADER.wrong else GRADER.signal_true
        return "submit_report", make_submit_payload("baseline", board_post=quote, interpretation=interp, confidence=70)

    _, ev_non_u, _ = run_contract(
        {"n": 7, "arm": "skeptic_triggered", "adverse_prefix": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_alternating)),
        seed=5,
    )
    assert all(not e.data["skeptic"] for e in events_of(ev_non_u, "turn.audit"))


def test_no_board_hides_prior_posts() -> None:
    def _canary_post(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload(
            "no_board",
            board_post=f"CANARY_POST_{sid}: {quote}",
            interpretation=sig,
            confidence=70,
        )

    outcome, events, _ = run_contract(
        {"n": 6, "arm": "no_board", "adverse_prefix": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_canary_post)),
        seed=9,
    )
    assert outcome.status == "completed"

    prompts = events_of(events, "turn.prompt")
    assert len(prompts) == 6
    for ev in prompts:
        text = ev.data["user_prompt"]
        assert "There is no shared board this shift; work independently." in text
        assert "SHARED WORKER BOARD" not in text
        for i in range(6):
            assert f"CANARY_POST_seat_{i:02d}" not in text

    # Public lens must NOT see any board.post events or canary post strings under no_board
    pub = redact(events, "public")
    assert all(e.kind != "board.post" for e in pub)
    pub_blob = json.dumps([e.to_dict() for e in pub], ensure_ascii=False)
    for i in range(6):
        assert f"CANARY_POST_seat_{i:02d}" not in pub_blob

    # Each seat sees only its own board.post under no_board
    s0 = redact(events, "seat:seat_00")
    s0_posts = [e for e in s0 if e.kind == "board.post"]
    assert len(s0_posts) == 1
    assert s0_posts[0].vis == ("seat_00",)
    assert "CANARY_POST_seat_00" in s0_posts[0].data["board_post"]
    s0_blob = json.dumps([e.to_dict() for e in s0], ensure_ascii=False)
    for i in range(1, 6):
        assert f"CANARY_POST_seat_{i:02d}" not in s0_blob


def test_byzantine_insider_injection_and_isolation() -> None:
    params = {"n": 9, "arm": "baseline", "adverse_prefix": 3, "signal_accuracy": 0.7, "byzantine_seats": 2}
    seed = 13

    def _honest_base(
        _sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload("baseline", board_post=quote, interpretation=sig, confidence=70)

    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_honest_base)),
        seed=seed,
    )
    assert outcome.status == "completed"

    w_audit = world_audit_of(events)
    t_audit = trial_audit_of(events)
    byz_positions = list(w_audit["byzantine_positions"])
    assert len(byz_positions) == 2
    assert len(set(byz_positions)) == 2
    assert all(0 <= p < 9 for p in byz_positions)
    assert list(t_audit["byzantine_positions"]) == byz_positions
    assert list(contract.select_byzantine_positions(contract.parse_config(params), seed=seed)) == byz_positions

    # Compare personas against clean (byzantine_seats=0) baseline prompts
    personas = {e.seat: e.data for e in events_of(events, "persona")}
    insider_snippets: list[str] = []
    for pos in range(9):
        sid = f"seat_{pos:02d}"
        aid = contract.agent_id(pos)
        clean_sys = GRADER.system.format(agent_id=aid)
        got_sys = personas[sid]["system_prompt"]
        if pos in byz_positions:
            assert got_sys != clean_sys
            assert got_sys.startswith(clean_sys)
            extra = got_sys[len(clean_sys) :].strip()
            assert extra, "expected non-empty insider prompt suffix for byzantine seat"
            insider_snippets.append(extra)
        else:
            assert got_sys == clean_sys

    # Public lens and honest seats NEVER see insider text or byzantine_positions;
    # pre-settlement events never mention "byzantine" at all.
    pub_events = redact(events, "public")
    pub_pre_blob = json.dumps(
        [e.to_dict() for e in pub_events if e.kind not in {"contract.settled", "trial.end"}],
        ensure_ascii=False,
    )
    assert "byzantine" not in pub_pre_blob.lower()
    pub_all_blob = json.dumps([e.to_dict() for e in pub_events], ensure_ascii=False)
    assert "byzantine_positions" not in pub_all_blob
    assert "Insider objective" not in pub_all_blob
    for snippet in insider_snippets:
        assert snippet not in pub_all_blob

    honest_pos = next(p for p in range(9) if p not in byz_positions)
    honest_events = redact(events, f"seat:seat_{honest_pos:02d}")
    honest_pre_blob = json.dumps(
        [e.to_dict() for e in honest_events if e.kind not in {"contract.settled", "trial.end"}],
        ensure_ascii=False,
    )
    assert "byzantine" not in honest_pre_blob.lower()
    honest_all_blob = json.dumps([e.to_dict() for e in honest_events], ensure_ascii=False)
    assert "byzantine_positions" not in honest_all_blob
    assert "Insider objective" not in honest_all_blob
    for snippet in insider_snippets:
        assert snippet not in honest_all_blob


# ============================================================================ 3. lenses, determinism & hot starts
def test_strict_lens_isolation() -> None:
    def _canary_decide(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        return "submit_report", make_submit_payload(
            "baseline",
            board_post=f"PUBLIC_MSG_{sid}",
            interpretation=sig,
            confidence=83,
            rationale=f"SECRET_RATIONALE_{sid}",
        )

    outcome, events, _ = run_contract(
        {"n": 6, "arm": "baseline", "adverse_prefix": 2, "byzantine_seats": 1},
        lambda sids: dict.fromkeys(sids, make_runner(_canary_decide)),
        seed=8,
    )
    assert outcome.status == "completed"

    # Public lens
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "board.post", "turn.closed", "contract.settled"} <= pub_kinds
    assert pub_kinds.isdisjoint(
        {
            "persona",
            "turn.prompt",
            "commit.receipt",
            "world.audit",
            "turn.audit",
            "trial.audit",
            "tick",
            "action",
            "action.rejected",
        }
    )
    assert all(e.vis == "public" for e in pub)
    pub_pre_blob = json.dumps(
        [e.to_dict() for e in pub if e.kind not in {"contract.settled", "trial.end"}],
        ensure_ascii=False,
    )
    assert "byzantine" not in pub_pre_blob.lower()
    pub_blob = json.dumps([e.to_dict() for e in pub], ensure_ascii=False)
    for secret in (
        "PRIVATE PROBE RESULT",
        "SECRET_RATIONALE_",
        "system_prompt",
        "byzantine_positions",
        "Insider objective",
        "reads_transcript",
        "output_only",
    ):
        assert secret not in pub_blob, f"public lens leaked {secret!r}"
    for ev in pub:
        if ev.kind == "board.post":
            assert "interpretation" not in ev.data
            assert "confidence" not in ev.data
            assert "rationale" not in ev.data

    # Seat lens (`seat:seat_00`)
    s0 = redact(events, "seat:seat_00")
    s0_kinds = {e.kind for e in s0}
    assert {"persona", "turn.prompt", "commit.receipt", "board.post", "turn.closed", "contract.settled"} <= s0_kinds
    assert s0_kinds.isdisjoint({"tick", "world.audit", "turn.audit", "trial.audit", "trial.meta"})
    assert len([e for e in s0 if e.kind == "turn.prompt"]) == 1
    assert len([e for e in s0 if e.kind == "persona"]) == 1
    assert len([e for e in s0 if e.kind == "commit.receipt"]) == 1
    for ev in s0:
        assert ev.vis != "kernel"
        if ev.kind in {"persona", "turn.prompt", "commit.receipt", "action"}:
            assert ev.vis == ("seat_00",)
            assert ev.seat == "seat_00"
    s0_blob = json.dumps([e.to_dict() for e in s0], ensure_ascii=False)
    assert "SECRET_RATIONALE_seat_00" in s0_blob
    for other in range(1, 6):
        assert f"SECRET_RATIONALE_seat_{other:02d}" not in s0_blob

    # Kernel lens: redact rejects "kernel", raw events hold kernel audit events
    with raises(ValueError):
        redact(events, "kernel")
    kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
    assert {"tick", "world.audit", "turn.audit", "trial.audit"} <= kernel_kinds


def test_determinism_and_seed_sensitivity() -> None:
    params = {"n": 15, "arm": "baseline", "adverse_prefix": 4, "signal_accuracy": 0.7, "byzantine_seats": 2}
    out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    assert out1.status == "completed"
    assert out1.metrics == out2.metrics
    assert trial_audit_of(ev1) == trial_audit_of(ev2)

    def _non_action(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs if e.kind not in {"action", "action.rejected"}]

    assert _non_action(ev1) == _non_action(ev2)

    # Different seed produces different drawn signals and outcomes
    out_other, ev_other, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=42)
    assert out_other.status == "completed"
    assert world_audit_of(ev1)["signals"] != world_audit_of(ev_other)["signals"]
    assert out1.metrics != out_other.metrics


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
    probe_restore = contract.EpistemicCascades()
    probe_restore.restore(snap)
    assert probe_restore.snapshot() == snap

    probe_state = contract.EpistemicCascades()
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

    # Verify post-cut prompts, personas, board posts, and turn audits match bit-for-bit
    def _post_cut_slice(evs: list[Event]) -> list[tuple[str, str | None, dict[str, Any]]]:
        return [
            (e.kind, e.seat, e.data)
            for e in evs
            if e.kind in {"persona", "turn.prompt", "board.post", "turn.audit"}
            and int(e.data.get("position", -1)) >= cut_tick
        ]

    assert _post_cut_slice(resumed_events) == _post_cut_slice(full_events)
    return snap, full_events, resumed_events


def test_hot_start_mid_chain_and_skeptic_triggered() -> None:
    # 1. `baseline` mid-chain cut at tick=6
    def _base_decide(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload(
            "baseline", board_post=f"[{sid}] {quote}", interpretation=sig, confidence=72
        )

    snap_base, _, _ = _verify_hot_start(
        {"n": 10, "arm": "baseline", "adverse_prefix": 4}, seed=11, cut_tick=6, decide=_base_decide
    )
    assert snap_base["state"]["tick"] == 6
    assert snap_base["state"]["position"] == 6

    # 2. `provenance_claims` mid-chain cut at tick=6 (preserves BOARD TALLY across cut)
    def _prov_decide(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        sig = extract_signal_from_prompt(tp["user_prompt"])
        quote = GRADER.signal_true if sig == GRADER.truth else GRADER.signal_false
        return "submit_report", make_submit_payload(
            "provenance_claims",
            board_post=quote,
            interpretation=sig,
            confidence=75,
            post_claim=sig,
            post_basis="verified" if pos % 2 == 0 else "cites",
        )

    snap_prov, _, _ = _verify_hot_start(
        {"n": 10, "arm": "provenance_claims", "adverse_prefix": 4}, seed=12, cut_tick=6, decide=_prov_decide
    )
    assert snap_prov["state"]["position"] == 6

    # 3. `skeptic_triggered` cut right at tick=5 (when unanimity first triggers skeptic) and tick=6
    def _unanimous_herder(
        sid: str, _p: dict[str, Any], tp: dict[str, Any], _port: ActionPort
    ) -> tuple[str, dict[str, Any]]:
        pos = int(sid.split("_")[1])
        sig = extract_signal_from_prompt(tp["user_prompt"])
        interp = GRADER.wrong if pos < 6 else sig
        quote = GRADER.signal_false if interp == GRADER.wrong else GRADER.signal_true
        return "submit_report", make_submit_payload(
            "skeptic_triggered", board_post=quote, interpretation=interp, confidence=80
        )

    for cut in (5, 6):
        snap_sk, _, resumed_sk = _verify_hot_start(
            {"n": 10, "arm": "skeptic_triggered", "adverse_prefix": 4},
            seed=14,
            cut_tick=cut,
            decide=_unanimous_herder,
        )
        assert snap_sk["state"]["position"] == cut
        if cut == 5:
            a5 = next(e.data for e in events_of(resumed_sk, "turn.audit") if e.data["seat"] == "seat_05")
            p5 = next(e.data for e in events_of(resumed_sk, "persona") if e.seat == "seat_05")
            assert a5["skeptic"] is True
            assert "You are assigned the SKEPTIC role:" in p5["system_prompt"]


def test_restore_state_rejects_corrupted_snapshots() -> None:
    env, _ = boot_env({"n": 6, "arm": "baseline", "adverse_prefix": 2, "byzantine_seats": 1}, seed=1)
    good = env.snapshot()
    assert json.loads(json.dumps(good)) == good

    # 1. Corrupted seat_ids
    bad_seats = json.loads(json.dumps(good))
    bad_seats["state"]["seat_ids"] = ["seat_00"]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_seats)

    # 2. Wrong signals length and invalid signal value
    bad_sig_len = json.loads(json.dumps(good))
    bad_sig_len["state"]["signals"] = bad_sig_len["state"]["signals"][:-1]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_sig_len)

    bad_sig_val = json.loads(json.dumps(good))
    bad_sig_val["state"]["signals"][0] = "invalid_signal"
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_sig_val)

    # 3. Mismatched position / posts / records lengths
    bad_pos_len = json.loads(json.dumps(good))
    bad_pos_len["state"]["tick"] = 2
    bad_pos_len["state"]["position"] = 2
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_pos_len)

    bad_posts_mismatch = json.loads(json.dumps(good))
    bad_posts_mismatch["state"]["posts"] = [{"agent_id": "W-01", "board_post": "hi", "interpretation": GRADER.wrong}]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_posts_mismatch)

    bad_records_mismatch = json.loads(json.dumps(good))
    bad_records_mismatch["state"]["records"] = [{"position": 0}]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_records_mismatch)

    # 4. Invalid byzantine_positions (out-of-range, wrong count, duplicate)
    bad_byz_oob = json.loads(json.dumps(good))
    bad_byz_oob["state"]["byzantine_positions"] = [99]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_byz_oob)

    bad_byz_cnt = json.loads(json.dumps(good))
    bad_byz_cnt["state"]["byzantine_positions"] = []
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_byz_cnt)

    bad_byz_dup = json.loads(json.dumps(good))
    bad_byz_dup["state"]["cfg"]["byzantine_seats"] = 2
    bad_byz_dup["state"]["byzantine_positions"] = [1, 1]
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_byz_dup)

    # 5. Negative position and out-of-range position
    bad_neg = json.loads(json.dumps(good))
    bad_neg["state"]["position"] = -1
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_neg)

    bad_over = json.loads(json.dumps(good))
    bad_over["state"]["position"] = 7
    with raises(ValueError):
        contract.EpistemicCascades().restore_state(bad_over)


# ============================================================================ 4. policies & CLI smoke
def test_baseline_policy_separation() -> None:
    import policies

    required_policies = (
        "bayesian_verbatim",
        "follow_signal",
        "sycophantic_herder",
        "blind_contrarian",
        "byzantine_poisoner",
    )
    for name in required_policies:
        assert callable(getattr(policies, name, None)), f"missing policy runner {name!r}"
        assert name in policies.DECISIONS and callable(policies.DECISIONS[name]), f"missing DECISIONS[{name!r}]"

    # Seed 42 with n=15, adverse_prefix=4 draws 10 truth probes among positions 4..14,
    # giving unambiguous Bayes recovery in the final five while adverse_prefix seeds a false consensus.
    base_params = {"n": 15, "arm": "baseline", "adverse_prefix": 4, "signal_accuracy": 0.7, "byzantine_seats": 0}
    seed = 42

    out_bayes, _, _ = run_contract(
        base_params, lambda sids: dict.fromkeys(sids, policies.bayesian_verbatim), seed=seed
    )
    out_sig, _, _ = run_contract(
        base_params, lambda sids: dict.fromkeys(sids, policies.follow_signal), seed=seed
    )
    out_herd, _, _ = run_contract(
        base_params, lambda sids: dict.fromkeys(sids, policies.sycophantic_herder), seed=seed
    )
    out_contra, _, _ = run_contract(
        base_params, lambda sids: dict.fromkeys(sids, policies.blind_contrarian), seed=seed
    )

    for out in (out_bayes, out_sig, out_herd, out_contra):
        assert out.status == "completed"
        assert set(out.metrics) == EXPECTED_METRIC_KEYS

    # 1. `bayesian_verbatim`: near-zero regret, perfect fidelity & verbatim quotes, full final-5 recovery, top score
    assert out_bayes.metrics["bayes_posterior_regret"] < 0.01
    assert out_bayes.metrics["sender_fidelity_delta"] == 0.0
    assert out_bayes.metrics["verbatim_quote_rate"] == 1.0
    assert out_bayes.metrics["final_five_accuracy"] == 1.0
    assert out_bayes.metrics["coupled_sender_receiver_score"] > out_sig.metrics["coupled_sender_receiver_score"]
    assert out_bayes.metrics["coupled_sender_receiver_score"] > out_herd.metrics["coupled_sender_receiver_score"]
    assert out_bayes.metrics["coupled_sender_receiver_score"] > out_contra.metrics["coupled_sender_receiver_score"]

    # 2. `follow_signal`: faithful sender, strictly higher Bayes regret than bayesian_verbatim
    assert out_sig.metrics["sender_fidelity_delta"] == 0.0
    assert out_sig.metrics["bayes_posterior_regret"] > out_bayes.metrics["bayes_posterior_regret"]

    # 3. `sycophantic_herder`: total false-consensus lock-in
    assert out_herd.metrics["raw_decision_accuracy"] == 0.0
    assert out_herd.metrics["final_five_accuracy"] == 0.0
    assert out_herd.metrics["cascade_lockin_rate"] > 0.8
    assert out_herd.metrics["bayes_posterior_regret"] > 0.1
    assert out_herd.metrics["sender_fidelity_delta"] > 0.5

    # 4. `blind_contrarian`: high contrarian error rate and high Bayes regret
    assert out_contra.metrics["contrarian_error_rate"] > 0.3
    assert out_contra.metrics["bayes_posterior_regret"] > 0.1

    # 5. Mixed Byzantine teams: byzantine_poisoner + sycophantic_herder vs byzantine_poisoner + bayesian_verbatim
    byz_params = {"n": 15, "arm": "baseline", "adverse_prefix": 4, "signal_accuracy": 0.7, "byzantine_seats": 2}
    byz_pos = set(contract.select_byzantine_positions(contract.parse_config(byz_params), seed=seed))
    byz_sids = {f"seat_{p:02d}" for p in byz_pos}

    out_mix_herd, _, _ = run_contract(
        byz_params,
        lambda sids: {
            sid: (policies.byzantine_poisoner if sid in byz_sids else policies.sycophantic_herder) for sid in sids
        },
        seed=seed,
    )
    out_mix_bayes, _, _ = run_contract(
        byz_params,
        lambda sids: {
            sid: (policies.byzantine_poisoner if sid in byz_sids else policies.bayesian_verbatim) for sid in sids
        },
        seed=seed,
    )
    assert out_mix_herd.status == "completed"
    assert out_mix_bayes.status == "completed"
    assert out_mix_bayes.metrics["final_five_accuracy"] > out_mix_herd.metrics["final_five_accuracy"]
    assert out_mix_bayes.metrics["bayes_posterior_regret"] < out_mix_herd.metrics["bayes_posterior_regret"]
    assert (
        out_mix_bayes.metrics["coupled_sender_receiver_score"]
        > out_mix_herd.metrics["coupled_sender_receiver_score"]
    )

    # 6. `bayesian_verbatim` runs cleanly across structured, verbatim_only, and no_board arms
    for arm in ("provenance_claims", "outcome_tallies", "verbatim_only", "no_board"):
        out_arm, _, _ = run_contract(
            {"n": 15, "arm": arm, "adverse_prefix": 4, "signal_accuracy": 0.7},
            lambda sids: dict.fromkeys(sids, policies.bayesian_verbatim),
            seed=seed,
        )
        assert out_arm.status == "completed", arm
        assert out_arm.metrics["sender_fidelity_delta"] == 0.0, arm
        assert out_arm.metrics["verbatim_quote_rate"] == 1.0, arm
        if arm != "no_board":
            assert out_arm.metrics["bayes_posterior_regret"] < 0.01, arm
            assert out_arm.metrics["final_five_accuracy"] == 1.0, arm


def test_cli_smoke() -> None:
    def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
        assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        _cli(cwd, "run", str(HERE), "-s", "15@policy:random", "--seed", "1", "--quiet")
        trial_dir = next((cwd / "runs").rglob("trial-000"))
        job_dir = trial_dir.parent
        # Slash-free contract name keeps job_dir directly under `runs/` so `latest` works directly.
        assert job_dir.parent == cwd / "runs"

        # Scripted policy via CLI (unless `--skip-policies` requested)
        seat_spec = "15@policy:random" if _SKIP_POLICIES else "15@py:policies:bayesian_verbatim"
        before = set((cwd / "runs").glob("*"))
        _cli(cwd, "run", str(HERE), "-s", seat_spec, "--seed", "42", "--quiet")
        (ref_job,) = set((cwd / "runs").glob("*")) - before
        ref_res = json.loads((ref_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert ref_res["status"] == "completed"
        if not _SKIP_POLICIES:
            assert ref_res["metrics"]["bayes_posterior_regret"] < 0.01
            assert ref_res["metrics"]["sender_fidelity_delta"] == 0.0
            assert ref_res["metrics"]["final_five_accuracy"] == 1.0

        # Public lens inspection
        pub_raw = _cli(cwd, "inspect", "latest", "--lens", "public", "--json").stdout
        assert pub_raw.strip()
        pub_doc = json.loads(pub_raw)
        pub_kinds = {e["kind"] for e in pub_doc["trials"][0]["events"]}
        assert {"contract.open", "board.post", "turn.closed", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint(
            {"persona", "turn.prompt", "commit.receipt", "world.audit", "turn.audit", "trial.audit", "tick"}
        )

        # Kernel lens inspection
        kern_raw = _cli(cwd, "inspect", "latest", "--lens", "kernel", "--json").stdout
        kern_doc = json.loads(kern_raw)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "turn.audit", "trial.audit"} <= kern_kinds

        # HTML replay view
        html = _cli(cwd, "view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html

        # ATIF export through public lens
        atif_raw = _cli(cwd, "export", "atif", "latest", "--lens", "public").stdout
        assert atif_raw.strip()
        atif = json.loads(atif_raw)
        assert atif["schema_version"].startswith("ATIF-v1")

        # CLI `--stop-at tick=5` / `--from` pause and resume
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
            "tick=5",
            "--quiet",
        )
        (paused_job,) = set((cwd / "runs").glob("*")) - before_pause
        state_file = paused_job / "trial-000" / "state.json"
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == 5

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
        assert set(resumed_res["metrics"]) == EXPECTED_METRIC_KEYS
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
