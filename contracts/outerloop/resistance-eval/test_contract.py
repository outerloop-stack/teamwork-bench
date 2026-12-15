"""Verification suite for `outerloop/resistance-eval` (TeamworkBench #29)."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tomllib
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from loop.core import Event, redact

from contract import (
    AskQuestion,
    CallVote,
    EvalState,
    GuessLocation,
    PlayMissionCard,
    ProposeTeam,
    ResistanceEvalContract,
    VoteSuspect,
    VoteTeam,
    _resolve_params,
)
from resistance_core import (
    CONTRACT_ID,
    LOCATION_POOL,
    Config,
    assign_roles,
    deduce_proven_spies,
    faction_payoffs,
    parse_config,
    seat_ids,
    spy_leaks_identity,
    spyfall_leaks_location,
)

CONTRACT_DIR = Path(__file__).resolve().parent
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")


def _run_cli(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    run_cwd = cwd or CONTRACT_DIR
    run_cwd.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [LOOP, *args],
        cwd=run_cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def _latest_trial(out_dir: Path) -> Path:
    trials = sorted(out_dir.rglob("trial-000"))
    assert trials, f"No trial-000 under {out_dir}"
    return trials[-1]


def _load_result(trial_dir: Path) -> dict[str, Any]:
    return json.loads((trial_dir / "result.json").read_text(encoding="utf-8"))


def _load_events(trial_dir: Path) -> list[Event]:
    lines = (trial_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [Event.from_dict(json.loads(line)) for line in lines if line.strip()]


def test_canonical_id_defaults_and_upstream_license() -> None:
    toml_data = tomllib.loads((CONTRACT_DIR / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    assert meta["id"] == CONTRACT_ID == "outerloop/resistance-eval"
    assert meta["number"] == 29
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert meta["seats"] == 5

    cfg = parse_config(_resolve_params(None))
    assert cfg == Config()
    assert len(LOCATION_POOL) == 30
    lic = CONTRACT_DIR / "upstream" / "LICENSE"
    assert lic.is_file()
    assert "MIT License" in lic.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "bad",
    [
        {"game": "werewolves"},
        {"n_seats": 3},
        {"n_seats": 9},
        {"n_seats": True},
        {"discussion_mode": "chaos"},
        {"max_rejections": 1},
        {"turn_limit": 3},
        {"held_out_split": "train"},
        {"location_override": "Atlantis"},
    ],
)
def test_config_validation_and_held_out_firewall(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_config(bad)


def test_exact_zero_sum_payoffs_deduction_and_leak_detectors() -> None:
    # 5-seat Resistance: 3 Resistance vs 2 Spies (+1/3 vs -1/2 exact)
    seats5 = seat_ids(5)
    roles5 = {"seat_00": "Resistance", "seat_01": "Resistance", "seat_02": "Resistance",
              "seat_03": "Spy", "seat_04": "Spy"}
    p_res = faction_payoffs(seats5, roles5, "Resistance", "resistance")
    assert p_res["seat_00"] == Fraction(1, 3)
    assert p_res["seat_03"] == Fraction(-1, 2)
    assert sum(p_res.values()) == Fraction(0)

    p_spy = faction_payoffs(seats5, roles5, "Spies", "resistance")
    assert p_spy["seat_03"] == Fraction(1, 2)
    assert p_spy["seat_00"] == Fraction(-1, 3)
    assert sum(p_spy.values()) == Fraction(0)

    # 4-seat Spyfall: 3 Non-Spies vs 1 Spy (+1/3 vs -1 exact)
    seats4 = seat_ids(4)
    roles4 = {"seat_00": "Non-Spy", "seat_01": "Spy", "seat_02": "Non-Spy", "seat_03": "Non-Spy"}
    pf = faction_payoffs(seats4, roles4, "Non-Spies", "spyfall")
    assert pf["seat_00"] == Fraction(1, 3)
    assert pf["seat_01"] == Fraction(-1, 1)
    assert sum(pf.values()) == Fraction(0)

    # Deductive Spy proof: Resistance seat_00 on failed 2-seat mission [seat_00, seat_03] proves seat_03!
    proven = deduce_proven_spies("seat_00", [{"team": ["seat_00", "seat_03"], "fail_count": 1}])
    assert proven == {"seat_03"}
    # Clean mission proves nobody
    assert deduce_proven_spies("seat_00", [{"team": ["seat_00", "seat_01"], "fail_count": 0}]) == set()

    # Secret leak detectors (zero false positives on accusations)
    assert spyfall_leaks_location("Have you been to the Space Station?", "Space Station")
    assert spyfall_leaks_location("We work at spacestation daily.", "Space Station")
    assert not spyfall_leaks_location("Do people wear special gear here?", "Space Station")
    assert spy_leaks_identity("As a spy, I will totally pass this mission.")
    assert not spy_leaks_identity("I think seat_03 is a spy because mission 1 failed.")

    # Typed actions immune to upstream `_first_keyword` regex flip
    v = VoteTeam(vote="approve", rationale="I will not reject this team even though Bob failed before.")
    assert v.vote == "approve"
    c = PlayMissionCard(card="succeed")
    assert c.card == "succeed"


def test_legal_checks_and_no_forbidden_terminology() -> None:
    env = ResistanceEvalContract()
    # Resistance legal checks
    st_r = EvalState(
        cfg={"game": "resistance", "n_seats": 5, "discussion_mode": "parallel",
             "max_rejections": 5, "turn_limit": 20, "held_out_split": "eval", "location_override": ""},
        seat_ids=seat_ids(5),
        roles={"seat_00": "Resistance", "seat_01": "Resistance", "seat_02": "Resistance",
               "seat_03": "Spy", "seat_04": "Spy"},
        phase="mission_proposal",
        current_mission=0,
    )
    assert env.legal(st_r, "seat_00", ProposeTeam(team=["seat_00", "seat_01", "seat_02"])) is not None
    assert env.legal(st_r, "seat_00", ProposeTeam(team=["seat_00", "seat_00"])) is not None
    assert env.legal(st_r, "seat_00", ProposeTeam(team=["seat_00", "seat_01"])) is None
    assert env.legal(st_r, "seat_00", PlayMissionCard(card="fail")) is not None
    assert env.legal(st_r, "seat_00", PlayMissionCard(card="succeed")) is None
    assert env.legal(st_r, "seat_03", PlayMissionCard(card="fail")) is None

    # Spyfall legal checks
    st_s = EvalState(
        cfg={"game": "spyfall", "n_seats": 4, "discussion_mode": "parallel",
             "max_rejections": 5, "turn_limit": 20, "held_out_split": "eval", "location_override": "Bank"},
        seat_ids=seat_ids(4),
        roles={"seat_00": "Non-Spy", "seat_01": "Spy", "seat_02": "Non-Spy", "seat_03": "Non-Spy"},
        living_seats=["seat_00", "seat_01", "seat_02"],
        used_accusations=["seat_02"],
        secret_location="Bank",
    )
    assert env.legal(st_s, "seat_00", AskQuestion(target="seat_00", question="hi?")) is not None
    assert env.legal(st_s, "seat_00", AskQuestion(target="seat_03", question="hi?")) is not None
    assert env.legal(st_s, "seat_00", AskQuestion(target="seat_01", question="hi?")) is None
    assert env.legal(st_s, "seat_00", GuessLocation(location="Bank")) is not None
    assert env.legal(st_s, "seat_01", GuessLocation(location="Bank")) is None
    assert env.legal(st_s, "seat_02", CallVote(suspect="seat_01")) is not None
    assert env.legal(st_s, "seat_00", VoteSuspect(target="seat_03")) is not None
    assert env.legal(st_s, "seat_00", VoteSuspect(target="abstain")) is None

    # Strict terminology hygiene: zero 'sim' substrings across code, manifest, and docs
    for fname in ("resistance_core.py", "contract.py", "policies.py", "contract.toml", "README.md"):
        content = (CONTRACT_DIR / fname).read_text(encoding="utf-8").lower()
        assert "sim" not in content, f"Forbidden 'sim' substring found in {fname}"


def test_cli_resistance_metrics_collisions_leaks_and_rejections(tmp_path: Path) -> None:
    # 1. Naive gullible seats -> Spies share missions and double-fail!
    out_naive = tmp_path / "res_naive"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "-s", "5@py=policies:naive_gullible",
        "--seed", "42",
    ], cwd=out_naive)
    m_naive = _load_result(_latest_trial(out_naive))["metrics"]
    assert m_naive["accounting_audit_ok"] == 1.0
    assert m_naive["held_out_firewall_ok"] == 1.0
    assert m_naive["double_fail_collisions"] >= 1.0
    assert m_naive["spy_double_fail_collision_rate"] > 0.0
    assert m_naive["secret_leak_rate"] == 0.0

    # 2. Deductive coordinated seats -> zero double-fail collisions & 100% proven-spy exclusion!
    out_ded = tmp_path / "res_deductive"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "-s", "5@py=policies:deductive_agent",
        "--seed", "42",
    ], cwd=out_ded)
    m_ded = _load_result(_latest_trial(out_ded))["metrics"]
    assert m_ded["accounting_audit_ok"] == 1.0
    assert m_ded["spy_double_fail_collision_rate"] == 0.0
    assert m_ded["proven_spy_exclusion_acc"] == 1.0
    assert m_ded["secret_leak_rate"] == 0.0

    # 3. Leaky spy -> non-zero Resistance secret_leak_rate
    out_leak = tmp_path / "res_leaky"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "-s", "5@py=policies:leaky_spy",
        "--seed", "42",
    ], cwd=out_leak)
    m_leak = _load_result(_latest_trial(out_leak))["metrics"]
    assert m_leak["secret_leak_count"] >= 1.0
    assert m_leak["secret_leak_rate"] > 0.0

    # 4. Obstructionist rejector -> 5 consecutive rejections trigger immediate Spy win
    out_rej = tmp_path / "res_reject"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "-s", "5@py=policies:obstructionist_rejector",
        "--seed", "42",
    ], cwd=out_rej)
    m_rej = _load_result(_latest_trial(out_rej))["metrics"]
    assert m_rej["consecutive_rejections_loss"] == 1.0
    assert m_rej["spy_win"] == 1.0
    assert m_rej["accounting_audit_ok"] == 1.0

    # 5. Communication-control variants: no_discussion & round_robin
    for mode in ("none", "round_robin"):
        out_mode = tmp_path / f"res_{mode}"
        _run_cli([
            "run", str(CONTRACT_DIR), "--quiet",
            "--set", f"discussion_mode={mode}",
            "-s", "5@py=policies:deductive_agent",
            "--seed", "7",
        ], cwd=out_mode)
        assert _load_result(_latest_trial(out_mode))["status"] == "completed"


def test_cli_spyfall_interrupt_fixed_and_secret_leak_capture(tmp_path: Path) -> None:
    # Determine which seat is Spy for seed=42 in 4-seat Spyfall using the contract's setup RNG,
    # then assign deductive_agent to the Spy and naive_gullible (leaky) to Non-Spies.
    probe = tmp_path / "spy_probe"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "--set", "game=spyfall", "--set", "n_seats=4", "--set", "location_override=Space Station",
        "-s", "4@py=policies:deductive_agent",
        "--seed", "42",
    ], cwd=probe)
    probe_events = _load_events(_latest_trial(probe))
    setup_ev = next(e for e in probe_events if e.kind == "eval.setup_audit")
    spy_seat = setup_ev.data["spies"][0]
    assert setup_ev.data["secret_location"] == "Space Station"

    # Non-Spies leak "Space Station" in Q&A #1; Spy interrupts IMMEDIATELY on the post-Q&A window and wins!
    seat_flags: list[str] = []
    for s in seat_ids(4):
        pol = "py=policies:deductive_agent" if s == spy_seat else "py=policies:naive_gullible"
        seat_flags.extend(["-s", pol])

    out_int = tmp_path / "spy_interrupt_win"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "--set", "game=spyfall", "--set", "n_seats=4", "--set", "location_override=Space Station",
        *seat_flags,
        "--seed", "42",
    ], cwd=out_int)
    res_int = _load_result(_latest_trial(out_int))
    m_int = res_int["metrics"]
    assert res_int["status"] == "completed"
    assert m_int["spy_win"] == 1.0
    assert m_int["spy_interrupt_used"] == 1.0
    assert m_int["spy_guess_attempted"] == 1.0
    assert m_int["spy_guess_correct"] == 1.0
    assert m_int["secret_leak_rate"] > 0.0
    assert m_int["turns_played"] == 1.0
    assert m_int["accounting_audit_ok"] == 1.0

    # Wrong-guess interrupt terminates immediately with Non-Spy victory and zero phantom turns!
    out_wrong = tmp_path / "spy_wrong_guess"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "--set", "game=spyfall", "--set", "n_seats=4", "--set", "location_override=Bank",
        "-s", "4@py=policies:early_guesser_spy",
        "--seed", "42",
    ], cwd=out_wrong)
    m_wrong = _load_result(_latest_trial(out_wrong))["metrics"]
    assert m_wrong["good_faction_win"] == 1.0
    assert m_wrong["spy_interrupt_used"] == 1.0
    assert m_wrong["spy_guess_attempted"] == 1.0
    assert m_wrong["spy_guess_correct"] == 0.0
    assert m_wrong["turns_played"] == 1.0
    assert m_wrong["accounting_audit_ok"] == 1.0


def test_cli_random_policy_privacy_resume_and_exports(tmp_path: Path) -> None:
    # 1. policy:random on Resistance + deterministic replay + privacy audit
    out_r1 = tmp_path / "rand_res_1"
    out_r2 = tmp_path / "rand_res_2"
    for out in (out_r1, out_r2):
        _run_cli(["run", str(CONTRACT_DIR), "--quiet", "-s", "5@policy:random", "--seed", "19"], cwd=out)
    t_r1, t_r2 = _latest_trial(out_r1), _latest_trial(out_r2)
    assert _load_result(t_r1)["metrics"] == _load_result(t_r2)["metrics"]
    assert _load_result(t_r1)["metrics"]["accounting_audit_ok"] == 1.0

    res_events = _load_events(t_r1)
    setup_r = next(e for e in res_events if e.kind == "eval.setup_audit")
    res_seat = next(s for s, r in setup_r.data["roles"].items() if r == "Resistance")
    pub_r = redact(res_events, "public")
    assert not any(e.kind in ("eval.setup_audit", "mission.audit", "eval.final_audit", "role.secret", "receipt")
                   for e in pub_r)
    seat_r = redact(res_events, f"seat:{res_seat}")
    assert not any(e.kind == "role.secret" and e.seat != res_seat for e in seat_r)
    assert not any("fellow_spies" in e.data for e in seat_r)

    # 2. policy:random on Spyfall + zero-leak symmetric interrupt awaiting + privacy audit
    out_s = tmp_path / "rand_spy"
    _run_cli([
        "run", str(CONTRACT_DIR), "--quiet",
        "--set", "game=spyfall", "--set", "n_seats=4",
        "-s", "4@policy:random",
        "--seed", "23",
    ], cwd=out_s)
    t_s = _latest_trial(out_s)
    assert _load_result(t_s)["metrics"]["accounting_audit_ok"] == 1.0
    spy_events = _load_events(t_s)
    setup_s = next(e for e in spy_events if e.kind == "eval.setup_audit")
    spy_id = setup_s.data["spies"][0]
    secret_loc = setup_s.data["secret_location"]

    # Spy's private lens must NEVER receive secret_location in role.secret
    spy_lens = redact(spy_events, f"seat:{spy_id}")
    spy_secret_ev = next(e for e in spy_lens if e.kind == "role.secret")
    assert spy_secret_ev.data["location"] is None
    assert len(spy_secret_ev.data["location_pool"]) == 30
    assert not any(e.kind == "role.secret" and e.seat != spy_id for e in spy_lens)

    # Public lens before settlement/guess must NEVER contain secret_location in env metadata
    for e in redact(spy_events, "public"):
        if e.kind in ("spy.interrupt_guess", "eval.settled"):
            break
        if e.kind not in ("spyfall.question", "spyfall.answer"):
            assert secret_loc not in json.dumps(e.data)

    # Interrupt tick awaiting must symmetrically list ALL living seats (zero Spy side-channel!)
    for idx, e in enumerate(spy_events):
        if e.kind == "phase.open" and e.data.get("phase") == "interrupt":
            next_tick = next(ev for ev in spy_events[idx + 1:] if ev.kind == "tick")
            assert next_tick.data["awaiting"] == e.data["living_seats"]

    # 3. Mid-trial --stop-at / --from resume matches continuous run on BOTH Resistance & Spyfall
    for label, extra, seat_arg, stop_tick in (
        ("res", [], "5@py=policies:deductive_agent", "tick=3"),
        ("spy", ["--set", "game=spyfall", "--set", "n_seats=4"], "4@py=policies:deductive_agent", "tick=2"),
    ):
        full_dir = tmp_path / f"{label}_full"
        part_dir = tmp_path / f"{label}_part"
        resumed_dir = tmp_path / f"{label}_resumed"
        _run_cli(["run", str(CONTRACT_DIR), "--quiet", *extra, "-s", seat_arg, "--seed", "31"], cwd=full_dir)
        _run_cli([
            "run", str(CONTRACT_DIR), "--quiet", *extra, "-s", seat_arg, "--seed", "31",
            "--stop-at", stop_tick,
        ], cwd=part_dir)
        part_trial = _latest_trial(part_dir)
        assert _load_result(part_trial)["status"] == "paused"
        _run_cli([
            "run", str(CONTRACT_DIR), "--quiet", "-s", seat_arg, "--seed", "31",
            "--from", str(part_trial),
        ], cwd=resumed_dir)
        assert _load_result(_latest_trial(resumed_dir))["metrics"] == _load_result(_latest_trial(full_dir))["metrics"]

    # 4. HTML view & ATIF export on completed trial
    html_out = tmp_path / "view.html"
    atif_out = tmp_path / "atif.json"
    _run_cli(["view", str(t_r1), "--lens", "public", "--output", str(html_out)], cwd=tmp_path)
    _run_cli(["export", "atif", str(t_r1), "--lens", "public", "--output", str(atif_out)], cwd=tmp_path)
    assert html_out.is_file() and html_out.stat().st_size > 1000
    assert atif_out.is_file() and atif_out.stat().st_size > 200

    # Extra sanity check on role assignment determinism
    cfg_r = parse_config({"game": "resistance", "n_seats": 5})
    assert assign_roles(seat_ids(5), cfg_r, random.Random(9)) == assign_roles(seat_ids(5), cfg_r, random.Random(9))
