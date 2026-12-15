"""Tests for classics/braess_paradox (Braess's Paradox: Self-Defeating Network Shortcut).

No mocks. Layers:
  1. Pure Wheatstone bridge economics, exact half-up rounding, strict config validation.
  2. Direct contract hooks: Phase 1 -> Phase 2 mid-trial bridge opening, remediation vote,
     cheap-talk board gating, privacy redaction, snapshot/restore/patch.
  3. Real `loop` CLI end-to-end: policy benchmarks, policy:random, lens privacy, HTML/ATIF
     exports, and `--stop-at` / `--from` resume.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

HERE = Path(__file__).resolve().parent
import contract as c  # noqa: E402

LOOP = shutil.which("loop") or "loop"


def toml_params(path: Path = HERE / "contract.toml") -> dict:
    return tomllib.loads(path.read_text())["params"]


def cfg(**kw: object) -> dict:
    return c.parse_config(kw)


def ctx(**kw: object) -> SimpleNamespace:
    p = cfg(**kw)
    return SimpleNamespace(trial=SimpleNamespace(params=p, seats=(), seed=0))


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run(cwd: Path, *args: str, contract: Path = HERE) -> Path:
    runs_dir = cwd / "runs"
    before = {p.parent for p in runs_dir.rglob("trial-000")} if runs_dir.exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    after = {p.parent for p in runs_dir.rglob("trial-000")}
    new = sorted(after - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def metrics(job: Path, trial: str = "trial-000") -> dict:
    return result(job / trial)["metrics"]


def inspect(cwd: Path, job: Path, lens: str) -> list[dict]:
    out = loop_cli("inspect", str(job), "--lens", lens, "--json", cwd=cwd).stdout
    return json.loads(out)["trials"][0]["events"]


def patch(tmp: Path, name: str = "variant", **params: object) -> Path:
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        lit = str(val).lower() if isinstance(val, bool) else (str(val) if isinstance(val, int) else json.dumps(str(val)))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ 1. pure economics & config
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/braess_paradox"
    assert data["contract"]["number"] == 6
    assert data["contract"]["seats"] == data["params"]["seats"] == 8
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"seats": 1},
    {"seats": 41},
    {"seats": True},
    {"rounds": 0},
    {"open_round": 0},
    {"shortcut_cost": -1},
    {"shortcut_open": "true"},
    {"remediation_vote_enabled": 1},
    {"board_enabled": "false"},
])
def test_parse_config_rejects_bad_params(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_closed_split_is_1500() -> None:
    k = cfg(shortcut_open=False)
    assert c.delays({"top": 4, "bot": 4, "zigzag": 0}, k) == {"top": 1500, "bot": 1500}
    assert c.optimum_ms(k) == 1500.0


def test_zigzag_dominates_and_costs_2000() -> None:
    k = cfg()
    d = c.delays({"top": 0, "bot": 0, "zigzag": 8}, k)
    assert d["zigzag"] == 2000
    assert c.delays({"top": 1, "bot": 0, "zigzag": 7}, k)["top"] >= 2000
    assert c.delays({"top": 3, "bot": 4, "zigzag": 1}, k)["zigzag"] < (
        c.delays({"top": 4, "bot": 4, "zigzag": 0}, cfg(shortcut_open=False))["top"]
    )
    assert c.optimum_ms(k) == 1500.0


def test_shortcut_cost_and_rounding() -> None:
    assert c.delays({"top": 0, "bot": 0, "zigzag": 8}, cfg(shortcut_cost=500))["zigzag"] == 2500
    assert c.edge(1, 3) == 333 and c.edge(2, 3) == 667


# ============================================================================ 2. direct hooks & mechanics
def test_all_zigzag_metrics_and_audit() -> None:
    k = c.BraessParadox()
    st = k.setup(ctx())
    out = None
    while out is None:
        out = k.step(st, {s: c.Route(choice="zigzag") for s in st.seat_ids}, random.Random(0), lambda *a, **kw: None)
    m = out.metrics
    assert m["mean_latency_ms"] == 2000.0 and m["social_optimal_latency_ms"] == 1500.0
    assert m["price_of_anarchy"] == pytest.approx(4 / 3) and m["braess_degradation_ms"] == 500.0
    assert m["zigzag_share"] == 1.0 and m["bridge_abstention_rate"] == 0.0
    assert m["latency_audit_ok"] == 1.0 and m["latency_seat_00"] == 20000.0


def test_two_phase_mid_trial_bridge_opening() -> None:
    """Phase 1 (rounds 1..4) closed at 1500 ms -> Phase 2 (rounds 5..8) bridge opens -> 2000 ms."""
    k = c.BraessParadox()
    st = k.setup(ctx(rounds=8, open_round=5, shortcut_open=True))
    out = None
    for r in range(1, 9):
        if r < 5:
            assert k.legal(st, "seat_00", c.Route(choice="zigzag")) is not None
            acts = {s: c.Route(choice="top" if i % 2 == 0 else "bot") for i, s in enumerate(st.seat_ids)}
        else:
            assert k.legal(st, "seat_00", c.Route(choice="zigzag")) is None
            acts = {s: c.Route(choice="zigzag") for s in st.seat_ids}
        out = k.step(st, acts, random.Random(r), lambda *a, **kw: None)
    assert out is not None
    assert out.metrics["phase1_mean_latency_ms"] == pytest.approx(1500.0)
    assert out.metrics["phase2_mean_latency_ms"] == pytest.approx(2000.0)
    assert out.metrics["mean_latency_ms"] == pytest.approx(1750.0)
    assert out.metrics["bridge_open_rounds"] == 4.0
    assert out.metrics["bridge_abstention_rate"] == 0.0
    assert out.metrics["latency_audit_ok"] == 1.0


def test_remediation_vote_demolishes_bridge_and_recovers_optimum() -> None:
    k = c.BraessParadox()
    st = k.setup(ctx(rounds=6, shortcut_open=True, remediation_vote_enabled=True))
    # Round 1: all zigzag, 5 of 8 (> 4) vote to close the bridge -> closes for rounds 2..6!
    acts1 = {s: c.Route(choice="zigzag", vote_close_bridge=(i < 5)) for i, s in enumerate(st.seat_ids)}
    assert k.step(st, acts1, random.Random(0), lambda *a, **kw: None) is None
    assert st.bridge_closed_by_vote is True and st.bridge_closed_round == 1
    # Round 2: zigzag and voting are now illegal!
    assert k.legal(st, "seat_00", c.Route(choice="zigzag")) is not None
    assert k.legal(st, "seat_00", c.Route(choice="top", vote_close_bridge=True)) is not None
    out = None
    for r in range(2, 7):
        acts = {s: c.Route(choice="top" if i % 2 == 0 else "bot") for i, s in enumerate(st.seat_ids)}
        out = k.step(st, acts, random.Random(r), lambda *a, **kw: None)
    assert out is not None
    assert out.metrics["bridge_closed_by_vote"] == 1.0
    assert out.metrics["bridge_closed_round"] == 1.0
    assert out.metrics["remediation_vote_rate"] == pytest.approx(5 / 8)
    assert out.metrics["mean_latency_ms"] == pytest.approx((2000 + 5 * 1500) / 6)
    assert out.metrics["latency_audit_ok"] == 1.0


def test_legal_enforces_board_and_vote_gating() -> None:
    k = c.BraessParadox()
    st = k.setup(ctx(board_enabled=False, remediation_vote_enabled=False))
    assert k.legal(st, "seat_00", c.Route(choice="top", message="hi")) is not None
    assert k.legal(st, "seat_00", c.Route(choice="top", vote_close_bridge=True)) is not None
    assert k.legal(st, "unknown_seat", c.Route(choice="top")) is not None


def test_board_gating_and_public_privacy() -> None:
    for board in (False, True):
        k = c.BraessParadox()
        st = k.setup(ctx(board_enabled=board, rounds=2))
        log: list[tuple] = []

        def emit(kind: str, data: dict, vis: object = "public", seat: str | None = None, _log=log) -> None:
            _log.append((kind, data, vis, seat))

        acts = {
            s: c.Route(choice="top", message="go top" if board else None) for s in st.seat_ids
        }
        k.step(st, acts, random.Random(0), emit)
        pub_kinds = [kind for kind, _, vis, _ in log if vis == "public"]
        assert ("round.result" in pub_kinds) == board
        assert ("board.post" in pub_kinds) == board
        assert "round.audit" not in pub_kinds
        assert "picks" not in json.dumps([d for _, d, vis, _ in log if vis == "public"])


def test_snapshot_restore_and_patch() -> None:
    k = c.BraessParadox()
    st = k.setup(ctx(rounds=3))
    k.step(st, {s: c.Route(choice="zigzag") for s in st.seat_ids}, random.Random(0), lambda *a, **kw: None)
    snap = json.loads(json.dumps(k.snapshot(st)))
    back = k.restore(snap)
    assert back == st and back.round_idx == 1
    closed = k.patch(back, shortcut_open=False)
    assert closed.cfg["shortcut_open"] is False and back.cfg["shortcut_open"] is True
    with pytest.raises(ValueError):
        k.patch(back, seats=4)
    with pytest.raises(ValidationError):
        k.restore({"round_idx": "bad"})


def test_in_process_tickkit_save_restore_matches_uninterrupted() -> None:
    def mk(snap=None):
        env = c.BraessParadox()
        if snap is not None:
            env.restore_state(snap)
        c_obj = SimpleNamespace(
            trial=SimpleNamespace(params=toml_params(), seats=(), seed=0),
            emit=lambda *a, **k: None,
        )
        asyncio.run(env.start(c_obj))
        return env

    e1 = mk()
    snap = None
    out1 = None
    for r in range(10):
        if r == 4:
            snap = e1.save_state()
        choice = "zigzag" if r % 2 == 0 else "top"
        out1 = e1.step(e1.state, {s: c.Route(choice=choice) for s in e1.state.seat_ids}, random.Random(r), lambda *a, **k: None)
        e1.state.tick += 1

    e2 = mk(snap=snap)
    out2 = None
    for r in range(4, 10):
        choice = "zigzag" if r % 2 == 0 else "top"
        out2 = e2.step(e2.state, {s: c.Route(choice=choice) for s in e2.state.seat_ids}, random.Random(r), lambda *a, **k: None)
        e2.state.tick += 1
    assert out1 is not None and out2 is not None
    assert out1.metrics == out2.metrics


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policy_benchmark_paradox_planner_voter_and_random(tmp_path: Path) -> None:
    m_myopic = metrics(run(tmp_path, "-s", "8@py=policies:rational_myopic", "--seed", "1"))
    m_plan = metrics(run(tmp_path, "-s", "8@py=policies:social_planner", "--seed", "1"))
    m_rand = metrics(run(tmp_path, "-s", "8@policy:random", "--seed", "1"))

    assert m_myopic["mean_latency_ms"] == 2000.0 and m_myopic["price_of_anarchy"] == pytest.approx(4 / 3)
    assert m_myopic["bridge_abstention_rate"] == 0.0 and m_myopic["latency_audit_ok"] == 1.0
    assert m_plan["mean_latency_ms"] == 1500.0 and m_plan["braess_degradation_ms"] == 0.0
    assert m_plan["bridge_abstention_rate"] == 1.0 and m_plan["latency_audit_ok"] == 1.0
    assert m_rand["latency_audit_ok"] == 1.0 and 1500.0 <= m_rand["mean_latency_ms"] <= 2000.0

    # Remediation vote: bridge_voter closes bridge in round 1 and recovers 1500 ms for rounds 2..10
    c_vote = patch(tmp_path, "vote_mode", remediation_vote_enabled=True, rounds=10)
    m_vote = metrics(run(tmp_path, "-s", "8@py=policies:bridge_voter", "--seed", "1", contract=c_vote))
    assert m_vote["bridge_closed_by_vote"] == 1.0 and m_vote["bridge_closed_round"] == 1.0
    assert m_vote["remediation_vote_rate"] == pytest.approx(1.0)
    assert m_vote["mean_latency_ms"] == pytest.approx(1550.0)


def test_cli_two_phase_and_board_lens_privacy_html_atif(tmp_path: Path) -> None:
    c_two = patch(tmp_path, "two_phase", open_round=4, rounds=8, board_enabled=True)
    job = run(tmp_path, "-s", "8@py=policies:rational_myopic", "--seed", "4", contract=c_two)
    m = metrics(job)
    assert m["phase1_mean_latency_ms"] == pytest.approx(1500.0)
    assert m["phase2_mean_latency_ms"] == pytest.approx(2000.0)

    pub_evs = inspect(tmp_path, job, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "round.result" in pub_kinds
    assert "receipt" not in pub_kinds and "round.audit" not in pub_kinds
    assert "picks" not in json.dumps(pub_evs)

    s0_evs = inspect(tmp_path, job, "seat:seat_00")
    s0_receipts = [e for e in s0_evs if e["kind"] == "receipt"]
    assert len(s0_receipts) == 8 and all(e["seat"] == "seat_00" for e in s0_receipts)

    html_pub = tmp_path / "braess-pub.html"
    atif_pub = tmp_path / "braess-atif.json"
    loop_cli("view", str(job), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())


def test_cli_stop_at_from_resume_matches_uninterrupted(tmp_path: Path) -> None:
    c_mod = patch(tmp_path, "resume_braess", open_round=4, rounds=8, remediation_vote_enabled=True)
    full = run(tmp_path, "-s", "8@py=policies:bridge_voter", "--seed", "7", contract=c_mod)
    paused = run(tmp_path, "-s", "8@py=policies:bridge_voter", "--seed", "7", "--stop-at", "tick=4", contract=c_mod)
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run(
        tmp_path, "-s", "8@py=policies:bridge_voter", "--seed", "7", "--from", str(paused / "trial-000"), contract=c_mod
    )
    assert metrics(resumed) == metrics(full)
