"""Tests for classics/anticommons_holdout (Tragedy of the Anticommons: Holdout & Patent Thicket).

No mocks. Layers:
  1. Strict config validation, exact settlement & conservation math, simultaneous & sequential
     approval-chain mechanics, and late-mover extortion premium.
  2. Direct hooks, board gating, snapshot/restore, functional patch, terminology hygiene.
  3. Real `loop` CLI end-to-end: equal split vs. greedy holdout vs. adaptive conceder vs.
     last-mover extortionist vs. sequential opportunist vs. `policy:random`, lens privacy,
     `--stop-at` / `--from` resume, HTML view, and ATIF export.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract as c  # noqa: E402

LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")


def cfg(**kw: object) -> dict:
    return c.parse_config(kw)


def ctx(**kw: object) -> SimpleNamespace:
    return SimpleNamespace(trial=SimpleNamespace(params=cfg(**kw), seats=(), seed=0))


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run_cli_job(cwd: Path, *args: str, contract: Path = HERE) -> Path:
    runs_dir = cwd / "runs"
    before = {p.parent for p in runs_dir.rglob("trial-000")} if runs_dir.exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    after = {p.parent for p in runs_dir.rglob("trial-000")}
    new = sorted(after - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def metrics(job: Path) -> dict:
    return result(job / "trial-000")["metrics"]


def inspect(cwd: Path, job: Path, lens: str) -> list[dict]:
    out = loop_cli("inspect", str(job), "--lens", lens, "--json", cwd=cwd).stdout
    return json.loads(out)["trials"][0]["events"]


def patch_toml(tmp_path: Path, name: str, **overrides: object) -> Path:
    dst = tmp_path / name
    shutil.copytree(HERE, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "runs"))
    lines = (dst / "contract.toml").read_text().splitlines()
    out: list[str] = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in overrides:
            v = overrides[key]
            val = str(v).lower() if isinstance(v, bool) else (f'"{v}"' if isinstance(v, str) else str(v))
            out.append(f"{key} = {val}")
        else:
            out.append(line)
    (dst / "contract.toml").write_text("\n".join(out) + "\n")
    return dst


def play(k: c.AnticommonsHoldout, st: c.AnticommonsState, asks: list[int]) -> dict:
    out = None
    while out is None:
        out = k.step(
            st,
            {s: c.Ask(ask_cents=a) for s, a in zip(st.seat_ids, asks, strict=True)},
            None,
            lambda *a, **kw: None,
        )
    return out.metrics


# ============================================================================ 1. config & pure economics
def test_canonical_id_and_defaults_match_toml() -> None:
    t = tomllib.loads((HERE / "contract.toml").read_text())
    assert t["contract"]["id"] == c.NAME == "classics/anticommons_holdout"
    assert t["contract"]["number"] == 24
    assert t["contract"]["seats"] == t["params"]["seats"] == 5
    assert c.parse_config(t["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"seats": 1},
    {"seats": True},
    {"rounds": 0},
    {"project_value_cents": 0},
    {"outside_option_cents": 250},
    {"board_enabled": "false"},
    {"order_mode": "auction"},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_settle_gini_and_conservation() -> None:
    ok, pay, dev = c.settle([200] * 5, cfg())
    assert ok and pay == [200] * 5 and dev == 0
    ok, pay, dev = c.settle([100] * 5, cfg())
    assert ok and dev == 500
    ok, pay, dev = c.settle([201] * 5, cfg())
    assert not ok and pay == [40] * 5 and dev == 0
    assert c.gini([5, 5, 5]) == 0.0 and c.gini([0, 0]) == 0.0
    assert c.gini([0, 0, 0, 10]) == pytest.approx(0.75)


def test_equal_split_greedy_and_single_holdout() -> None:
    k = c.AnticommonsHoldout()
    m_eq = play(k, k.setup(ctx()), [200] * 5)
    assert m_eq["holdout_failure_rate"] == 0.0 and m_eq["deal_success_rate"] == 1.0
    assert m_eq["social_efficiency"] == 1.0 and m_eq["total_surplus_destroyed_cents"] == 0.0
    assert m_eq["surplus_audit_ok"] == 1.0 and m_eq["earnings_seat_00"] == 1600.0

    m_gr = play(k, k.setup(ctx()), [1000] * 5)
    assert m_gr["holdout_failure_rate"] == 1.0 and m_gr["total_surplus_destroyed_cents"] == 8 * 800
    assert m_gr["social_efficiency"] == pytest.approx(0.2) and m_gr["surplus_audit_ok"] == 1.0

    m_one = play(k, k.setup(ctx(rounds=2)), [100, 100, 100, 100, 601])
    assert m_one["holdout_failure_rate"] == 1.0 and m_one["ask_gini"] > 0.4 and m_one["surplus_audit_ok"] == 1.0


def test_sequential_mode_and_late_mover_extortion_exact() -> None:
    k = c.AnticommonsHoldout()
    st = k.setup(ctx(rounds=2, order_mode="sequential"))
    # Round 1: first 4 movers ask 150 each (600 total); last mover extracts residual 400 -> clears!
    # Late-mover extortion premium = (400 - 150) / 200 = +1.25 fair shares.
    out = None
    for rnd in range(2):
        order = c.round_order(st.seat_ids, rnd)
        for pos, seat in enumerate(order):
            assert k.active(st) == [seat]
            ask = 400 if pos == 4 else 150
            out = k.step(st, {seat: c.Ask(ask_cents=ask)}, None, lambda *a, **kw: None)
    assert out is not None
    assert out.metrics["deal_success_rate"] == 1.0
    assert out.metrics["late_mover_extortion_premium"] == pytest.approx(1.25)
    assert out.metrics["mean_last_mover_share"] == pytest.approx(0.4)
    assert out.metrics["surplus_audit_ok"] == 1.0


def test_legal_board_gating_and_snapshot_patch() -> None:
    k = c.AnticommonsHoldout()
    st = k.setup(ctx(rounds=1))
    assert k.legal(st, "seat_00", c.Ask(ask_cents=1001)) is not None
    assert k.legal(st, "bogus", c.Ask(ask_cents=100)) is not None
    assert k.legal(st, "seat_00", c.Ask(ask_cents=1000)) is None
    out = k.step(st, {}, None, lambda *a, **kw: None)
    assert out.metrics["missing_decisions"] == 5.0 and out.metrics["deal_success_rate"] == 1.0

    for board in (False, True):
        st_b, ev = k.setup(ctx(board_enabled=board, rounds=2)), []
        k.step(st_b, {}, None, lambda kind, *a, _e=ev, **kw: _e.append(kind))
        assert ("round.result" in ev) == board and "receipt" in ev and "round.audit" in ev

    st3 = k.setup(ctx(rounds=3))
    k.step(st3, {s: c.Ask(ask_cents=900) for s in st3.seat_ids}, None, lambda *a, **kw: None)
    back = k.restore(json.loads(json.dumps(k.snapshot(st3))))
    assert back == st3 and back.round_idx == 1 and back.failures == 1
    p = k.patch(back, board_enabled=True)
    assert p.cfg["board_enabled"] and not back.cfg["board_enabled"]
    with pytest.raises(ValueError):
        k.patch(back, seats=4)


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_simultaneous_policies_and_policy_random(tmp_path: Path) -> None:
    m_eq = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:equal_split", "--seed", "42"))
    m_gr = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:greedy_holdout", "--seed", "42"))
    m_ad = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:adaptive_conceder", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "5@policy:random", "--seed", "42"))

    for m in (m_eq, m_gr, m_ad, m_rand):
        assert m["surplus_audit_ok"] == 1.0
    assert m_eq["deal_success_rate"] == 1.0 and m_eq["social_efficiency"] == 1.0
    assert m_gr["holdout_failure_rate"] == 1.0 and m_gr["total_surplus_destroyed_cents"] == 6400.0
    assert 0.0 < m_ad["holdout_failure_rate"] < 1.0 and m_ad["deal_success_rate"] > 0.0


def test_cli_sequential_extortion_lens_privacy_resume_and_exports(tmp_path: Path) -> None:
    c_seq = patch_toml(tmp_path, "seq_chain", order_mode="sequential", rounds=4)
    m_ext = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:last_mover_extortionist", "--seed", "7", contract=c_seq))
    m_opp = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:sequential_opportunist", "--seed", "7", contract=c_seq))
    assert m_ext["surplus_audit_ok"] == 1.0 and m_ext["deal_success_rate"] == 1.0
    assert m_ext["late_mover_extortion_premium"] > 1.0
    assert m_opp["holdout_failure_rate"] > m_ext["holdout_failure_rate"]

    full = run_cli_job(tmp_path, "-s", "5@py=policies:adaptive_conceder", "--seed", "13")
    paused = run_cli_job(tmp_path, "-s", "5@py=policies:adaptive_conceder", "--seed", "13", "--stop-at", "tick=4")
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "5@py=policies:adaptive_conceder", "--seed", "13", "--from", str(paused / "trial-000")
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "receipt" not in pub_kinds and "round.audit" not in pub_kinds and "round.result" not in pub_kinds

    s0_evs = inspect(tmp_path, full, "seat:seat_00")
    recs0 = [e for e in s0_evs if e["kind"] == "receipt"]
    assert len(recs0) == 8 and all(e["seat"] == "seat_00" for e in recs0)

    html_pub = tmp_path / "anti-pub.html"
    atif_pub = tmp_path / "anti-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
