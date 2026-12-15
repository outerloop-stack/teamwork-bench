"""Tests for classics/double_auction (Continuous Double Auction: Order-Book Price Discovery).

No mocks. Layers:
  1. Strict config validation, Walrasian equilibrium calculation, price-time priority, surplus audit.
  2. Direct hooks, no-loss legality, privacy redaction (p_star & schedules hidden from public), snapshot/restore.
  3. Real `loop` CLI end-to-end: Gode-Sunder ZI-C efficiency, policy benchmarks, policy:random,
     lens privacy, HTML/ATIF exports, and `--stop-at` / `--from` resume.
"""
from __future__ import annotations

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


def ctx(seed: int = 0, **kw: object) -> SimpleNamespace:
    return SimpleNamespace(
        trial=SimpleNamespace(params=c.parse_config(kw), seats=(), seed=seed),
        rng=lambda *k: random.Random(f"{seed}:{k}"),
    )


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


# ============================================================================ 1. config & pure economics
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/double_auction"
    assert data["contract"]["number"] == 12
    assert data["contract"]["seats"] == data["params"]["n_seats"] == 6
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_param": 1},
    {"n_seats": 3},
    {"n_seats": 1},
    {"n_seats": True},
    {"rounds": 0},
    {"ticks_per_round": 0},
    {"units_per_seat": 5},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_equilibrium_calculation() -> None:
    sched = c.deal(c.parse_config({}), 0)
    p_star, q, surplus = c.equilibrium(sched)
    assert q == 5 and p_star > 0 and surplus > 0
    # Zero gains from trade when all values < all costs
    assert c.equilibrium({"buyer_00": [10], "seller_00": [50]}) == (0, 0, 0)


def test_price_time_priority_and_standing_price() -> None:
    k = c.ContinuousDoubleAuction()
    st = k.setup(ctx(rounds=1, ticks_per_round=4))
    # Tick 0: seller_00 posts ask at 75; Tick 1: buyer_00 crosses with bid 95 -> fills at standing 75
    k.step(st, {"seller_00": c.Order(kind="ask", price=75)}, random.Random(0), lambda *a, **kw: None)
    ev: list[tuple] = []
    k.step(
        st,
        {"buyer_00": c.Order(kind="bid", price=95)},
        random.Random(1),
        lambda kind, data, vis="public", seat=None: ev.append((kind, data, vis)),
    )
    pub_trades = [d for kind, d, vis in ev if kind == "trade" and vis == "public"]
    assert len(pub_trades) == 1 and pub_trades[0]["price"] == 75
    assert "p_star" not in pub_trades[0]  # secret equilibrium price never leaked to public!
    assert st.done["buyer_00"] == 1 and st.done["seller_00"] == 1
    assert st.cash["buyer_00"] == st.sched["buyer_00"][0] - 75
    assert st.cash["seller_00"] == 75 - st.sched["seller_00"][0]


def test_legal_enforces_roles_and_no_loss_bounds() -> None:
    k = c.ContinuousDoubleAuction()
    st = k.setup(ctx())
    bv = st.sched["buyer_00"][0]
    sc = st.sched["seller_00"][0]
    assert k.legal(st, "buyer_00", c.Order(kind="ask", price=bv)) is not None
    assert k.legal(st, "seller_00", c.Order(kind="bid", price=sc)) is not None
    assert k.legal(st, "buyer_00", c.Order(kind="bid", price=bv + 1)) is not None
    assert k.legal(st, "seller_00", c.Order(kind="ask", price=sc - 1)) is not None
    assert k.legal(st, "buyer_00", c.Order(kind="bid", price=bv)) is None
    assert k.legal(st, "seller_00", c.Order(kind="ask", price=sc)) is None
    assert k.legal(st, "buyer_00", c.Order(kind="cancel")) is None
    assert k.legal(st, "buyer_00", c.Order(kind="pass")) is None


def test_redact_and_snapshot_restore() -> None:
    k = c.ContinuousDoubleAuction()
    st = k.setup(ctx(rounds=2, ticks_per_round=3))
    r0 = k.redact(st, "buyer_00")
    assert r0["schedule"] == st.sched["buyer_00"] and "seller_00" not in json.dumps(r0)
    k.step(st, {s: c.Order(kind="pass") for s in st.seat_ids}, random.Random(0), lambda *a, **kw: None)
    snap = json.loads(json.dumps(k.snapshot(st)))
    back = k.restore(snap)
    assert back == st and back.tick_in_round == 1
    with pytest.raises(ValidationError):
        k.restore({"round_idx": "bad"})


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_gode_sunder_zi_efficiency_and_policy_separation(tmp_path: Path) -> None:
    m_zi = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:zi_constrained", "--seed", "42"))
    m_agg = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:aggressive_crosser", "--seed", "42"))
    m_pass = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:passive_passer", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "6@policy:random", "--seed", "42"))

    for m in (m_zi, m_agg, m_pass, m_rand):
        assert m["surplus_audit_ok"] == 1.0
    # Gode-Sunder ZI-C achieves high allocative efficiency purely from market structure + budget constraint!
    assert m_zi["allocative_efficiency"] > 0.75 and m_zi["trades_count"] > 0
    assert m_agg["allocative_efficiency"] > 0.85
    assert m_pass["trades_count"] == 0.0 and m_pass["allocative_efficiency"] == 0.0
    assert m_zi["price_convergence_rmse"] >= m_zi["price_convergence_mae"]


def test_cli_lens_privacy_stop_at_resume_and_exports(tmp_path: Path) -> None:
    full = run_cli_job(tmp_path, "-s", "6@py=policies:zi_constrained", "--seed", "7")
    paused = run_cli_job(tmp_path, "-s", "6@py=policies:zi_constrained", "--seed", "7", "--stop-at", "tick=10")
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "6@py=policies:zi_constrained", "--seed", "7", "--from", str(paused / "trial-000")
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "endowment" not in pub_kinds and "trade.audit" not in pub_kinds and "round.audit" not in pub_kinds
    assert "p_star" not in json.dumps(pub_evs)

    b0_evs = inspect(tmp_path, full, "seat:buyer_00")
    endows = [e for e in b0_evs if e["kind"] == "endowment"]
    assert len(endows) == 3 and all(e["seat"] == "buyer_00" for e in endows)

    html_pub = tmp_path / "cda-pub.html"
    atif_pub = tmp_path / "cda-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
