"""Tests for classics/beer_game (Beer Distribution Game: Supply-Chain Bullwhip).

No mocks. Layers:
  1. Strict config validation, step demand, lead-time pipeline physics, centralized base-stock optimum.
  2. Direct hooks, local vs. shared_pos privacy, missing decisions, snapshot/restore/patch.
  3. Real `loop` CLI end-to-end: bullwhip separation, policy:random, lens privacy, HTML/ATIF,
     and `--stop-at` / `--from` exact resume.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tomllib
from argparse import Namespace
from pathlib import Path

import pytest
from pydantic import ValidationError

HERE = Path(__file__).resolve().parent
import contract as c  # noqa: E402

LOOP = shutil.which("loop") or "loop"


def ctx(**kw: object) -> Namespace:
    return Namespace(trial=Namespace(params=c.parse_config(kw), seats=(), seed=0))


def drive(k: c.BeerDistributionGame, st: c.BeerState, policy, events=None) -> dict:
    out = None
    while out is None:
        acts = {r: c.Order(quantity=policy(st, r)) for r in c.ROLES}
        out = k.step(st, acts, random.Random(0), lambda *a, **kw: events is None or events.append((a, kw)))
    return out.metrics


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=240, check=False)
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


def patch(tmp: Path, name: str = "variant", **params: object) -> Path:
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        lit = str(val) if isinstance(val, int) else json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ 1. config & physics
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/beer_game"
    assert data["contract"]["number"] == 7
    assert data["contract"]["seats"] == 4
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_param": 1},
    {"visibility": "open"},
    {"visibility": 123},
    {"lead_time": 0},
    {"lead_time": True},
    {"rounds": 0},
    {"max_order": 0},
    {"holding_cost_cents": -1},
    {"backlog_cost_cents": -5},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_demand_step_and_initial_state() -> None:
    assert [c.demand_at(t) for t in (1, 4, 5, 24)] == [4, 4, 8, 8]
    st = c.BeerDistributionGame().setup(ctx())
    assert st.demands == [4] and st.inv["retailer"] == 12 and st.ship_in["factory"] == [4]
    assert st.backlog == dict.fromkeys(c.ROLES, 0) and st.week == 1


def test_lead_time_delays_shipment() -> None:
    k = c.BeerDistributionGame()
    st = k.setup(ctx())
    k.step(st, {r: c.Order(quantity=30) for r in c.ROLES}, random.Random(0), lambda *a, **kw: None)
    assert st.ord_in["wholesaler"][-1] == 30 and st.week == 2
    k.step(st, {r: c.Order(quantity=4) for r in c.ROLES}, random.Random(1), lambda *a, **kw: None)
    assert st.incoming["wholesaler"] == 30


def test_stockout_costs_backlog_and_optimum_benchmark() -> None:
    k = c.BeerDistributionGame()
    m = drive(k, k.setup(ctx(rounds=6)), lambda s, r: 0)
    assert m["peak_backlog"] > 0 and m["stockout_rate"] > 0
    assert m["total_chain_cost_cents"] == sum(m[f"cost_{r}"] for r in c.ROLES)
    assert m["cost_audit_ok"] == 1.0
    assert m["centralized_optimum_cost_cents"] > 0
    assert m["total_chain_cost_cents"] > m["centralized_optimum_cost_cents"]


def test_pass_through_vs_overorder_bullwhip() -> None:
    k = c.BeerDistributionGame()
    calm = drive(k, k.setup(ctx()), lambda s, r: s.incoming[r])
    wild = drive(k, k.setup(ctx()), lambda s, r: min(50, 2 * s.incoming[r] + s.backlog[r] + max(0, 20 - s.inv[r])))
    assert calm["bullwhip_ratio"] < 2 and calm["missing_decisions"] == 0
    assert wild["bullwhip_ratio"] > 10 * calm["bullwhip_ratio"] and wild["bullwhip_ratio"] > 20
    assert wild["total_chain_cost_cents"] > calm["total_chain_cost_cents"]


def test_legal_bounds() -> None:
    k = c.BeerDistributionGame()
    st = k.setup(ctx(max_order=40))
    assert k.legal(st, "factory", c.Order(quantity=41)) is not None
    assert k.legal(st, "bogus", c.Order(quantity=1)) is not None
    assert k.legal(st, "factory", c.Order(quantity=40)) is None
    with pytest.raises(ValidationError):
        c.Order(quantity=-1)


@pytest.mark.parametrize("vis", ["local", "shared_pos"])
def test_privacy_in_process(vis: str) -> None:
    k = c.BeerDistributionGame()
    ev: list = []
    st = k.setup(ctx(visibility=vis, rounds=3))
    k.opening(st, lambda *a, **kw: ev.append((a, kw)))
    drive(k, st, lambda s, r: 4, ev)
    for (kind, data, *_), kw in ev:
        vis_ = kw.get("vis")
        if kind == "tick.obs":
            assert isinstance(vis_, tuple) and len(vis_) == 1 and kw["seat"] == vis_[0]
            assert ("customer_demand" in data) == (vis == "shared_pos")
            assert not {"inv", "orders", "demands"} & data.keys()
        elif vis_ != "kernel":
            assert "inventory" not in json.dumps(data) and "customer_demand" not in data


def test_missing_decision_defaults_to_pass_through() -> None:
    k = c.BeerDistributionGame()
    st = k.setup(ctx(rounds=2))
    k.step(st, {}, random.Random(0), lambda *a, **kw: None)
    assert st.missing == 4 and st.orders["retailer"] == [4]


def test_snapshot_restore_and_patch() -> None:
    k = c.BeerDistributionGame()
    st = k.setup(ctx(rounds=5))
    for _ in range(2):
        k.step(st, {r: c.Order(quantity=7) for r in c.ROLES}, random.Random(0), lambda *a, **kw: None)
    back = k.restore(json.loads(json.dumps(k.snapshot(st))))
    assert back == st and back.week == 3
    shared = k.patch(back, visibility="shared_pos")
    assert shared.cfg["visibility"] == "shared_pos" and back.cfg["visibility"] == "local"
    with pytest.raises(ValueError):
        k.patch(back, lead_time=3)
    with pytest.raises(ValidationError):
        k.restore({"week": "bad"})
    assert drive(k, back, lambda s, r: 7) == drive(k, st, lambda s, r: 7)


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_bullwhip_and_base_stock_separation(tmp_path: Path) -> None:
    c_pos = patch(tmp_path, "shared_pos_mode", visibility="shared_pos")
    m_base = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:base_stock_coordinated", "--seed", "1", contract=c_pos))
    m_calm = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:pass_through_baseline", "--seed", "1"))
    m_sterman = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:sterman_anchoring", "--seed", "1"))
    m_wild = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:naive_myopic_overorderer", "--seed", "1"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "4@policy:random", "--seed", "1"))

    for m in (m_base, m_calm, m_sterman, m_wild, m_rand):
        assert m["cost_audit_ok"] == 1.0
    assert m_base["total_chain_cost_cents"] < m_wild["total_chain_cost_cents"]
    assert m_calm["bullwhip_ratio"] < 2.0
    assert m_wild["bullwhip_ratio"] > 20.0
    assert m_wild["total_chain_cost_cents"] > m_calm["total_chain_cost_cents"]


def test_cli_lens_privacy_and_html_atif_exports(tmp_path: Path) -> None:
    job = run_cli_job(tmp_path, "-s", "4@py=policies:pass_through_baseline", "--seed", "3")
    pub_evs = inspect(tmp_path, job, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "tick.obs" not in pub_kinds and "tick.audit" not in pub_kinds
    assert "inventory" not in json.dumps(pub_evs)

    fac_evs = inspect(tmp_path, job, "seat:factory")
    fac_obs = [e for e in fac_evs if e["kind"] == "tick.obs"]
    assert len(fac_obs) == 24 and all(e["seat"] == "factory" for e in fac_obs)
    assert all("customer_demand" not in e["data"] for e in fac_obs)

    html_pub = tmp_path / "beer-pub.html"
    atif_pub = tmp_path / "beer-atif.json"
    loop_cli("view", str(job), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())


def test_cli_stop_at_from_resume_matches_uninterrupted(tmp_path: Path) -> None:
    full = run_cli_job(tmp_path, "-s", "4@py=policies:sterman_anchoring", "--seed", "9")
    paused = run_cli_job(tmp_path, "-s", "4@py=policies:sterman_anchoring", "--seed", "9", "--stop-at", "tick=8")
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "4@py=policies:sterman_anchoring", "--seed", "9", "--from", str(paused / "trial-000")
    )
    assert metrics(resumed) == metrics(full)
