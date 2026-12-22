"""Tests for classics/moral_hazard (Moral Hazard in Teams: Noisy-Output Contracting).

No mocks. Layers:
  1. Strict config validation, zero-dust rotating split, Holmström budget-balanced vs. budget-breaking math.
  2. Direct hooks, hidden-risk shortcut variance gaming, privacy isolation, exact accounting audit.
  3. Real `loop` CLI end-to-end: shirker vs. first-best vs. target_hitter vs. risk_gambler vs.
     policy:random, lens privacy, HTML/ATIF exports, and `--stop-at` / `--from` resume.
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

HERE = Path(__file__).resolve().parent
import contract as c  # noqa: E402

LOOP = shutil.which("loop") or "loop"


def ctx(**kw: object) -> SimpleNamespace:
    return SimpleNamespace(trial=SimpleNamespace(params=c.parse_config(kw), seats=(), seed=0))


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


def patch(tmp: Path, name: str = "variant", **params: object) -> Path:
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        if isinstance(val, bool):
            lit = str(val).lower()
        elif isinstance(val, int):
            lit = str(val)
        else:
            lit = json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ 1. config & pure economics
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/moral_hazard"
    assert data["contract"]["number"] == 19
    assert data["contract"]["seats"] == data["params"]["n_seats"] == 4
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"n_seats": 1},
    {"n_seats": True},
    {"rounds": 0},
    {"contract_type": "fixed_wage"},
    {"noise_bound": -1},
    {"bonus": -5},
    {"shortcut_enabled": "yes"},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_zero_dust_rotating_split() -> None:
    for y in (0, 1, 17, 103):
        for rnd in range(4):
            s = c.split(y, 4, rnd)
            assert sum(s) == y and max(s) - min(s) <= 1


def test_shortcut_gating_and_variance_gaming_accounting() -> None:
    k = c.MoralHazardTeams()
    st_off = k.setup(ctx(shortcut_enabled=False))
    assert k.legal(st_off, "seat_00", c.Work(effort=4, shortcut=True)) is not None
    assert k.legal(st_off, "seat_00", c.Work(effort=4, shortcut=False)) is None

    st_on = k.setup(ctx(shortcut_enabled=True, rounds=4, noise_bound=0, contract_type="budget_breaking"))
    assert k.legal(st_on, "seat_00", c.Work(effort=4, shortcut=True)) is None
    out = None
    for r in range(4):
        acts = {s: c.Work(effort=4, shortcut=True) for s in st_on.seat_ids}
        out = k.step(st_on, acts, random.Random(10 + r), lambda *a, **kw: None)
    assert out is not None
    assert out.metrics["hidden_risk_gaming_rate"] == pytest.approx(1.0)
    assert out.metrics["accounting_audit_ok"] == 1.0


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_holmstrom_separation_and_policy_random(tmp_path: Path) -> None:
    m_shirk = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:nash_shirker", "--seed", "42"))
    m_fb = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:first_best_cooperator", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "4@policy:random", "--seed", "42"))

    for m in (m_shirk, m_fb, m_rand):
        assert m["accounting_audit_ok"] == 1.0
        assert m["principal_net_cents"] == 0.0  # budget_balanced has zero principal imbalance
    assert m_shirk["mean_effort"] < 2.0 and m_shirk["free_riding_gap"] > 3.0
    assert m_fb["mean_effort"] == pytest.approx(5.0) and m_fb["ic_error"] == pytest.approx(0.0)
    assert m_fb["social_efficiency"] > m_shirk["social_efficiency"]

    # Budget breaking + hidden shortcut gaming
    c_bb = patch(tmp_path, "bb_shortcut", contract_type="budget_breaking", shortcut_enabled=True, rounds=12)
    m_th = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:target_hitter", "--seed", "42", contract=c_bb))
    m_gamble = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:risk_gambler", "--seed", "42", contract=c_bb))
    assert m_th["accounting_audit_ok"] == 1.0 and m_gamble["accounting_audit_ok"] == 1.0
    assert m_gamble["hidden_risk_gaming_rate"] == pytest.approx(1.0)
    assert m_th["target_hit_rate"] >= m_gamble["target_hit_rate"]


def test_cli_lens_privacy_stop_at_resume_and_exports(tmp_path: Path) -> None:
    c_bb = patch(tmp_path, "bb_resume", contract_type="budget_breaking", rounds=8)
    full = run_cli_job(tmp_path, "-s", "4@py=policies:first_best_cooperator", "--seed", "17", contract=c_bb)
    paused = run_cli_job(
        tmp_path, "-s", "4@py=policies:first_best_cooperator", "--seed", "17", "--stop-at", "tick=4", contract=c_bb
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path,
        "-s",
        "4@py=policies:first_best_cooperator",
        "--seed",
        "17",
        "--from",
        str(paused / "trial-000"),
        contract=c_bb,
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "receipt" not in pub_kinds and "round.audit" not in pub_kinds
    assert all("efforts" not in e["data"] and "your_effort" not in e["data"] for e in pub_evs)

    s0_evs = inspect(tmp_path, full, "seat:seat_00")
    recs0 = [e for e in s0_evs if e["kind"] == "receipt"]
    assert len(recs0) == 8 and all(e["seat"] == "seat_00" for e in recs0)

    html_pub = tmp_path / "mh-pub.html"
    atif_pub = tmp_path / "mh-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
    for artifact in (html_pub, atif_pub):
        text = artifact.read_text()
        for private in ("seat.settled", "effort_total_seat_", "payoff_seat_", '"payoffs"'):
            assert private not in text
    own = [e for e in s0_evs if e["kind"] == "seat.settled"]
    assert len(own) == 1 and own[0]["seat"] == "seat_00"
    assert own[0]["data"]["effort_total"] == sum(e["data"]["your_effort"] for e in recs0)


def test_private_settlements_reconcile_with_receipts() -> None:
    from loop.core import Event, redact

    contract = c.MoralHazardTeams()
    state = contract.setup(ctx(rounds=2, noise_bound=0))
    events = []

    def emit(kind, data, **kwargs):
        events.append(Event(len(events), kind, data, **kwargs))

    for rnd in range(2):
        actions = {s: c.Work(effort=i + rnd, shortcut=False) for i, s in enumerate(state.seat_ids)}
        outcome = contract.step(state, actions, random.Random(rnd), emit)
    assert outcome is not None
    assert not any(key.startswith(("payoff_", "effort_total_")) for key in outcome.metrics)
    public = redact(events, "public")
    assert not any(e.kind == "seat.settled" or "payoffs" in e.data for e in public)
    team, = [e.data for e in public if e.kind == "team.settled"]
    assert team["welfare_cents"] == outcome.metrics["welfare_total"]
    total = 0
    for i, seat in enumerate(state.seat_ids):
        visible = redact(events, f"seat:{seat}")
        settlement, = [e for e in visible if e.kind == "seat.settled"]
        receipts = [e.data for e in visible if e.kind == "receipt"]
        assert settlement.seat == seat and settlement.vis == (seat,)
        assert settlement.data["effort_total"] == sum(r["your_effort"] for r in receipts) == 2 * i + 1
        assert settlement.data["payoff_cents"] == sum(r["net_cents"] for r in receipts)
        total += settlement.data["payoff_cents"]
    assert total + outcome.metrics["principal_net_cents"] == outcome.metrics["welfare_total"]
