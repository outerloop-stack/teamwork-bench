"""Tests for classics/gift_exchange (Gift-Exchange Market: Incomplete Contracts).

No mocks. Layers:
  1. Strict config validation, partner vs. stranger pairing, Pearson & OLS reciprocity slope.
  2. Direct hooks, phase/role legality, privacy isolation, exact payoff audit.
  3. Real `loop` CLI end-to-end: selfish vs. reciprocal vs. exploiter vs. policy:random,
     lens privacy, HTML/ATIF exports, and `--stop-at` / `--from` resume.
"""
from __future__ import annotations

import json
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
        lit = str(val) if isinstance(val, int) else json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ 1. config & pure economics
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/gift_exchange"
    assert data["contract"]["number"] == 18
    assert data["contract"]["seats"] == data["params"]["seats"] == 6
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"seats": 3},
    {"seats": True},
    {"pairing": "random"},
    {"wage_min": 100, "wage_max": 50},
    {"rounds": 0},
    {"cost": [5, 2, 1]},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_pairing_and_reciprocity_slope() -> None:
    p_cfg = c.parse_config({"seats": 6, "pairing": "partner"})
    s_cfg = c.parse_config({"seats": 6, "pairing": "stranger"})
    assert c.match(p_cfg, 0) == c.match(p_cfg, 1)
    assert c.match(s_cfg, 0) != c.match(s_cfg, 1)
    assert c.ols_slope([20.0, 60.0, 100.0], [1.0, 5.0, 9.0]) == pytest.approx(0.1)
    assert c.pearson([20.0, 60.0, 100.0], [1.0, 5.0, 9.0]) == pytest.approx(1.0)


def test_legal_enforces_phases_and_roles() -> None:
    k = c.GiftExchange()
    st = k.setup(ctx())
    assert k.legal(st, "firm_0", c.Offer(wage=80)) is None
    assert k.legal(st, "worker_0", c.Offer(wage=80)) is not None
    assert k.legal(st, "firm_0", c.Work(effort=5)) is not None
    st.tick = 1
    assert k.legal(st, "worker_0", c.Work(effort=5)) is None
    assert k.legal(st, "firm_0", c.Work(effort=5)) is not None


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_reciprocity_vs_selfish_vs_exploiter_and_random(tmp_path: Path) -> None:
    m_self = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:nash_selfish", "--seed", "1"))
    m_fair = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:reciprocal_fair", "--seed", "1"))
    m_exp = metrics(run_cli_job(tmp_path, "-s", "6@py=policies:exploiter", "--seed", "1"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "6@policy:random", "--seed", "42"))

    for m in (m_self, m_fair, m_exp, m_rand):
        assert m["payoff_audit_ok"] == 1.0
    assert m_fair["surplus_efficiency"] > m_self["surplus_efficiency"]
    assert m_fair["mean_effort"] > m_self["mean_effort"]
    assert m_exp["shirking_rate"] == pytest.approx(1.0)
    assert m_exp["payoff_firm_0"] < 0 and m_exp["payoff_worker_0"] > 0

    # Mixed wages + reciprocal workers -> strictly positive OLS slope & correlation
    m_mix = metrics(
        run_cli_job(
            tmp_path,
            "-s", "2@py=policies:reciprocal_fair",
            "-s", "1@py=policies:nash_selfish",
            "-s", "3@py=policies:reciprocal_fair",
            "--seed", "2",
        )
    )
    assert m_mix["wage_effort_slope"] > 0.05 and m_mix["wage_effort_correlation"] > 0.9


def test_cli_lens_privacy_stranger_resume_and_exports(tmp_path: Path) -> None:
    c_str = patch(tmp_path, "stranger_mode", pairing="stranger", rounds=6)
    full = run_cli_job(tmp_path, "-s", "6@py=policies:conditional_firm", "--seed", "5", contract=c_str)
    paused = run_cli_job(
        tmp_path, "-s", "6@py=policies:conditional_firm", "--seed", "5", "--stop-at", "tick=5", contract=c_str
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "6@py=policies:conditional_firm", "--seed", "5", "--from", str(paused / "trial-000"), contract=c_str
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "wage.offer" not in pub_kinds and "effort.result" not in pub_kinds and "round.audit" not in pub_kinds

    html_pub = tmp_path / "gift-pub.html"
    atif_pub = tmp_path / "gift-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
