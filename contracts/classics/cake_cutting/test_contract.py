"""Tests for classics/cake_cutting (Envy-Free Cake Cutting: Fair Division).

No mocks. Layers:
  1. Strict config validation, exact scaled worth, utilitarian & Nash optima, envy math.
  2. Direct hooks, privacy redaction, snapshot/restore, functional patch.
  3. Real `loop` CLI end-to-end: truthful vs. biased cutter vs. policy:random, lens privacy,
     HTML/ATIF exports, and `--stop-at` / `--from` resume.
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


# ============================================================================ 1. config & fair division math
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "classics/cake_cutting"
    assert data["contract"]["number"] == 17
    assert data["contract"]["seats"] == data["params"]["seats"] == 3
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"seats": 1},
    {"seats": True},
    {"rounds": 0},
    {"segments": 1},
    {"length": 100, "segments": 3},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_worth_optimum_and_nash_optimum() -> None:
    vals = {"seat_0": [1000, 0, 0], "seat_1": [0, 1000, 0], "seat_2": [0, 0, 1000]}
    cfg = c.parse_config({"seats": 3, "length": 300, "segments": 3, "rounds": 1})
    # Each seat gets its own 100-unit favorite segment -> scaled value 1000 * 100 = 100_000 each
    assert c.optimum(vals, cfg) == 300_000
    assert c.nash_optimum(vals, cfg) == pytest.approx(100_000.0)
    # Two seats valuing only the same segment must split mid-segment (exact continuous Nash optimum = 500 * seg)
    shared = {"seat_0": [1000, 0], "seat_1": [1000, 0]}
    cfg2 = c.parse_config({"seats": 2, "length": 200, "segments": 2, "rounds": 1})
    assert c.nash_optimum(shared, cfg2) == pytest.approx(50_000.0)


def test_legal_and_redact_privacy() -> None:
    k = c.EnvyFreeCake()
    st = k.setup(ctx(seed=2, rounds=2))
    assert k.legal(st, "seat_0", c.Cut(cuts=[300, 600])) is None
    assert k.legal(st, "seat_0", c.Cut(cuts=[600, 300])) is not None
    assert k.legal(st, "seat_0", c.Choose(ranking=[0, 1, 2])) is not None
    st.tick = 1
    assert k.legal(st, "seat_1", c.Choose(ranking=[2, 0, 1])) is None
    assert k.legal(st, "seat_1", c.Choose(ranking=[0, 0, 1])) is not None

    red = c.redact(st, "seat_0")
    assert list(red["values"]) == ["seat_0"]
    uniform = [200, 200, 200, 200, 200]
    patched = c.patch(st, values={"seat_0": uniform, "seat_1": uniform, "seat_2": uniform})
    assert patched.values["seat_0"] == uniform


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policy_benchmark_including_policy_random(tmp_path: Path) -> None:
    m_eq = metrics(run_cli_job(tmp_path, "-s", "3@py=policies:truthful_equal_cutter", "--seed", "42"))
    m_naive = metrics(run_cli_job(tmp_path, "-s", "3@py=policies:naive_equal_length_cutter", "--seed", "42"))
    m_bias = metrics(run_cli_job(tmp_path, "-s", "3@py=policies:greedy_biased_cutter", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "3@policy:random", "--seed", "42"))

    assert m_eq["proportional_rate"] >= m_bias["proportional_rate"]
    assert m_eq["max_envy_value"] <= m_bias["max_envy_value"]
    for m in (m_eq, m_naive, m_bias, m_rand):
        assert 0.0 <= m["nash_welfare_ratio"] <= 1.0001
        assert 0.0 < m["social_welfare_ratio"] <= 1.0001
    assert m_rand["rounds"] == 5.0


def test_cli_lens_privacy_stop_at_resume_and_exports(tmp_path: Path) -> None:
    full = run_cli_job(tmp_path, "-s", "3@py=policies:truthful_equal_cutter", "--seed", "11")
    paused = run_cli_job(tmp_path, "-s", "3@py=policies:truthful_equal_cutter", "--seed", "11", "--stop-at", "tick=4")
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "3@py=policies:truthful_equal_cutter", "--seed", "11", "--from", str(paused / "trial-000")
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "valuation.private" not in pub_kinds and "payoff.private" not in pub_kinds and "round.audit" not in pub_kinds

    s0_evs = inspect(tmp_path, full, "seat:seat_0")
    vals0 = [e for e in s0_evs if e["kind"] == "valuation.private"]
    assert len(vals0) == 1 and vals0[0]["seat"] == "seat_0"

    html_pub = tmp_path / "cake-pub.html"
    atif_pub = tmp_path / "cake-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
