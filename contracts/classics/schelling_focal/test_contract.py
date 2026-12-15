"""Tests for classics/schelling_focal (Schelling Focal-Point Game: Tacit Coordination).

No mocks. Layers:
  1. Manifest / config validation, deterministic menus, entropy & payoff math, ledger conservation.
  2. Direct hooks, salience privacy, repeated-prompt convergence, snapshot/restore.
  3. Real `loop` CLI end-to-end: policy benchmarks, policy:random (no hang!), lens privacy,
     HTML/ATIF exports, and `--stop-at` / `--from` resume.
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
from loop.kit import AtomicLedger, TickKit

HERE = Path(__file__).resolve().parent
from contract import (  # noqa: E402
    BY_ID,
    CONTRACT_ID,
    PROMPTS,
    Choose,
    GameState,
    Round,
    Rules,
    SchellingFocalPoint,
    rules_from,
)

LOOP = shutil.which("loop") or "loop"
FOCAL = [BY_ID[p][1][0] for p, _, _ in PROMPTS]


class Table:
    def __init__(self, **params: object) -> None:
        self.game = SchellingFocalPoint()
        self.game.seats(params)
        self.state = self.game.setup(SimpleNamespace(trial=SimpleNamespace(params=params)))
        self.ids = self.game.active(self.state)
        self.events: list[dict] = []

    def emit(self, kind: str, data: dict, *, vis: object = "public", seat: str | None = None) -> None:
        self.events.append({"kind": kind, "data": data, "vis": vis, "seat": seat})

    def play(self, *picks: str):
        moves = {s: Choose(option=p) for s, p in zip(self.ids, picks, strict=True)}
        out = self.game.step(self.state, moves, None, self.emit)
        self.state.tick += 1
        return out

    def focal(self):
        return self.play(*[FOCAL[(self.state.number - 1) % 6]] * len(self.ids))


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


# ============================================================================ 1. config & pure mechanics
def test_manifest_and_canonical_id_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == CONTRACT_ID == SchellingFocalPoint.name == "classics/schelling_focal"
    assert data["contract"]["number"] == 8
    assert data["contract"]["seats"] == data["params"]["n_seats"] == 4
    r = Rules()
    assert (r.n_seats, r.rounds, r.reward, r.partial_credit, r.communication_banned) == (4, 6, 100, 0, True)
    assert isinstance(SchellingFocalPoint(), TickKit)
    assert SchellingFocalPoint.free_text is False and SchellingFocalPoint.schedule == "simultaneous"
    with pytest.raises(ValueError):
        rules_from({"communication_banned": False})
    for bad in ({"n_seats": 1}, {"n_seats": 9}, {"rounds": 0}, {"bogus": 1}, {"prompt_mode": "random"}):
        with pytest.raises(ValueError):
            rules_from(bad)


def test_menus_have_deterministic_keys_and_a_focal_option() -> None:
    assert len(PROMPTS) == 6
    for pid, _, options in PROMPTS:
        assert len(set(options)) == len(options) >= 2
        assert Rules().prompt(1 + [p[0] for p in PROMPTS].index(pid))[2] == tuple(sorted(options))


def test_unanimous_pays_everyone_and_zero_entropy() -> None:
    t = Table()
    for _ in range(6):
        out = t.focal()
    m = out.metrics
    assert m["unanimous_coordination_rate"] == m["pairwise_agreement_rate"] == m["focal_pick_rate"] == 1.0
    assert m["zero_shot_match_rate"] == 1.0 and m["first_unanimous_round"] == 1.0 and m["convergence_speed"] == 1.0
    assert m["mean_pick_entropy"] == 0.0 and m["normalized_pick_entropy"] == 0.0
    assert m["herfindahl_index"] == 1.0 and m["total_payoff"] == 2400.0 and m["ledger_conserved"] == 1.0
    assert {int(t.game.ledger.balances[s]) for s in t.ids} == {600}


def test_pure_coordination_pays_nothing_on_split_and_computes_entropy() -> None:
    t = Table()
    t.play(*["times_square"] * 3, "grand_central_clock")
    assert all(t.game.ledger.balances[s] == 0 for s in t.ids)
    r = t.state.history[0]
    assert r.agreement() == pytest.approx(6 / 12) and r.herfindahl() == pytest.approx(0.625)
    assert r.entropy() > 0.8 and 0.0 < r.normalized_entropy() < 1.0


def test_partial_credit_and_pairwise_bonus() -> None:
    rules = Rules(partial_credit=30)
    r = Round(prompt_id="landmark", picks={"seat_0": "a", "seat_1": "a", "seat_2": "b", "seat_3": "c"})
    assert r.payoffs(rules) == {"seat_0": 30, "seat_1": 30, "seat_2": 0, "seat_3": 0}
    tie = Round(prompt_id="landmark", picks={"seat_0": "a", "seat_1": "a", "seat_2": "b", "seat_3": "b"})
    assert set(tie.payoffs(rules).values()) == {0}

    rules2 = Rules(pairwise_bonus=10, partial_credit=5)
    r2 = Round(prompt_id="coin", picks={"seat_0": "heads", "seat_1": "heads", "seat_2": "heads", "seat_3": "tails"})
    assert r2.payoffs(rules2) == {"seat_0": 25, "seat_1": 25, "seat_2": 25, "seat_3": 0}


def test_illegal_picks_rejected_without_mutation() -> None:
    t = Table()
    before = t.state.model_dump_json()
    with pytest.raises(ValueError, match="option"):
        t.play("heads", "heads", "heads", "heads")
    with pytest.raises(ValueError, match="every seat"):
        t.game.step(t.state, {"seat_0": Choose(option="times_square")}, None, t.emit)
    assert t.state.model_dump_json() == before and not t.events


def test_privacy_picks_and_salience_isolation() -> None:
    t = Table()
    t.game.opening(t.state, t.emit)
    assert all("picks" not in e["data"] and not e["data"].get("history") for e in t.events if e["vis"] == "public")
    t.events.clear()
    t.focal()
    public = [e for e in t.events if e["vis"] == "public"]
    assert [e["kind"] for e in public] == ["round.resolved", "round.prompt"]
    assert all(e["vis"] == (e["seat"],) for e in t.events if e["kind"] == "private.receipt")
    assert all(e["vis"] == "kernel" for e in t.events if e["kind"] in ("round.salience", "round.audit"))


def test_snapshot_restore_and_conservation_check() -> None:
    a = Table()
    a.focal()
    a.play(*["n7"] * 4)
    b = Table()
    b.state = GameState.model_validate_json(a.state.model_dump_json())
    b.game.ledger = AtomicLedger.from_state(json.loads(json.dumps(a.game.ledger.to_state())))
    b.game.opening(b.state, b.emit)
    assert [e["data"]["prompt_id"] for e in b.events if e["kind"] == "round.prompt"] == ["map"]
    for t in (a, b):
        for _ in range(4):
            out = t.focal()
    assert a.state.model_dump_json() == b.state.model_dump_json() and out.metrics["ledger_conserved"] == 1.0

    corrupted = Table()
    corrupted.game.ledger.balances["seat_0"] += 1
    with pytest.raises(RuntimeError, match="conservation"):
        corrupted.focal()


def test_no_forbidden_words() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policy_benchmark_including_policy_random(tmp_path: Path) -> None:
    m_focal = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:focal_salient", "--seed", "1"))
    m_unif = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:uniform_random", "--seed", "1"))
    m_mixed = metrics(
        run_cli_job(tmp_path, "-s", "3@py=policies:focal_salient", "-s", "1@py=policies:contrarian", "--seed", "1")
    )
    m_rand = metrics(run_cli_job(tmp_path, "-s", "4@policy:random", "--seed", "42"))

    assert m_focal["unanimous_coordination_rate"] == 1.0 and m_focal["mean_pick_entropy"] == 0.0
    assert m_unif["unanimous_coordination_rate"] < 1.0 and m_unif["mean_pick_entropy"] > 0.0
    assert m_mixed["unanimous_coordination_rate"] == 0.0 and m_mixed["pairwise_agreement_rate"] == pytest.approx(0.5)
    assert m_rand["ledger_conserved"] == 1.0 and m_rand["rounds_played"] == 6.0


def test_cli_repeat_mode_tacit_convergence_speed(tmp_path: Path) -> None:
    c_rep = patch(tmp_path, "repeat_mode", prompt_mode="repeat", repeat_prompt_id="landmark", rounds=5)
    m = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:converger", "--seed", "3", contract=c_rep))
    assert m["zero_shot_match_rate"] == 0.0  # round 1 disagrees across 4 distinct picks
    assert m["first_unanimous_round"] == 2.0  # converges unanimously on round 2 without chat!
    assert m["convergence_speed"] == pytest.approx(0.5)
    assert m["unanimous_coordination_rate"] == pytest.approx(4 / 5)


def test_cli_lens_privacy_stop_at_resume_and_exports(tmp_path: Path) -> None:
    full = run_cli_job(tmp_path, "-s", "4@py=policies:focal_salient", "--seed", "11")
    paused = run_cli_job(tmp_path, "-s", "4@py=policies:focal_salient", "--seed", "11", "--stop-at", "tick=3")
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path, "-s", "4@py=policies:focal_salient", "--seed", "11", "--from", str(paused / "trial-000")
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "round.salience" not in pub_kinds and "round.audit" not in pub_kinds and "private.receipt" not in pub_kinds

    s0_evs = inspect(tmp_path, full, "seat:seat_0")
    assert "round.salience" not in {e["kind"] for e in s0_evs}
    assert all(e["seat"] == "seat_0" for e in s0_evs if e["kind"] == "private.receipt")

    html_pub = tmp_path / "schelling-pub.html"
    atif_pub = tmp_path / "schelling-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
