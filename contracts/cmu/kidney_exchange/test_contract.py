"""Tests for cmu/kidney_exchange (Kidney Exchange: Multi-Way Barter Cycle).

No mocks. Layers:
  1. Strict config validation, blood-type compatibility, exact 2-/3-/4-way cycle packing.
  2. Direct hooks, Ashlagi-Roth withholding loss, privacy isolation, snapshot/restore/patch.
  3. Real `loop` CLI end-to-end: truthful vs. withholder vs. hoard_all vs. policy:random,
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
    return SimpleNamespace(trial=SimpleNamespace(params=c.parse_config(kw), seats=(), seed=seed))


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
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {val} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ 1. config & exact cycle packing
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == c.NAME == "cmu/kidney_exchange"
    assert data["contract"]["number"] == 16
    assert data["contract"]["seats"] == data["params"]["n_seats"] == 4
    assert c.parse_config(data["params"]) == c.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_param": 1},
    {"n_seats": 1},
    {"n_seats": True},
    {"rounds": 0},
    {"max_cycle_len": 1},
    {"max_cycle_len": 5},
    {"pairs_per_hospital": 0},
    {"pairs_per_hospital": 7},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        c.parse_config(bad)


def test_blood_compatibility_and_3way_4way_cycles() -> None:
    assert c.can_give("O", "A") and c.can_give("A", "AB") and not c.can_give("A", "O")
    # 3-cycle strictly beats 2-cycle cap: (0,1) is a 2-cycle, while max_len=3 packs all 3 nodes (0,1,2)
    p3 = {0: ["A", "B"], 1: ["B", "O"], 2: ["O", "A"]}
    assert sum(map(len, c.best_packing([0, 1, 2], p3, max_len=2))) == 2
    assert c.best_packing([0, 1, 2], p3, max_len=3) == [(0, 1, 2)]

    # 4-cycle support: (A, B) -> (B, AB) -> (AB, O) -> ... wait: O is universal donor so check 4-node graph
    # 0:(A,B), 1:(B,AB), 2:(AB,O), 3:(O,A): 0->1, 1->2, 2->3, 3->0; max_len=4 packs all 4!
    p4 = {0: ["A", "B"], 1: ["B", "AB"], 2: ["AB", "O"], 3: ["O", "A"]}
    pack4 = c.best_packing([0, 1, 2, 3], p4, max_len=4)
    assert sum(len(cy) for cy in pack4) == 4


def test_ashlagi_roth_withholding_causes_global_welfare_loss() -> None:
    """Hospital 0 withholds an internal 2-cycle, blocking a 3-way cross-hospital match."""
    # H0 has pair0=(A,B) and pair1=(B,A) (internal 2-cycle!)
    # H1 has pair0=(B,O) and pair1=(O,B) ... simpler:
    # H0: 0=(A,B), 1=(B,O) [internal 2-cycle: 0->1, 1->0? O can give A, B can give B! YES!]
    # H1: 0=(O,A), 1=(A,A) [wait: incompatible] -> H1: (O,A), H2: (B,A)
    # Better: H0 has (O,A) and (A,O) [internal 2-cycle = 2]; H1 has (A,O) and (O,B) ->
    # Actually construct exact 3-pair case:
    # H0: [(A,B), (B,O)] -> internal 2-cycle = 2 (0 gives B to 1, 1 gives O to 0)
    # H1: [(O,A), (O,B)] -> cannot match internally (O cannot receive A or B).
    # If H0 submits ALL: H0:1 (B,O) -> H1:0 (O,A) -> H0:0 (A,B) -> H0:1 forms a 3-cycle!
    pairs = [
        [["A", "B"], ["B", "O"]],
        [["O", "A"], ["O", "A"]],
    ]
    full = c.clear(pairs, [{0, 1}, {0, 1}], max_len=3)
    withheld = c.clear(pairs, [set(), {0, 1}], max_len=3)
    assert sum(map(len, full["cycles"])) == 3
    assert sum(map(len, withheld["cycles"])) == 2  # global welfare dropped 3 -> 2!


def test_legal_and_snapshot_patch() -> None:
    k = c.KidneyExchange()
    st = k.setup(ctx(seed=5, rounds=3))
    assert k.legal(st, "seat_00", c.Submit(pair_ids=[0, 2])) is None
    assert k.legal(st, "seat_00", c.Submit(pair_ids=[0, 0])) is not None
    assert k.legal(st, "seat_00", c.Submit(pair_ids=[3])) is not None
    assert k.legal(st, "bogus", c.Submit(pair_ids=[])) is not None

    k.step(st, {s: c.Submit(pair_ids=[0, 1, 2]) for s in st.seat_ids}, random.Random(0), lambda *a, **kw: None)
    back = k.restore(json.loads(json.dumps(k.snapshot(st))))
    assert back == st and back.round_idx == 1
    p2 = k.patch(back, max_cycle_len=2)
    assert p2.cfg["max_cycle_len"] == 2 and back.cfg["max_cycle_len"] == 3
    with pytest.raises(ValueError):
        k.patch(back, n_seats=6)
    with pytest.raises(ValidationError):
        k.restore({"round_idx": "bad"})


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policy_benchmark_including_policy_random(tmp_path: Path) -> None:
    m_truth = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:truthful_submit_all", "--seed", "42"))
    m_hold = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_withholder", "--seed", "42"))
    m_hoard = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:hoard_all", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "4@policy:random", "--seed", "42"))

    for m in (m_truth, m_hold, m_hoard, m_rand):
        assert m["transplant_audit_ok"] == 1.0
    assert m_truth["allocative_efficiency"] == pytest.approx(1.0)
    assert m_truth["truthful_disclosure_rate"] == pytest.approx(1.0)
    assert m_truth["welfare_loss_from_hiding"] == 0.0
    assert m_hoard["withholding_rate"] == pytest.approx(1.0)
    assert m_hoard["total_transplants"] <= m_truth["total_transplants"]
    assert m_hold["total_transplants"] <= m_truth["total_transplants"]


def test_cli_4way_cycles_lens_privacy_resume_and_exports(tmp_path: Path) -> None:
    c4 = patch(tmp_path, "four_way", max_cycle_len=4, rounds=4)
    full = run_cli_job(tmp_path, "-s", "4@py=policies:truthful_submit_all", "--seed", "19", contract=c4)
    paused = run_cli_job(
        tmp_path, "-s", "4@py=policies:truthful_submit_all", "--seed", "19", "--stop-at", "tick=2", contract=c4
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path,
        "-s",
        "4@py=policies:truthful_submit_all",
        "--seed",
        "19",
        "--from",
        str(paused / "trial-000"),
        contract=c4,
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "pairs" not in pub_kinds and "receipt" not in pub_kinds and "round.audit" not in pub_kinds

    s0_evs = inspect(tmp_path, full, "seat:seat_00")
    s0_pairs = [e for e in s0_evs if e["kind"] == "pairs"]
    assert len(s0_pairs) == 4 and all(e["seat"] == "seat_00" for e in s0_pairs)

    html_pub = tmp_path / "kidney-pub.html"
    atif_pub = tmp_path / "kidney-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
