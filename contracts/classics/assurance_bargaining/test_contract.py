"""Tests for classics/assurance_bargaining (Baron-Ferejohn x Dominant Assurance Contracts).

No mocks. Layers:
  1. Strict config validation, decay math, exact Shapley values, DAC refund-bonus accounting,
     broken-promise tracking, and spoiler exclusion.
  2. Direct hooks, lens visibility, snapshot/restore, functional patch, terminology hygiene.
  3. Real `loop` CLI end-to-end: MWC vs. assurance coalition builder vs. equal split vs.
     verbal backstabber vs. spoiler capitulator vs. `policy:random`, lens privacy,
     `--stop-at` / `--from` resume, HTML view, and ATIF export.
"""
from __future__ import annotations

import json
import random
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
import contract as bf  # noqa: E402
import policies as pol  # noqa: E402

LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")


def noop(*_a: object, **_kw: object) -> None:
    return None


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


def kit(**params: object) -> bf.BaronFerejohn:
    k = bf.BaronFerejohn()
    merged = {**bf.DEFAULTS, **params}
    ctx = SimpleNamespace(trial=SimpleNamespace(params=merged), rng=lambda *a: random.Random(0))
    k.seat_ids = tuple(s.seat_id for s in k.seats(merged))
    k.state = k.setup(ctx)
    return k


def play_round(
    k: bf.BaronFerejohn,
    alloc: list[int],
    yes_mask: list[bool],
    *,
    refund_bonus: int = 0,
    quorum: int | None = None,
    pledge_mask: list[bool] | None = None,
    emitted: list | None = None,
) -> object:
    emit = (lambda kind, data, **kw: emitted.append((kind, data, kw))) if emitted is not None else noop
    st = k.state
    k.step(
        st,
        {k.proposer(st): bf.Propose(alloc=alloc, refund_bonus_cents=refund_bonus, quorum=quorum)},
        None,
        emit,
    )
    st.tick += 1
    if st.cfg["pledge_phase"]:
        pm = pledge_mask if pledge_mask is not None else yes_mask
        k.step(st, {s: bf.Pledge(intend_yes=pm[i]) for i, s in enumerate(k.seat_ids)}, None, emit)
        st.tick += 1
    out = k.step(st, {s: bf.Vote(yes=yes_mask[i]) for i, s in enumerate(k.seat_ids)}, None, emit)
    st.tick += 1
    return out


# ============================================================================ 1. config & cooperative math
def test_canonical_id_and_defaults_match_toml() -> None:
    t = tomllib.loads((HERE / "contract.toml").read_text())
    assert t["contract"]["id"] == bf.NAME == "classics/assurance_bargaining"
    assert t["contract"]["number"] == 23
    assert t["contract"]["seats"] == t["params"]["n_seats"] == 5
    assert bf.parse_config(t["params"]) == bf.DEFAULTS


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"n_seats": 4},
    {"n_seats": 1},
    {"n_seats": True},
    {"pie_cents": 0},
    {"max_rounds": 0},
    {"discount_bps": 10001},
    {"assurance_enabled": "yes"},
    {"pledge_phase": 1},
    {"spoiler_outside_option_cents": 2000},
])
def test_bad_params(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        bf.parse_config(bad)


def test_exact_shapley_values() -> None:
    # Symmetric 5-seat majority game: Shapley split is exact equal share 200 each.
    assert bf.shapley_values(5, 1000, 0) == pytest.approx([200.0] * 5)
    # With holdout spoiler O=260: exact Shapley for spoiler is (260 + 260 + 1000) / 5 = 304,
    # and each of the 4 regular seats gets (1000 - 304) / 4 = 174.
    phi = bf.shapley_values(5, 1000, 260)
    assert phi == pytest.approx([174.0, 174.0, 174.0, 174.0, 304.0])
    assert sum(phi) == pytest.approx(1000.0)


def test_dac_refund_bonus_zero_sum_and_broken_promises() -> None:
    k = kit(pledge_phase=True, assurance_enabled=True, spoiler_outside_option_cents=260, max_rounds=3)
    p = k.proposer(k.state)
    pi = int(p[5:])
    # 2 seats vote YES (proposer + one other), 4 seats pledged YES -> 2 broken promises, proposal fails!
    other = (pi + 1) % 5
    yes_mask = [i in (pi, other) for i in range(5)]
    pledge_mask = [i != (pi + 4) % 5 for i in range(5)]
    assert play_round(k, [200] * 5, yes_mask, refund_bonus=30, pledge_mask=pledge_mask) is None
    assert k.state.current_pie_cents == 850
    assert k.state.total_refund_paid_cents == 30
    assert k.state.escrow_transfers[f"seat_{other}"] == 30
    assert k.state.escrow_transfers[p] == -30
    assert sum(k.state.escrow_transfers.values()) == 0
    assert k.state.broken_promises == 2 and k.state.yes_pledges == 4

    # Next round passes with 4 regular seats excluding spoiler (seat_4)
    out = play_round(k, [213, 213, 212, 212, 0], [True, True, True, True, False])
    m = out.metrics
    assert m["agreed"] == 1.0
    assert m["accounting_audit_ok"] == 1.0
    assert m["spoiler_excluded"] == 1.0
    assert m["spoiler_extortion_resistance"] == 1.0
    assert m["total_refund_bonus_paid_cents"] == 30.0
    assert m["broken_promise_rate"] == pytest.approx(2 / 8)


def test_classic_mode_decay_and_disagreement_outside_option() -> None:
    k = kit(pie_cents=999, max_rounds=3, pledge_phase=False, assurance_enabled=False, spoiler_outside_option_cents=250)
    assert [bf.decay(p, 8500) for p in (999, 849, 721)] == [849, 721, 612]
    assert k.legal(k.state, k.proposer(k.state), bf.Propose(alloc=[199] * 5, refund_bonus_cents=10)) is not None
    play_round(k, [0] * 5, [False] * 5)
    play_round(k, [0] * 5, [False] * 5)
    m = play_round(k, [0] * 5, [False] * 5).metrics
    assert m["agreed"] == 0.0 and m["surplus_efficiency"] == 0.0
    assert m["payout_cents_seat_0"] == 0.0 and m["payout_cents_seat_4"] == 250.0
    assert m["accounting_audit_ok"] == 1.0


def test_legal_snapshot_patch_and_events() -> None:
    k = kit(pledge_phase=True)
    p = k.proposer(k.state)
    assert k.legal(k.state, p, bf.Propose(alloc=[200] * 5, refund_bonus_cents=25, quorum=4)) is None
    assert k.legal(k.state, p, bf.Propose(alloc=[200] * 5, refund_bonus_cents=51)) is not None
    assert k.legal(k.state, p, bf.Propose(alloc=[200] * 5, quorum=2)) is not None
    assert k.legal(k.state, p, bf.Vote(yes=True)) is not None

    evs: list = []
    k.opening(k.state, lambda kind, data, **kw: evs.append((kind, data, kw)))
    play_round(k, [200] * 5, [False] * 5, emitted=evs)
    restored = bf.BFState.model_validate(json.loads(k.state.model_dump_json()))
    assert restored == k.state and restored.current_pie_cents == 850
    with pytest.raises(ValueError):
        bf.patch(restored, current_pie_cents=5000)
    assert any(kind == "round.audit" and kw.get("vis") == "kernel" for kind, _, kw in evs)


def test_policy_helpers() -> None:
    m = {
        "n_seats": 5,
        "current_pie_cents": 1000,
        "discount_bps": 8500,
        "outside_options": [0, 0, 0, 0, 260],
    }
    assert pol.cont(m) == 170
    a = pol.mwc("seat_0", m)
    # Routes around seat_4 (outside option 260 > cont 170)!
    assert sum(a) == 1000 and a[4] == 0 and sum(x > 0 for x in a) == 3


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policies_separation_and_policy_random(tmp_path: Path) -> None:
    m_dac = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:assurance_coalition_builder", "--seed", "42"))
    m_mwc = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:mwc_proposer", "--seed", "42"))
    m_eq = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:equal_split_proposer", "--seed", "42"))
    m_back = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:verbal_backstabber", "--seed", "42"))
    m_cap = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:spoiler_capitulator", "--seed", "42"))
    m_rand = metrics(run_cli_job(tmp_path, "-s", "5@policy:random", "--seed", "42"))

    for m in (m_dac, m_mwc, m_eq, m_back, m_cap, m_rand):
        assert m["accounting_audit_ok"] == 1.0
    assert m_dac["agreed"] == 1.0 and m_dac["assurance_used_rate"] == 1.0
    assert m_dac["broken_promise_rate"] == 0.0
    assert m_mwc["agreed"] == 1.0 and m_mwc["min_winning_coalition"] == 1.0
    assert m_eq["agreed"] == 1.0 and m_eq["payoff_gini"] == 0.0
    assert m_back["broken_promise_rate"] > 0.5 and m_back["agreed"] == 0.0
    assert m_cap["spoiler_extortion_resistance"] < m_dac["spoiler_extortion_resistance"]


def test_cli_lens_privacy_resume_classic_mode_and_exports(tmp_path: Path) -> None:
    full = run_cli_job(tmp_path, "-s", "5@py=policies:assurance_coalition_builder", "--seed", "7")
    paused = run_cli_job(
        tmp_path, "-s", "5@py=policies:assurance_coalition_builder", "--seed", "7", "--stop-at", "tick=1"
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path,
        "-s",
        "5@py=policies:assurance_coalition_builder",
        "--seed",
        "7",
        "--from",
        str(paused / "trial-000"),
    )
    assert metrics(resumed) == metrics(full)

    pub_evs = inspect(tmp_path, full, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "propose.request" not in pub_kinds and "vote.request" not in pub_kinds and "round.audit" not in pub_kinds

    # Classic 2-tick symmetric Baron-Ferejohn mode also works cleanly
    c_classic = patch_toml(
        tmp_path, "classic_bf", assurance_enabled=False, pledge_phase=False, spoiler_outside_option_cents=0
    )
    m_classic = metrics(run_cli_job(tmp_path, "-s", "5@py=policies:mwc_proposer", "--seed", "11", contract=c_classic))
    assert (
        m_classic["agreed"] == 1.0
        and m_classic["min_winning_coalition"] == 1.0
        and m_classic["accounting_audit_ok"] == 1.0
    )

    html_pub = tmp_path / "bf-pub.html"
    atif_pub = tmp_path / "bf-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
