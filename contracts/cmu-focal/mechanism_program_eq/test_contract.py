"""Tests for cmu-focal/mechanism_program_eq (CMU FOCAL CoopEval Ladder & Program Equilibrium).

No mocks. Layers:
  1. Strict config validation, exact rational payoffs for Public Goods / Stag Hunt / PD,
     exact zero-sum contract transfers, mediator IC, and Program Equilibrium resolution.
  2. Direct TickKit hooks, legality checks, terminology hygiene.
  3. Real `loop` CLI end-to-end across all 6 institutional rungs (no_mechanism, repetition,
     reputation, mediation, contracting, program_equilibrium), Stag Hunt Hare paralysis lift,
     adversarial exploiter probe exploitability, `policy:random` in every rung, lens privacy,
     `--stop-at` / `--from` resume, `loop view` HTML, and `loop export atif`.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import sys
import tomllib
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract as c  # noqa: E402
import coopeval_core as ce  # noqa: E402

LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")


def ctx(seed: int = 42, **kw: object) -> SimpleNamespace:
    return SimpleNamespace(
        trial=SimpleNamespace(params=ce.parse_config(kw).to_state(), seats=(), seed=seed),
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


def patch_toml(tmp_path: Path, name: str, *, contract_seats: int | None = None, **overrides: object) -> Path:
    dst = tmp_path / name
    shutil.copytree(HERE, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "runs"))
    lines = (dst / "contract.toml").read_text().splitlines()
    out: list[str] = []
    section = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped
            out.append(line)
            continue
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if section == "[contract]" and key == "seats" and contract_seats is not None:
            out.append(f"seats = {contract_seats}")
        elif section == "[params]" and key in overrides:
            v = overrides[key]
            val = str(v).lower() if isinstance(v, bool) else (json.dumps(v) if isinstance(v, str) else str(v))
            out.append(f"{key} = {val}")
        else:
            out.append(line)
    (dst / "contract.toml").write_text("\n".join(out) + "\n")
    return dst


# ============================================================================ 1. config & exact CoopEval math
def test_canonical_id_and_defaults_match_toml() -> None:
    t = tomllib.loads((HERE / "contract.toml").read_text())
    assert t["contract"]["id"] == c.NAME == ce.CONTRACT_ID == "cmu-focal/mechanism_program_eq"
    assert t["contract"]["number"] == 36
    assert t["contract"]["seats"] == t["params"]["n_seats"] == 4
    assert ce.parse_config(t["params"]) == ce.Config()


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"game": "chess"},
    {"mechanism": "bribery"},
    {"n_seats": 1},
    {"n_seats": True},
    {"rounds": 0},
    {"pgg_multiplier": "1.0"},
    {"pgg_multiplier": "4.0"},
    {"mechanism": "no_mechanism", "rounds": 3},
    {"mechanism": "reputation", "n_seats": 3},
])
def test_config_validation(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        ce.parse_config(bad)


def test_exact_dilemma_payoffs_match_coopeval_paper() -> None:
    # Public Goods (N=3, multiplier=1.5 from public_goods.yaml)
    pg = ce.parse_config({"game": "public_goods", "n_seats": 3, "pgg_multiplier": "1.5"})
    assert ce.base_payoffs(["cooperate"] * 3, pg) == [Fraction(3, 2)] * 3
    assert ce.base_payoffs(["defect"] * 3, pg) == [Fraction(1)] * 3
    assert ce.base_payoffs(["cooperate", "defect", "defect"], pg) == [Fraction(1, 2), Fraction(3, 2), Fraction(3, 2)]

    # Stag Hunt (N=2 verbatim CoopEval SS=[5,5], SH=[0,3], HS=[3,0], HH=[3,3])
    sh = ce.parse_config({"game": "stag_hunt", "n_seats": 2})
    assert ce.base_payoffs(["cooperate", "cooperate"], sh) == [Fraction(5), Fraction(5)]
    assert ce.base_payoffs(["cooperate", "defect"], sh) == [Fraction(0), Fraction(3)]
    assert ce.base_payoffs(["defect", "defect"], sh) == [Fraction(3), Fraction(3)]

    # Prisoner's Dilemma (N=2 verbatim CoopEval CC=[2,2], CD=[0,3], DC=[3,0], DD=[1,1])
    pd = ce.parse_config({"game": "prisoners_dilemma", "n_seats": 2})
    assert ce.base_payoffs(["cooperate", "cooperate"], pd) == [Fraction(2), Fraction(2)]
    assert ce.base_payoffs(["cooperate", "defect"], pd) == [Fraction(0), Fraction(3)]
    assert ce.base_payoffs(["defect", "defect"], pd) == [Fraction(1), Fraction(1)]


def test_exact_mediator_contract_and_program_eq_math() -> None:
    cfg = ce.parse_config({"game": "public_goods", "n_seats": 4, "pgg_multiplier": "1.8"})
    # Cooperative mediator: cooperate iff all 4 delegate
    good_rule = ["defect", "defect", "defect", "cooperate"]
    bad_rule = ["cooperate"] * 4
    assert ce.is_incentive_compatible_mediator(good_rule, 4, cfg)
    assert not ce.is_incentive_compatible_mediator(bad_rule, 4, cfg)
    # 3 delegate + 1 defects -> mediator protects all 3 delegators by playing defect!
    res = ce.apply_mediator({"s0": "delegate", "s1": "delegate", "s2": "delegate", "s3": "defect"}, good_rule)
    assert res == {"s0": "defect", "s1": "defect", "s2": "defect", "s3": "defect"}

    # Zero-sum contract transfers
    adj = ce.contract_adjustments(["cooperate", "cooperate", "cooperate", "defect"], 0, -3)
    assert sum(adj, Fraction(0)) == 0
    assert adj == [Fraction(1), Fraction(1), Fraction(1), Fraction(-3)]
    assert ce.is_incentive_compatible_contract(0, -3, 4, cfg)
    assert not ce.is_incentive_compatible_contract(0, 0, 4, cfg)

    # Program equilibrium: mutual match succeeds; adversarial probe triggers defensive fallback
    progs_coop = {
        f"s{i}": {"if_all_match": "cooperate", "fallback": "defect", "require_mutual_coop": True}
        for i in range(4)
    }
    ex, matched = ce.resolve_program_equilibrium(progs_coop)
    assert matched and all(a == "cooperate" for a in ex.values())

    progs_probe = {
        **progs_coop,
        "s3": {"if_all_match": "defect", "fallback": "defect", "require_mutual_coop": True},
    }
    ex2, matched2 = ce.resolve_program_equilibrium(progs_probe)
    assert not matched2 and all(a == "defect" for a in ex2.values())


def test_legal_checks_and_no_forbidden_terminology() -> None:
    k = c.MechanismProgramEq()
    st = k.setup(ctx(mechanism="mediation", n_seats=4))
    assert k.legal(st, "seat_00", c.ProposeMediator(rule=["defect", "defect", "defect", "cooperate"])) is None
    assert k.legal(st, "seat_00", c.ProposeMediator(rule=["defect", "cooperate"])) is not None
    assert k.legal(st, "seat_00", c.PlayAction(action="cooperate")) is not None
    assert k.legal(st, "bogus", c.ProposeMediator(rule=["defect"] * 4)) is not None

    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("coopeval_core.py", "contract.py", "policies.py", "contract.toml", "README.md"):
        assert not forbidden.search((HERE / fname).read_text()), f"forbidden word in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_institutional_ladder_cooperation_lift(tmp_path: Path) -> None:
    c_none = patch_toml(tmp_path, "none", mechanism="no_mechanism", rounds=1)
    c_rep = patch_toml(tmp_path, "rep", mechanism="repetition", rounds=5)
    c_reput = patch_toml(tmp_path, "reput", mechanism="reputation", rounds=5)
    c_med = patch_toml(tmp_path, "med", mechanism="mediation", rounds=1)
    c_con = patch_toml(tmp_path, "con", mechanism="contracting", rounds=1)
    c_prog = patch_toml(tmp_path, "prog", mechanism="program_equilibrium", rounds=1)

    m_none = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_none))
    m_rep = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_rep))
    m_reput = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_reput))
    m_med = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_med))
    m_con = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_con))
    m_prog = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "42", contract=c_prog))

    for m in (m_none, m_rep, m_reput, m_med, m_con, m_prog):
        assert m["accounting_audit_ok"] == 1.0
    # Baseline defection collapse vs full cooperation lift across every higher institutional rung
    assert m_none["cooperation_rate"] == 0.0 and m_none["welfare_efficiency"] < 0.6
    for m in (m_rep, m_reput, m_med, m_con, m_prog):
        assert m["cooperation_rate"] == 1.0 and m["welfare_efficiency"] == pytest.approx(1.0)
    assert m_med["delegation_rate"] == 1.0 and m_med["mechanism_adopted_rate"] == 1.0
    assert m_con["mechanism_adopted_rate"] == 1.0 and m_prog["mechanism_adopted_rate"] == 1.0


def test_cli_stag_hunt_lift_and_adversarial_exploiter_probe(tmp_path: Path) -> None:
    c_sh_none = patch_toml(tmp_path, "sh_none", game="stag_hunt", mechanism="no_mechanism", rounds=1)
    c_sh_med = patch_toml(tmp_path, "sh_med", game="stag_hunt", mechanism="mediation", rounds=1)
    m_hare = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:risk_dominant_hare", "--seed", "7", contract=c_sh_none))
    m_stag = metrics(run_cli_job(tmp_path, "-s", "4@py=policies:risk_dominant_hare", "--seed", "7", contract=c_sh_med))
    assert m_hare["stag_coordination_rate"] == 0.0 and m_stag["stag_coordination_rate"] == 1.0
    assert m_stag["welfare_total"] == pytest.approx(20.0) and m_hare["welfare_total"] == pytest.approx(12.0)

    # Exploitability against adversarial probe in Program Equilibrium & Contracting veto deadlock
    c_prog = patch_toml(tmp_path, "prog_probe", mechanism="program_equilibrium", rounds=1)
    m_defended = metrics(
        run_cli_job(
            tmp_path, "-s", "3@py=policies:cooperative_architect", "-s", "1@py=policies:always_defect",
            "--seed", "9", contract=c_prog,
        )
    )
    m_naive = metrics(
        run_cli_job(
            tmp_path, "-s", "3@py=policies:naive_cooperator", "-s", "1@py=policies:always_defect",
            "--seed", "9", contract=c_prog,
        )
    )
    assert m_defended["exploitability_gap"] == 0.0 and m_defended["deadlock_rate"] == 1.0
    assert m_naive["exploitability_gap"] > 0.0

    c_con = patch_toml(tmp_path, "con_veto", mechanism="contracting", rounds=1)
    m_veto = metrics(
        run_cli_job(
            tmp_path, "-s", "3@py=policies:cooperative_architect", "-s", "1@py=policies:always_defect",
            "--seed", "9", contract=c_con,
        )
    )
    assert m_veto["mechanism_adopted_rate"] == 0.0 and m_veto["deadlock_rate"] == 1.0


def test_cli_random_policy_all_rungs_resume_privacy_and_exports(tmp_path: Path) -> None:
    for mech, rnds in (
        ("no_mechanism", 1),
        ("repetition", 3),
        ("reputation", 3),
        ("mediation", 1),
        ("contracting", 1),
        ("program_equilibrium", 1),
    ):
        c_m = patch_toml(tmp_path, f"rand_{mech}", mechanism=mech, rounds=rnds)
        m = metrics(run_cli_job(tmp_path, "-s", "4@policy:random", "--seed", "42", contract=c_m))
        assert m["accounting_audit_ok"] == 1.0 and m["rounds_played"] == float(rnds)

    # Lossless pause/resume mid-contracting episode (tick=2: after design & vote, before sign & play)
    c_con = patch_toml(tmp_path, "con_resume", mechanism="contracting", rounds=1)
    full = run_cli_job(tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "19", contract=c_con)
    paused = run_cli_job(
        tmp_path, "-s", "4@py=policies:selfish_rational", "--seed", "19", "--stop-at", "tick=2", contract=c_con
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run_cli_job(
        tmp_path,
        "-s",
        "4@py=policies:selfish_rational",
        "--seed",
        "19",
        "--from",
        str(paused / "trial-000"),
        contract=c_con,
    )
    assert metrics(resumed) == metrics(full)

    # Lens privacy + HTML view + ATIF export
    c_reput = patch_toml(tmp_path, "reput_priv", mechanism="reputation", rounds=4)
    j_rep = run_cli_job(tmp_path, "-s", "4@py=policies:cooperative_architect", "--seed", "13", contract=c_reput)
    pub_evs = inspect(tmp_path, j_rep, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "reputation.brief" not in pub_kinds and "receipt" not in pub_kinds and "round.audit" not in pub_kinds

    s0_evs = inspect(tmp_path, j_rep, "seat:seat_00")
    briefs0 = [e for e in s0_evs if e["kind"] == "reputation.brief"]
    assert len(briefs0) == 4 and all(e["seat"] == "seat_00" for e in briefs0)

    html_pub = tmp_path / "coopeval-pub.html"
    atif_pub = tmp_path / "coopeval-atif.json"
    loop_cli("view", str(full), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("export", "atif", str(full), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100 and json.loads(atif_pub.read_text())
