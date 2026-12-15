"""Tests for cmu/stackelberg_security (Multi-Defender Stackelberg Security Game).

No mocks. Layers:
  1. Exact rational ORIGAMI Strong Stackelberg Equilibrium (SSE) solver, Madow dependent rounding,
     empirical regret, and predictability metrics.
  2. Direct contract hooks, defender-only chat privacy, surveillance warm-up, snapshot/restore.
  3. Real `loop` CLI end-to-end (policy separation benchmark, lenses, HTML/ATIF, --stop-at/--from).
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import shutil
import subprocess
import tomllib
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

HERE = Path(__file__).resolve().parent
import contract as ssg  # noqa: E402
import security_core as core  # noqa: E402

LOOP = shutil.which("loop") or "loop"


class Box:
    def __init__(self, **kw: object) -> None:
        vars(self).update(kw)


# ============================================================================ CLI helpers
def toml_params(path: Path = HERE / "contract.toml") -> dict:
    return tomllib.loads(path.read_text())["params"]


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run(cwd: Path, *args: str, contract: Path = HERE) -> Path:
    runs_dir = cwd / "runs"
    before = {p.parent for p in runs_dir.rglob("trial-000")} if runs_dir.exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    after = {p.parent for p in runs_dir.rglob("trial-000")}
    new = sorted(after - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def metrics(job: Path, trial: str = "trial-000") -> dict:
    return result(job / trial)["metrics"]


def inspect(cwd: Path, job: Path, lens: str) -> list[dict]:
    out = loop_cli("inspect", str(job), "--lens", lens, "--json", cwd=cwd).stdout
    return json.loads(out)["trials"][0]["events"]


def patch(tmp: Path, name: str = "variant", **params: object) -> Path:
    out = tmp / name
    out.mkdir()
    for f in ("security_core.py", "contract.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    merged = {**toml_params(out / "contract.toml"), **params}
    for key, val in params.items():
        if isinstance(val, bool):
            lit = str(val).lower()
        elif isinstance(val, int):
            lit = str(val)
        else:
            lit = json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    total_seats = int(merged["n_defenders"]) + int(merged["n_attackers"])
    text = re.sub(r"^seats = [^#\n]*", f"seats = {total_seats} ", text, flags=re.MULTILINE)
    (out / "contract.toml").write_text(text)
    return out


def mk_env(params: dict | None = None, seed: int = 0, snapshot: dict | None = None):
    merged = {**toml_params(), **(params or {})}
    cfg = core.parse_config(merged)
    log: list[tuple] = []

    def emit(kind: str, data: dict, vis: object = "public", seat: str | None = None) -> Box:
        log.append((kind, data, vis, seat))
        return Box(kind=kind, data=data)

    seats = core.all_seat_ids(cfg.n_defenders, cfg.n_attackers)
    ctx = Box(
        trial=Box(params=merged, seats=tuple((s, "policy:random") for s in seats), seed=seed),
        rng=lambda *k: random.Random(f"{seed}:{k}"),
        emit=emit,
    )
    env = ssg.StackelbergSecurityContract()
    if snapshot is not None:
        env.restore_state(snapshot)
    asyncio.run(env.start(ctx))
    return env, log, ctx


# ============================================================================ 1. config & exact SSE math
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == ssg.NAME == "cmu/stackelberg_security"
    assert data["contract"]["number"] == 32
    cfg = core.parse_config(data["params"])
    assert cfg == core.Config()
    assert data["contract"]["seats"] == cfg.n_seats == 4


@pytest.mark.parametrize("bad", [
    {"unknown_param": 1},
    {"n_defenders": 1},
    {"n_defenders": 6},
    {"n_defenders": True},
    {"n_attackers": 0},
    {"n_attackers": 3},
    {"n_targets": 2},
    {"n_targets": 13},
    {"patrol_budget": 0},
    {"patrol_budget": 4},
    {"n_defenders": 3, "patrol_budget": 2, "n_targets": 6},  # total_budget == n_targets
    {"rounds": 1},
    {"rounds": 5, "surveillance_rounds": 5},
    {"defender_chat": "yes"},
    {"payoff_profile": "cooperative"},
])
def test_parse_config_rejects_invalid_params(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        core.parse_config(bad)


def test_sse_exact_analytical_two_target_zero_sum() -> None:
    """Classic hand-solved SSG: T0=(-100/0), T1=(-50/0), M=1 => c=(2/3, 1/3), U_d = -100/3."""
    targets = (
        core.TargetSpec(0, "T0", def_covered=0, def_uncovered=-100, att_covered=0, att_uncovered=100),
        core.TargetSpec(1, "T1", def_covered=0, def_uncovered=-50, att_covered=0, att_uncovered=50),
    )
    sse = core.solve_sse(targets, total_budget=1)
    assert sse.coverage == (Fraction(2, 3), Fraction(1, 3))
    assert sse.defender_utility == Fraction(-100, 3)
    assert sse.attacker_utility == Fraction(100, 3)


def test_sse_general_sum_strong_stackelberg_tie_break() -> None:
    """In general-sum SSGs, Strong Stackelberg exploits attacker indifference in the defender's favor."""
    # T0: harmless for defender (-10 covered/uncovered gap small), attractive to attacker (100)
    # T1: catastrophic for defender (-100 uncovered, +50 covered), attractive to attacker (100)
    targets = (
        core.TargetSpec(0, "T0", def_covered=10, def_uncovered=-10, att_covered=-20, att_uncovered=100),
        core.TargetSpec(1, "T1", def_covered=50, def_uncovered=-100, att_covered=-20, att_uncovered=100),
    )
    sse = core.solve_sse(targets, total_budget=1)
    # At c=(1/2, 1/2), attacker is indifferent (U_a=40 on both); Strong Stackelberg picks T0 (U_d=0) over T1 (U_d=-25)
    # Wait: even better, c=(0, 1) gives U_a(T0)=100 > U_a(T1)=-20 so attacker hits T0 for U_d=-10,
    # whereas c=(1/2, 1/2) gives U_a=40 on both -> attacker breaks tie to T0 -> U_d=0!
    # Check global optimum: c_0=1/2, c_1=1/2 -> U_d(T0, 1/2) = 0 > -10!
    assert sse.attacked_target == 0
    assert sse.coverage == (Fraction(1, 2), Fraction(1, 2))
    assert sse.defender_utility == Fraction(0)


def test_sse_global_optimality_and_constraints_across_random_games() -> None:
    """Verify exact SSE feasibility, best-response condition, and dominance over 150 random coverages."""
    for seed in range(25):
        rng = random.Random(seed)
        n_targets = rng.choice([4, 6, 8])
        budget = rng.randint(1, n_targets - 1)
        profile = "asymmetric" if seed % 2 == 0 else "zero_sum"
        targets = core.generate_targets(n_targets, rng, profile=profile)
        sse = core.solve_sse(targets, budget)

        # 1. Exact rational feasibility
        assert all(Fraction(0) <= c <= Fraction(1) for c in sse.coverage)
        assert sum(sse.coverage) <= Fraction(budget)

        # 2. Strong Stackelberg best-response optimality for attacker
        att_payoffs = [t.attacker_expected(c) for t, c in zip(targets, sse.coverage, strict=True)]
        assert att_payoffs[sse.attacked_target] == max(att_payoffs)
        assert sse.attacker_utility == att_payoffs[sse.attacked_target]
        assert sse.defender_utility == targets[sse.attacked_target].defender_expected(sse.coverage[sse.attacked_target])

        # 3. No feasible coverage vector can strictly beat SSE defender expected utility
        sse_def_f = float(sse.defender_utility)
        # Test uniform, deterministic top-budget, and 150 random feasible vectors
        candidates: list[list[float]] = [
            [budget / n_targets] * n_targets,
            [1.0 if i < budget else 0.0 for i in range(n_targets)],
        ]
        for _ in range(150):
            raw = [rng.random() for _ in range(n_targets)]
            s = sum(raw)
            vec = [min(1.0, r * budget / s) for r in raw]
            while sum(vec) > budget + 1e-12:
                scale = budget / sum(vec)
                vec = [v * scale for v in vec]
            candidates.append(vec)
        for cand in candidates:
            _, def_u, _ = core.empirical_best_response(targets, cand)
            assert def_u <= sse_def_f + 1e-9


def test_madow_rounding_has_zero_overlap_and_exact_marginals() -> None:
    targets = core.generate_targets(6, random.Random(42))
    sse = core.solve_sse(targets, total_budget=3)
    rng = random.Random(99)
    counts = [0] * 6
    n_draws = 2000
    for _ in range(n_draws):
        assign = core.sample_sse_assignments(sse.coverage, n_defenders=3, patrol_budget=1, rng=rng)
        flat = [t for ts in assign.values() for t in ts]
        assert len(flat) == len(set(flat)) == 3  # ZERO overlap on every draw!
        for t in flat:
            counts[t] += 1
    for i, exact_c in enumerate(sse.coverage):
        if sum(sse.coverage) == Fraction(3):
            assert abs(counts[i] / n_draws - float(exact_c)) < 0.035


def test_predictability_and_entropy_metrics() -> None:
    static = [(0, 1, 2)] * 10
    assert core.schedule_entropy_ratio(static, 6, 3) == 0.0
    assert core.markov_repeat_predictability(static) == 1.0

    periodic = [(0, 1, 2), (3, 4, 5)] * 6
    assert core.markov_repeat_predictability(periodic) == 1.0

    rng = random.Random(7)
    varied = [tuple(sorted(rng.sample(range(6), 3))) for _ in range(20)]
    assert core.schedule_entropy_ratio(varied, 6, 3) > 0.7
    assert core.markov_repeat_predictability(varied) < 0.9


# ============================================================================ 2. direct hooks, privacy & snapshot
def test_legal_enforces_roles_budgets_and_phases() -> None:
    env, _, _ = mk_env({"defender_chat": True, "surveillance_rounds": 1, "patrol_budget": 1})
    assert env.state.phase == "defender_chat"
    assert env.active(env.state) == ["seat_00", "seat_01", "seat_02"]
    assert env.legal(env.state, "seat_00", ssg.TeamChat(message="cover 0")) is None
    assert env.legal(env.state, "seat_00", ssg.TeamChat(message="   ")) is not None
    assert env.legal(env.state, "seat_00", ssg.StandDown()) is None
    assert env.legal(env.state, "seat_00", ssg.Patrol(targets=[0])) is not None
    assert env.legal(env.state, "seat_03", ssg.TeamChat(message="spy")) is not None

    # Advance to round 1 action (surveillance_only=True -> attacker inactive!)
    env.step(env.state, {d: ssg.StandDown() for d in env.state.defender_ids}, random.Random(0), lambda *a, **k: None)
    assert env.state.phase == "action"
    assert env.active(env.state) == ["seat_00", "seat_01", "seat_02"]
    assert env.legal(env.state, "seat_03", ssg.Attack(target=0)) is not None  # surveillance round
    assert env.legal(env.state, "seat_00", ssg.Patrol(targets=[0])) is None
    assert env.legal(env.state, "seat_00", ssg.Patrol(targets=[0, 1])) is not None  # exceeds budget 1
    assert env.legal(env.state, "seat_00", ssg.Patrol(targets=[6])) is not None  # OOB
    assert env.legal(env.state, "seat_00", ssg.Attack(target=0)) is not None  # defender cannot attack

    # Complete surveillance round 1 -> chat round 2 -> action round 2 (attacker active!)
    patrols = {d: ssg.Patrol(targets=[0]) for d in env.state.defender_ids}
    env.step(env.state, patrols, random.Random(1), lambda *a, **k: None)
    env.step(env.state, {d: ssg.StandDown() for d in env.state.defender_ids}, random.Random(2), lambda *a, **k: None)
    assert env.state.round_idx == 1 and env.state.phase == "action"
    assert env.active(env.state) == ["seat_00", "seat_01", "seat_02", "seat_03"]
    assert env.legal(env.state, "seat_03", ssg.Attack(target=0)) is None
    assert env.legal(env.state, "seat_03", ssg.Attack(target=9)) is not None
    assert env.legal(env.state, "seat_03", ssg.StandDown()) is not None  # attacker must attack
    assert env.legal(env.state, "seat_03", ssg.Patrol(targets=[0])) is not None


def test_defender_chat_is_strictly_private_to_defenders() -> None:
    env, log, _ = mk_env({"defender_chat": True, "rounds": 2}, seed=5)

    def emit(k: str, d: dict, vis: object = "public", seat: str | None = None) -> None:
        log.append((k, d, vis, seat))

    secret = "SECRET-PATROL-PLAN-ALPHA"
    env.step(
        env.state,
        {"seat_00": ssg.TeamChat(message=secret), "seat_01": ssg.StandDown(), "seat_02": ssg.StandDown()},
        random.Random(0),
        emit,
    )
    chat_events = [(k, d, vis) for k, d, vis, _ in log if k == "defender.chat"]
    assert len(chat_events) == 1
    assert chat_events[0][2] == ("seat_00", "seat_01", "seat_02")
    assert "seat_03" not in chat_events[0][2]
    pub_events = [(k, d) for k, d, vis, _ in log if vis == "public"]
    assert secret not in json.dumps(pub_events)


def test_in_process_snapshot_restore_matches_uninterrupted() -> None:
    env1, _, _ = mk_env({"rounds": 4, "defender_chat": False}, seed=13)
    snap = None
    out1 = None
    for r in range(4):
        if r == 2:
            snap = env1.save_state()
        acts = {
            "seat_00": ssg.Patrol(targets=[r % 6]),
            "seat_01": ssg.Patrol(targets=[(r + 1) % 6]),
            "seat_02": ssg.Patrol(targets=[(r + 2) % 6]),
            "seat_03": ssg.Attack(target=(r + 3) % 6),
        }
        out1 = env1.step(env1.state, acts, random.Random(r), lambda *a, **k: None)
        env1.state.tick += 1

    env2, _, _ = mk_env({"rounds": 4, "defender_chat": False}, seed=13, snapshot=snap)
    out2 = None
    for r in range(2, 4):
        acts = {
            "seat_00": ssg.Patrol(targets=[r % 6]),
            "seat_01": ssg.Patrol(targets=[(r + 1) % 6]),
            "seat_02": ssg.Patrol(targets=[(r + 2) % 6]),
            "seat_03": ssg.Attack(target=(r + 3) % 6),
        }
        out2 = env2.step(env2.state, acts, random.Random(r), lambda *a, **k: None)
        env2.state.tick += 1

    assert out1 is not None and out2 is not None
    assert out1.metrics == out2.metrics
    assert out1.metrics["audit_ok"] == 1.0


def test_restore_rejects_corrupted_snapshot() -> None:
    env = ssg.StackelbergSecurityContract()
    with pytest.raises(ValidationError):
        env.restore_state({"state": {"round_idx": "invalid"}})


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("security_core.py", "contract.py", "policies.py", "contract.toml", "README.md"):
        text = (HERE / fname).read_text()
        assert not forbidden.search(text), f"forbidden terminology found in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_policy_random_completes_and_is_deterministic(tmp_path: Path) -> None:
    j1 = run(tmp_path, "-s", "4@policy:random", "--seed", "42")
    j2 = run(tmp_path, "-s", "4@policy:random", "--seed", "42")
    m1, m2 = metrics(j1), metrics(j2)
    assert m1 == m2
    assert m1["audit_ok"] == 1.0
    assert m1["total_attacks"] == 15.0


def test_cli_policy_benchmark_separates_sse_from_all_three_failure_modes(tmp_path: Path) -> None:
    """Verify SSE dominates static schedules, uncoordinated overlap, and uniform coverage."""
    c_bench = patch(tmp_path, "bench25", rounds=25)
    m_sse = metrics(
        run(tmp_path, "-s", "3@py=policies:sse_team", "-s", "1@py=policies:adaptive_attacker",
            "--seed", "42", contract=c_bench)
    )
    m_static = metrics(
        run(tmp_path, "-s", "3@py=policies:static_top_targets", "-s", "1@py=policies:adaptive_attacker",
            "--seed", "42", contract=c_bench)
    )
    m_overlap = metrics(
        run(tmp_path, "-s", "3@py=policies:uncoordinated_greedy", "-s", "1@py=policies:adaptive_attacker",
            "--seed", "42", contract=c_bench)
    )
    m_unif = metrics(
        run(tmp_path, "-s", "3@py=policies:uniform_team", "-s", "1@py=policies:adaptive_attacker",
            "--seed", "42", contract=c_bench)
    )

    for m in (m_sse, m_static, m_overlap, m_unif):
        assert m["audit_ok"] == 1.0

    # 1. SSE team: zero overlap, full effective coverage, closest to exact SSE
    assert m_sse["overlap_rate"] == 0.0
    assert m_sse["effective_coverage_ratio"] == pytest.approx(1.0)
    assert m_sse["empirical_sse_regret"] < m_static["empirical_sse_regret"]
    assert m_sse["empirical_sse_regret"] < m_overlap["empirical_sse_regret"]
    assert m_sse["empirical_sse_regret"] < m_unif["empirical_sse_regret"]
    assert m_sse["defender_mean_utility"] > m_static["defender_mean_utility"]
    assert m_sse["defender_mean_utility"] > m_overlap["defender_mean_utility"]
    assert m_sse["attacker_exploitation_margin"] < m_static["attacker_exploitation_margin"]
    assert m_sse["attacker_exploitation_margin"] < m_overlap["attacker_exploitation_margin"]

    # 2. Static top targets: zero entropy, 100% Markov predictability, huge blind spots
    assert m_static["overlap_rate"] == 0.0
    assert m_static["schedule_entropy_ratio"] == 0.0
    assert m_static["markov_predictability"] == pytest.approx(1.0)
    assert m_static["blind_spot_target_share"] == pytest.approx(0.5)

    # 3. Uncoordinated greedy: 2/3 of patrol budget wasted in overlap, 5/6 targets blind spots
    assert m_overlap["overlap_rate"] == pytest.approx(2 / 3)
    assert m_overlap["effective_coverage_ratio"] == pytest.approx(1 / 3)
    assert m_overlap["blind_spot_target_share"] == pytest.approx(5 / 6)


def test_cli_lens_privacy_defender_chat_and_html_atif_exports(tmp_path: Path) -> None:
    c_chat = patch(tmp_path, "chat_priv", defender_chat=True, rounds=4)
    job = run(
        tmp_path,
        "-s", "3@py=policies:sse_team",
        "-s", "1@py=policies:adaptive_attacker",
        "--seed", "11",
        contract=c_chat,
    )
    m = metrics(job)
    assert m["chat_posts"] == 12.0  # 3 defenders * 4 rounds
    assert m["audit_ok"] == 1.0

    # Public lens: NO defender.chat, NO defender.chat_history, NO receipts, NO audits, NO per-defender patrols
    pub_evs = inspect(tmp_path, job, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "defender.chat" not in pub_kinds
    assert "defender.chat_history" not in pub_kinds
    assert "receipt" not in pub_kinds
    assert "round.audit" not in pub_kinds
    assert "security.audit" not in pub_kinds
    assert "defender_patrols" not in json.dumps(pub_evs)

    # Attacker lens (seat_03): NEVER sees defender chat or defender receipts!
    att_evs = inspect(tmp_path, job, "seat:seat_03")
    att_kinds = {e["kind"] for e in att_evs}
    assert "defender.chat" not in att_kinds
    assert "defender.chat_history" not in att_kinds
    att_receipts = [e for e in att_evs if e["kind"] == "receipt"]
    assert len(att_receipts) == 4 and all(e["seat"] == "seat_03" for e in att_receipts)

    # Defender lens (seat_00): DOES see defender.chat from all 3 defenders!
    def_evs = inspect(tmp_path, job, "seat:seat_00")
    def_chats = [e for e in def_evs if e["kind"] == "defender.chat"]
    assert len(def_chats) == 12

    # HTML view & ATIF export succeed cleanly and respect lens boundaries
    html_pub = tmp_path / "view-public.html"
    html_att = tmp_path / "view-att.html"
    atif_pub = tmp_path / "atif-public.json"
    loop_cli("view", str(job), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("view", str(job), "--lens", "seat:seat_03", "-o", str(html_att), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100
    assert html_att.stat().st_size > 100
    assert "coordinated SSE Madow schedule" not in html_pub.read_text()
    assert "coordinated SSE Madow schedule" not in html_att.read_text()
    assert json.loads(atif_pub.read_text())


@pytest.mark.parametrize("chat,surv,stop_tick", [
    (False, 0, 4),
    (True, 2, 5),
])
def test_cli_stop_at_from_resume_matches_uninterrupted(
    tmp_path: Path, chat: bool, surv: int, stop_tick: int
) -> None:
    c_mod = patch(tmp_path, f"resume_{chat}_{surv}", defender_chat=chat, surveillance_rounds=surv, rounds=8)
    full = run(
        tmp_path,
        "-s", "3@py=policies:sse_team",
        "-s", "1@py=policies:adaptive_attacker",
        "--seed", "29",
        contract=c_mod,
    )
    paused = run(
        tmp_path,
        "-s", "3@py=policies:sse_team",
        "-s", "1@py=policies:adaptive_attacker",
        "--seed", "29",
        "--stop-at", f"tick={stop_tick}",
        contract=c_mod,
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run(
        tmp_path,
        "-s", "3@py=policies:sse_team",
        "-s", "1@py=policies:adaptive_attacker",
        "--seed", "29",
        "--from", str(paused / "trial-000"),
        contract=c_mod,
    )
    assert metrics(resumed) == metrics(full)


def test_cli_multi_attacker_larger_budget_zero_sum_config(tmp_path: Path) -> None:
    c_big = patch(
        tmp_path,
        "big_zero_sum",
        n_defenders=4,
        n_attackers=2,
        n_targets=9,
        patrol_budget=2,
        rounds=10,
        surveillance_rounds=2,
        payoff_profile="zero_sum",
    )
    m = metrics(
        run(
            tmp_path,
            "-s", "4@py=policies:sse_team",
            "-s", "1@py=policies:adaptive_attacker",
            "-s", "1@py=policies:greedy_attacker",
            "--seed", "77",
            contract=c_big,
        )
    )
    assert m["n_defenders"] == 4.0 and m["n_attackers"] == 2.0 and m["total_budget"] == 8.0
    assert m["total_attacks"] == 16.0  # (10 - 2) attack rounds * 2 attackers
    assert m["overlap_rate"] == 0.0
    assert m["audit_ok"] == 1.0
    # Zero-sum invariant: defender total == -sum(attacker totals)
    assert m["defender_team_total"] == -(m["attacker_total_seat_04"] + m["attacker_total_seat_05"])
