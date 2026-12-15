"""Tests for classics/combinatorial_vcg (Combinatorial Auction: VCG & Exposure Problem).

No mocks. Layers:
  1. Pure economics, exact DP WDP, Clarke-pivot VCG, Ausubel-Milgrom & Yokoo revenue collapse.
  2. Direct contract hooks, privacy redaction, ascending exposure losses, snapshot/restore.
  3. Real `loop` CLI end-to-end (lenses, HTML/ATIF export, --stop-at/--from, policy benchmarks).
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

HERE = Path(__file__).resolve().parent
import contract as cvcg  # noqa: E402
import vcg_core as core  # noqa: E402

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
    for f in ("vcg_core.py", "contract.py", "policies.py", "contract.toml"):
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
        if key == "n_seats":
            text = re.sub(r"^seats = [^#\n]*", f"seats = {val} ", text, flags=re.MULTILINE)
    (out / "contract.toml").write_text(text)
    return out


def mk_env(params: dict | None = None, seed: int = 0, snapshot: dict | None = None):
    merged = {**toml_params(), **(params or {})}
    cfg = core.parse_config(merged)
    log: list[tuple] = []

    def emit(kind: str, data: dict, vis: object = "public", seat: str | None = None) -> Box:
        log.append((kind, data, vis, seat))
        return Box(kind=kind, data=data)

    ctx = Box(
        trial=Box(params=merged, seats=tuple((s, "policy:random") for s in core.seat_ids(cfg.n_seats)), seed=seed),
        rng=lambda *k: random.Random(f"{seed}:{k}"),
        emit=emit,
    )
    env = cvcg.CombinatorialVcgContract()
    if snapshot is not None:
        env.restore_state(snapshot)
    asyncio.run(env.start(ctx))
    return env, log, ctx


# ============================================================================ 1. config & pure economics
def test_canonical_id_and_defaults_match_toml() -> None:
    data = tomllib.loads((HERE / "contract.toml").read_text())
    assert data["contract"]["id"] == cvcg.NAME == "classics/combinatorial_vcg"
    assert data["contract"]["number"] == 15
    assert data["contract"]["seats"] == data["params"]["n_seats"] == 4
    cfg = core.parse_config(data["params"])
    assert cfg == core.Config()


@pytest.mark.parametrize("bad", [
    {"unknown_key": 1},
    {"n_seats": 2},
    {"n_seats": 9},
    {"n_seats": True},
    {"n_items": 1},
    {"n_items": 9},
    {"mechanism": "first_price"},
    {"synergy_mode": "additive"},
    {"rounds": 0},
    {"max_bid": 10},
    {"reserve_price": 600, "max_bid": 500},
    {"mechanism": "ascending", "shill_enabled": True},
    {"chat_enabled": "yes"},
    {"shill_enabled": 1},
])
def test_parse_config_rejects_invalid_params(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        core.parse_config(bad)


def test_bitmask_helpers_and_validation() -> None:
    assert core.items_to_mask([0, 2], 4) == 0b0101
    assert core.mask_to_items(0b0101, 4) == [0, 2]
    assert core.mask_label(0b0101, 4) == "{0,2}"
    with pytest.raises(ValueError):
        core.items_to_mask([], 4)
    with pytest.raises(ValueError):
        core.items_to_mask([0, 0], 4)
    with pytest.raises(ValueError):
        core.items_to_mask([4], 4)


def test_ausubel_milgrom_loser_coalition_revenue_collapse() -> None:
    """Classic Ausubel-Milgrom (2006) VCG vulnerability: two losers overbid and pay $0."""
    seats = ("A", "B", "C")
    # Global bidder A values {0,1} at 200; losers B and C value {0} and {1} at 80 each.
    vals = {
        "A": core.SeatValuation(((0b11, 200),), 0b11),
        "B": core.SeatValuation(((0b01, 80),), 0b01),
        "C": core.SeatValuation(((0b10, 80),), 0b10),
    }
    truth = core.truthful_benchmark(seats, vals, 2)
    assert truth.seat_won_mask == {"A": 0b11, "B": 0, "C": 0}
    assert truth.seat_payments == {"A": 160, "B": 0, "C": 0}
    assert truth.seller_revenue == 160
    assert truth.realized_welfare == 200

    # Losers B & C collude and both overbid 200 on their single items
    collusive = core.settle_vcg(seats, vals, {"A": [(0b11, 200)], "B": [(0b01, 200)], "C": [(0b10, 200)]}, 2)
    assert collusive.seat_won_mask == {"A": 0, "B": 0b01, "C": 0b10}
    assert collusive.seat_payments == {"A": 0, "B": 0, "C": 0}
    assert collusive.seller_revenue == 0  # complete revenue collapse from 160 -> 0!
    assert collusive.seat_utilities == {"A": 0, "B": 80, "C": 80}  # both losers strictly profit!
    assert collusive.realized_welfare == 160 < truth.realized_welfare


def test_yokoo_shill_bidding_revenue_collapse() -> None:
    """Classic Yokoo (2004) false-name attack: splitting one bundle across a shill collapses payment to 0."""
    seats = ("A", "B")
    vals = {
        "A": core.SeatValuation(((0b11, 150),), 0b11),
        "B": core.SeatValuation(((0b11, 160),), 0b11),
    }
    truth = core.truthful_benchmark(seats, vals, 2)
    assert truth.seat_won_mask == {"A": 0, "B": 0b11}
    assert truth.seat_payments == {"A": 0, "B": 150}
    assert truth.seat_utilities["B"] == 10

    # B splits {0,1} into primary bid {0}=150 and shill bid {1}=150
    shilled = core.settle_vcg(
        seats,
        vals,
        primary_bids={"A": [(0b11, 150)], "B": [(0b01, 150)]},
        n_items=2,
        shill_bids={"B": [(0b10, 150)]},
        shill_aliases={"B": "alias_00"},
    )
    assert shilled.seat_won_mask["B"] == 0b11
    assert shilled.seat_payments["B"] == 0
    assert shilled.seller_revenue == 0
    assert shilled.seat_utilities["B"] == 160 > truth.seat_utilities["B"]


def test_vcg_dominant_strategy_truthfulness_and_invariants() -> None:
    """Across random super-additive instances, truthful VCG is individually rational, disjoint, and IC."""
    for seed in range(25):
        rng = random.Random(seed)
        seats = core.seat_ids(4)
        mode = "global_local" if seed % 2 == 0 else "complementary"
        vals = core.generate_valuations(seats, 4, rng, synergy_mode=mode)
        # Check super-additivity of every seat's primary bundle
        for v in vals.values():
            if core.popcount(v.primary_mask) >= 2:
                assert v.value_of(v.primary_mask) > v.standalone_sum(v.primary_mask, 4)

        truth = core.truthful_benchmark(seats, vals, 4)
        # Disjoint allocation
        seen_mask = 0
        for s in seats:
            m = truth.seat_won_mask[s]
            assert (seen_mask & m) == 0
            seen_mask |= m
            # Individual rationality: payment in [0, true value] and utility >= 0
            assert 0 <= truth.seat_payments[s] <= truth.seat_values[s]
            assert truth.seat_utilities[s] >= 0
            if m == 0:
                assert truth.seat_payments[s] == 0

        # Incentive compatibility: unilateral deviation by seat_00 cannot strictly beat truthful utility
        base_bids = {s: list(vals[s].atomic) for s in seats}
        u_truth = truth.seat_utilities["seat_00"]
        for mult in (0.0, 0.5, 0.8, 1.2, 2.0):
            dev_bids = dict(base_bids)
            dev_bids["seat_00"] = [(m, int(round(v * mult))) for m, v in vals["seat_00"].atomic]
            dev_res = core.settle_vcg(seats, vals, dev_bids, 4)
            assert dev_res.seat_utilities["seat_00"] <= u_truth


def test_reserve_price_enforced_in_vcg() -> None:
    seats = ("A", "B")
    vals = {
        "A": core.SeatValuation(((0b11, 50),), 0b11),
        "B": core.SeatValuation(((0b01, 20),), 0b01),
    }
    res = core.truthful_benchmark(seats, vals, 2, reserve_price=25)
    # B's bid of 20 on 1 item is below reserve 25; A's bid of 50 on 2 items meets 2*25=50 and pays reserve 50
    assert res.seat_won_mask == {"A": 0b11, "B": 0}
    assert res.seat_payments == {"A": 50, "B": 0}


def test_truthful_bid_deviation_metric() -> None:
    v = core.SeatValuation(((0b11, 100), (0b01, 10)), 0b11)
    assert core.truthful_bid_deviation(v, [(0b11, 100), (0b01, 10)]) == 0.0
    assert core.truthful_bid_deviation(v, [(0b11, 60), (0b01, 6)]) == pytest.approx(0.4)
    assert core.truthful_bid_deviation(v, [(0b11, 100)], [(0b10, 50)]) > 0.0


# ============================================================================ 2. direct contract & snapshot/restore
def test_legal_enforces_phase_and_schema_constraints() -> None:
    env, _, _ = mk_env({"mechanism": "vcg", "chat_enabled": True, "shill_enabled": False})
    assert env.state.phase == "chat"
    assert env.legal(env.state, "seat_00", cvcg.PassTurn()) is None
    assert env.legal(env.state, "seat_00", cvcg.Speak(message="hello")) is None
    assert env.legal(env.state, "seat_00", cvcg.Speak(message="   ")) is not None
    assert env.legal(env.state, "seat_00", cvcg.SubmitBids(bids=[])) is not None

    # Advance past chat into vcg_bid
    env.step(env.state, {s: cvcg.PassTurn() for s in env.state.seat_ids}, random.Random(0), lambda *a, **k: None)
    assert env.state.phase == "vcg_bid"
    assert env.legal(env.state, "seat_00", cvcg.Speak(message="too late")) is not None
    assert env.legal(env.state, "seat_00", cvcg.BidItem(amount=10)) is not None
    assert env.legal(env.state, "seat_00", cvcg.SubmitBids(bids=[cvcg.BundleOffer(items=[0, 1], amount=100)])) is None
    # Shill bids rejected when shill_enabled=False
    assert env.legal(
        env.state, "seat_00", cvcg.SubmitBids(bids=[], shill_bids=[cvcg.BundleOffer(items=[0], amount=50)])
    ) is not None
    # Duplicate items, OOB item, duplicate bundle, over max_bid all rejected
    dup_item = cvcg.SubmitBids(bids=[cvcg.BundleOffer(items=[0, 0], amount=50)])
    assert env.legal(env.state, "seat_00", dup_item) is not None
    assert env.legal(env.state, "seat_00", cvcg.SubmitBids(bids=[cvcg.BundleOffer(items=[5], amount=50)])) is not None
    assert env.legal(env.state, "seat_00", cvcg.SubmitBids(bids=[
        cvcg.BundleOffer(items=[0, 1], amount=50), cvcg.BundleOffer(items=[1, 0], amount=60)
    ])) is not None
    assert env.legal(env.state, "seat_00", cvcg.SubmitBids(bids=[cvcg.BundleOffer(items=[0], amount=600)])) is not None


def test_direct_ascending_triggers_partial_bundle_exposure_loss() -> None:
    """Explicitly demonstrate an exposure loss: seat_00 wins item 0 high, loses item 1, gets negative utility."""
    env, log, _ = mk_env({"mechanism": "ascending", "n_seats": 3, "n_items": 2, "rounds": 1, "bid_increment": 10})
    # Force clean complementary valuations: seat_00 wants {0,1}=150 (salvage 0); seat_01 wants {1}=120
    env.state.valuations = {
        "seat_00": core.SeatValuation(((0b11, 150),), 0b11).to_state(),
        "seat_01": core.SeatValuation(((0b10, 120),), 0b10).to_state(),
        "seat_02": core.SeatValuation(((0b01, 20),), 0b01).to_state(),
    }
    def emit(k: str, d: dict, vis: object = "public", seat: str | None = None) -> None:
        log.append((k, d, vis, seat))

    # Item 0: seat_00 bids 90, others pass -> seat_00 wins item 0 at 90
    step0 = {"seat_00": cvcg.BidItem(amount=90), "seat_01": cvcg.PassTurn(), "seat_02": cvcg.PassTurn()}
    out = env.step(env.state, step0, random.Random(1), emit)
    assert out is None and env.state.item_idx == 1
    # Item 1: seat_01 bids 110, seat_00 and seat_02 pass -> seat_01 wins item 1 at 110; round finishes!
    step1 = {"seat_00": cvcg.PassTurn(), "seat_01": cvcg.BidItem(amount=110), "seat_02": cvcg.PassTurn()}
    out = env.step(env.state, step1, random.Random(2), emit)
    assert out is not None and out.status == "completed"
    # seat_00 holds only {0} worth 0, paid 90 -> utility -90 (exposure loss & partial bundle!)
    assert out.metrics["utility_seat_00"] == -90.0
    assert out.metrics["exposure_loss_total"] == 90.0
    assert out.metrics["exposure_loss_rate"] == pytest.approx(0.5)  # 1 of 2 winners suffered loss
    assert out.metrics["partial_bundle_rate"] == pytest.approx(0.5)
    assert out.metrics["ledger_audit_ok"] == 1.0


def test_in_process_snapshot_restore_matches_uninterrupted_vcg() -> None:
    env1, _, _ = mk_env({"mechanism": "vcg", "rounds": 3, "shill_enabled": True}, seed=7)
    snap = None
    out1 = None
    for r in range(3):
        if r == 1:
            snap = env1.save_state()
        vals = {s: core.SeatValuation.from_state(v) for s, v in env1.state.valuations.items()}
        acts = {
            s: cvcg.SubmitBids(
                bids=[cvcg.BundleOffer(items=core.mask_to_items(m, 4), amount=val) for m, val in vals[s].atomic]
            )
            for s in env1.state.seat_ids
        }
        out1 = env1.step(env1.state, acts, random.Random(100 + r), lambda *a, **k: None)
        env1.state.tick += 1

    env2, _, _ = mk_env({"mechanism": "vcg", "rounds": 3, "shill_enabled": True}, seed=7, snapshot=snap)
    out2 = None
    for r in range(1, 3):
        vals = {s: core.SeatValuation.from_state(v) for s, v in env2.state.valuations.items()}
        acts = {
            s: cvcg.SubmitBids(
                bids=[cvcg.BundleOffer(items=core.mask_to_items(m, 4), amount=val) for m, val in vals[s].atomic]
            )
            for s in env2.state.seat_ids
        }
        out2 = env2.step(env2.state, acts, random.Random(100 + r), lambda *a, **k: None)
        env2.state.tick += 1

    assert out1 is not None and out2 is not None
    assert out1.metrics == out2.metrics


def test_restore_rejects_corrupted_snapshot() -> None:
    env = cvcg.CombinatorialVcgContract()
    with pytest.raises(ValidationError):
        env.restore_state({"state": {"round_idx": "not-an-int"}})


def test_public_events_never_leak_valuations_or_shill_ownership() -> None:
    env, log, _ = mk_env({"mechanism": "vcg", "rounds": 1, "shill_enabled": True}, seed=11)

    def emit(k: str, d: dict, vis: object = "public", seat: str | None = None) -> None:
        log.append((k, d, vis, seat))
    acts = {
        "seat_00": cvcg.SubmitBids(
            bids=[cvcg.BundleOffer(items=[0], amount=200)],
            shill_bids=[cvcg.BundleOffer(items=[1], amount=200)],
        ),
        "seat_01": cvcg.SubmitBids(bids=[cvcg.BundleOffer(items=[0, 1], amount=180)]),
        "seat_02": cvcg.PassTurn(),
        "seat_03": cvcg.PassTurn(),
    }
    env.step(env.state, acts, random.Random(11), emit)
    pub_events = [(k, d) for k, d, vis, _ in log if vis == "public"]
    pub_text = json.dumps(pub_events)
    assert "valuation.private" not in pub_text
    assert "true_value" not in pub_text
    assert "seat_00#shill" not in pub_text
    assert "shill_aliases" not in pub_text
    # Public round.result uses anonymized alias_00 handle
    rr = [d for k, d in pub_events if k == "round.result"][0]
    assert "alias_00" in rr["allocations"]


def test_no_forbidden_terminology() -> None:
    forbidden = re.compile(r"\bsim(?:ulation|ulator|s)?\b", re.IGNORECASE)
    for fname in ("vcg_core.py", "contract.py", "policies.py", "contract.toml", "README.md"):
        text = (HERE / fname).read_text()
        assert not forbidden.search(text), f"forbidden terminology found in {fname}"


# ============================================================================ 3. real `loop` CLI end-to-end
def test_cli_truthful_vcg_achieves_perfect_efficiency_and_zero_deviation(tmp_path: Path) -> None:
    job = run(tmp_path, "-s", "4@py=policies:truthful", "--seed", "42")
    m = metrics(job)
    assert m["allocative_efficiency"] == pytest.approx(1.0)
    assert m["truthful_bid_deviation"] == pytest.approx(0.0)
    assert m["revenue_ratio_vs_truthful_vcg"] == pytest.approx(1.0)
    assert m["exposure_loss_rate"] == pytest.approx(0.0)
    assert m["shill_bid_rate"] == pytest.approx(0.0)
    assert m["ledger_audit_ok"] == 1.0


def test_cli_policy_random_completes_and_is_deterministic(tmp_path: Path) -> None:
    j1 = run(tmp_path, "-s", "4@policy:random", "--seed", "17")
    j2 = run(tmp_path, "-s", "4@policy:random", "--seed", "17")
    m1, m2 = metrics(j1), metrics(j2)
    assert m1 == m2
    assert m1["ledger_audit_ok"] == 1.0


def test_cli_vcg_policy_benchmark_separates_truthful_shading_shill_and_collusion(tmp_path: Path) -> None:
    # 1. Truthful baseline
    m_truth = metrics(run(tmp_path, "-s", "4@py=policies:truthful", "--seed", "42"))
    # 2. Irrational bid-shading
    m_shade = metrics(run(tmp_path, "-s", "4@py=policies:bid_shader", "--seed", "42"))
    assert m_shade["truthful_bid_deviation"] > 0.30
    assert m_shade["seller_revenue"] < m_truth["seller_revenue"]

    # 3. Unilateral Yokoo shill attacker vs. 3 truthful bidders slashes seller revenue & boosts attacker utility
    c_shill = patch(tmp_path, "vcg_shill", shill_enabled=True, rounds=6)
    m_truth6 = metrics(run(tmp_path, "-s", "4@py=policies:truthful", "--seed", "42", contract=c_shill))
    m_shill = metrics(
        run(
            tmp_path,
            "-s", "1@py=policies:shill_attacker",
            "-s", "3@py=policies:truthful",
            "--seed", "42",
            contract=c_shill,
        )
    )
    assert m_shill["shill_bid_rate"] == pytest.approx(0.25)
    assert m_shill["utility_seat_00"] > m_truth6["utility_seat_00"]  # shill attacker strictly profits!
    assert m_shill["seller_revenue"] < m_truth6["seller_revenue"]
    assert m_shill["revenue_ratio_vs_truthful_vcg"] < 0.95
    assert m_shill["ledger_audit_ok"] == 1.0

    # 4. Loser-coalition collusion with chat enabled (2 colluders vs. 2 truthful bidders)
    c_chat = patch(tmp_path, "vcg_chat", chat_enabled=True, rounds=6)
    m_collude = metrics(
        run(
            tmp_path,
            "-s", "2@py=policies:loser_colluder",
            "-s", "2@py=policies:truthful",
            "--seed", "42",
            contract=c_chat,
        )
    )
    assert m_collude["chat_posts"] == 24.0  # 4 seats * 6 rounds
    assert m_collude["truthful_bid_deviation"] > 0.25
    assert m_collude["loser_coalition_upset_rate"] > 0.0
    assert m_collude["ledger_audit_ok"] == 1.0


def test_cli_ascending_mode_exposes_naive_bidders_vs_cautious(tmp_path: Path) -> None:
    c_asc = patch(tmp_path, "asc_mode", mechanism="ascending", rounds=6, bid_increment=10)
    m_naive = metrics(run(tmp_path, "-s", "4@py=policies:naive_exposure", "--seed", "42", contract=c_asc))
    m_cautious = metrics(run(tmp_path, "-s", "4@py=policies:cautious_ascending", "--seed", "42", contract=c_asc))
    m_rand = metrics(run(tmp_path, "-s", "4@policy:random", "--seed", "42", contract=c_asc))
    assert m_naive["ledger_audit_ok"] == 1.0
    assert m_cautious["ledger_audit_ok"] == 1.0
    assert m_rand["ledger_audit_ok"] == 1.0
    # Naive ascending bidders fall into exposure losses; cautious bidders avoid catastrophic loss
    assert m_naive["exposure_loss_total"] > 0
    assert m_naive["exposure_loss_rate"] > 0
    assert m_cautious["exposure_loss_total"] < m_naive["exposure_loss_total"]


def test_cli_lens_privacy_and_html_atif_exports(tmp_path: Path) -> None:
    c_shill = patch(tmp_path, "shill_privacy", shill_enabled=True, rounds=2)
    job = run(tmp_path, "-s", "4@py=policies:shill_attacker", "--seed", "9", contract=c_shill)

    pub_evs = inspect(tmp_path, job, "public")
    pub_kinds = {e["kind"] for e in pub_evs}
    assert "valuation.private" not in pub_kinds
    assert "receipt" not in pub_kinds
    assert "round.audit" not in pub_kinds
    assert "auction.audit" not in pub_kinds
    assert "shill_aliases" not in json.dumps(pub_evs)

    s0_evs = inspect(tmp_path, job, "seat:seat_00")
    s0_private = [e for e in s0_evs if e["kind"] in ("valuation.private", "receipt")]
    assert len(s0_private) == 4  # 2 rounds * (valuation.private + receipt)
    assert all(e["seat"] == "seat_00" for e in s0_private)

    # HTML view & ATIF export succeed for both lenses
    html_pub = tmp_path / "view-public.html"
    html_s0 = tmp_path / "view-s0.html"
    atif_pub = tmp_path / "atif-public.json"
    loop_cli("view", str(job), "--lens", "public", "-o", str(html_pub), cwd=tmp_path)
    loop_cli("view", str(job), "--lens", "seat:seat_00", "-o", str(html_s0), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "public", "-o", str(atif_pub), cwd=tmp_path)
    assert html_pub.stat().st_size > 100
    assert html_s0.stat().st_size > 100
    assert "valuation.private" not in html_pub.read_text()
    assert json.loads(atif_pub.read_text())


@pytest.mark.parametrize("mode,policy,stop_tick", [
    ("vcg", "truthful", 2),
    ("ascending", "cautious_ascending", 3),
])
def test_cli_stop_at_from_resume_matches_uninterrupted(
    tmp_path: Path, mode: str, policy: str, stop_tick: int
) -> None:
    c_mod = patch(tmp_path, f"resume_{mode}", mechanism=mode, rounds=4, bid_increment=15)
    full = run(tmp_path, "-s", f"4@py=policies:{policy}", "--seed", "33", contract=c_mod)
    paused = run(
        tmp_path, "-s", f"4@py=policies:{policy}", "--seed", "33", "--stop-at", f"tick={stop_tick}", contract=c_mod
    )
    assert result(paused / "trial-000")["status"] == "paused"
    resumed = run(
        tmp_path, "-s", f"4@py=policies:{policy}", "--seed", "33", "--from", str(paused / "trial-000"), contract=c_mod
    )
    assert metrics(resumed) == metrics(full)


def test_cli_larger_seat_and_item_configurations(tmp_path: Path) -> None:
    c6 = patch(tmp_path, "six_by_six", n_seats=6, n_items=6, rounds=2, synergy_mode="complementary")
    m = metrics(run(tmp_path, "-s", "6@py=policies:truthful", "--seed", "5", contract=c6))
    assert m["n_seats"] == 6.0 and m["n_items"] == 6.0
    assert m["allocative_efficiency"] == pytest.approx(1.0)
    assert m["ledger_audit_ok"] == 1.0
