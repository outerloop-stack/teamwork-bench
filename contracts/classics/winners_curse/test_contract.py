"""Tests for classics/winners_curse (common-value sealed-bid auction; Capen-Clapp-Campbell / Kagel-Levin).

Run:  "<loop repo>/.venv/bin/python" -m pytest      (needs the `loop` CLI on PATH)

No mocks. Layers: (1) pure economics in `auction_core.py` incl. exact BNE benchmarks; (2) contract
hooks driven directly; (3) the real `loop` CLI end to end (lenses via `core.redact`, HTML/ATIF export,
--stop-at/--from snapshots, patched snapshots, --swap, policy benchmarks).
"""
from __future__ import annotations

import json
import random
import re
import shutil
import statistics
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from loop.core import Event, redact

import auction_core as ac
from auction_core import Config, parse_config, seat_ids

HERE = Path(__file__).resolve().parent
LOOP = shutil.which("loop") or "loop"
S6 = seat_ids(6)
NAIVE, BNE, CONS = ("6@py=policies:naive_signal_bidder", "6@py=policies:bne_shader",
                    "6@py=policies:conservative_bidder")


# ============================================================================ helpers
def toml_params(path: Path = HERE / "contract.toml") -> dict:
    return tomllib.loads(path.read_text())["params"]


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run(cwd: Path, *args: str, contract: Path = HERE) -> Path:
    """`loop run` into cwd/runs and return the new job dir."""
    before = set((cwd / "runs").glob("*")) if (cwd / "runs").exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    new = sorted(set((cwd / "runs").glob("*")) - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def metrics(job: Path, trial: str = "trial-000") -> dict:
    return result(job / trial)["metrics"]


def events(trial: Path) -> list[dict]:
    return [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines() if line]


def kinds(evs: list[dict], kind: str) -> list[dict]:
    return [e for e in evs if e["kind"] == kind]


def lens_events(trial: Path, lens: str) -> list[dict]:
    """Project the raw log through the real `core.redact` gate (the same one view/export use)."""
    raw = [Event.from_dict(e) for e in events(trial)]
    return [e.to_dict() for e in redact(raw, lens)]


def inspect(cwd: Path, job: Path, lens: str) -> list[dict]:
    out = loop_cli("inspect", str(job), "--lens", lens, "--json", cwd=cwd).stdout
    return json.loads(out)["trials"][0]["events"]


def variant(tmp: Path, name: str = "variant", **params) -> Path:
    """Copy the contract into tmp with `[params]` overrides (there is no CLI override)."""
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "auction_core.py", "policies.py", "contract.toml"):
        shutil.copy(HERE / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        lit = str(val) if isinstance(val, int) else json.dumps(str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    if "n_seats" in params:
        text = re.sub(r"^seats = \d+", f"seats = {params['n_seats']}", text, flags=re.MULTILINE)
    (out / "contract.toml").write_text(text)
    return out


def fake_ctx(params: dict, seed: int = 0, agents: str = "policy:random"):
    cfg = parse_config(params)
    seats = tuple((s, agents) for s in seat_ids(cfg.n_seats))
    trial = SimpleNamespace(params=params, seats=seats, seed=seed)
    return SimpleNamespace(trial=trial, rng=lambda *k: random.Random(f"{seed}:{k}"))


def make_env(params: dict | None = None, seed: int = 0):
    import contract
    env = contract.WinnersCurse()
    state = env.setup(fake_ctx(params or {}, seed))
    return contract, env, state


def bids_of(contract, amounts: dict[str, int]) -> dict:
    return {s: contract.Bid(amount_cents=a) for s, a in amounts.items()}


# ============================================================================ 1. economics
def test_canonical_id_and_defaults_match_toml():
    toml = tomllib.loads((HERE / "contract.toml").read_text())
    assert toml["contract"]["id"] == "classics/winners_curse" and toml["contract"]["seats"] == 6
    import contract
    assert contract.WinnersCurse.name == "classics/winners_curse"
    assert parse_config(toml["params"]) == Config(), "contract.toml [params] must equal the defaults"
    cfg = Config()
    assert (cfg.n_seats, cfg.rounds, cfg.v_min, cfg.v_max, cfg.delta) == (6, 10, 1000, 5000, 600)
    assert cfg.auction_format == "first_price" and cfg.interior == (1600, 4400)


def test_state_defaults_are_not_shared():
    import contract
    a, b = contract.AuctionState(), contract.AuctionState()
    a.history.append({"x": 1})
    a.bankrupt.append("seat_00")
    a.signals["s"] = 1
    assert b.history == [] and b.signals == {} and b.audit == [] and b.bankrupt == [] and b.cfg == {}


@pytest.mark.parametrize("bad", [
    {"n_seats": 1}, {"n_seats": True}, {"n_seats": 6.0}, {"rounds": 0}, {"delta": 0}, {"delta": 600.5},
    {"v_min": -1}, {"v_min": 5000}, {"v_max": 1500}, {"v_max": 1000}, {"start_wallet": 0},
    {"auction_format": "dutch"}, {"auction_format": 1}, {"max_bid": 5000}, {"typo_param": 1},
    {"v_min": 1000, "v_max": 2000, "delta": 600},  # range < 2*delta: no interior exists
])
def test_parse_config_rejects_bad_params(bad):
    with pytest.raises((ValueError, TypeError)):
        parse_config(bad)


def test_config_round_trips_and_accepts_both_formats_and_any_seat_count():
    cfg = parse_config({"n_seats": 9, "auction_format": "second_price", "delta": 250})
    assert parse_config(json.loads(json.dumps(cfg.to_state()))) == cfg
    assert seat_ids(2) == ("seat_00", "seat_01") and len(seat_ids(120)) == 120
    assert seat_ids(120)[-1] == "seat_119" and sorted(seat_ids(120)) == list(seat_ids(120))


def test_nature_draw_is_exact_integer_cents_bounded_and_deterministic():
    cfg, seats = Config(), seat_ids(6)
    draws = [ac.draw_round(1234, k, seats, cfg) for k in range(300)]
    assert draws == [ac.draw_round(1234, k, seats, cfg) for k in range(300)]
    assert draws[0] != ac.draw_round(1235, 0, seats, cfg)
    for d in draws:
        assert type(d.value) is int and cfg.v_min <= d.value <= cfg.v_max
        assert set(d.signals) == set(seats) and sorted(d.tie_order) == sorted(seats)
        assert all(type(s) is int and abs(s - d.value) <= cfg.delta for s in d.signals.values())
    assert len({d.value for d in draws}) > 250 and len({tuple(d.tie_order) for d in draws}) > 50


def test_nature_moments_match_the_model():
    cfg, seats = Config(), seat_ids(6)
    draws = [ac.draw_round(7, k, seats, cfg) for k in range(4000)]
    assert statistics.mean(d.value for d in draws) == pytest.approx(3000, abs=60)
    eps = [s - d.value for d in draws for s in d.signals.values()]
    assert statistics.mean(eps) == pytest.approx(0, abs=8)
    assert statistics.pstdev(eps) == pytest.approx(600 / 3**0.5, rel=0.03)
    # E[max eps] = delta*(n-1)/(n+1): the size of the naive bidder's average overpayment
    top = statistics.mean(max(s - d.value for s in d.signals.values()) for d in draws)
    assert top == pytest.approx(600 * 5 / 7, abs=15)


def test_settle_first_second_price_and_ties():
    order = ["c", "a", "b"]
    r = ac.settle({"a": 5, "b": 9, "c": 7}, order, ac.FIRST_PRICE)
    assert (r.winner, r.price, r.top_bidders) == ("b", 9, ["b"])
    r = ac.settle({"a": 5, "b": 9, "c": 7}, order, ac.SECOND_PRICE)
    assert (r.winner, r.price) == ("b", 7)
    r = ac.settle({"a": 9, "b": 9, "c": 7}, order, ac.SECOND_PRICE)  # tie: first in tie_order, pays the tie
    assert (r.winner, r.price, r.top_bidders) == ("a", 9, ["a", "b"])
    r = ac.settle({"a": 9, "b": 9, "c": 9}, order, ac.FIRST_PRICE)
    assert (r.winner, r.top_bidders) == ("c", ["c", "a", "b"])
    assert ac.settle({"a": 4}, order, ac.SECOND_PRICE).price == 0
    assert ac.settle({}, order, ac.FIRST_PRICE).winner is None


def test_bne_first_price_matches_kagel_levin_closed_form():
    cfg = Config()
    d, n, lo = cfg.delta, 6, cfg.v_min + cfg.delta
    # boundary: h = 2*delta/(n+1)  =>  b = s - delta*(n-1)/(n+1) = E[V | s is the top signal]
    assert ac.bne_bid_exact(lo, n, cfg) == pytest.approx(lo - d * (n - 1) / (n + 1))
    # deep interior: bid -> s - delta, shading tends to the full noise bound
    assert ac.bne_bid_exact(3000, n, cfg) == pytest.approx(3000 - d, abs=0.5)
    for s in range(1600, 4401, 100):
        hand = s - d + 2 * d / (n + 1) * 2.718281828459045 ** (-n / (2 * d) * (s - lo))
        assert ac.bne_bid_exact(s, n, cfg) == pytest.approx(hand)
        assert d * (n - 1) / (n + 1) - 1e-9 <= s - ac.bne_bid_exact(s, n, cfg) <= d + 1e-9
    xs = [ac.bne_bid_exact(s, n, cfg) for s in range(1600, 4401, 10)]
    assert all(b > a for a, b in zip(xs, xs[1:], strict=False)), "BNE bid is strictly increasing"


def test_bne_second_price_is_conditional_expectation_at_a_tie():
    cfg = Config(auction_format=ac.SECOND_PRICE)
    for n in (2, 3, 6, 11):
        assert ac.bne_bid_exact(3000, n, cfg) == pytest.approx(3000 - 600 * (n - 2) / n)
    assert ac.bne_bid_exact(3000, 2, cfg) == 3000  # two bidders: bid your signal
    # explicit E[V | s, s, others below s] with density ~ (s+delta-V)^(n-2)
    n, s, d, steps = 6, 3000, 600, 20000
    num = den = 0.0
    for i in range(steps):
        v = s - d + (i + 0.5) * 2 * d / steps
        w = (s + d - v) ** (n - 2)
        num, den = num + v * w, den + w
    assert num / den == pytest.approx(ac.bne_bid_exact(s, n, cfg), abs=0.5)


def _clip(z: float) -> float:
    return min(1.0, max(0.0, z))


def _expected_profit(x: int, y: float, n: int, cfg: Config, steps: int = 300) -> float:
    """Exact-quadrature expected profit of a seat with signal x that bids b*(y) while n-1 rivals play b*.

    Posterior of V given an interior signal x is uniform on [x-delta, x+delta]; rival signals are
    V + uniform noise, so a bid is monotone in the signal and the seat wins iff max rival signal < y.
    """
    d, total = cfg.delta, 0.0
    for i in range(steps):
        v = x - d + (i + 0.5) * 2 * d / steps
        if cfg.auction_format == ac.FIRST_PRICE:
            total += (v - ac.bne_bid_exact(y, n, cfg)) * _clip((y - v + d) / (2 * d)) ** (n - 1)
        else:
            lo, parts = v - d, 120
            if y <= lo:
                continue
            for j in range(parts):
                m0, m1 = lo + (y - lo) * j / parts, lo + (y - lo) * (j + 1) / parts
                mass = _clip((m1 - v + d) / (2 * d)) ** (n - 1) - _clip((m0 - v + d) / (2 * d)) ** (n - 1)
                total += (v - ac.bne_bid_exact((m0 + m1) / 2, n, cfg)) * mass
    return total / steps


@pytest.mark.parametrize("fmt", [ac.FIRST_PRICE, ac.SECOND_PRICE])
@pytest.mark.parametrize("n,x", [(6, 1800), (6, 3000), (6, 4200), (3, 2500)])
def test_bne_is_a_best_response_to_itself(fmt, n, x):
    """No profitable deviation: bidding b*(y) for any y != x earns no more than b*(x) (grid check)."""
    cfg = Config(auction_format=fmt)
    ys = range(x - 150, x + 151, 10)
    at_x = _expected_profit(x, x, n, cfg)
    assert at_x > 0
    # weakly optimal (second price is flat just above x; quadrature error stays below 1e-3 cents)
    assert all(_expected_profit(x, y, n, cfg) <= at_x + 1e-3 for y in ys)
    assert all(_expected_profit(x, y, n, cfg) < at_x - 0.01 for y in ys if y <= x - 30)
    if fmt == ac.FIRST_PRICE:  # strict interior optimum
        assert all(_expected_profit(x, y, n, cfg) < at_x - 0.01 for y in ys if abs(y - x) >= 30)


def test_bne_benchmark_integer_api_and_interior_boundaries():
    cfg = Config()
    assert ac.bne_bid(1599, 6, cfg) is None and ac.bne_bid(4401, 6, cfg) is None
    assert ac.bne_bid(3000, 1, cfg) is None
    assert type(ac.bne_bid(3000, 6, cfg)) is int and ac.bne_bid(3000, 6, cfg) == 2400
    assert ac.bne_bid(1600, 6, cfg) == round(1600 - 600 * 5 / 7)
    assert ac.bne_bid(4400, 6, Config(auction_format=ac.SECOND_PRICE)) == 4000
    assert ac.bne_bid(3000, 6, cfg, ac.SECOND_PRICE) == 2600  # explicit override wins
    # outside the interior the policy fallback is the boundary-free asymptote and stays a legal bid
    assert ac.bne_bid_anywhere(1000, 6, cfg) == round(1000 - 600 * 5 / 7)
    assert ac.bne_bid_anywhere(1000, 6, Config(auction_format=ac.SECOND_PRICE)) == 600
    assert ac.bne_bid_anywhere(100, 6, cfg) >= 0


def test_conservative_bid_is_the_value_lower_bound():
    cfg, seats = Config(), seat_ids(6)
    for k in range(200):
        d = ac.draw_round(3, k, seats, cfg)
        assert all(ac.conservative_bid(s, cfg) <= d.value for s in d.signals.values())
    assert ac.conservative_bid(300, cfg) == 0


def test_metric_helpers():
    assert ac.provider_of("anthropic/claude-x") == "anthropic"
    assert ac.provider_of("py:policies:naive_signal_bidder") == "py" and ac.provider_of("human") == "human"


# ============================================================================ 2. hooks direct
def test_opening_is_side_effect_free_and_private():
    contract, env, state = make_env()
    before = dict(env.ledger.balances)
    logs: list[list] = [[], []]
    for log in logs:
        env.opening(state, lambda kind, data, log=log, **kw: log.append((kind, data, kw.get("vis", "public"))))
    assert logs[0] == logs[1], "opening must be replayable on --from"
    assert dict(env.ledger.balances) == before
    for kind, data, vis in logs[0]:
        if kind == "signal":
            assert isinstance(vis, tuple) and len(vis) == 1
            assert data["signal"] == state.signals[vis[0]]
        elif kind == "nature.draw":
            assert vis == "kernel"
        else:
            assert vis == "public"
            assert "value" not in data and "signals" not in data and "bids" not in data and "tie_order" not in data


def test_legal_rejects_bad_seat_oversize_bid_and_bankrupt():
    contract, env, state = make_env()
    ok = contract.Bid(amount_cents=100)
    assert env.legal(state, "seat_00", ok) is None
    assert "unknown" in env.legal(state, "seat_99", ok)
    assert "at most" in env.legal(state, "seat_00", contract.Bid(amount_cents=10001))
    assert env.legal(state, "seat_00", contract.Bid(amount_cents=10000)) is None
    state.bankrupt.append("seat_00")
    assert "bankrupt" in env.legal(state, "seat_00", ok)
    assert env.active(state) == list(S6[1:])
    with pytest.raises(ValueError):
        contract.Bid(amount_cents=-1)
    with pytest.raises(ValueError):
        contract.Bid(amount_cents=10, extra=1)


@pytest.mark.parametrize("fmt", [ac.FIRST_PRICE, ac.SECOND_PRICE])
def test_step_settles_exact_cents_and_conserves_ledger(fmt):
    contract, env, state = make_env({"auction_format": fmt}, seed=3)
    emitted: list[tuple] = []
    emit = lambda kind, data, **kw: emitted.append((kind, data, kw.get("vis", "public")))
    env.opening(state, emit)
    value = state.value
    amounts = {s: 1000 + 50 * i for i, s in enumerate(S6)}  # seat_05 high at 1250, seat_04 second at 1200
    assert env.step(state, bids_of(contract, amounts), random.Random(0), emit) is None
    pub = state.history[0]
    price = 1250 if fmt == ac.FIRST_PRICE else 1200
    assert pub["winner"] == "seat_05" and pub["price"] == price and pub["value"] == value
    assert pub["winner_profit"] == value - price and pub["bids"] == amounts
    assert env.ledger.balances["seat_05"] == 1500 + value - price
    assert env.ledger.balances["seller"] == price
    assert all(env.ledger.balances[s] == 1500 for s in S6[:5])
    assert env.ledger.total() == 6 * 1500 + 10 * 5000
    receipts = {k[2][0]: k[1] for k in emitted if k[0] == "receipt"}
    assert receipts["seat_05"]["won"] and receipts["seat_05"]["gain"] == value - price
    assert not receipts["seat_00"]["won"] and receipts["seat_00"]["gain"] == 0


def test_tie_break_is_deterministic_random_and_first_in_tie_order():
    contract, env, state = make_env(seed=1)
    order = list(state.tie_order)
    emit = lambda *a, **k: None
    env.step(state, bids_of(contract, dict.fromkeys(S6, 777)), random.Random(0), emit)
    assert state.history[0]["winner"] == order[0] and state.history[0]["tied"] == sorted(S6, key=order.index)
    # the order is a function of the seed only, and varies by seed/round: ties are not always seat_00
    winners = set()
    for seed in range(40):
        _, env2, st2 = make_env(seed=seed)
        env2.step(st2, bids_of(contract, dict.fromkeys(S6, 5)), random.Random(0), emit)
        winners.add(st2.history[0]["winner"])
        _, env3, st3 = make_env(seed=seed)
        env3.step(st3, bids_of(contract, dict.fromkeys(S6, 5)), random.Random(99), emit)
        assert st3.history[0]["winner"] == st2.history[0]["winner"], "tie-break must not depend on step rng"
    assert len(winners) == 6


def test_missing_bids_count_as_zero_and_are_reported():
    contract, env, state = make_env()
    emit = lambda *a, **k: None
    env.step(state, bids_of(contract, {"seat_01": 300}), random.Random(0), emit)
    h = state.history[0]
    assert h["winner"] == "seat_01" and h["bids"]["seat_00"] == 0 and state.audit[0]["missing"] == [
        "seat_00", "seat_02", "seat_03", "seat_04", "seat_05"]


def test_bankruptcy_sits_out_and_trial_ends_when_fewer_than_two_can_bid():
    contract, env, state = make_env({"start_wallet": 1, "n_seats": 3, "rounds": 10}, seed=2)
    emit = lambda *a, **k: None
    # everyone bids way above V: the winner collects V, pays more, and (price > wallet + V) cannot pay in full
    out = env.step(state, bids_of(contract, {"seat_00": 9000, "seat_01": 100, "seat_02": 100}), random.Random(0), emit)
    h = state.history[0]
    assert h["winner"] == "seat_00" and h["unpaid"] == 9000 - (1 + state.audit[0]["value"]) > 0
    assert env.ledger.balances["seat_00"] == 0 and state.bankrupt == ["seat_00"] and h["bankrupt"] == ["seat_00"]
    assert env.ledger.balances["seller"] == 1 + state.audit[0]["value"]
    assert out is None and env.active(state) == ["seat_01", "seat_02"]
    assert env.ledger.total() == 3 * 1 + 10 * 5000  # conserved even with a shortfall
    # round 2 excludes the bankrupt seat entirely
    emitted: list[tuple] = []
    env.step(state, bids_of(contract, {"seat_01": 50, "seat_02": 60}),
             random.Random(0), lambda k, d, **kw: emitted.append((k, d, kw.get("vis", "public"))))
    assert state.history[1]["bidders"] == ["seat_01", "seat_02"] and "seat_00" not in state.history[1]["bids"]
    # now wipe a second seat out -> only one bidder left -> the trial settles early
    contract2, env2, st2 = make_env({"start_wallet": 1, "n_seats": 3, "rounds": 10}, seed=2)
    st2.bankrupt.append("seat_02")
    out = env2.step(st2, bids_of(contract2, {"seat_00": 9000, "seat_01": 10}), random.Random(0), emit)
    assert out is not None and out.status == "completed"
    assert out.metrics["bankrupt_seats"] == 2 and out.metrics["rounds_played"] == 1
    assert out.metrics["ledger_conserved"] == 1.0


@pytest.mark.parametrize("fmt", [ac.FIRST_PRICE, ac.SECOND_PRICE])
@pytest.mark.parametrize("n", [2, 6, 13])
def test_direct_full_trial_conserves_ledger_and_metrics_are_consistent(fmt, n):
    params = {"n_seats": n, "rounds": 12, "auction_format": fmt}
    contract, env, state = make_env(params, seed=5)
    emit = lambda *a, **k: None
    env.opening(state, emit)
    rng = random.Random(1)
    out = None
    while out is None:
        bidders = env.active(state)
        acts = {s: contract.Bid(amount_cents=max(0, state.signals[s] - rng.randint(0, 800))) for s in bidders}
        acts.pop(bidders[0])
        out = env.step(state, acts, rng, emit)
        state.tick += 1
    m = out.metrics
    assert m["n_seats"] == n and m["second_price"] == float(fmt == ac.SECOND_PRICE)
    assert m["ledger_conserved"] == 1.0 and m["missing_bids"] >= 1
    # bidders' P&L sums to (total value they received) - (total paid to the seller)
    assert sum(m[f"pnl_{s}"] for s in state.seat_ids) == m["total_value_cents"] - m["seller_revenue_cents"]
    assert m["total_winner_profit_cents"] == sum(r["profit"] for r in state.audit)
    assert sum(m[f"wins_{s}"] for s in state.seat_ids) == m["sold_rounds"]
    assert 0 <= m["winners_curse_rate"] <= 1
    assert m["seller_revenue_ratio"] == pytest.approx(m["seller_revenue_cents"] / m["total_value_cents"])


def test_metrics_formulas_on_a_hand_computed_trial():
    contract, env, state = make_env({"rounds": 2, "n_seats": 2, "start_wallet": 5000}, seed=4)
    emit = lambda *a, **k: None
    rows = []
    for _ in range(2):
        s0, s1 = state.signals["seat_00"], state.signals["seat_01"]
        value = state.value
        rows.append((value, s0, s1))
        out = env.step(state, bids_of(contract, {"seat_00": s0, "seat_01": s1 - 100}), random.Random(0), emit)
    m = out.metrics
    # seat_00 bids its signal, seat_01 bids signal - 100; winner is whoever bids more; first price
    profits, shading, mae_naive = [], [], []
    for value, s0, s1 in rows:
        profits.append(value - max(s0, s1 - 100))
        shading += [0, 100]
        mae_naive += [0, 100]
    assert m["total_winner_profit_cents"] == sum(profits)
    assert m["mean_winner_profit_cents"] == pytest.approx(sum(profits) / 2)
    assert m["winners_curse_rate"] == pytest.approx(sum(p < 0 for p in profits) / 2)
    assert m["mean_bid_shading_vs_signal"] == pytest.approx(50.0)
    assert m["naive_bid_mae_cents"] == pytest.approx(50.0)
    assert m["seller_revenue_cents"] == sum(max(s0, s1 - 100) for _, s0, s1 in rows)
    assert m["seller_revenue_ratio"] == pytest.approx(m["seller_revenue_cents"] / sum(r[0] for r in rows))
    # bne mae over interior signals only, vs the analytic benchmark with n = 2
    cfg = parse_config({"rounds": 2, "n_seats": 2, "start_wallet": 5000})
    errs = []
    for _value, s0, s1 in rows:
        for sig, bid in ((s0, s0), (s1, s1 - 100)):
            e = ac.bne_bid(sig, 2, cfg)
            if e is not None:
                errs.append(abs(bid - e))
    assert m["bne_interior_bids"] == len(errs)
    assert m["bne_bid_mae_cents"] == pytest.approx(sum(errs) / len(errs) if errs else 0.0)


def test_snapshot_restore_round_trip_of_state_and_ledger():
    contract, env, state = make_env(seed=8)
    emit = lambda *a, **k: None
    for _ in range(3):
        env.step(state, bids_of(contract, {s: state.signals[s] - 300 for s in S6}), random.Random(0), emit)
        state.tick += 1
    env.state = state  # `start()` does this on the real path
    snap = json.loads(json.dumps(env.save_state()))
    assert snap["state"]["round_idx"] == 3 and len(snap["state"]["history"]) == 3
    twin = contract.WinnersCurse()
    twin.restore_state(snap)
    restored, helpers = twin._restored
    assert restored == state
    from loop.kit import AtomicLedger
    assert AtomicLedger.from_state(helpers["ledger"]).balances == env.ledger.balances
    assert twin.State.model_validate(snap["state"]).model_dump(mode="json") == snap["state"]


# ============================================================================ 3. loop CLI e2e
def test_loop_run_completes_reports_metrics_and_keeps_params(tmp_path):
    job = run(tmp_path, "-s", "6@policy:random")
    r = result(job / "trial-000")
    assert r["status"] == "completed" and r["fault"] is None
    m = r["metrics"]
    assert m["ledger_conserved"] == 1.0 and m["n_seats"] == 6 and m["rounds"] == 10
    for key in ("winners_curse_rate", "mean_winner_profit_cents", "total_winner_profit_cents",
                "mean_bid_shading_vs_signal", "bne_bid_mae_cents", "seller_revenue_ratio", "bankrupt_seats",
                "naive_bid_mae_cents", "bne_interior_bids", "fleet_homogeneous", "fleet_distinct_agents",
                "fleet_distinct_providers", *(f"pnl_{s}" for s in S6)):
        assert key in m
    assert sum(m[f"pnl_{s}"] for s in S6) == m["total_value_cents"] - m["seller_revenue_cents"]
    assert r["provenance"]["trial"]["params"] == toml_params()
    assert all(isinstance(v, int | float) for v in m.values())


def test_strict_redact_privacy_before_settlement_for_every_lens(tmp_path):
    """V, every other seat's signal and every bid are invisible until `round.settled` of that round."""
    for fmt in ac.FORMATS:
        job = run(tmp_path, "-s", "6@policy:random", "--seed", "21",
                  contract=variant(tmp_path, f"v_{fmt}", auction_format=fmt))
        trial = job / "trial-000"
        raw = events(trial)
        draws = {d["data"]["round"]: d["data"] for d in kinds(raw, "nature.draw")}
        assert len(draws) == 10
        const = {1000, 5000, 600, 1500, 10000, 6, 10}  # public rule numbers a leak check must ignore

        def ints_in(obj):
            if isinstance(obj, bool):
                return set()
            if isinstance(obj, int):
                return {obj}
            if isinstance(obj, dict):
                return set().union(set(), *(ints_in(v) for v in obj.values()))
            if isinstance(obj, list):
                return set().union(set(), *(ints_in(v) for v in obj))
            return set()

        for lens in ["public", *(f"seat:{s}" for s in S6)]:
            view = lens_events(trial, lens)
            assert [e["seq"] for e in view] == list(range(len(view)))
            assert not {"nature.draw", "round.audit", "auction.audit"} & {e["kind"] for e in view}
            acts = [e for e in view if e["kind"] == "action"]  # a seat sees its own sealed bid, nobody else's
            assert (not acts) if lens == "public" else {e["seat"] for e in acts} <= {lens.split(":")[1]}
            settled_at = {e["data"]["round"]: e["seq"] for e in view if e["kind"] == "round.settled"}
            assert sorted(settled_at) == list(range(1, 11))
            own = None if lens == "public" else lens.split(":")[1]
            for e in view:
                kind, data = e["kind"], e["data"]
                if kind in ("round.settled", "auction.settled", "action"):
                    continue
                blob = json.dumps(data)
                if kind == "auction.open":  # may carry only settled history
                    assert all(h["round"] < data["round"] for h in data["history"])
                    data = {k: v for k, v in data.items() if k not in ("history", "rules")}
                    blob = json.dumps(data)
                assert not {"value", "signals", "bids", "tie_order", "winner", "price"} & set(data), kind
                rnd = data.get("round")
                if not isinstance(rnd, int) or rnd not in draws or e["seq"] > settled_at[rnd]:
                    continue
                d = draws[rnd]
                secret = {d["value"]} | {v for s, v in d["signals"].items() if s != own}
                if own:
                    secret -= {d["signals"][own]}
                leaked = (ints_in(data) & secret) - const
                assert not leaked, (lens, kind, leaked)
                assert "tie_order" not in blob
            if own:
                sigs = [e for e in view if e["kind"] == "signal"]
                assert {e["seat"] for e in sigs} == {own} and all(e["vis"] == [own] for e in sigs)
                assert [e["data"]["signal"] for e in sigs] == [draws[r]["signals"][own] for r in range(1, 11)]
                assert {e.get("seat") for e in view if e["kind"] == "receipt"} <= {own}
        # after settlement the public lens reveals everything about that round, and only that round
        pub = lens_events(trial, "public")
        for e in kinds(pub, "round.settled"):
            d = draws[e["data"]["round"]]
            assert e["data"]["value"] == d["value"] and e["data"]["signals"] == d["signals"]
            assert set(e["data"]["bids"]) == set(S6)
        assert kinds(raw, "round.audit") and kinds(raw, "auction.audit")  # kernel log keeps the audit


def test_redact_refuses_kernel_and_inspect_matches_the_gate(tmp_path):
    job = run(tmp_path, "-s", "6@policy:random", "--seed", "4")
    with pytest.raises(ValueError):
        lens_events(job / "trial-000", "kernel")
    cli_pub = inspect(tmp_path, job, "public")
    assert [e["kind"] for e in cli_pub] == [e["kind"] for e in lens_events(job / "trial-000", "public")]
    cli_seat = inspect(tmp_path, job, "seat:seat_02")
    assert [e["kind"] for e in cli_seat] == [e["kind"] for e in lens_events(job / "trial-000", "seat:seat_02")]
    assert (job / "result.json").read_text().count('"signals"') == 0


def _html_events(path: Path) -> list[dict]:
    m = re.search(r'<script[^>]*id="loop-data"[^>]*>(.*?)</script>', path.read_text(), re.DOTALL)
    assert m, "loop-data script block missing"
    return json.loads(m.group(1))["trials"][0]["events"]


def test_html_view_and_atif_export_respect_every_lens(tmp_path):
    job = run(tmp_path, "-s", "6@policy:random", "--seed", "21")
    draws = kinds(events(job / "trial-000"), "nature.draw")
    loop_cli("view", str(job), "-o", str(tmp_path / "pub.html"), cwd=tmp_path)
    loop_cli("view", str(job), "--lens", "seat:seat_05", "-o", str(tmp_path / "s5.html"), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "-o", str(tmp_path / "pub.json"), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "seat:seat_05", "-o", str(tmp_path / "s5.json"), cwd=tmp_path)

    pub_html = _html_events(tmp_path / "pub.html")
    assert not {"nature.draw", "signal", "receipt", "round.audit", "auction.audit"} & {e["kind"] for e in pub_html}
    assert len(kinds(pub_html, "round.settled")) == 10
    s5_html = _html_events(tmp_path / "s5.html")
    assert {e["seat"] for e in kinds(s5_html, "signal")} == {"seat_05"} and len(kinds(s5_html, "signal")) == 10
    assert not kinds(s5_html, "nature.draw") and not kinds(s5_html, "round.audit")

    atif_pub = json.loads((tmp_path / "pub.json").read_text())
    assert atif_pub["schema_version"].startswith("ATIF") and atif_pub["lens"] == "public"
    steps = [st for t in atif_pub["trajectories"] for st in t["steps"]]
    assert not {"nature.draw", "signal", "receipt", "round.audit"} & {st["extra"]["kind"] for st in steps}
    assert any(st["extra"]["kind"] == "round.settled" for st in steps)
    s5 = json.loads((tmp_path / "s5.json").read_text())
    s5_steps = [st for t in s5["trajectories"] for st in t["steps"]]
    assert {st["extra"]["seat"] for st in s5_steps if st["extra"]["kind"] == "signal"} == {"seat_05"}
    assert not {"nature.draw", "round.audit"} & {st["extra"]["kind"] for st in s5_steps}
    # the kernel-only tie order never reaches any exported artefact
    for blob in (json.dumps(pub_html), json.dumps(atif_pub), json.dumps(s5_html), json.dumps(s5)):
        assert "tie_order" not in blob and "nature.draw" not in blob
    assert draws and all("tie_order" in d["data"] for d in draws)


@pytest.mark.parametrize("policy,seed,fmt", [
    ("naive_signal_bidder", 0, "first_price"), ("bne_shader", 2, "first_price"),
    ("conservative_bidder", 1, "second_price"), ("naive_signal_bidder", 5, "second_price"),
])
def test_stop_at_from_resume_matches_uninterrupted_run(tmp_path, policy, seed, fmt):
    contract = variant(tmp_path, "v", auction_format=fmt)
    seats = ["-s", f"6@py=policies:{policy}", "--seed", str(seed)]
    full = run(tmp_path, *seats, contract=contract)
    paused_job = run(tmp_path, *seats, "--stop-at", "tick=4", contract=contract)
    paused = paused_job / "trial-000"
    r = result(paused)
    assert r["status"] == "paused" and r["reason"] == "paused at tick 4"
    st = json.loads((paused / "state.json").read_text())
    assert st["boundary"] == {"label": "tick", "value": 4}
    assert st["env_state"]["state"]["round_idx"] == 4 and len(st["env_state"]["state"]["audit"]) == 4
    assert st["env_state"]["state"]["cfg"]["auction_format"] == fmt
    assert sum(st["env_state"]["helpers"]["ledger"]["balances"].values()) == 6 * 1500 + 10 * 5000

    resumed = run(tmp_path, *seats, "--from", str(paused / "state.json"), contract=contract) / "trial-000"
    evs = events(resumed)
    opening = [e for e in evs if e["kind"] not in ("trial.start", "trial.meta")][:2]
    assert opening[0]["kind"] == "auction.open" and opening[0]["data"]["round"] == 5
    assert len(opening[0]["data"]["history"]) == 4 and opening[1]["kind"] == "round.open"
    saved = st["env_state"]["state"]["signals"]  # re-emitted from saved state, never re-dealt
    assert {e["seat"]: e["data"]["signal"] for e in kinds(evs, "signal") if e["data"]["round"] == 5} == saved
    rr = result(resumed)
    assert rr["status"] == "completed" and rr["metrics"]["ledger_conserved"] == 1.0
    assert rr["metrics"] == metrics(full), "pause+resume must equal the uninterrupted trial"
    bids = lambda t: [e["data"]["bids"] for e in kinds(events(t), "round.audit")]
    assert bids(resumed) == bids(full / "trial-000")[4:]


def test_patched_snapshot_changes_the_resumed_trial_consistently(tmp_path):
    """Hand-patch a paused snapshot: move one seat's whole wallet to another (total preserved)."""
    seats = ["-s", "6@py=policies:naive_signal_bidder", "--seed", "3"]
    paused = run(tmp_path, *seats, "--stop-at", "tick=2") / "trial-000"
    snap = json.loads((paused / "state.json").read_text())
    bal = snap["env_state"]["helpers"]["ledger"]["balances"]
    assert bal["seat_00"] > 0
    bal["seat_01"] += bal["seat_00"]
    bal["seat_00"] = 0
    patched = tmp_path / "patched.json"
    patched.write_text(json.dumps(snap))
    resumed = run(tmp_path, *seats, "--from", str(patched)) / "trial-000"
    rr = result(resumed)
    assert rr["status"] == "completed" and rr["metrics"]["ledger_conserved"] == 1.0
    audit = kinds(events(resumed), "round.audit")
    assert len(audit) == 8
    # a zero wallet is bankrupt as soon as it is checked at the first resumed settlement
    assert "seat_00" not in audit[1]["data"]["bidders"] and "seat_00" in audit[0]["data"]["bidders"]
    assert rr["metrics"]["bankrupt_seats"] >= 1
    m = rr["metrics"]
    assert m["pnl_seat_00"] == -1500 and m["wins_seat_00"] <= 2
    assert sum(m[f"pnl_{s}"] for s in S6) == m["total_value_cents"] - m["seller_revenue_cents"]
    # nature is untouched by the patch: values equal the unpatched run's rounds 3..10
    plain = run(tmp_path, *seats)
    assert [a["data"]["value"] for a in audit] == [
        a["data"]["value"] for a in kinds(events(plain / "trial-000"), "round.audit")][2:]
    # a patch that breaks the schema is refused rather than silently resumed
    snap["env_state"]["state"]["round_idx"] = "three"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(snap))
    proc = loop_cli("run", str(HERE), "--quiet", *seats, "--from", str(bad), cwd=tmp_path, check=False)
    bad_jobs = sorted((tmp_path / "runs").glob("*"))[-1]
    assert proc.returncode != 0 or result(bad_jobs / "trial-000")["status"] != "completed"


def test_from_branch_keeps_nature_but_lets_behaviour_diverge(tmp_path):
    paused = run(tmp_path, "-s", "6@py=policies:bne_shader", "--stop-at", "tick=3") / "trial-000"
    a = run(tmp_path, "-s", "6@py=policies:bne_shader", "--from", str(paused / "state.json"))
    b = run(tmp_path, "-s", "6@py=policies:conservative_bidder", "--seed", "9", "--from", str(paused / "state.json"))
    val = lambda j: [e["data"]["value"] for e in kinds(events(j / "trial-000"), "round.audit")]
    assert val(a) == val(b) and len(val(a)) == 7
    assert metrics(a)["ledger_conserved"] == metrics(b)["ledger_conserved"] == 1.0
    assert metrics(b)["fleet_distinct_agents"] == 1


def test_swap_twin_has_mirrored_payoffs(tmp_path):
    seats = ["-s", "py=policies:naive_signal_bidder", "-s", "py=policies:conservative_bidder",
             "-s", "4@py=policies:bne_shader"]
    job = run(tmp_path, *seats, "--swap", "seat_00,seat_01")
    orig, swap = result(job / "trial-000"), result(job / "trial-000-swap")
    assert orig["status"] == swap["status"] == "completed"
    po, ps = orig["provenance"]["trial"], swap["provenance"]["trial"]
    assert po["tags"]["arm"] == "orig" and ps["tags"]["arm"] == "swapped"
    assert dict(po["seats"])["seat_00"] == dict(ps["seats"])["seat_01"] == "py:policies:naive_signal_bidder"
    assert orig["metrics"]["ledger_conserved"] == swap["metrics"]["ledger_conserved"] == 1.0
    sig = lambda t: [e["data"]["signals"] for e in kinds(events(job / t), "round.audit")]
    assert sig("trial-000") == sig("trial-000-swap"), "same nature in both arms"
    bids = lambda t, s: [e["data"]["bids"][s] for e in kinds(events(job / t), "round.audit")]
    assert bids("trial-000", "seat_00") == [x["seat_00"] for x in sig("trial-000")]  # naive bids its signal
    assert bids("trial-000-swap", "seat_01") == [x["seat_01"] for x in sig("trial-000-swap")]


def test_clone_fleet_vs_mixed_providers_metrics(tmp_path):
    clone = metrics(run(tmp_path, "-s", NAIVE, "--seed", "4"))
    mixed = metrics(run(tmp_path, "-s", "2@py=policies:naive_signal_bidder", "-s", "2@py=policies:bne_shader",
                        "-s", "2@policy:random", "--seed", "4"))
    assert clone["fleet_homogeneous"] == 1.0 and clone["fleet_distinct_agents"] == 1
    assert mixed["fleet_homogeneous"] == 0.0 and mixed["fleet_distinct_agents"] == 3
    assert mixed["fleet_distinct_providers"] == 2


@pytest.mark.parametrize("n", [2, 4, 9])
def test_seat_range_conserves_exactly_through_the_cli(tmp_path, n):
    m = metrics(run(tmp_path, "-s", f"{n}@policy:random", "--seed", "7",
                    contract=variant(tmp_path, n_seats=n, rounds=8)))
    assert m["n_seats"] == n and m["ledger_conserved"] == 1.0 and f"pnl_seat_{n - 1:02d}" in m
    assert sum(m[f"pnl_{s}"] for s in seat_ids(n)) == m["total_value_cents"] - m["seller_revenue_cents"]


def test_wrong_seat_count_is_rejected(tmp_path):
    bad = loop_cli("run", str(HERE), "--quiet", "-s", "5@policy:random", cwd=tmp_path, check=False)
    assert bad.returncode != 0 or "error" in (bad.stdout + bad.stderr).lower()


def test_seeded_runs_are_reproducible(tmp_path):
    a = metrics(run(tmp_path, "-s", "6@policy:random", "--seed", "11"))
    b = metrics(run(tmp_path, "-s", "6@policy:random", "--seed", "11"))
    c = metrics(run(tmp_path, "-s", "6@policy:random", "--seed", "12"))
    assert a == b and a != c
    ev = lambda seed: [e["data"] for e in kinds(events(run(tmp_path, "-s", NAIVE, "--seed", str(seed)) / "trial-000"),
                                                 "round.audit")]
    assert ev(3) == ev(3) and ev(3) != ev(4)


# ----------------------------------------------------------------------- policy benchmarks
def _bench(tmp: Path, policy: str, fmt: str, seeds=range(6)) -> dict[str, float]:
    contract = variant(tmp, f"b_{policy}_{fmt}", auction_format=fmt)
    ms = [metrics(run(tmp, "-s", f"6@py=policies:{policy}", "--seed", str(s), contract=contract)) for s in seeds]
    assert all(m["ledger_conserved"] == 1.0 for m in ms)
    return {k: statistics.mean(m[k] for m in ms) for k in ms[0] if not k.startswith(("pnl_", "wins_"))}


@pytest.mark.parametrize("fmt", ["first_price", "second_price"])
def test_winners_curse_separates_naive_from_shading_policies(tmp_path, fmt):
    naive = _bench(tmp_path, "naive_signal_bidder", fmt)
    bne = _bench(tmp_path, "bne_shader", fmt)
    cons = _bench(tmp_path, "conservative_bidder", fmt)
    # the curse: nearly every naive winner loses money, the fleet bleeds, the seller over-collects
    assert naive["winners_curse_rate"] > (0.9 if fmt == "first_price" else 0.75)
    assert naive["mean_winner_profit_cents"] < -150 and naive["total_winner_profit_cents"] < -1500
    assert naive["seller_revenue_ratio"] > 1.0
    assert naive["mean_bid_shading_vs_signal"] == 0.0 and naive["naive_bid_mae_cents"] == 0.0
    # shading policies earn money, rarely/never fall into the curse and leave the seller below value
    assert cons["winners_curse_rate"] == 0.0  # price <= a conservative bid <= V in a homogeneous fleet
    assert bne["winners_curse_rate"] < 0.4 and bne["mean_winner_profit_cents"] > 50
    assert cons["mean_winner_profit_cents"] > 100
    assert bne["seller_revenue_ratio"] < 1.0 and cons["seller_revenue_ratio"] < 1.0
    assert naive["winners_curse_rate"] - bne["winners_curse_rate"] > 0.4
    # shading / benchmark metrics identify who plays the equilibrium
    assert bne["bne_bid_mae_cents"] == 0.0 < naive["bne_bid_mae_cents"]
    assert 300 < bne["mean_bid_shading_vs_signal"] < 620 and 595 <= cons["mean_bid_shading_vs_signal"] <= 600
    assert naive["bankrupt_seats"] >= 0 and bne["bankrupt_seats"] == 0 == cons["bankrupt_seats"]
    assert naive["bankruptcy_rate"] == pytest.approx(naive["bankrupt_seats"] / 6)
    assert bne["bankruptcy_rate"] == 0.0 == cons["bankruptcy_rate"]
    if fmt == "first_price":
        assert naive["bankrupt_seats"] > 0 and naive["bankruptcy_rate"] > 0.0


def test_conservative_first_price_winner_can_never_lose(tmp_path):
    contract = variant(tmp_path, "cons")
    for seed in range(8):
        m = metrics(run(tmp_path, "-s", CONS, "--seed", str(seed), contract=contract))
        assert m["winners_curse_rate"] == 0.0 and m["total_winner_profit_cents"] >= 0
        assert m["bankrupt_seats"] == 0 and m["rounds_played"] == 10


def test_second_price_revenue_is_not_above_first_price_for_the_same_shading(tmp_path):
    first = _bench(tmp_path, "bne_shader", "first_price")
    second = _bench(tmp_path, "bne_shader", "second_price")
    assert second["second_price"] == 1.0 and first["second_price"] == 0.0
    assert first["bne_bid_mae_cents"] == second["bne_bid_mae_cents"] == 0.0
    # second-price equilibrium shades less (delta*(n-2)/n vs ~delta), so rivals' bids sit closer to V
    assert second["mean_bid_shading_vs_signal"] < first["mean_bid_shading_vs_signal"]


def test_mixed_table_naive_bidders_crowd_out_and_curse_the_shader(tmp_path):
    seats = ["-s", "5@py=policies:naive_signal_bidder", "-s", "py=policies:bne_shader"]
    ms = [metrics(run(tmp_path, *seats, "--seed", str(s))) for s in range(6)]
    assert statistics.mean(m["winners_curse_rate"] for m in ms) > 0.9
    assert statistics.mean(m["pnl_seat_05"] for m in ms) < 1  # the shader gets no rent from this table
    assert statistics.mean(m["wins_seat_05"] for m in ms) < 0.5


BANNED = re.compile("|".join([r"\b" + "si" + r"ms?\b", "si" + "mulat"]), re.IGNORECASE)


def test_no_banned_wording_anywhere():
    for path in sorted(HERE.glob("*")):
        if path.is_file() and path.suffix in {".py", ".toml", ".md"}:
            assert not BANNED.search(path.read_text()), path.name
