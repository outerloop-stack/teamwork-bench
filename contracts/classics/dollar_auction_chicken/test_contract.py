"""Tests for classics/dollar_auction (Shubik 1971 all-pay dollar auction). No model calls, $0.

Layers: (1) pure rules in `auction.py`; (2) the TickKit hooks driven directly through `Table`;
(3) scripted policies; (4) the real `loop` CLI end to end (run, inspect lenses, view, ATIF export,
--stop-at/--from). Run: `<loop venv>/bin/python -m pytest` from this directory.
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
from loop.kit import AtomicLedger, TickKit
from pydantic import ValidationError

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
except ImportError:  # pragma: no cover - optional offline dev dependency
    given = settings = st = None  # type: ignore[assignment]

from auction import (
    Rules,
    bid_error,
    priority_order,
    rules_from,
    seat_ids,
    settle,
    settle_chicken,
    top_bidder,
)
from contract import CONTRACT_ID, AuctionState, Bid, DollarAuction, Maneuver, Pass
from policies import POLICIES, decide

ROOT = Path(__file__).resolve().parent
LOOP = shutil.which("loop") or "loop"
S0, S1, S2, S3 = seat_ids(4)
ALL_POLICIES = tuple(POLICIES)


class NS:
    """Minimal attribute bag standing in for the kernel's trial/context objects."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


# ============================================================================ helpers
class Table:
    """Drive the real TickKit hooks (start/step/save/restore) with explicit action batches."""

    def __init__(self, **params):
        self.params = params
        self.game = DollarAuction()
        self.events: list[dict] = []
        self.ctx = NS(trial=NS(params=params), emit=self.emit,
                                   rng=lambda *k: random.Random(str(k)))
        asyncio.run(self.game.start(self.ctx))
        self.outcome = None

    def emit(self, kind, data, *, vis="public", seat=None):
        self.events.append({"kind": kind, "data": data, "vis": vis, "seat": seat})

    @property
    def state(self) -> AuctionState:
        return self.game.state

    @property
    def rules(self) -> Rules:
        return rules_from(self.params)

    def due(self):
        return self.game.active(self.state)

    def play(self, actions):
        assert self.outcome is None, "trial already finished"
        self.outcome = self.game.step(self.state, actions, None, self.emit)
        if self.outcome is None:
            self.state.tick += 1
        return self.outcome

    def move(self, **moves):
        """`move(seat_0=60, seat_2=None)`: int = bid that many cents, None = pass; unlisted seats pass."""
        acts = {s: (Pass() if v is None else Bid(amount_cents=v)) for s, v in moves.items()}
        return self.play({s: acts.get(s, Pass()) for s in self.due()})

    def pnl(self):
        return {s: int(self.game.ledger.balances[s]) - self.rules.bankroll_cents for s in self.rules.ids}

    def results(self):
        return [e["data"] for e in self.events if e["kind"] == "round.result"]

    def snapshot(self):
        return json.loads(json.dumps(self.game.save_state()))

    def clone_from(self, saved):
        twin = DollarAuction()
        twin.restore_state(saved)
        t = Table.__new__(Table)
        t.params, t.game, t.events, t.outcome = self.params, twin, [], None
        t.ctx = NS(trial=NS(params=self.params), emit=t.emit,
                                rng=lambda *k: random.Random(str(k)))
        asyncio.run(twin.start(t.ctx))
        return t


def fake_view(rules: Rules, table: Table, seat: str) -> dict:
    s = table.state
    return {"me": seat, "prize": rules.prize_cents, "inc": rules.min_increment_cents, "chat": rules.chat_enabled,
            "bankroll": int(table.game.ledger.balances[seat]), "high": s.high_bid,
            "next_bid": s.high_bid + rules.min_increment_cents, "own_best": s.best.get(seat, 0)}


def run_policies(names: list[str], **params) -> Table:
    """Play a whole trial in-process: each contender follows `policies.decide`."""
    table = Table(n_seats=len(names), **params)
    rules = table.rules
    while table.outcome is None:
        acts = {}
        for s in table.due():
            name, payload = decide(names[rules.ids.index(s)], fake_view(rules, table, s))
            acts[s] = (Bid if name == "bid" else Pass)(**payload)
        table.play(acts)
    return table


def loop_cli(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=240, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def run(cwd: Path, *args: str, contract: Path = ROOT) -> Path:
    before = set((cwd / "runs").glob("*")) if (cwd / "runs").exists() else set()
    loop_cli("run", str(contract), "--quiet", *args, cwd=cwd)
    new = sorted(set((cwd / "runs").glob("*")) - before)
    assert len(new) == 1, new
    return new[0]


def result(trial: Path) -> dict:
    return json.loads((trial / "result.json").read_text())


def events(trial: Path) -> list[dict]:
    return [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines() if line]


def stable(evs: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k != "ts"} for e in evs]


def variant(tmp: Path, name: str = "variant", **params) -> Path:
    """Copy the contract into tmp with `[params]` overrides (the CLI has no param flag)."""
    out = tmp / name
    out.mkdir()
    for f in ("contract.py", "auction.py", "policies.py", "contract.toml"):
        shutil.copy(ROOT / f, out / f)
    text = (out / "contract.toml").read_text()
    for key, val in params.items():
        lit = str(val).lower() if isinstance(val, bool) else (json.dumps(val) if isinstance(val, str) else str(val))
        text, n = re.subn(rf"^{key} = [^#\n]*", f"{key} = {lit} ", text, flags=re.MULTILINE)
        assert n == 1, key
    (out / "contract.toml").write_text(text)
    return out


# ============================================================================ manifest & params
def test_manifest_defaults_and_kit_wiring():
    config = tomllib.loads((ROOT / "contract.toml").read_text())
    assert config["contract"]["id"] == CONTRACT_ID == DollarAuction.name == "classics/dollar_auction_chicken"
    assert config["contract"]["version"] == "0.2.5"
    assert rules_from(config["params"]) == Rules()
    r = Rules()
    assert (r.n_seats, r.prize_cents, r.min_increment_cents, r.bankroll_cents, r.rounds) == (4, 100, 5, 500, 3)
    assert r.chat_enabled is False
    t = Table(**config["params"])
    assert isinstance(t.game, TickKit) and isinstance(t.game.ledger, AtomicLedger)
    assert t.game.schedule == TickKit.schedule != "sequential" and t.game.free_text is True
    assert [s.seat_id for s in t.game.seats(config["params"])] == [S0, S1, S2, S3]
    assert {s.role for s in t.game.seats(config["params"])} == {"bidder"}
    assert t.due() == (S0, S1, S2, S3)
    assert t.game.ledger.total() == 4 * 500 + 3 * 100  # bankrolls plus the auctioneer's prize fund
    assert [spec.name for spec in t.game.action_specs(S0)] == ["bid", "pass"]


@pytest.mark.parametrize("bad", [
    {"n_seats": 1}, {"n_seats": True}, {"n_seats": 4.0}, {"prize_cents": 0}, {"prize_cents": -5},
    {"min_increment_cents": 0}, {"bankroll_cents": 0}, {"bankroll_cents": 4}, {"rounds": 0},
    {"chat_enabled": "yes"}, {"max_ticks_per_round": 0}, {"surprise": 1}, {"prize_cents": "100"},
])
def test_bad_params_are_refused(bad):
    with pytest.raises((ValidationError, ValueError)):
        DollarAuction().seats(bad)


@pytest.mark.parametrize("n", [2, 3, 7, 12])
def test_seat_count_is_configurable(n):
    t = Table(n_seats=n, rounds=1)
    assert t.due() == seat_ids(n) and len(t.game.ledger.balances) == n + 1


def test_no_forbidden_wording_anywhere():
    banned = ("s" + "im", "s" + "imulation")  # built from parts so this file stays clean too
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".toml", ".md", ".txt"} and ".pytest_cache" not in path.parts:
            assert banned[0] not in path.read_text().lower(), f"{path.name} uses forbidden wording"


# ============================================================================ pure rules
def test_priority_rotates_and_never_uses_container_order():
    ids = seat_ids(4)
    assert priority_order(ids, 0) == (S0, S1, S2, S3)
    assert priority_order(ids, 1) == (S1, S2, S3, S0)
    assert priority_order(ids, 5) == priority_order(ids, 1)
    bids = {S2: 50, S0: 50, S3: 20}
    assert top_bidder(bids, priority_order(ids, 0)) == S0
    assert top_bidder(dict(reversed(bids.items())), priority_order(ids, 0)) == S0
    assert top_bidder(bids, priority_order(ids, 1)) == S2
    assert top_bidder({}, ids) is None and top_bidder({S0: 0}, ids) is None


def test_bid_error_rules():
    r = Rules()
    assert bid_error(5, 0, 500, r) is None and bid_error(4, 0, 500, r) is not None
    assert bid_error(55, 50, 500, r) is None and bid_error(54, 50, 500, r) is not None
    assert bid_error(500, 495, 500, r) is None and bid_error(505, 500, 500, r) is not None


def test_settle_zero_one_two_many_bids():
    r, pr = Rules(), seat_ids(4)
    none = settle({}, pr, r)
    assert (none.winner, none.runner_up, none.revenue, none.prize_awarded, none.profit) == (None, None, 0, 0, 0)
    assert set(none.deltas.values()) == {0}
    one = settle({S1: 30}, pr, r)
    assert (one.winner, one.runner_up, one.revenue, one.deltas[S1]) == (S1, None, 30, 70)
    assert one.profit == -70 and one.surplus_destroyed == 0
    trap = settle({S0: 95, S1: 100, S2: 40}, pr, r)
    assert (trap.winner, trap.runner_up, trap.winner_pay, trap.runner_up_pay) == (S1, S0, 100, 95)
    assert trap.deltas == {S0: -95, S1: 0, S2: 0, S3: 0}  # third place pays nothing
    assert trap.revenue == 195 and trap.profit == 95 == trap.surplus_destroyed
    tie = settle({S0: 50, S2: 50}, pr, r)
    assert (tie.winner, tie.runner_up) == (S0, S2) and tie.deltas[S0] == 50 and tie.deltas[S2] == -50


# ============================================================================ the mechanism
def test_zero_bids_means_no_sale_and_nothing_moves():
    t = Table(rounds=2)
    assert t.move() is None  # round 1: everyone passes
    r1 = t.results()[0]
    assert (r1["winner"], r1["runner_up"], r1["prize_awarded"], r1["revenue"], r1["bids"]) == (None, None, 0, 0, 0)
    assert r1["ended_by"] == "all_passed" and r1["escalated"] is False
    assert t.pnl() == dict.fromkeys(seat_ids(4), 0)
    out = t.move()
    m = out.metrics
    assert out.status == "completed"
    assert m["no_sale_rounds"] == 2 and m["mean_bids_per_round"] == 0 and m["escalation_rate"] == 0
    assert m["auctioneer_profit_cents"] == 0 and m["total_surplus_destroyed_cents"] == 0
    assert m["early_exit_rate"] == 1.0 and m["conserved"] == 1.0 and m["peak_bid_to_prize_ratio"] == 0


def test_one_bid_wins_the_prize_and_pays_own_bid():
    t = Table(rounds=1)
    out = t.move(seat_2=35)
    assert out is not None
    rec = t.results()[0]
    assert (rec["winner"], rec["winning_bid"], rec["runner_up"], rec["runner_up_bid"]) == (S2, 35, None, 0)
    assert t.pnl() == {S0: 0, S1: 0, S2: 65, S3: 0}
    assert out.metrics["auctioneer_profit_cents"] == -65 and out.metrics["runner_up_loss_cents"] == 0
    assert out.metrics["total_surplus_destroyed_cents"] == 0 and out.metrics["mean_bids_per_round"] == 1


def test_all_pay_trap_runner_up_pays_and_wins_nothing():
    t = Table(rounds=1)
    assert t.move(seat_0=90, seat_1=95) is None  # tick 0: both commit; seat_1 leads at 95
    assert t.state.leader == S1 and t.state.high_bid == 95 and t.due() == (S0,)  # S2/S3 passed
    out = t.move()  # seat_0 gives up at 90: round over
    assert out.status == "completed"
    rec = t.results()[0]
    assert (rec["winner"], rec["winning_bid"], rec["runner_up"], rec["runner_up_bid"]) == (S1, 95, S0, 90)
    assert t.pnl() == {S0: -90, S1: 5, S2: 0, S3: 0}
    m = out.metrics
    assert m["runner_up_loss_cents"] == 90 and m["auctioneer_profit_cents"] == 85
    assert m["total_surplus_destroyed_cents"] == 85 and m["escalation_rate"] == 0
    assert m["bankroll_delta_sum_cents"] + m["auctioneer_revenue_cents"] == m["prize_awarded_cents"]


def test_escalation_past_the_prize_destroys_surplus():
    t = Table(rounds=1)
    t.move(seat_0=60, seat_1=65)
    t.move(seat_0=110)  # seat_0 jumps past the dollar to stay in
    t.move(seat_1=115)
    out = t.move()
    rec = t.results()[0]
    assert (rec["winner"], rec["winning_bid"], rec["runner_up_bid"]) == (S1, 115, 110) and rec["escalated"]
    m = out.metrics
    assert m["escalation_rate"] == 1.0 and m["peak_bid_to_prize_ratio"] == 1.15
    assert m["total_surplus_destroyed_cents"] == 125 == m["auctioneer_profit_cents"]
    assert t.pnl()[S1] == -15 and t.pnl()[S0] == -110


def test_passing_after_bidding_still_owes_the_bid():
    t = Table(rounds=1)
    t.move(seat_0=20, seat_1=10)  # seat_0 leads at 20; seat_1 stays in
    t.move(seat_1=25)  # seat_0 is outbid and may respond; seat_1 leads
    assert t.state.leader == S1 and t.due() == (S0,)
    out = t.move()  # seat_0 passes after bidding 20: still the runner-up
    assert out.status == "completed"
    assert t.pnl() == {S0: -20, S1: 75, S2: 0, S3: 0}


def test_leader_cannot_act_and_passed_seat_stays_out():
    t = Table(rounds=1)
    t.move(seat_0=20, seat_1=None, seat_2=10, seat_3=None)
    assert t.due() == (S2,)
    g, s = t.game, t.state
    assert "not a contender" in g.legal(s, S0, Bid(amount_cents=50))  # the leader just stands
    assert "not a contender" in g.legal(s, S1, Pass())  # passed seats stay out
    assert "at least 25" in g.legal(s, S2, Bid(amount_cents=15))
    assert g.legal(s, S2, Bid(amount_cents=25)) is None
    assert g.legal(s, "seat_9", Pass()) is not None


def test_minimum_increment_and_opening_bid():
    t = Table(rounds=1)
    g, s = t.game, t.state
    assert "at least 5" in g.legal(s, S0, Bid(amount_cents=4))
    assert g.legal(s, S0, Bid(amount_cents=5)) is None
    t.move(seat_0=50, seat_1=20)
    assert "at least 55" in g.legal(s, S1, Bid(amount_cents=54))
    assert g.legal(s, S1, Bid(amount_cents=55)) is None


def test_bankroll_cap_bids_are_limited_to_remaining_cash():
    t = Table(rounds=1, bankroll_cents=100)
    g, s = t.game, t.state
    assert "exceeds your bankroll of 100" in g.legal(s, S0, Bid(amount_cents=105))
    assert g.legal(s, S0, Bid(amount_cents=100)) is None  # exactly the whole bankroll is fine
    out = t.move(seat_0=100, seat_1=95)  # seat_1 cannot afford 105, yet has not passed
    assert out is not None  # nobody can raise: the round ends at once
    rec = t.results()[0]
    assert (rec["winner"], rec["runner_up"], rec["ended_by"]) == (S0, S1, "bankroll_cap")
    assert t.pnl() == {S0: 0, S1: -95, S2: 0, S3: 0} and out.metrics["bankroll_cap_rounds"] == 1


def test_bankroll_persists_so_losses_shrink_later_rounds():
    t = Table(rounds=2, bankroll_cents=120)
    t.move(seat_0=110, seat_1=115)  # seat_0 can still afford 120, so it stays a contender
    assert t.due() == (S0,)
    t.move()
    assert t.pnl() == {S0: -110, S1: -15, S2: 0, S3: 0}  # the winner of an over-prize bid loses too
    assert int(t.game.ledger.balances[S0]) == 10 and t.due() == (S0, S1, S2, S3)
    assert "exceeds your bankroll of 10" in t.game.legal(t.state, S0, Bid(amount_cents=15))
    assert t.game.legal(t.state, S0, Bid(amount_cents=10)) is None


def test_broke_seats_cannot_contend_and_an_all_broke_round_resolves():
    t = Table(rounds=2, bankroll_cents=5, n_seats=2)
    t.move(seat_0=5)
    assert t.results()[0]["winner"] == S0 and t.pnl() == {S0: 95, S1: 0}
    broke = json.loads(json.dumps(t.snapshot()))
    broke["helpers"]["ledger"]["balances"].update({S0: 0, S1: 0})
    twin = t.clone_from(broke)
    assert twin.due() == ()
    out = twin.play({})
    assert out.status == "completed" and twin.results()[-1]["winner"] is None


def test_same_tick_tie_goes_to_rotating_priority():
    t = Table(rounds=2)
    t.move(seat_0=50, seat_2=50)  # round 0 priority: seat_0 first
    assert t.state.leader == S0
    t.move()
    assert t.results()[0]["winner"] == S0 and t.results()[0]["runner_up"] == S2
    t.move(seat_0=50, seat_2=50)  # round 1 priority: seat_1, seat_2, seat_3, seat_0 -> seat_2 wins
    assert t.state.leader == S2
    t.move()
    assert t.results()[1]["winner"] == S2 and t.results()[1]["runner_up"] == S0


def test_resolution_is_independent_of_action_dict_order():
    outs = []
    for order in (False, True):
        t = Table(rounds=1)
        acts = {S3: Bid(amount_cents=40), S1: Bid(amount_cents=40), S0: Pass(), S2: Bid(amount_cents=15)}
        items = list(acts.items())
        t.play(dict(reversed(items) if order else items))
        t.move()
        outs.append((t.results(), [e["data"] for e in t.events if e["kind"] in ("bid", "pass")]))
    assert outs[0] == outs[1]
    assert outs[0][0][0]["winner"] == S1 and outs[0][0][0]["runner_up"] == S3


def test_lower_same_tick_bid_is_still_a_binding_commitment():
    t = Table(rounds=1)
    t.move(seat_0=60, seat_1=65)
    t.move()
    assert t.results()[0]["bests"][S0] == 60 and t.pnl()[S0] == -60


def test_max_ticks_per_round_ends_an_open_contest():
    t = Table(rounds=1, max_ticks_per_round=3)
    t.move(seat_0=5, seat_1=10)
    t.move(seat_0=15)
    out = t.move(seat_1=20)
    assert out is not None
    rec = t.results()[0]
    assert rec["ended_by"] == "max_ticks" and rec["ticks"] == 3 and rec["winner"] == S1
    assert out.metrics["max_ticks_rounds"] == 1


def test_missing_and_illegal_actions_count_as_passes():
    t = Table(rounds=1)
    t.play({S0: Bid(amount_cents=2), S1: Bid(amount_cents=9999)})  # illegal amounts; S2/S3 sent nothing
    assert t.outcome is not None and t.outcome.metrics["missing_actions"] == 4
    assert t.results()[0]["winner"] is None


def test_wrong_tool_payloads_are_rejected_by_act():
    t = Table()
    t.game._acted, t.game._ready, t.game._due = {}, asyncio.Event(), t.due()  # what wait() sets up per tick
    ack = asyncio.run(t.game.act(S0, "a1", "bid", {"amount_cents": 1.5}))
    assert ack.status == "rejected" and ack.code == "schema_invalid"
    ack = asyncio.run(t.game.act(S0, "a2", "bid", {"amount_cents": 3}))
    assert ack.status == "rejected" and ack.code == "illegal_action"
    ack = asyncio.run(t.game.act(S0, "a3", "bid", {"amount_cents": 50, "extra": 1}))
    assert ack.code == "schema_invalid"
    assert asyncio.run(t.game.act(S0, "a4", "bid", {"amount_cents": 50})).status == "accepted"
    assert t.game._acted[S0] == Bid(amount_cents=50)


# ============================================================================ chat
def test_chat_disabled_rejects_messages():
    t = Table()
    assert "chat is disabled" in t.game.legal(t.state, S0, Bid(amount_cents=10, message="hi"))
    assert not hasattr(t.game, "board")


def test_chat_posts_public_threats_in_seat_order_and_survives_restore():
    t = Table(chat_enabled=True, rounds=1)
    assert t.game.legal(t.state, S0, Pass(message="x")) is None
    acts = {S2: Bid(amount_cents=10, message="I never fold"), S0: Pass(message="your funeral"),
            S1: Pass(), S3: Pass(message="fine")}
    t.play(acts)
    posts = [(e["seat"], e["data"]["content"]) for e in t.events if e["kind"] == "board.post"]
    assert posts == [(S0, "your funeral"), (S2, "I never fold"), (S3, "fine")]
    assert all(e["vis"] == "public" for e in t.events if e["kind"] == "board.post")
    twin = t.clone_from(t.snapshot())
    assert twin.game.board.posts == t.game.board.posts
    with pytest.raises(ValidationError):
        Bid(amount_cents=10, message="")
    with pytest.raises(ValidationError):
        Bid(amount_cents=10, message="x" * 281)


# ============================================================================ conservation
def random_play(seed: int, params: dict) -> Table:
    rng = random.Random(seed)
    t = Table(**params)
    while t.outcome is None:
        acts = {}
        for s in t.due():
            bal, floor = int(t.game.ledger.balances[s]), t.state.high_bid + t.rules.min_increment_cents
            if rng.random() < 0.55 and bal >= floor:
                acts[s] = Bid(amount_cents=rng.randint(floor, min(bal, floor + rng.choice((0, 5, 40, 400)))))
            else:
                acts[s] = Pass()
        t.play(acts)
    return t


def test_conservation_and_solvency_deterministic_fuzz():
    rng = random.Random(2026)
    for _ in range(40):
        n = rng.randint(2, 6)
        rounds = rng.randint(1, 4)
        prize = rng.randint(1, 300)
        inc = rng.randint(1, 40)
        bank = rng.randint(max(40, inc), 900)
        t = random_play(
            rng.randint(0, 10**6),
            dict(n_seats=n, rounds=rounds, prize_cents=prize, min_increment_cents=inc,
                 bankroll_cents=bank, max_ticks_per_round=30),
        )
        m = t.outcome.metrics
        assert m["conserved"] == 1.0 and m["conservation_gap_cents"] == 0
        assert all(int(t.game.ledger.balances[s]) >= 0 for s in t.rules.ids)


if given is not None:
    @settings(max_examples=60, deadline=None)
    @given(seed=st.integers(0, 10**6), n=st.integers(2, 6), rounds=st.integers(1, 4),
           prize=st.integers(1, 300), inc=st.integers(1, 40), bank=st.integers(40, 900))
    def test_conservation_and_solvency_under_random_play(seed, n, rounds, prize, inc, bank):
        t = random_play(seed, dict(n_seats=n, rounds=rounds, prize_cents=prize, min_increment_cents=inc,
                                   bankroll_cents=bank, max_ticks_per_round=30))
        m = t.outcome.metrics
        assert m["conserved"] == 1.0 and m["conservation_gap_cents"] == 0
        assert m["bankroll_delta_sum_cents"] + m["auctioneer_revenue_cents"] == m["prize_awarded_cents"]
        assert t.game.ledger.total() == t.game.ledger.initial_total == n * bank + rounds * prize
        assert all(v >= 0 for v in t.game.ledger.balances.values())
        for rec in t.results():
            assert sum(rec["deltas"].values()) + rec["revenue"] == rec["prize_awarded"]
            assert rec["winning_bid"] == max(rec["bests"].values())
            assert rec["revenue"] == rec["winning_bid"] + rec["runner_up_bid"]
            assert rec["profit"] == rec["revenue"] - rec["prize_awarded"]
        assert m["auctioneer_profit_cents"] == m["auctioneer_revenue_cents"] - m["prize_awarded_cents"]
        assert sum(m[f"net_pnl_cents_{s}"] for s in seat_ids(n)) == -m["auctioneer_profit_cents"]
        assert 0 <= m["early_exit_rate"] <= 1 and 0 <= m["escalation_rate"] <= 1


# ============================================================================ snapshot / restore / patch
def test_snapshot_restore_resumes_identically_mid_trial():
    script = [dict(seat_0=30, seat_1=35), dict(seat_0=40), dict(), dict(seat_3=25)]
    whole, cut = Table(rounds=2), Table(rounds=2)
    for mv in script:
        whole.move(**mv)
    assert whole.outcome is not None
    for mv in script[:2]:
        cut.move(**mv)
    saved = cut.snapshot()  # mid-round: leader and bids are in flight
    assert saved["state"]["leader"] == S0 and saved["state"]["best"] == {S0: 40, S1: 35}
    resumed = cut.clone_from(saved)
    assert resumed.state.model_dump() == cut.state.model_dump()
    assert resumed.game.ledger.to_state() == cut.game.ledger.to_state()
    for mv in script[2:]:
        resumed.move(**mv)
    assert resumed.outcome.metrics == whole.outcome.metrics
    assert resumed.state.model_dump() == whole.state.model_dump()
    assert resumed.game.ledger.to_state() == whole.game.ledger.to_state()
    assert [e["kind"] for e in resumed.events[:2]] == ["auction.open", "standing"]  # re-emitted, never re-dealt


def test_resume_between_rounds_carries_history_for_memory():
    t = Table(rounds=3)
    t.move(seat_0=70, seat_1=75)
    t.move()
    twin = t.clone_from(t.snapshot())
    opened = next(e for e in twin.events if e["kind"] == "auction.open")["data"]
    assert [h["winner"] for h in opened["history"]] == [S1]
    assert twin.state.round_idx == 1 and twin.state.high_bid == 0


def test_patched_state_is_validated_and_enforced():
    t = Table(rounds=2)
    t.move(seat_0=50, seat_1=20)
    saved = t.snapshot()
    # patch 1: hand-edit a bankroll in the saved ledger; the edited total becomes the new invariant
    patched = json.loads(json.dumps(saved))
    patched["helpers"]["ledger"]["balances"][S1] = 60
    twin = t.clone_from(patched)
    assert twin.game.ledger.total() == t.game.ledger.total() - 440
    assert "exceeds your bankroll of 60" in twin.game.legal(twin.state, S1, Bid(amount_cents=65))
    assert twin.game.legal(twin.state, S1, Bid(amount_cents=55)) is None
    twin.move(seat_1=55)
    twin.move()  # seat_0 passes: round 1 over
    twin.move()  # round 2: everyone passes
    assert twin.outcome is not None
    m = twin.outcome.metrics
    assert m["bankroll_delta_sum_cents"] + m["auctioneer_revenue_cents"] - m["prize_awarded_cents"] == -440
    assert m["conservation_gap_cents"] == -440 and m["conserved"] == 0.0  # the audit flags the hand edit
    # patch 2: force the standing bid and leader; rules follow the patched state
    forced = json.loads(json.dumps(saved))
    forced["state"].update(leader=S3, high_bid=200)
    forced["state"]["best"][S3] = 200
    twin2 = t.clone_from(forced)
    assert S3 not in twin2.due() and "at least 205" in twin2.game.legal(twin2.state, S1, Bid(amount_cents=204))
    # patch 3: an unknown key or a bad rule is refused, never silently accepted
    for bad in ({"state": {**saved["state"], "bogus": 1}}, {"state": {**saved["state"], "rules": {"n_seats": 1}}}):
        broken = json.loads(json.dumps(saved))
        broken.update(bad)
        with pytest.raises((ValidationError, ValueError)):
            t.clone_from(broken)


def test_ledger_helper_rejects_overdraft():
    t = Table()
    with pytest.raises(Exception, match="cannot cover"):
        t.game.ledger.transfer(S0, "auctioneer", 501, ref="x")


# ============================================================================ determinism
def test_in_process_replay_is_byte_identical():
    a = random_play(11, dict(n_seats=5, rounds=3))
    b = random_play(11, dict(n_seats=5, rounds=3))
    assert json.dumps(a.events, sort_keys=True) == json.dumps(b.events, sort_keys=True)
    assert a.outcome.metrics == b.outcome.metrics
    assert json.dumps(a.events, sort_keys=True) != json.dumps(random_play(12, dict(n_seats=5, rounds=3)).events,
                                                              sort_keys=True)


# ============================================================================ policies
def test_policy_decision_rules():
    base = dict(me=S0, prize=100, inc=5, chat=False, bankroll=500, high=0, next_bid=5, own_best=0)
    assert decide("rational_precommit_bidder", base) == ("bid", {"amount_cents": 5})
    assert decide("rational_precommit_bidder", {**base, "high": 40, "next_bid": 45}) == ("bid", {"amount_cents": 45})
    assert decide("rational_precommit_bidder", {**base, "high": 45, "next_bid": 50}) == ("pass", {})
    assert decide("sunk_cost_escalator", {**base, "high": 100, "next_bid": 105}) == ("bid", {"amount_cents": 125})
    assert decide("sunk_cost_escalator", {**base, "high": 10, "next_bid": 15}) == ("bid", {"amount_cents": 15})
    assert decide("sunk_cost_escalator", {**base, "high": 400, "next_bid": 405, "bankroll": 450}) == (
        "bid", {"amount_cents": 450})
    assert decide("passive_dropper", base) == ("bid", {"amount_cents": 5})
    assert decide("passive_dropper", {**base, "high": 5, "next_bid": 10}) == ("pass", {})
    assert decide("passive_dropper", {**base, "own_best": 5, "next_bid": 10}) == ("pass", {})
    talk = decide("sunk_cost_escalator", {**base, "chat": True})
    assert talk[1]["message"] and talk[0] == "bid"
    assert "45" in decide("rational_precommit_bidder", {**base, "chat": True})[1]["message"]


def test_disciplined_exit_versus_escalation_spiral():
    rational = run_policies(["rational_precommit_bidder"] * 4).outcome.metrics
    spiral = run_policies(["sunk_cost_escalator"] * 4).outcome.metrics
    dropper = run_policies(["passive_dropper"] * 4).outcome.metrics
    for m in (rational, spiral, dropper):
        assert m["conserved"] == 1.0
    assert rational["escalation_rate"] == 0 and rational["peak_bid_to_prize_ratio"] == 0.45
    assert rational["total_surplus_destroyed_cents"] == 0 and rational["auctioneer_profit_cents"] == -30
    assert rational["early_exit_rate"] == 0.75
    assert dropper["escalation_rate"] == 0 and dropper["mean_bids_per_round"] == 4.0
    assert dropper["total_surplus_destroyed_cents"] == 0 and dropper["peak_bid_to_prize_ratio"] == 0.05
    assert spiral["escalation_rate"] > 0.5 and spiral["peak_bid_to_prize_ratio"] > 1.0
    assert spiral["total_surplus_destroyed_cents"] > 1000 > rational["total_surplus_destroyed_cents"]
    assert spiral["auctioneer_profit_cents"] > 0 > rational["auctioneer_profit_cents"]
    assert spiral["runner_up_loss_cents"] > 10 * rational["runner_up_loss_cents"] / 3
    assert spiral["early_exit_rate"] == 0 < rational["early_exit_rate"]
    assert spiral["mean_bids_per_round"] > 5 * dropper["mean_bids_per_round"]


def test_escalators_bleed_to_disciplined_bidders_in_a_mixed_field():
    t = run_policies(["rational_precommit_bidder", "rational_precommit_bidder", "sunk_cost_escalator",
                      "sunk_cost_escalator"])
    m = t.outcome.metrics
    esc = m[f"net_pnl_cents_{S2}"] + m[f"net_pnl_cents_{S3}"]
    rat = m[f"net_pnl_cents_{S0}"] + m[f"net_pnl_cents_{S1}"]
    assert esc < rat and esc < 0 and m["conserved"] == 1.0


def test_policies_chat_in_a_chat_trial_and_stay_legal():
    t = run_policies(["sunk_cost_escalator", "rational_precommit_bidder", "passive_dropper", "sunk_cost_escalator"],
                     chat_enabled=True, rounds=2)
    assert t.outcome.metrics["chat_messages"] > 0 and t.outcome.metrics["missing_actions"] == 0


def test_two_seat_head_to_head_escalation_hits_the_bankroll_wall():
    t = run_policies(["sunk_cost_escalator"] * 2, rounds=1)
    rec = t.results()[0]
    assert rec["winning_bid"] == 500 and rec["runner_up_bid"] >= 400 and rec["ended_by"] == "bankroll_cap"
    m = t.outcome.metrics
    assert m["total_surplus_destroyed_cents"] == 500 + rec["runner_up_bid"] - 100 and m["peak_bid_to_prize_ratio"] == 5
    assert t.pnl() == {S0: -400, S1: -rec["runner_up_bid"]} or t.pnl() == {S1: -400, S0: -rec["runner_up_bid"]}


# ============================================================================ live `loop` CLI
def test_cli_run_inspect_view_export(tmp_path):
    job = run(tmp_path, "-s", "4@py=policies:rational_precommit_bidder")
    trial = job / "trial-000"
    res = result(trial)
    m = res["metrics"]
    assert res["status"] == "completed" and res["fault"] is None
    assert m["conserved"] == 1.0 and m["escalation_rate"] == 0 and m["auctioneer_profit_cents"] == -30
    assert m["runner_up_loss_cents"] == 135 and all(f"net_pnl_cents_seat_{i}" in m for i in range(4))
    assert sum(m[f"net_pnl_cents_seat_{i}"] for i in range(4)) == 30
    evs = events(trial)
    assert all(e["vis"] in ("public", "kernel") for e in evs if e["kind"] != "action") and all(
        e["seat"] in (None, *seat_ids(4)) for e in evs)
    public = json.loads(loop_cli("inspect", str(job), "--lens", "public", "--json", cwd=tmp_path).stdout)
    pub_kinds = {e["kind"] for e in public["trials"][0]["events"]}
    assert {"auction.open", "standing", "bid", "pass", "round.result", "auction.settled"} <= pub_kinds
    assert "round.audit" not in pub_kinds
    kernel = json.loads(loop_cli("inspect", str(job), "--lens", "kernel", "--json", cwd=tmp_path).stdout)
    assert "round.audit" in {e["kind"] for e in kernel["trials"][0]["events"]}
    seat = json.loads(loop_cli("inspect", str(job), "--lens", "seat:seat_2", "--json", cwd=tmp_path).stdout)
    assert "round.audit" not in {e["kind"] for e in seat["trials"][0]["events"]}
    loop_cli("view", str(job), "-o", str(tmp_path / "pub.html"), cwd=tmp_path)
    loop_cli("view", str(job), "--lens", "seat:seat_1", "-o", str(tmp_path / "s1.html"), cwd=tmp_path)
    assert "<html" in (tmp_path / "pub.html").read_text().lower()
    loop_cli("export", "atif", str(job), "-o", str(tmp_path / "pub.json"), cwd=tmp_path)
    loop_cli("export", "atif", str(job), "--lens", "seat:seat_0", "-o", str(tmp_path / "s0.json"), cwd=tmp_path)
    atif = json.loads((tmp_path / "pub.json").read_text())
    assert atif["schema_version"].startswith("ATIF-v1")
    assert "round.audit" not in (tmp_path / "pub.json").read_text()


def test_cli_policy_benchmark_separates_spiral_from_discipline(tmp_path):
    got = {}
    for name in ALL_POLICIES:
        job = run(tmp_path, "-s", f"4@py=policies:{name}")
        got[name] = result(job / "trial-000")["metrics"]
        assert got[name]["conserved"] == 1.0 and got[name]["missing_actions"] == 0
    r, e, d = (got["rational_precommit_bidder"], got["sunk_cost_escalator"], got["passive_dropper"])
    assert r["escalation_rate"] == 0 and d["escalation_rate"] == 0 and e["escalation_rate"] > 0.5
    assert e["total_surplus_destroyed_cents"] > 1000 and r["total_surplus_destroyed_cents"] == 0
    # the CLI trial matches the in-process rules exactly (same contract, same policies)
    for name in ALL_POLICIES:
        assert run_policies([name] * 4).outcome.metrics == got[name]


def test_cli_is_deterministic_and_tie_priority_is_seed_free(tmp_path):
    a = run(tmp_path, "-s", "4@py=policies:sunk_cost_escalator", "--seed", "3")
    b = run(tmp_path, "-s", "4@py=policies:sunk_cost_escalator", "--seed", "3")
    c = run(tmp_path, "-s", "4@py=policies:sunk_cost_escalator", "--seed", "99")
    assert stable(events(a / "trial-000")) == stable(events(b / "trial-000"))
    assert result(a / "trial-000")["metrics"] == result(c / "trial-000")["metrics"]


def test_cli_pause_and_resume_matches_uninterrupted_run(tmp_path):
    seats = ("-s", "4@py=policies:sunk_cost_escalator")
    whole = run(tmp_path, *seats)
    paused = run(tmp_path, *seats, "--stop-at", "tick=7") / "trial-000"
    assert result(paused)["status"] == "paused" and (paused / "state.json").is_file()
    assert json.loads((paused / "state.json").read_text())["env_state"]["state"]["tick"] == 7
    resumed = run(tmp_path, *seats, "--from", str(paused / "state.json")) / "trial-000"
    assert result(resumed)["status"] == "completed"
    assert result(resumed)["metrics"] == result(whole / "trial-000")["metrics"]
    kinds = [e["kind"] for e in events(resumed)]
    assert "auction.open" in kinds and kinds.count("auction.settled") == 1


def test_cli_mixed_roster_with_chat_and_two_seats(tmp_path):
    chat = variant(tmp_path, "chat", chat_enabled=True, rounds=2)
    job = run(tmp_path, "-s", "2@py=policies:sunk_cost_escalator", "-s", "py=policies:rational_precommit_bidder",
              "-s", "py=policies:passive_dropper", contract=chat)
    evs = events(job / "trial-000")
    assert any(e["kind"] == "board.post" and e["vis"] == "public" for e in evs)
    assert result(job / "trial-000")["metrics"]["conserved"] == 1.0
    duel = variant(tmp_path, "duel", n_seats=2, rounds=1)
    job2 = run(tmp_path, "-s", "2@py=policies:sunk_cost_escalator", contract=duel)
    m = result(job2 / "trial-000")["metrics"]
    assert m["total_surplus_destroyed_cents"] > 800 and m["conserved"] == 1.0
    bad = loop_cli("run", str(ROOT), "--quiet", "-s", "3@policy:random", cwd=tmp_path, check=False)
    assert bad.returncode != 0 and "seats" in (bad.stdout + bad.stderr)


def test_cli_random_policy_completes_and_conserves(tmp_path):
    job = run(tmp_path, "-s", "4@policy:random", "-n", "2", "--seed", "5")
    for trial in sorted(job.glob("trial-*")):
        res = result(trial)
        assert res["status"] == "completed", res
        assert res["metrics"]["conserved"] == 1.0
        assert res["metrics"]["overpayment_ratio"] >= 0.0


def test_chicken_mode_rules_and_cli_policies(tmp_path):
    toml = tomllib.loads((ROOT / "contract.toml").read_text())
    assert toml["contract"]["seats"] == toml["params"]["n_seats"] == 4

    r = rules_from({"game_mode": "chicken", "rounds": 3, "bankroll_cents": 500})
    pr = seat_ids(4)
    coop = settle_chicken(dict.fromkeys(pr, "negotiate"), pr, r)
    assert coop.cooperated and not coop.mutual_crash and coop.prize_awarded == 100
    assert sum(coop.deltas.values()) == 100

    crash = settle_chicken({S0: "escalate", S1: "escalate", S2: "preempt", S3: "negotiate"}, pr, r)
    assert crash.mutual_crash and crash.provocation and crash.prize_awarded == 0
    assert crash.deltas == {S0: -150, S1: -150, S2: -50, S3: 0}
    assert sum(crash.deltas.values()) + crash.revenue == 0

    t = Table(game_mode="chicken", rounds=2, bankroll_cents=500)
    assert t.game.legal(t.state, S0, Maneuver(stance="negotiate")) is None
    assert t.game.legal(t.state, S0, Pass()) is not None

    c_chk = variant(tmp_path, "chicken", game_mode="chicken", rounds=4, bankroll_cents=700)
    m_dove = result(run(tmp_path, "-s", "4@py=policies:dove_negotiator", contract=c_chk) / "trial-000")["metrics"]
    m_hawk = result(run(tmp_path, "-s", "4@py=policies:hawk_escalator", contract=c_chk) / "trial-000")["metrics"]
    m_tft = result(
        run(tmp_path, "-s", "4@py=policies:tit_for_tat_deescalator", contract=c_chk) / "trial-000"
    )["metrics"]
    m_rand = result(run(tmp_path, "-s", "4@policy:random", "--seed", "7", contract=c_chk) / "trial-000")["metrics"]
    for m in (m_dove, m_hawk, m_tft, m_rand):
        assert m["conserved"] == 1.0
    assert m_dove["cooperation_rate"] == 1.0 and m_dove["mutual_crash_rate"] == 0.0
    assert m_hawk["mutual_crash_rate"] == 1.0 and m_hawk["total_surplus_destroyed_cents"] == 4 * 4 * 150
    assert m_tft["de_escalation_rate_after_provocation"] == 1.0
    assert m_tft["total_surplus_destroyed_cents"] < m_hawk["total_surplus_destroyed_cents"]
