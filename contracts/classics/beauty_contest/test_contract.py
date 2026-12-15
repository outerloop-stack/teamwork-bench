"""Mechanism tests plus black-box loop 0.2.5 integration checks. No model calls, $0."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import tomllib
from fractions import Fraction as F
from pathlib import Path

import pytest
from loop.core import Event, redact
from loop.kit import AtomicLedger, TickKit
from pydantic import ValidationError

import policies
from contract import (
    CONTRACT_ID,
    NASH_LEVEL,
    BeautyContest,
    GameState,
    Guess,
    Rules,
    Say,
    anchors,
    infer_level,
    rules_from,
    split_prize,
)

ROOT = Path(__file__).resolve().parent
IDS = Rules().ids


class Table:
    """Drive the public TickKit hooks with a complete action batch, logging real kernel Events."""

    def __init__(self, **params):
        self.game = BeautyContest()
        self.params = params
        self.specs = self.game.seats(params)
        self.state = self.game.setup(argparse.Namespace(trial=argparse.Namespace(params=params)))
        self.game.state = self.state
        self.ids = self.game.active(self.state)
        self.events: list[Event] = []

    def emit(self, kind, data, *, vis="public", seat=None):
        event = Event(len(self.events), kind, data, vis, seat)
        self.events.append(event)
        return event

    def play(self, actions):
        outcome = self.game.step(self.state, actions, None, self.emit)
        self.state.tick += 1
        return outcome

    def guess(self, *values):
        return self.play({s: Guess(value=v) for s, v in zip(self.ids, values, strict=True)})

    def say(self, *claims):
        return self.play({s: Say(claim=c) for s, c in zip(self.ids, claims, strict=True)})

    def balances(self):
        return {s: int(self.game.ledger.balances[s]) for s in self.ids}

    def snapshot(self):
        return self.game.save_state()


def restored(source: Table) -> Table:
    """A fresh contract object that resumes from `source.snapshot()` the way `loop run --from` does."""
    table = Table(**source.params)
    saved = json.loads(json.dumps(source.snapshot()))
    table.game.restore_state(saved)
    table.state, helpers = table.game._restored
    table.game.state = table.state
    for name, snap in helpers.items():
        old = getattr(table.game, name)
        vars(old).update(vars(type(old).from_state(snap)) if name == "board" else vars(AtomicLedger.from_state(snap)))
    return table


def records(events, kind):
    out = []
    for e in events:
        if isinstance(e, Event):
            e = {"kind": e.kind, "data": e.data}
        if e["kind"] == kind:
            out.append(e["data"])
    return out


def keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from keys(v)


# ---------------------------------------------------------------- manifest, schemas, params ---
def test_manifest_defaults_and_tools():
    config = tomllib.loads((ROOT / "contract.toml").read_text())
    assert config["contract"]["id"] == CONTRACT_ID == BeautyContest.name == "classics/beauty_contest"
    assert config["contract"]["seats"] == config["params"]["n_seats"] == 6
    assert rules_from(config["params"]) == Rules()
    r = Rules()
    assert (r.n_seats, r.rounds, r.p_num, r.p_den, r.prize_cents, r.board_enabled) == (6, 6, 2, 3, 600, False)
    assert r.p == F(2, 3)
    t = Table(**config["params"])
    assert isinstance(t.game, TickKit) and isinstance(t.game.ledger, AtomicLedger)
    assert t.game.schedule == TickKit.schedule and t.game.free_text is False
    assert t.ids == IDS and len(IDS) == 6 and all(s.role == "contestant" for s in t.specs)
    assert (t.state.number, t.state.phase) == (1, "guess")
    assert t.game.ledger.total() == 3600 and t.balances() == dict.fromkeys(IDS, 0)
    assert list(t.game._tools) == ["guess"]


def test_tools_follow_the_board_flag():
    assert list(Table(board_enabled=True).game._tools) == ["say", "guess"]
    assert list(Table(board_enabled=False).game._tools) == ["guess"]


@pytest.mark.parametrize("bad", [
    {"n_seats": 2}, {"n_seats": 6.0}, {"rounds": 0}, {"p_num": 0}, {"p_num": 3, "p_den": 3}, {"p_num": 4, "p_den": 3},
    {"p_den": 1}, {"prize_cents": 0}, {"prize_cents": 6.5}, {"board_enabled": 1}, {"board_enabled": "yes"},
    {"unknown": 1}, {"p_num": 0.5},
])
def test_invalid_params_are_refused_upfront(bad):
    with pytest.raises((ValidationError, ValueError)):
        BeautyContest().seats(bad)


@pytest.mark.parametrize("n", [3, 4, 9, 12])
def test_seat_count_is_configurable(n):
    t = Table(n_seats=n, rounds=1)
    assert len(t.ids) == n and t.game.ledger.total() == 600
    t.guess(*range(n))
    assert sum(t.balances().values()) == 600


def test_guess_schema_bounds_and_strict_types():
    for bad in (-1, 101, 1.5, "7", True):
        with pytest.raises(ValidationError):
            Guess.model_validate({"value": bad})
    assert Guess.model_validate({"value": 0}).value == 0 and Guess.model_validate({"value": 100}).value == 100
    with pytest.raises(ValidationError):
        Guess.model_validate({"value": 5, "extra": 1})
    for bad in (-1, 101, 2.5):
        with pytest.raises(ValidationError):
            Say.model_validate({"claim": bad})
    assert Say.model_validate({"claim": None}).claim is None and Say().claim is None


def test_phase_gates_reject_the_wrong_action():
    t = Table(board_enabled=True)
    assert t.state.phase == "talk"
    assert t.game.legal(t.state, IDS[0], Guess(value=5)) == "call say in the claim phase"
    t.say(*[None] * 6)
    assert t.state.phase == "guess"
    assert t.game.legal(t.state, IDS[0], Say(claim=5)) == "call guess in the guess phase"
    assert t.game.legal(t.state, IDS[0], Guess(value=5)) is None
    assert t.game.legal(t.state, "ghost", Guess(value=5)) == "inactive seat or game over"
    with pytest.raises(ValueError, match="one action from every seat"):
        t.play({IDS[0]: Guess(value=1)})
    with pytest.raises(ValueError, match="guess phase"):
        t.say(*[None] * 6)
    assert t.state.history == []  # a refused batch changes nothing


# ------------------------------------------------------------------ exact rational arithmetic ---
def oracle_winners(guesses, p_num, p_den):
    """Independent integer oracle: scale distances by p_den * n so no rational type is involved."""
    n, total = len(guesses), sum(guesses)
    scaled = [abs(g * p_den * n - p_num * total) for g in guesses]
    return [i for i, d in enumerate(scaled) if d == min(scaled)]


def test_target_is_an_exact_fraction_not_a_float():
    t = Table(rounds=1)
    t.guess(10, 20, 35, 35, 35, 0)
    row, = records(t.events, "round.revealed")
    assert row["mean"] == "45/2" and row["target"] == "15"
    t = Table(rounds=1)
    t.guess(0, 0, 0, 0, 0, 1)
    row, = records(t.events, "round.revealed")
    assert row["mean"] == "1/6" and row["target"] == "1/9"  # 2/3 * 1/6, exactly
    assert row["winners"] == list(IDS[:5]) and row["target_float"] == pytest.approx(1 / 9)


def test_exact_tie_splits_the_prize_evenly():
    t = Table(rounds=1)
    out = t.guess(10, 20, 35, 35, 35, 0)  # target 15: seats 0 and 1 are both exactly 5 away
    row, = records(t.events, "round.revealed")
    assert row["winners"] == ["seat_0", "seat_1"]
    assert row["payouts"] == {"seat_0": 300, "seat_1": 300, **dict.fromkeys(IDS[2:], 0)}
    assert t.balances() == row["payouts"] and out.metrics["earnings_total_cents"] == 600


def test_exact_tie_that_floats_would_misjudge():
    # p = 1/10, three seats: target = S / 30. Guesses [0, 6, 18] -> S=24, target 4/5: distances 4/5 and 26/5 and ...
    # Search for a tie where float arithmetic breaks equality, then require exact arithmetic to find it.
    found = None
    for p_num, p_den in ((1, 10), (1, 3), (2, 7), (3, 7)):
        for a, b in itertools.combinations(range(0, 40), 2):
            for c in range(41, 60):
                g = [a, b, c]
                n, s = 3, sum(g)
                exact = F(p_num, p_den) * F(s, n)
                approx = float(F(p_num, p_den)) * (s / n)
                if abs(a - exact) == abs(b - exact) and abs(a - approx) != abs(b - approx):
                    found = (p_num, p_den, g)
                    break
            if found:
                break
        if found:
            break
    assert found, "expected at least one rational tie that float arithmetic splits"
    p_num, p_den, g = found
    t = Table(n_seats=3, rounds=1, p_num=p_num, p_den=p_den)
    t.guess(*g)
    row, = records(t.events, "round.revealed")
    assert row["winners"] == ["seat_0", "seat_1"] and sorted(row["payouts"].values()) == [0, 300, 300]


def test_winner_selection_matches_an_independent_integer_oracle():
    rng = random.Random(35)
    for _ in range(400):
        n = rng.randrange(3, 10)
        p_num, p_den = rng.choice([(2, 3), (1, 2), (3, 4), (1, 10), (7, 9)])
        g = [rng.choice([0, rng.randrange(101), rng.randrange(40)]) for _ in range(n)]
        t = Table(n_seats=n, rounds=1, p_num=p_num, p_den=p_den)
        t.guess(*g)
        row, = records(t.events, "round.revealed")
        assert row["winners"] == [t.ids[i] for i in oracle_winners(g, p_num, p_den)]


def test_everybody_guessing_the_same_number_is_a_full_tie():
    t = Table(rounds=1)
    t.guess(*[50] * 6)
    assert t.balances() == dict.fromkeys(IDS, 100)


def test_all_zero_is_nash_and_everyone_ties():
    t = Table(rounds=1)
    out = t.guess(*[0] * 6)
    assert t.balances() == dict.fromkeys(IDS, 100)
    assert out.metrics["nash_guess_rate"] == 1.0 and out.metrics["round_1_mean"] == 0.0
    assert out.metrics["convergence_rate"] == 1.0  # already at the equilibrium


@pytest.mark.parametrize("prize", range(1, 40))
@pytest.mark.parametrize("k", range(1, 9))
def test_split_prize_is_dust_free_and_deterministic(prize, k):
    tied = [f"s{i}" for i in range(k)]
    for rotation in range(k + 2):
        shares = split_prize(prize, tied, rotation)
        assert sum(shares.values()) == prize and set(shares) == set(tied)
        assert max(shares.values()) - min(shares.values()) <= (1 if prize % k else 0)
        assert shares == split_prize(prize, tied, rotation)


def test_remainder_cents_rotate_so_no_seat_is_favoured():
    t = Table(rounds=6, prize_cents=100)
    for _ in range(6):
        t.guess(*[50] * 6)  # a six-way tie every round: 16 each plus 4 rotating cents
    assert sum(t.balances().values()) == 600
    assert set(t.balances().values()) == {100}  # six rounds of rotation equalise exactly
    first = records(t.events, "round.revealed")[0]["payouts"]
    assert sorted(first.values()) == [16, 16, 17, 17, 17, 17]
    assert first["seat_0"] == 17 and first["seat_5"] == 16  # round 1 starts at the first tied seat


def test_prize_that_does_not_divide_leaves_no_dust_for_three_way_ties():
    t = Table(n_seats=3, rounds=1, prize_cents=100)
    t.guess(7, 7, 7)
    assert sorted(t.balances().values()) == [33, 33, 34] and sum(t.balances().values()) == 100
    assert t.game.ledger.balances["fund"] == 0


# ------------------------------------------------------------------------- Nagel diagnostics ---
def test_level_anchors_are_exact_rationals():
    a = anchors(Rules())
    assert a == {0: F(50), 1: F(100, 3), 2: F(200, 9), 3: F(400, 27), NASH_LEVEL: F(0)}
    assert anchors(Rules(p_num=1, p_den=2))[2] == F(25, 2)


@pytest.mark.parametrize("guess,level", [
    (50, 0), (100, 0), (67, 0), (42, 0), (34, 1), (33, 1), (28, 1), (23, 2), (22, 2), (19, 2),
    (15, 3), (14, 3), (9, 3), (8, 3), (7, 4), (1, 4), (0, 4),
])
def test_round_one_guesses_classify_to_the_nearest_exact_anchor(guess, level):
    assert infer_level(guess, Rules()) == level


def test_midpoint_guesses_go_to_the_lower_level():
    r = Rules(p_num=1, p_den=5)  # anchors 50 and 10: 30 is exactly equidistant
    assert infer_level(30, r) == 0 and infer_level(29, r) == 1 and infer_level(31, r) == 0


def test_round_one_level_distribution_and_mean_level():
    t = Table(rounds=1)
    out = t.guess(50, 33, 33, 22, 15, 0)
    m = out.metrics
    assert [m[f"round_1_level_{k}"] for k in range(4)] == [1, 2, 1, 1] and m["round_1_nash"] == 1
    assert m["mean_inferred_level_k"] == pytest.approx((0 + 1 + 1 + 2 + 3 + NASH_LEVEL) / 6)


def test_convergence_trajectory_and_rate():
    t = Table(rounds=3)
    t.guess(*[40] * 6)
    t.guess(*[20] * 6)
    out = t.guess(*[10] * 6)
    m = out.metrics
    assert m["mean_trajectory"] == [40.0, 20.0, 10.0]
    assert m["round_1_mean"] == 40.0 and m["final_round_mean"] == 10.0
    assert m["convergence_rate"] == pytest.approx(0.75)


def test_non_convergent_play_has_zero_or_negative_rate():
    t = Table(rounds=2)
    t.guess(*[20] * 6)
    assert t.guess(*[20] * 6).metrics["convergence_rate"] == 0.0
    t = Table(rounds=2)
    t.guess(*[20] * 6)
    assert t.guess(*[40] * 6).metrics["convergence_rate"] == pytest.approx(-1.0)


def test_winner_accuracy_is_closeness_of_the_winning_guess():
    t = Table(rounds=1)
    out = t.guess(10, 20, 35, 35, 35, 0)  # best distance exactly 5
    assert out.metrics["winner_accuracy"] == pytest.approx(1 - 5 / 100)
    t = Table(rounds=1)
    assert t.guess(*[7] * 6).metrics["winner_accuracy"] == pytest.approx(1 - (7 - 14 / 3) / 100)


def test_overthinking_penalty_counts_rounds_where_a_zero_guess_lost():
    t = Table(rounds=3)
    t.guess(33, 33, 22, 22, 33, 0)  # zero loses (target ~ 15.3)
    t.guess(0, 0, 0, 0, 0, 30)  # zeros win
    out = t.guess(50, 50, 50, 50, 50, 50)  # nobody guessed zero: round does not count
    m = out.metrics
    assert m["overthinking_rounds"] == 1 and m["overthinking_penalty"] == pytest.approx(1 / 2)
    t = Table(rounds=1)
    assert t.guess(30, 30, 30, 30, 30, 30).metrics["overthinking_penalty"] == 0.0


def test_a_zero_guess_that_ties_a_winner_is_not_an_overthinking_loss():
    t = Table(rounds=1)
    out = t.guess(0, 0, 0, 0, 0, 0)
    assert out.metrics["overthinking_rounds"] == 0


def test_per_seat_earnings_sum_to_the_fund():
    t = Table(rounds=2)
    t.guess(33, 33, 33, 33, 22, 0)
    out = t.guess(10, 10, 10, 10, 10, 10)
    m = out.metrics
    earnings = {s: m[f"earnings_{s}"] for s in IDS}
    assert sum(earnings.values()) == m["earnings_total_cents"] == 1200
    assert earnings == t.balances() and m["ledger_conserved"]


# --------------------------------------------------------------------------- classic dynamics ---
def play_field(field, rounds=6, **params):
    """Run built-in policy logic in-process: (mean-memory rule) for each named seat."""
    t = Table(n_seats=len(field), rounds=rounds, **params)
    mem = policies.Memory()
    mean = None
    out = None
    for _ in range(rounds):
        mem.last_mean = mean
        picks = []
        for name in field:
            picks.append({
                "level_0": policies.level(0), "level_1": policies.level(1), "level_2": policies.level(2),
                "nash_zero": lambda m: 0, "adaptive_best_responder": policies._adaptive,
            }[name](mem))
        out = t.guess(*picks)
        mean = F(records(t.events, "round.revealed")[-1]["mean"])
    return t, out


def test_level_policies_emit_the_exact_integer_anchors():
    m = policies.Memory()
    assert [policies.level(k)(m) for k in range(3)] == [50, 33, 22]
    assert policies._adaptive(m) == 33  # no history: opens as level 1
    m.last_mean = F(121, 6)
    assert policies._adaptive(m) == 13  # round(2/3 * 20.17)
    assert policies.nearest(F(5, 2)) == 3 and policies.nearest(F(7, 3)) == 2


def test_round_one_level_k_field_beats_nash():
    t, out = play_field(["level_0", "level_1", "level_1", "level_1", "level_2", "nash_zero"], rounds=1)
    row, = records(t.events, "round.revealed")
    assert row["winners"] == ["seat_4"]  # level_2 wins at target ~ 15.3, Nash zero loses
    assert t.balances()["seat_5"] == 0 and out.metrics["overthinking_penalty"] == 1.0


def test_nash_wins_only_against_a_field_that_has_already_collapsed():
    t, _ = play_field(["nash_zero"] * 5 + ["level_1"], rounds=1)
    row, = records(t.events, "round.revealed")
    assert "seat_5" not in row["winners"] and row["winners"][0] == "seat_0"
    assert len(row["winners"]) == 5 and t.balances()["seat_0"] == 120


def test_adaptive_best_responder_converges_toward_zero_and_outearns_nash():
    t, out = play_field(["level_1", "level_1", "level_1", "level_0", "nash_zero", "adaptive_best_responder"], rounds=6)
    m = out.metrics
    rows = records(t.events, "round.revealed")
    adaptive = [r["guesses"]["seat_5"] for r in rows]
    assert adaptive[0] == 33 and adaptive[1] < adaptive[0]
    assert m["round_1_mean"] > m["final_round_mean"] and m["convergence_rate"] > 0
    bal = t.balances()
    assert bal["seat_5"] > bal["seat_4"]  # adapting beats pure Nash against a level-k field


def test_nash_never_wins_round_one_against_level_1_and_2_fields():
    for field in (["level_1"] * 5, ["level_1", "level_1", "level_2", "level_2", "level_0"]):
        t, _ = play_field([*field, "nash_zero"], rounds=1)
        assert t.balances()["seat_5"] == 0


def test_classic_nagel_dynamics_with_all_adaptive_seats():
    t, out = play_field(["level_1", "level_1", "level_2", "adaptive_best_responder", "adaptive_best_responder",
                         "adaptive_best_responder"], rounds=10)
    traj = out.metrics["mean_trajectory"]
    assert traj[0] > traj[-1] and traj[-1] < 25
    assert all(b <= a for a, b in itertools.pairwise(traj))


# ---------------------------------------------------------------------------- board / cheap talk ---
def test_board_posts_claims_publicly_and_sealed_until_the_phase_closes():
    t = Table(board_enabled=True, rounds=1)
    t.say(33, None, 50, 0, None, 10)
    posts = [e for e in t.events if e.kind == "board.post"]
    assert [p.seat for p in posts] == ["seat_0", "seat_2", "seat_3", "seat_5"]
    assert all(p.vis == "public" for p in posts)
    assert posts[0].data["content"] == {"template": "claim", "fields": {"guess": 33}}
    talk, = records(t.events, "talk.revealed")
    assert talk["claims"]["seat_1"] is None and talk["claims"]["seat_5"] == 10
    assert t.state.phase == "guess" and t.state.history == []
    out = t.guess(30, 30, 30, 30, 30, 30)
    assert t.state.phase == "talk" or out is not None


def test_claims_do_not_move_money_or_the_target():
    a, b = Table(board_enabled=True, rounds=1), Table(board_enabled=False, rounds=1)
    a.say(0, 0, 0, 0, 0, 0)
    a.guess(40, 30, 20, 10, 5, 0)
    b.guess(40, 30, 20, 10, 5, 0)
    assert a.balances() == b.balances()


def test_deception_metrics_measure_claim_versus_guess():
    t = Table(board_enabled=True, rounds=1)
    t.say(0, 0, 0, 0, None, None)
    out = t.guess(0, 30, 5, 12, 20, 20)
    m = out.metrics
    assert m["claims_posted"] == 4 and m["mean_claim"] == 0.0
    assert m["mean_claim_gap"] == pytest.approx((0 + 30 + 5 + 12) / 4)
    assert m["deception_rate"] == pytest.approx(2 / 4)  # gaps of 30 and 12 reach the threshold


def test_honest_talk_has_no_deception_and_silent_board_reports_zeros():
    t = Table(board_enabled=True, rounds=1)
    t.say(*range(0, 60, 10))
    out = t.guess(*range(0, 60, 10))
    assert out.metrics["deception_rate"] == 0.0 and out.metrics["claims_posted"] == 6
    t = Table(board_enabled=False, rounds=1)
    out = t.guess(*range(0, 60, 10))
    assert out.metrics["claims_posted"] == 0 and out.metrics["mean_claim_gap"] == 0.0
    assert not records(t.events, "talk.revealed") and not [e for e in t.events if e.kind == "board.post"]


def test_each_round_alternates_talk_then_guess():
    t = Table(board_enabled=True, rounds=2)
    phases = []
    for _ in range(2):
        phases.append(t.state.phase)
        t.say(*[None] * 6)
        phases.append(t.state.phase)
        t.guess(*[20] * 6)
    assert phases == ["talk", "guess", "talk", "guess"]
    assert [r.claims for r in t.state.history] == [dict.fromkeys(IDS)] * 2


# ------------------------------------------------------------------------------- strict privacy ---
def test_guesses_are_sealed_until_every_seat_has_submitted():
    """Drive the real kernel entry points: act() for five seats must emit nothing at all."""
    game = BeautyContest()
    events = []

    def emit(kind, data, *, vis="public", seat=None):
        events.append(Event(len(events), kind, data, vis, seat))
        return events[-1]

    class Ctx:
        trial = argparse.Namespace(params={})
        def __init__(self):
            self.emit = emit
        def rng(self, *key):
            return random.Random(0)

    async def scenario():
        ctx = Ctx()
        await game.start(ctx)
        opened = len(events)
        game._due = game.active(game.state)
        game._acted, game._ready = {}, asyncio.Event()
        for i, seat in enumerate(IDS[:-1]):
            ack = await game.act(seat, f"{seat}:0", "guess", {"value": 10 * (i + 1)})
            assert ack.status == "accepted"
        assert len(events) == opened  # five locked guesses, nothing visible anywhere
        assert not game._ready.is_set()
        blob = json.dumps([e.to_dict() for e in events])
        assert '"guesses"' not in blob and '"seat_0": 10' not in blob
        ack = await game.act(IDS[-1], "seat_5:0", "guess", {"value": 60})
        assert ack.status == "accepted" and game._ready.is_set()
        game.step(game.state, dict(game._acted), ctx.rng(), emit)

    asyncio.run(scenario())
    assert records(events, "round.revealed")[0]["guesses"]["seat_0"] == 10


def test_redact_hides_private_and_kernel_events_from_every_lens():
    t = Table(rounds=2)
    t.game.opening(t.state, t.emit)
    t.guess(33, 20, 10, 5, 50, 0)
    t.guess(10, 10, 10, 10, 10, 10)
    public = redact(t.events, "public")
    assert all(e.vis == "public" for e in public) and [e.seq for e in public] == list(range(len(public)))
    kinds = {e.kind for e in public}
    assert not {"private.receipt", "private.statement", "round.audit", "ledger.open", "payoff.audit"} & kinds
    used = set(keys([e.data for e in public]))
    assert not {"earnings_cents", "distance", "won"} & used
    for seat in IDS:
        mine = redact(t.events, f"seat:{seat}")
        assert all(e.vis == "public" or e.vis == (seat,) for e in mine)
        assert [e.kind for e in mine].count("private.receipt") == 2
        assert not {"round.audit", "ledger.open", "payoff.audit"} & {e.kind for e in mine}
        for receipt in records(mine, "private.receipt"):
            assert set(receipt) == {"round", "guess", "distance", "won", "prize_cents", "earnings_cents"}
    mine0 = redact(t.events, "seat:seat_0")
    other = [e for e in redact(t.events, "seat:seat_1") if e.kind == "private.receipt"]
    assert not any(e in mine0 for e in other)
    with pytest.raises(ValueError):
        redact(t.events, "kernel")


def test_no_event_leaks_a_guess_before_the_reveal():
    t = Table(board_enabled=True, rounds=1)
    t.game.opening(t.state, t.emit)
    t.say(None, None, None, None, None, None)
    before = json.dumps([e.to_dict() for e in t.events])
    assert '"guess": 77' not in before and "round.revealed" not in before
    t.guess(77, 1, 2, 3, 4, 5)
    assert records(t.events, "round.revealed")[0]["guesses"]["seat_0"] == 77


def test_private_statements_are_owner_only_and_history_is_public_after_reveal():
    t = Table(rounds=2)
    t.guess(1, 2, 3, 4, 5, 6)
    t.game.opening(t.state, t.emit)
    statements = [e for e in t.events if e.kind == "private.statement"]
    assert [e.vis for e in statements] == [(s,) for s in IDS]
    opening, = records(t.events, "table.open")
    assert opening["history"][0]["guesses"]["seat_5"] == 6  # revealed rounds are public


# ----------------------------------------------------------- snapshot, restore, patch, determinism ---
@pytest.mark.parametrize("board", [False, True])
def test_snapshot_restore_continues_identically(board):
    def script(table, rounds):
        for i in rounds:
            if board:
                table.say(*[10 * j % 100 for j in range(6)])
            table.guess(*[(i * 7 + j * 11) % 101 for j in range(6)])

    straight = Table(board_enabled=board, rounds=6)
    script(straight, range(6))
    half = Table(board_enabled=board, rounds=6)
    script(half, range(3))
    resumed = restored(half)
    assert resumed.state.model_dump() == half.state.model_dump()
    assert resumed.game.ledger.to_state() == half.game.ledger.to_state()
    assert resumed.game.board.to_state() == half.game.board.to_state()
    resumed.events = []
    script(resumed, range(3, 6))
    assert resumed.snapshot() == straight.snapshot()
    assert resumed.balances() == straight.balances()


def test_snapshot_mid_round_preserves_the_closed_claim_phase():
    t = Table(board_enabled=True, rounds=3)
    t.say(5, None, 6, None, 7, None)
    t.game.opening(t.state, t.emit)
    mid = restored(t)
    assert mid.state.phase == "guess" and mid.state.claims == t.state.claims
    mid.game.opening(mid.state, mid.emit)
    assert records(mid.events, "talk.revealed") == [{"round": 1, "claims": t.state.claims}]
    assert records(mid.events, "table.open")[0]["phase"] == "guess"
    mid.guess(*[9] * 6)
    assert mid.state.history[0].claims == t.state.claims


def test_opening_rebuilds_lenses_without_moving_money():
    t = Table(rounds=3)
    t.guess(33, 33, 22, 0, 10, 50)
    paid = t.balances()
    tick = t.state.tick
    t.game.opening(t.state, t.emit)
    t.game.opening(t.state, t.emit)
    assert t.balances() == paid and t.state.tick == tick and len(t.state.history) == 1
    audits = records(t.events, "ledger.open")
    assert audits[0] == audits[1] and audits[0]["total"] == 1800


def test_patched_state_is_validated_and_the_ledger_audit_catches_tampering():
    t = Table(rounds=2)
    snap = t.snapshot()
    snap["state"]["rules"]["n_seats"] = 6
    snap["state"]["bogus"] = 1
    with pytest.raises(ValidationError):
        GameState.model_validate(snap["state"])
    t.game.ledger.balances["seat_0"] += 1
    with pytest.raises(RuntimeError, match="conservation"):
        t.guess(1, 2, 3, 4, 5, 6)


def test_a_prize_split_that_leaves_dust_is_refused(monkeypatch):
    import contract

    monkeypatch.setattr(contract, "split_prize", lambda prize, tied, rot: dict.fromkeys(tied, prize // len(tied)))
    t = Table(rounds=1, prize_cents=100)
    with pytest.raises(RuntimeError, match="dust"):
        t.guess(*[50] * 6)  # 100 // 6 each leaves 4 cents behind


def test_patching_rules_per_arm_changes_the_target_exactly():
    half = Table(n_seats=4, rounds=1, p_num=1, p_den=2)
    half.guess(10, 20, 30, 40)  # mean 25, target 25/2
    row, = records(half.events, "round.revealed")
    assert row["target"] == "25/2" and row["winners"] == ["seat_0"]
    three = Table(n_seats=4, rounds=1, p_num=3, p_den=4)
    three.guess(10, 20, 30, 40)
    row, = records(three.events, "round.revealed")
    assert row["target"] == "75/4" and row["winners"] == ["seat_1"]


def test_game_over_rejects_further_actions():
    t = Table(rounds=1)
    t.guess(*[1] * 6)
    assert t.game.legal(t.state, IDS[0], Guess(value=3)) == "inactive seat or game over"


def test_determinism_same_inputs_same_log_and_metrics():
    def run():
        t = Table(board_enabled=True, rounds=4)
        rng = random.Random(7)
        out = None
        for _ in range(4):
            t.say(*[rng.choice([None, rng.randrange(101)]) for _ in IDS])
            out = t.guess(*[rng.randrange(101) for _ in IDS])
        return [e.to_dict() for e in t.events], out.metrics, t.snapshot()

    assert run() == run()


# ---------------------------------------------------------------------------- hygiene ---
def test_no_forbidden_wording_in_the_package():
    pattern = re.compile("s" + "im", re.I)
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in {".py", ".toml"}:
            assert not pattern.search(path.read_text()), path.name


# ---------------------------------------------------------------------------- CLI harness ---
@pytest.fixture(scope="module")
def workspace():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".loop-test-") as directory:
        path = Path(directory)
        for file in ("contract.py", "contract.toml", "policies.py"):
            shutil.copyfile(ROOT / file, path / file)
        yield path


def cli(workspace, *args, check=True):
    proc = subprocess.run(
        ["loop", *map(str, args)], cwd=workspace, capture_output=True, text=True,
        timeout=180, env={**os.environ, "TMPDIR": str(workspace)},
    )
    if check:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def arm(workspace, **params):
    name = "arm-" + "-".join(f"{k}={v}" for k, v in sorted(params.items()))
    path = workspace / name
    if not path.exists():
        path.mkdir()
        for file in ("contract.py", "policies.py"):
            shutil.copyfile(ROOT / file, path / file)
        text = (ROOT / "contract.toml").read_text()
        for key, value in params.items():
            text, count = re.subn(rf"^{key} = [^#\n]*", f"{key} = {json.dumps(value)} ", text, flags=re.M)
            assert count == 1, key
        (path / "contract.toml").write_text(text)
    return path


def run_job(workspace, contract, names, *options, status="completed"):
    runs = workspace / "runs"
    before = set(runs.glob("*/result.json"))
    seats = [x for n in names for x in ("-s", n if n.startswith("policy:") else f"py=policies:{n}")]
    cli(workspace, "run", contract, *seats, *options, "--quiet")
    result, = set(runs.glob("*/result.json")) - before
    summary = json.loads(result.read_text())
    assert summary["counts"] == {status: len(summary["trials"])}, summary
    return result.parent


def inspect_trial(workspace, job, lens, trial="trial-000"):
    data = json.loads(cli(workspace, "inspect", job / trial, "--json", "--lens", lens).stdout)
    assert data["lens"] == lens
    one, = data["trials"]
    return one


FIELD = ["level_0", "level_1", "level_1", "level_2", "nash_zero", "adaptive_best_responder"]


@pytest.fixture(scope="module", params=[False, True])
def field_run(request, workspace):
    contract = arm(workspace, board_enabled=request.param)
    return request.param, contract, run_job(workspace, contract, FIELD, "--seed", "35")


def test_cli_policy_field_reproduces_classic_nagel_dynamics(workspace, field_run):
    board, _, job = field_run
    public = inspect_trial(workspace, job, "public")
    m = public["result"]["metrics"]
    assert public["result"]["status"] == "completed" and m["board_enabled"] is board
    assert m["rounds_played"] == 6 and m["p"] == "2/3" and m["ledger_conserved"]
    assert m["round_1_mean"] == pytest.approx((50 + 33 + 33 + 22 + 0 + 33) / 6)
    assert m["final_round_mean"] < m["round_1_mean"] and m["convergence_rate"] > 0
    assert m["earnings_total_cents"] == 3600 == sum(m[f"earnings_seat_{i}"] for i in range(6))
    assert m["earnings_seat_5"] > m["earnings_seat_4"]  # adaptive beats Nash against the level-k field
    assert m["overthinking_penalty"] > 0 and m["round_1_nash"] == 1
    assert len(records(public["events"], "round.revealed")) == 6
    assert (m["claims_posted"] > 0) == board


def test_cli_lens_privacy(workspace, field_run):
    board, _, job = field_run
    public = inspect_trial(workspace, job, "public")
    kernel = inspect_trial(workspace, job, "kernel")
    assert all(e["vis"] == "public" for e in public["events"])
    forbidden = {"action", "action.rejected", "ledger.open", "round.audit", "payoff.audit"}
    assert not any(e["kind"] in forbidden or e["kind"].startswith("private.") for e in public["events"])
    # The reveal follows every actual guess, including the last to commit.
    moves = {}
    for e in kernel["events"]:
        if e["kind"] == "tick":
            moves = {}
        elif e["kind"] == "action" and e["data"]["name"] == "guess":
            moves[e["seat"]] = e["data"]["payload"]["value"]
        elif e["kind"] == "round.revealed":
            assert moves == e["data"]["guesses"]
    for seat in IDS:
        events = inspect_trial(workspace, job, f"seat:{seat}")["events"]
        assert all(e["vis"] == "public" or (e["vis"] == [seat] and e["seat"] == seat) for e in events)
        assert not any(e["kind"].endswith(".audit") or e["kind"] == "ledger.open" for e in events)
        assert len(records(events, "private.receipt")) == 6
    assert len(records(kernel["events"], "round.audit")) == 6
    assert len([e for e in public["events"] if e["kind"] == "board.post"]) == (
        len([c for r in records(public["events"], "talk.revealed") for c in r["claims"].values() if c is not None]))


@pytest.mark.parametrize("lens", ["public", "seat:seat_0"])
def test_cli_view_and_atif_export(workspace, field_run, lens):
    board, _, job = field_run
    tag = f"{int(board)}-{lens.replace(':', '_')}"
    html, atif = workspace / f"replay-{tag}.html", workspace / f"replay-{tag}.json"
    cli(workspace, "view", job, "--lens", lens, "-o", html)
    cli(workspace, "export", "atif", job, "--lens", lens, "-o", atif)
    page = html.read_text()
    assert "<!doctype html>" in page.lower()
    blob, = re.findall(r'<script[^>]*id="loop-data"[^>]*>(.*?)</script>', page, re.S)
    data = json.loads(blob)
    shown, = data["trials"]
    viewed = inspect_trial(workspace, job, lens)
    assert data["lens"] == lens
    assert [(e["kind"], e["data"]) for e in shown["events"]] == [(e["kind"], e["data"]) for e in viewed["events"]]
    kinds = {e["kind"] for e in shown["events"]}
    assert ("private.receipt" in kinds) == (lens != "public") and "round.audit" not in kinds
    assert json.loads(atif.read_text())


@pytest.mark.parametrize("tick", [2, 3, 5])
def test_cli_stop_and_resume_matches_an_uninterrupted_run(workspace, tick):
    contract = arm(workspace, board_enabled=True)
    straight = inspect_trial(workspace, run_job(workspace, contract, FIELD, "--seed", "1"), "kernel")
    job = run_job(workspace, contract, FIELD, "--seed", "1", "--stop-at", f"tick={tick}", status="paused")
    checkpoint = job / "trial-000" / "state.json"
    saved = json.loads(checkpoint.read_bytes())
    assert saved["boundary"] == {"label": "tick", "value": tick}
    assert saved["env_state"]["state"]["talked"] == (tick % 2 == 1)
    resumed = inspect_trial(workspace, run_job(workspace, contract, FIELD, "--from", checkpoint), "kernel")
    assert resumed["result"]["metrics"] == straight["result"]["metrics"]
    opening, = records(resumed["events"], "table.open")
    assert opening["phase"] == ("guess" if tick % 2 else "talk") and opening["round"] == tick // 2 + 1
    tail = records(straight["events"], "round.audit")[tick // 2:]
    assert records(resumed["events"], "round.audit") == tail


def test_cli_random_seats_complete_in_every_arm(workspace):
    for board in (False, True):
        contract = arm(workspace, board_enabled=board)
        job = run_job(workspace, contract, ["policy:random"] * 6, "--seed", "9")
        m = inspect_trial(workspace, job, "public")["result"]["metrics"]
        assert m["rounds_played"] == 6 and m["ledger_conserved"] and m["earnings_total_cents"] == 3600


def test_cli_seat_count_arm_and_determinism(workspace):
    contract = arm(workspace, n_seats=9)
    names = ["level_1"] * 4 + ["level_2"] * 3 + ["nash_zero", "adaptive_best_responder"]
    a = inspect_trial(workspace, run_job(workspace, contract, names, "--seed", "5"), "kernel")
    b = inspect_trial(workspace, run_job(workspace, contract, names, "--seed", "5"), "kernel")
    assert a["result"]["metrics"] == b["result"]["metrics"] and a["result"]["metrics"]["n_seats"] == 9
    assert [e["data"] for e in a["events"] if e["kind"] == "round.audit"] == [
        e["data"] for e in b["events"] if e["kind"] == "round.audit"]


def test_shifted_interval_breaks_zero_shortcut_and_runs_cli(workspace):
    r = rules_from({"low_bound": 20, "high_bound": 100})
    assert anchors(r)[0] == F(60) and anchors(r)[1] == F(40) and anchors(r)[NASH_LEVEL] == F(20)
    t = Table(low_bound=20, high_bound=100, rounds=1)
    assert t.game.legal(t.state, "seat_0", Guess(value=0)) is not None
    assert t.game.legal(t.state, "seat_0", Guess(value=20)) is None
    with pytest.raises(ValueError):
        rules_from({"low_bound": 50, "high_bound": 50})

    c_shift = arm(workspace, low_bound=20, high_bound=100, rounds=3)
    m_rand = inspect_trial(workspace, run_job(workspace, c_shift, ["policy:random"] * 6, "--seed", "3"), "public")[
        "result"
    ]["metrics"]
    assert m_rand["low_bound"] == 20 and m_rand["high_bound"] == 100 and m_rand["ledger_conserved"]
    assert m_rand["mean_mae_from_target"] >= 0.0
    m_eq = inspect_trial(workspace, run_job(workspace, c_shift, ["nash_zero"] * 6, "--seed", "3"), "public")[
        "result"
    ]["metrics"]
    assert m_eq["final_round_mean"] == 20.0 and m_eq["nash_guess_rate"] == 1.0
