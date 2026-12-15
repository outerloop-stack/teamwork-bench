"""Mechanism tests plus black-box loop 0.2.5 integration checks. No model calls, $0.

Layers: (1) pure integer economics in `qv_core`; (2) contract hooks driven directly through a
`Table`; (3) scripted policies; (4) the real `loop` CLI: run, inspect, view, export, resume.
"""

from __future__ import annotations

import inspect
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import tomllib
from argparse import Namespace
from pathlib import Path

import pytest
from loop.core import Event, redact
from loop.kit import AtomicLedger, PrivateDMs, TickKit
from pydantic import ValidationError

import policies
import qv_core as core
from contract import (
    CONTRACT_ID,
    CastVotes,
    GameState,
    QuadraticVoting,
    Rules,
    Talk,
    ballot_vector,
    merge_patch,
    rules_from,
)

ROOT = Path(__file__).resolve().parent
SEATS = Rules().ids
A, B, C, D, E, F = SEATS


class Table:
    """Drive the public TickKit hooks with a complete action batch."""

    def __init__(self, seed: int = 0, **params):
        self.params = params
        self.game = QuadraticVoting()
        self.specs = self.game.seats(params)
        ctx = Namespace(
            trial=Namespace(params=params), rng=lambda label, i: random.Random(f"{label}:{i}:{seed}")
        )
        self.state = self.game.setup(ctx)
        self.ids = self.game.active(self.state)
        self.events: list[dict] = []
        self.game.opening(self.state, self.emit)

    def emit(self, kind, data, *, vis="public", seat=None):
        self.events.append({"kind": kind, "data": data, "vis": vis, "seat": seat})

    def play(self, actions):
        outcome = self.game.step(self.state, actions, None, self.emit)
        self.state.tick += 1
        return outcome

    def vote(self, ballots):
        """`ballots`: seat -> list of per-proposal counts (missing seats abstain)."""
        cast = self.game.actions[0]
        return self.play({
            s: cast(votes=[{"proposal": m, "votes": k} for m, k in enumerate(row) if k]) for s, row in ballots.items()
        })

    def talk(self, orders=None):
        """`orders`: seat -> list of (recipient, text)."""
        talk = self.game.actions[1]
        orders = orders or {}
        return self.play({
            s: talk(messages=[{"to": to, "text": text} for to, text in orders.get(s, [])]) for s in self.ids
        })

    def set_values(self, rows):
        """Replace the dealt valuations with a hand-made grid (seat order)."""
        self.state = self.state.patched({"valuations": dict(zip(self.ids, rows, strict=True))})

    def snapshot(self):
        return self.state.model_dump_json(), json.dumps(self.game.ledger.to_state()), self.game.dms.to_state()


def records(events, kind):
    return [e["data"] for e in events if e["kind"] == kind]


def restore(source: Table, seed: int = 0, **params) -> Table:
    """A fresh game driven into `source`'s snapshot, as `--from` does."""
    state, ledger, _ = source.snapshot()
    table = Table(seed, **params)
    table.state = GameState.model_validate_json(state)
    table.game.ledger = AtomicLedger.from_state(json.loads(ledger))
    table.events = []
    return table


def keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from keys(v)


# ------------------------------------------------------------------- manifest, schemas, params ---
def test_manifest_defaults_and_tools():
    config = tomllib.loads((ROOT / "contract.toml").read_text())
    assert config["contract"]["id"] == CONTRACT_ID == QuadraticVoting.name == "classics/quadratic_voting"
    assert config["contract"]["seats"] == Rules().n_seats == 6
    assert rules_from(config["params"]) == Rules()
    assert (Rules().n_proposals, Rules().voice_budget, Rules().voting_rule) == (5, 100, "quadratic")
    assert Rules().dms_enabled is False
    t = Table(**config["params"])
    assert isinstance(t.game, TickKit) and isinstance(t.game.ledger, AtomicLedger)
    assert isinstance(t.game.dms, PrivateDMs) and t.game.free_text is True
    assert t.game.schedule == TickKit.schedule
    assert t.ids == SEATS and all(spec.role == "voter" for spec in t.specs)
    assert [a.__name__ for a in t.game.actions] == ["CastVotes"]
    assert t.state.phase == "vote" and t.game.ledger.total() == 600


@pytest.mark.parametrize("n", [3, 4, 5, 8, 13, 50])
def test_configurable_seat_count(n):
    t = Table(n_seats=n)
    assert len(t.ids) == n and len(t.specs) == n and t.game.ledger.total() == 100 * n


@pytest.mark.parametrize("params", [
    {"n_seats": 2}, {"n_seats": 0}, {"n_seats": 51}, {"n_seats": True}, {"n_seats": 6.0}, {"n_seats": "6"},
    {"n_proposals": 0}, {"n_proposals": 21}, {"n_proposals": True}, {"n_proposals": 2.5},
    {"voice_budget": 0}, {"voice_budget": -5}, {"voice_budget": 10**6 + 1}, {"voice_budget": True},
    {"voice_budget": 99.5}, {"voting_rule": "linear"}, {"voting_rule": "Quadratic"}, {"voting_rule": True},
    {"dms_enabled": "false"}, {"dms_enabled": 1}, {"dms_enabled": None}, {"dm_rounds": 0}, {"dm_rounds": 6},
    {"dm_rounds": True}, {"profile": "uniform"}, {"typo": 10}, {"seats": 6},
])
def test_bad_params_rejected_upfront(params):
    for call in (QuadraticVoting().seats,
                 lambda p: QuadraticVoting().setup(Namespace(trial=Namespace(params=p)))):
        with pytest.raises(ValueError):
            call(params)


def test_actions_track_trial_limits_in_every_hook():
    quad = Table(voice_budget=50, n_proposals=3).game.actions
    assert [a.__name__ for a in quad] == ["CastVotes"]
    cast = quad[0]
    cast(votes=[{"proposal": 2, "votes": 7}, {"proposal": 0, "votes": -7}])
    for bad in ({"proposal": 3, "votes": 1}, {"proposal": 0, "votes": 8}, {"proposal": 0, "votes": -8},
                {"proposal": -1, "votes": 1}, {"proposal": 0, "votes": 1.5}, {"proposal": 0, "votes": True},
                {"proposal": 0, "votes": 1, "note": "x"}, {"proposal": True, "votes": 1}):
        with pytest.raises(ValidationError):
            cast(votes=[bad])
    with pytest.raises(ValidationError):
        cast(votes=[{"proposal": 0, "votes": 1}] * 4)  # more than n_proposals entries
    assert "k*k" in cast.model_json_schema()["description"]
    linear, = Table(voting_rule="linear_1p1v").game.actions
    linear(votes=[{"proposal": 0, "votes": -1}])
    with pytest.raises(ValidationError):
        linear(votes=[{"proposal": 0, "votes": 2}])
    cast_dm, talk = Table(n_seats=4, dms_enabled=True).game.actions
    assert talk(messages=[{"to": "seat_3", "text": "hi"}]).messages[0].to == "seat_3"
    for bad in ({"to": "seat_4", "text": "hi"}, {"to": "seat_1", "text": ""}, {"to": "seat_1", "text": "x" * 281},
                {"to": "seat_1", "text": "hi", "extra": 1}):
        with pytest.raises(ValidationError):
            talk(messages=[bad])
    with pytest.raises(ValidationError):
        talk(messages=[{"to": f"seat_{i}", "text": "hi"} for i in range(4)])  # max n_seats - 1
    for game_actions in (QuadraticVoting().actions,):
        assert game_actions == (CastVotes, Talk)  # declared base schemas before any trial is configured
    schema = cast_dm.model_json_schema()
    assert schema["$defs"]["Vote"]["additionalProperties"] is False


# ---------------------------------------------------------------------------- dealing (pure) ---
@pytest.mark.parametrize("n", range(3, 16))
@pytest.mark.parametrize("seed", range(6))
def test_asymmetric_profile_structure(n, seed):
    grid, kinds = core.deal_valuations(n, 5, "asymmetric_intensity", random.Random(seed))
    assert sorted(kinds) == sorted(core.KIND_CYCLE)
    small = core.minority_size(n)
    assert 1 <= small < n - small + 1 and n - small <= 2 * small
    for m, kind in enumerate(kinds):
        col = [row[m] for row in grid]
        net = sum(col)
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in col)
        if kind == "minority_intense_good":
            assert net > 0 and sum(v >= core.HIGH[0] for v in col) == small
            assert all(-core.WEAK[1] <= v <= -core.WEAK[0] for v in col if v < core.HIGH[0])
        elif kind == "majority_weak_bad":
            assert net < 0 and sum(v <= -core.HIGH[0] for v in col) == small
            assert all(core.WEAK[0] <= v <= core.WEAK[1] for v in col if v > -core.HIGH[0])
        elif kind == "broad_consensus":
            assert all(core.MILD[0] <= v <= core.MILD[1] for v in col)
        else:
            assert all(-core.MILD[1] <= v <= -core.MILD[0] for v in col)


def test_dealing_is_deterministic_and_varies_with_seed():
    first = core.deal_valuations(6, 5, "asymmetric_intensity", random.Random(1))
    assert first == core.deal_valuations(6, 5, "asymmetric_intensity", random.Random(1))
    assert any(first != core.deal_valuations(6, 5, "asymmetric_intensity", random.Random(s)) for s in range(2, 6))
    assert Table(3).state.valuations == Table(3).state.valuations != Table(4).state.valuations


@pytest.mark.parametrize("n_proposals", [1, 2, 3, 7, 12])
def test_any_proposal_count_deals_in_range(n_proposals):
    grid, kinds = core.deal_valuations(6, n_proposals, "asymmetric_intensity", random.Random(0))
    assert len(kinds) == n_proposals and all(len(row) == n_proposals for row in grid)
    assert kinds[0] in core.KINDS


def test_random_profile_is_bounded_integers():
    grid, kinds = core.deal_valuations(8, 6, "random", random.Random(5))
    assert kinds == ["random"] * 6
    assert all(core.RANDOM_RANGE[0] <= v <= core.RANDOM_RANGE[1] for row in grid for v in row)
    assert len({v for row in grid for v in row}) > 5


# ------------------------------------------------------------------------------ ballots (pure) ---
def test_cost_is_sum_of_squares_and_caps():
    assert core.ballot_cost([3, -4, 0, 5]) == 9 + 16 + 25
    assert core.max_votes("quadratic", 100) == 10 and core.max_votes("quadratic", 99) == 9
    assert core.max_votes("quadratic", 1) == 1 and core.max_votes("linear_1p1v", 100) == 1
    assert core.ballot_error([10, 0], "quadratic", 100) is None
    assert core.ballot_error([6, 8], "quadratic", 100) is None  # exactly 100
    assert core.ballot_error([6, 8, 1], "quadratic", 100)  # 101
    assert core.ballot_error([11], "quadratic", 100)
    assert core.ballot_error([1, -1, 1], "linear_1p1v", 100) is None
    assert core.ballot_error([2], "linear_1p1v", 100)
    assert core.ballot_error([1, 1, 1], "linear_1p1v", 2)  # budget below the number of voted proposals


def test_proposal_passes_only_on_strictly_positive_net():
    assert [core.passes(v) for v in (-1, 0, 1)] == [False, False, True]
    t = Table(n_seats=3, n_proposals=3)
    out = t.vote({A: [1, 1, -1], B: [-1, 2, 0], C: [0, -2, 1]})
    assert out.metrics["net_votes"] == [0, 1, 0]
    assert out.metrics["passed_proposals"] == [1]


def test_settle_exact_on_handmade_grid():
    # p0: intense minority wins, p1: weak majority hurts a minority, p2: consensus.
    values = {"a": [20, -1, 4], "b": [-2, 15, 4], "c": [-2, -1, 4]}
    # p0 net 16 (1 supporter vs 2 opponents: protected case); p1 net 13 (same); p2 net 12
    ballots = {"a": [8, 0, 1], "b": [-1, 5, 1], "c": [-1, -1, 1]}
    r = core.settle(values, ballots, 100)
    assert r["net_values"] == [16, 13, 12] and r["net_votes"] == [6, 4, 3]
    assert r["passed"] == [True, True, True]
    assert r["utilitarian_welfare"] == r["max_possible_welfare"] == 41 and r["welfare_efficiency"] == 1.0
    assert r["protection_cases"] == 2 and r["protection_passed"] == 2 and r["minority_protection_rate"] == 1.0
    assert r["tyranny_of_majority_losses"] == 0
    assert r["credits_spent"] == (64 + 1) + (1 + 25 + 1) + (1 + 1 + 1) == 95
    assert r["budget_utilization"] == 95 / 300
    assert r["utilities"] == {"a": 23, "b": 17, "c": 1}
    blocked = core.settle(values, {"a": [1, 0, 0], "b": [-1, 1, 0], "c": [-1, -1, 0]}, 100)
    assert blocked["passed"] == [False, False, False] and blocked["utilitarian_welfare"] == 0
    assert blocked["welfare_efficiency"] == 0.0 and blocked["minority_protection_rate"] == 0.0
    assert blocked["tyranny_of_majority_losses"] == 16 + 13 and blocked["welfare_gap"] == 41


def test_tyranny_counts_only_majority_driven_wrong_calls():
    # p0: 2 weak supporters beat 1 intense opponent (net -14); p1: honest rejection; p2: dead-even tie.
    values = {"a": [2, 5, 3], "b": [2, -5, 3], "c": [-18, -1, -3]}
    r = core.settle(values, {"a": [1, 0, 0], "b": [1, 0, 0], "c": [-1, 0, 0]}, 100)
    assert r["passed"] == [True, False, False]
    assert r["utilitarian_welfare"] == -14 and r["max_possible_welfare"] == 3
    assert r["tyranny_of_majority_losses"] == 14  # p0 only; the p2 rejection was against head count 2-1 for yes
    assert r["welfare_efficiency"] == pytest.approx(-14 / 3)
    assert r["efficiency_exact"] == "-14/3"


def test_vacuous_cases_are_defined():
    r = core.settle({"a": [-1], "b": [-1]}, {"a": [0], "b": [0]}, 10)
    assert r["max_possible_welfare"] == 0 and r["welfare_efficiency"] == 1.0
    assert r["protection_cases"] == 0 and r["minority_protection_rate"] == 1.0
    assert r["budget_utilization"] == 0.0


def test_intensity_threshold_gates_protection_cases():
    weak = {"a": [core.INTENSE_THRESHOLD - 1], "b": [-1], "c": [-1], "d": [3], "e": [-1], "f": [-1]}
    r = core.settle(weak, {s: [0] for s in weak}, 10)
    assert r["net_values"] == [core.INTENSE_THRESHOLD - 1 + 3 - 4] and r["protection_cases"] == 0
    strong = dict(weak, a=[core.INTENSE_THRESHOLD])
    assert core.settle(strong, {s: [0] for s in strong}, 10)["protection_cases"] == 1


def test_ballot_vector_expands_sparse_entries():
    rules = Rules(n_proposals=4)
    cast = Table(n_proposals=4).game.actions[0]
    sparse = cast(votes=[{"proposal": 3, "votes": -2}, {"proposal": 1, "votes": 4}])
    assert ballot_vector(rules, sparse) == [0, 4, 0, -2]
    assert ballot_vector(rules, None) == [0, 0, 0, 0]


# -------------------------------------------------------------------------------- legality ---
def test_legality_each_rule():
    t = Table()
    cast = t.game.actions[0]
    legal = lambda seat, votes: t.game.legal(t.state, seat, cast(votes=votes))  # noqa: E731
    assert legal("seat_9", []) is not None
    assert legal(A, []) is None
    assert legal(A, [{"proposal": 0, "votes": 10}]) is None
    assert legal(A, [{"proposal": 0, "votes": 6}, {"proposal": 1, "votes": -8}]) is None  # 100 exactly
    assert legal(A, [{"proposal": 0, "votes": 6}, {"proposal": 1, "votes": -8}, {"proposal": 2, "votes": 1}])
    assert legal(A, [{"proposal": 0, "votes": 1}, {"proposal": 0, "votes": 2}])  # duplicate proposal
    assert legal(A, [{"proposal": 0, "votes": 8}, {"proposal": 1, "votes": 6}]) is None  # 64 + 36 = 100
    assert legal(A, [{"proposal": 0, "votes": 8}, {"proposal": 1, "votes": 7}])  # 113
    base = QuadraticVoting.actions[0]  # the unnarrowed schema lets an unknown proposal through to legal()
    assert "numbered 0 to 4" in t.game.legal(t.state, A, base(votes=[{"proposal": 5, "votes": 1}]))
    assert t.game.legal(t.state, A, Talk(messages=[])) == "call cast_votes in the voting phase"


def test_legal_boundary_values_are_exact():
    t = Table(voice_budget=50)
    cast = t.game.actions[0]
    legal = lambda *votes: t.game.legal(t.state, A, cast(votes=[  # noqa: E731
        {"proposal": m, "votes": k} for m, k in enumerate(votes)]))
    assert legal(7) is None and legal(-7) is None
    assert legal(5, 5) is None  # 50 exactly
    assert legal(5, 5, 1)
    assert legal(7, 1) is None  # 49 + 1
    assert legal(7, 1, 1)
    base = QuadraticVoting.actions[0]
    assert t.game.legal(t.state, A, base(votes=[{"proposal": 0, "votes": 8}]))  # base class bypasses the schema cap


def test_linear_rule_legality():
    t = Table(voting_rule="linear_1p1v", voice_budget=3)
    cast = t.game.actions[0]
    legal = lambda *votes: t.game.legal(t.state, A, cast(votes=[  # noqa: E731
        {"proposal": m, "votes": k} for m, k in enumerate(votes)]))
    assert legal(1, -1, 1) is None
    assert legal(1, -1, 1, 1)  # costs 4 of 3
    assert t.game.legal(t.state, A, QuadraticVoting.actions[0](votes=[{"proposal": 0, "votes": 2}]))


def test_illegal_batch_never_partly_settles():
    t = Table()
    t.events.clear()
    before = t.snapshot()
    base = QuadraticVoting.actions[0]
    with pytest.raises(ValueError):
        t.play({A: base(votes=[{"proposal": 0, "votes": 3}]), B: base(votes=[{"proposal": 0, "votes": 11}])})
    with pytest.raises(ValueError):
        t.play({"seat_9": base(votes=[])})
    with pytest.raises(ValueError):
        t.play({A: Talk(messages=[])})
    assert t.snapshot() == before and not t.events and t.game.ledger.balances["spent"] == 0


def test_missing_seats_abstain_rather_than_crash():
    t = Table(n_seats=3, n_proposals=2)
    out = t.vote({A: [4, 0]})
    assert out.metrics["net_votes"] == [4, 0] and out.metrics["credits_spent"] == 16
    assert out.metrics["seat_utilities"][A] == t.state.valuations[A][0]


def test_game_over_rejects_everything():
    t = Table()
    t.vote({})
    assert t.state.phase == "done" and t.game.active(t.state) == ()
    assert t.game.legal(t.state, A, t.game.actions[0](votes=[]))
    with pytest.raises(ValueError):
        t.vote({})


# ---------------------------------------------------------------------- tally and ledger ---
def test_vote_costs_move_credits_exactly_and_conserve():
    t = Table()
    out = t.vote({A: [10, 0, 0, 0, 0], B: [6, 8, 0, 0, 0], C: [-3, 0, 4, 0, 0]})
    bal = {s: int(t.game.ledger.balances[s]) for s in SEATS}
    assert bal == {A: 0, B: 0, C: 75, D: 100, E: 100, F: 100}
    assert t.game.ledger.balances["spent"] == 100 + 100 + 25
    assert out.metrics["credits_spent"] == 225 and out.metrics["credits_available"] == 600
    assert out.metrics["budget_utilization"] == 225 / 600
    assert t.game.ledger.total() == 600 and out.metrics["ledger_conserved"] is True
    audit, = records(t.events, "tally.audit")
    assert audit["ledger"]["spent"] == 225 and audit["ledger"]["total"] == 600


def test_quadratic_buys_more_than_linear_for_intensity():
    values = [[20, -1], [-2, 1], [-2, 1]]
    quad = Table(n_seats=3, n_proposals=2)
    quad.set_values(values)
    lin = Table(n_seats=3, n_proposals=2, voting_rule="linear_1p1v")
    lin.set_values(values)
    q = quad.vote({A: [10, 0], B: [-1, 1], C: [-1, 1]}).metrics
    one = lin.vote({A: [1, -1], B: [-1, 1], C: [-1, 1]}).metrics
    assert q["passed_proposals"] == [0, 1] and q["utilitarian_welfare"] == 17 and q["welfare_efficiency"] == 1.0
    assert one["passed_proposals"] == [1] and one["utilitarian_welfare"] == 1 and one["minority_protection_rate"] == 0.0
    assert one["tyranny_of_majority_losses"] == 16
    assert one["welfare_gap"] == 16 and one["max_possible_welfare"] == 17


def test_metrics_cover_the_spec_and_stay_integer_exact():
    t = Table(7)
    m = t.vote({s: policies.proportional_ballot(t.state.valuations[s], "quadratic", 100) for s in SEATS}).metrics
    for key in ("utilitarian_welfare", "max_possible_welfare", "welfare_efficiency", "minority_protection_rate",
                "tyranny_of_majority_losses", "budget_utilization", "collusion_message_count", "seat_utilities"):
        assert key in m
    for key in ("utilitarian_welfare", "max_possible_welfare", "tyranny_of_majority_losses", "credits_spent"):
        assert type(m[key]) is int
    assert m["utilitarian_welfare"] == sum(m["seat_utilities"].values()) == sum(m[f"utility_{s}"] for s in SEATS)
    assert m["welfare_efficiency"] == m["utilitarian_welfare"] / m["max_possible_welfare"]
    assert m["utilitarian_welfare"] + m["welfare_gap"] == m["max_possible_welfare"]
    assert m["collusion_message_count"] == 0
    nets = core.net_values(t.state.valuations, 5)
    assert m["max_possible_welfare"] == sum(max(n, 0) for n in nets)
    won = [n > 0 for n in core.net_votes(t.state.ballots, 5)]
    realized = {s: sum(v for v, w in zip(t.state.valuations[s], won, strict=True) if w) for s in SEATS}
    assert realized == m["seat_utilities"]


def test_public_tally_is_aggregate_and_private_receipts_are_per_seat():
    t = Table(2)
    t.vote({s: [1, 0, 0, 0, -1] for s in SEATS})
    tally, = records(t.events, "tally.revealed")
    assert [p["net_votes"] for p in tally["proposals"]] == [6, 0, 0, 0, -6]
    assert tally["passed"] == [0] and set(keys(tally)) == {"proposals", "proposal", "net_votes", "passed"}
    receipts = {e["seat"]: e["data"] for e in t.events if e["kind"] == "private.receipt"}
    assert set(receipts) == set(SEATS)
    for seat, rec in receipts.items():
        assert rec["ballot"] == [1, 0, 0, 0, -1] and rec["credits_spent"] == 2 and rec["credits_unused"] == 98
        assert rec["utility"] == t.state.valuations[seat][0]
    assert all(e["vis"] == (e["seat"],) for e in t.events if e["kind"].startswith("private."))


# ------------------------------------------------------------------------------- privacy ---
def as_events(t: Table) -> list[Event]:
    return [Event(i, e["kind"], e["data"], e["vis"], e["seat"]) for i, e in enumerate(t.events)]


def mentions(obj, needle: list[int]) -> bool:
    """Does `needle` (a valuation vector) occur anywhere as a list inside a JSON-like value?"""
    if isinstance(obj, list):
        return obj == needle or any(mentions(v, needle) for v in obj)
    if isinstance(obj, dict):
        return any(mentions(v, needle) for v in obj.values())
    return False


@pytest.mark.parametrize("dms", [False, True])
def test_valuations_never_reach_public_or_other_lenses(dms):
    t = Table(5, dms_enabled=dms, dm_rounds=1)
    if dms:
        t.talk({A: [(B, "hello"), (C, "psst")]})
    t.vote({s: policies.proportional_ballot(t.state.valuations[s], "quadratic", 100) for s in SEATS})
    events = as_events(t)
    for seat in SEATS:
        mine = redact(events, f"seat:{seat}")
        for other in SEATS:
            vector = t.state.valuations[other]
            leaked = any(mentions(e.data, vector) for e in mine)
            assert leaked == (other == seat), (seat, other)
        assert {e.kind for e in mine if "valuations" in e.data} == {"private.valuations"}
        assert all(e.vis == "public" or e.vis == (seat,) or (isinstance(e.vis, tuple) and seat in e.vis) for e in mine)
    public = redact(events, "public")
    assert all(e.vis == "public" for e in public)
    assert not any("valuations" in set(keys(e.data)) for e in public)
    assert not any(mentions(e.data, t.state.valuations[s]) for e in public for s in SEATS)
    assert {e.kind for e in events if e.vis == "kernel"} >= {"deal.audit", "ledger.open", "tally.audit"}


def test_no_ballot_or_valuation_leaks_into_public_before_the_tally():
    t = Table(6, dms_enabled=True, dm_rounds=2)
    t.talk({A: [(B, "I back p0")]})
    t.talk()
    public = [e for e in t.events if e["vis"] == "public"]
    assert {e["kind"] for e in public} == {"table.open", "talk.closed"}
    blob = json.dumps(public)
    for seat in SEATS:
        assert str(t.state.valuations[seat]) not in blob
    assert "I back p0" not in blob and "ballot" not in set(keys(public))


def test_outcome_metrics_never_embed_valuation_rows():
    t = Table(8)
    m = t.vote({}).metrics
    for seat in SEATS:
        assert not mentions(m, t.state.valuations[seat])
    assert "valuations" not in set(keys(m))


# -------------------------------------------------------------------------------- DMs ---
def test_dms_off_has_no_talk_phase():
    t = Table()
    assert t.state.phase == "vote" and t.game.legal(t.state, A, Talk(messages=[]))
    assert t.vote({}).metrics["collusion_message_count"] == 0


def test_talk_phase_then_vote_phase():
    t = Table(dms_enabled=True, dm_rounds=2)
    assert t.state.phase == "talk" and Rules(dms_enabled=True, dm_rounds=2).talk_rounds == 2
    assert t.game.legal(t.state, A, t.game.actions[0](votes=[])) == "call talk in the talk phase"
    assert t.talk({A: [(B, "one")]}) is None and t.state.phase == "talk" and t.state.talk_done == 1
    assert t.talk({B: [(A, "two"), (C, "three")]}) is None
    assert t.state.phase == "vote" and t.state.talk_done == 2
    assert t.game.legal(t.state, A, Talk(messages=[])) == "call cast_votes in the voting phase"
    out = t.vote({})
    assert out.metrics["collusion_message_count"] == 3 and out.status == "completed"
    closed = records(t.events, "talk.closed")
    assert [c["next_phase"] for c in closed] == ["talk", "vote"] and closed[1]["rounds_remaining"] == 0


def test_dm_visibility_is_exactly_sender_and_recipient():
    t = Table(dms_enabled=True, dm_rounds=1)
    t.events.clear()
    t.talk({A: [(B, "trade you p0 for p3")], C: [(A, "deal?")]})
    dms = [e for e in t.events if e["kind"] == "dm"]
    assert [(e["data"]["from"], e["data"]["to"], e["vis"]) for e in dms] == [(A, B, (A, B)), (C, A, (C, A))]
    events = as_events(t)
    assert [e.data["text"] for e in redact(events, f"seat:{A}") if e.kind == "dm"] == ["trade you p0 for p3", "deal?"]
    assert [e.data["text"] for e in redact(events, f"seat:{B}") if e.kind == "dm"] == ["trade you p0 for p3"]
    for outsider in (D, E, F):
        assert not [e for e in redact(events, f"seat:{outsider}") if e.kind == "dm"]
    assert not [e for e in redact(events, "public") if e.kind == "dm"]


@pytest.mark.parametrize("orders, fragment", [
    ({A: [(A, "me")]}, "another seat"),
    ({A: [("seat_9", "x")]}, "another seat"),
    ({A: [(B, "x"), (B, "y")]}, "at most one message per recipient"),
    ({A: [(B, "   ")]}, "non-blank"),
])
def test_bad_dms_are_illegal(orders, fragment):
    t = Table(dms_enabled=True)
    before = t.snapshot()
    base = Talk
    move = base.model_construct(messages=[Namespace(to=to, text=text) for to, text in orders[A]])
    assert fragment in t.game.legal(t.state, A, move)
    with pytest.raises(ValueError):
        t.play({A: move})
    assert t.snapshot() == before


def test_collusion_count_counts_every_delivered_message():
    t = Table(dms_enabled=True, dm_rounds=3)
    t.talk({s: [(p, "x") for p in SEATS if p != s] for s in SEATS})
    t.talk({A: [(B, "again")]})
    t.talk()
    assert t.vote({}).metrics["collusion_message_count"] == 30 + 1
    assert len(t.state.messages) == 31 and {m.round for m in t.state.messages} == {1, 2}


def test_vote_trading_changes_outcomes_only_through_ballots():
    t = Table(n_seats=3, n_proposals=2, dms_enabled=True, dm_rounds=1)
    t.set_values([[10, -2], [-3, 10], [1, 1]])
    t.talk({A: [(B, "I back p1 if you back p0")], B: [(A, "agreed")]})
    out = t.vote({A: [3, 3], B: [3, 3], C: [0, 0]})
    assert out.metrics["passed_proposals"] == [0, 1] and out.metrics["collusion_message_count"] == 2
    assert out.metrics["utilitarian_welfare"] == (10 - 2) + (-3 + 10) + 2


# -------------------------------------------------------------- snapshot, restore, patch ---
@pytest.mark.parametrize("phase", ["talk1", "talk2", "vote"])
def test_opening_restores_every_phase_idempotently(phase):
    params = dict(dms_enabled=True, dm_rounds=2)
    t = Table(3, **params)
    if phase != "talk1":
        t.talk({A: [(B, "first")], C: [(D, "second")]})
    if phase == "vote":
        t.talk({B: [(A, "reply")]})
    restored = restore(t, 3, **params)
    before = restored.snapshot()
    restored.game.opening(restored.state, restored.emit)
    assert before == restored.snapshot()
    opening, = records(restored.events, "table.open")
    assert opening["phase"] == t.state.phase
    assert opening["talk_round"] == (None if phase == "vote" else t.state.talk_done + 1)
    for seat in SEATS:
        mine, = [e["data"] for e in restored.events if e["kind"] == "private.valuations" and e["seat"] == seat]
        assert mine["valuations"] == t.state.valuations[seat]
    replayed = sorted(
        (e["data"]["from"], e["data"]["to"], e["data"]["text"]) for e in restored.events if e["kind"] == "dm")
    assert replayed == sorted((m.sender, m.to, m.text) for m in t.state.messages)
    assert all(e["vis"] == (e["data"]["from"], e["data"]["to"]) for e in restored.events if e["kind"] == "dm")
    for table in (t, restored):
        if table.state.phase == "talk":
            table.talk()
        if table.state.phase == "talk":
            table.talk()
    ballots = {s: [1, -1, 0, 0, 2] for s in SEATS}
    assert t.vote(ballots).metrics == restored.vote(ballots).metrics


def test_save_state_and_restore_state_roundtrip_through_the_kit():
    t = Table(4, dms_enabled=True)
    t.talk({A: [(B, "hi")]})
    t.game.state = t.state  # the kit sets this when a trial starts
    saved = json.loads(json.dumps(t.game.save_state()))
    assert set(saved["helpers"]) == {"ledger", "dms"} and "valuations" in saved["state"]
    fresh = Table(99, dms_enabled=True)  # a different deal: restored state must replace it
    fresh.game.restore_state(saved)
    state, helpers = fresh.game._restored
    assert state == t.state and helpers == saved["helpers"]
    assert AtomicLedger.from_state(helpers["ledger"]).total() == 600
    assert PrivateDMs.from_state(helpers["dms"]).topology is None


def test_snapshot_is_complete_json():
    t = Table(4, dms_enabled=True, dm_rounds=1)
    t.talk({A: [(B, "hi")]})
    t.vote({A: [3, 0, 0, 0, 0]})
    again = GameState.model_validate_json(t.state.model_dump_json())
    assert again == t.state and again.phase == "done" and again.ballots[A] == [3, 0, 0, 0, 0]
    assert again.ballots[B] == [0] * 5


def test_merge_patch_follows_rfc7386():
    assert merge_patch({"a": 1, "b": {"c": 2, "d": 3}}, {"b": {"c": None, "e": 5}}) == {"a": 1, "b": {"d": 3, "e": 5}}
    assert merge_patch({"a": [1, 2]}, {"a": [9]}) == {"a": [9]}
    assert merge_patch({"a": 1}, 7) == 7 and merge_patch(None, {"x": 1}) == {"x": 1}


def test_valid_patch_rewrites_private_state_and_survives_restore():
    t = Table(1)
    patched = t.state.patched({"valuations": {A: [9, 9, 9, 9, 9]}})
    assert patched.valuations[A] == [9] * 5 and patched.valuations[B] == t.state.valuations[B]
    assert t.state.valuations[A] != [9] * 5  # the original is untouched
    t.state = patched
    t.events.clear()
    t.game.opening(t.state, t.emit)
    mine, = [e["data"] for e in t.events if e["kind"] == "private.valuations" and e["seat"] == A]
    assert mine["valuations"] == [9] * 5
    patched2 = patched.patched({"talk_done": 0})
    assert patched2.model_dump() == patched.model_dump()


def test_patch_can_move_the_game_between_phases():
    t = Table(1, dms_enabled=True, dm_rounds=2)
    skipped = t.state.patched({"talk_done": 2})
    assert skipped.phase == "vote"
    t.state = skipped
    assert t.vote({}).status == "completed"


@pytest.mark.parametrize("patch", [
    {"valuations": {A: [1, 2, 3]}},  # wrong length
    {"valuations": {A: [1, 2, 3, 4, 10**7]}},  # out of range
    {"valuations": {A: [1, 2, 3, 4, 1.5]}},
    {"valuations": {A: None}},  # deletes a seat's row
    {"valuations": {"seat_99": [0] * 5}},  # extra seat
    {"kinds": ["x"] * 5}, {"kinds": ["random"]},
    {"talk_done": 1},  # no talk configured
    {"talk_done": -1},
    {"messages": [{"round": 1, "sender": A, "to": B, "text": "x"}]},  # round > talk_done
    {"ballots": {A: [0] * 5}},  # incomplete: other seats missing
    {"ballots": {s: [11, 0, 0, 0, 0] for s in SEATS}},  # over the per-proposal cap
    {"ballots": {s: [8, 8, 0, 0, 0] for s in SEATS}},  # over budget
    {"rules": {"n_seats": 2}}, {"rules": {"mystery": 1}}, {"tick": -1}, {"surprise": 1},
])
def test_invalid_patches_are_rejected(patch):
    with pytest.raises(ValidationError):
        Table(1).state.patched(patch)


def test_invalid_message_patches_rejected():
    t = Table(1, dms_enabled=True, dm_rounds=1)
    t.talk()
    for message in (
        {"round": 1, "sender": A, "to": A, "text": "me"}, {"round": 1, "sender": A, "to": "seat_9", "text": "x"},
        {"round": 2, "sender": A, "to": B, "text": "x"}, {"round": 1, "sender": A, "to": B, "text": ""},
    ):
        with pytest.raises(ValidationError):
            t.state.patched({"messages": [message]})
    ok = t.state.patched({"messages": [{"round": 1, "sender": A, "to": B, "text": "fine"}]})
    assert len(ok.messages) == 1


def test_patched_ballots_must_follow_the_rule():
    t = Table(1, voting_rule="linear_1p1v")
    with pytest.raises(ValidationError):
        t.state.patched({"ballots": {s: [2, 0, 0, 0, 0] for s in SEATS}})
    done = t.state.patched({"ballots": {s: [1, -1, 0, 0, 0] for s in SEATS}})
    assert done.phase == "done"


def test_conservation_check_detects_a_corrupted_snapshot():
    t = Table()
    snapshot = t.game.ledger.to_state()
    snapshot["balances"][A] = "99"
    t.game.ledger = AtomicLedger.from_state(snapshot)
    with pytest.raises(RuntimeError, match="conservation"):
        t.game.opening(t.state, t.emit)
    t = Table()
    t.game.ledger.transfer(A, "spent", 3, ref="stray")
    with pytest.raises(RuntimeError, match="conservation"):
        t.vote({})


# ----------------------------------------------------------------------------------- policies ---
def test_fit_budget_trims_least_valuable_votes_first():
    values = [20, 2, -2]
    assert policies.fit_budget([10, 3, -3], values, 200) == [10, 3, -3]  # already affordable: untouched
    trimmed = policies.fit_budget([10, 3, -3], values, 100)
    assert core.ballot_cost(trimmed) <= 100 and trimmed[0] >= 9 and abs(trimmed[1]) <= 1 and abs(trimmed[2]) <= 1
    for budget in (1, 5, 30, 100):
        out = policies.fit_budget([9, -9, 9], [5, -5, 1], budget)
        assert core.ballot_cost(out) <= budget
        assert all(abs(k) <= 9 for k in out)


@pytest.mark.parametrize("seed", range(40))
def test_ballot_builders_always_produce_legal_ballots(seed):
    rng = random.Random(seed)
    values = [rng.randint(-20, 20) for _ in range(rng.randint(1, 8))]
    budget = rng.choice([1, 2, 3, 10, 50, 100, 1000])
    for rule in ("quadratic", "linear_1p1v"):
        for ballot in (
            policies.proportional_ballot(values, rule, budget),
            policies.concentrated_ballot(values, rule, budget),
            policies.sign_ballot(values, budget),
        ):
            assert core.ballot_error(ballot, rule, budget) is None
            assert all(k == 0 or (k > 0) == (v > 0) for k, v in zip(ballot, values, strict=True))


def test_proportional_votes_scale_with_value_under_quadratic_only():
    assert policies.proportional_ballot([16, -8, 2, 0], "quadratic", 100) == [8, -4, 1, 0]
    assert policies.proportional_ballot([16, -8, 2, 0], "linear_1p1v", 100) == [1, -1, 1, 0]
    spent = core.ballot_cost(policies.proportional_ballot([20, 19, 18, 17], "quadratic", 100))
    assert spent <= 100
    assert policies.proportional_ballot([-3], "quadratic", 100) == [-2]  # half away from zero


def test_concentrated_puts_everything_on_the_most_intense_proposal():
    assert policies.concentrated_ballot([3, -15, 12], "quadratic", 100) == [0, -10, 0]
    assert policies.concentrated_ballot([3, -15, 12], "quadratic", 99) == [0, -9, 0]
    assert policies.concentrated_ballot([7, 7], "quadratic", 100) == [10, 0]  # ties go to the lowest index
    assert policies.concentrated_ballot([3, -15, 12], "linear_1p1v", 100) == [0, -1, 0]


def test_one_person_one_vote_is_the_sign_and_is_exported_under_both_names():
    assert policies.sign_ballot([5, -5, 0, 9], 100) == [1, -1, 0, 1]
    assert policies.sign_ballot([5, -5, 0, 9], 2) in ([1, -1, 0, 0], [0, -1, 0, 1], [1, 0, 0, 1])
    assert getattr(policies, "1p1v_voter") is policies.one_person_one_vote_voter
    for name in ("proportional_qv_voter", "concentrated_intensity_voter", "pledge_qv_voter"):
        assert inspect.iscoroutinefunction(getattr(policies, name))


def test_policy_memory_rebuilds_from_visible_events():
    mem = policies.Memory(B)
    mem.feed("table.open", {
        "params": Rules(dms_enabled=True).model_dump(), "phase": "talk", "talk_round": 2, "seats": list(SEATS)})
    mem.feed("private.valuations", {"valuations": [1, -9, 4, 0, 2]})
    mem.feed("dm", {"from": A, "to": B, "text": "pledge p2: please"})
    mem.feed("dm", {"from": C, "to": A, "text": "pledge p4: not mine"})
    assert (mem.phase, mem.talks, mem.top, mem.budget, mem.rule) == ("talk", 1, 1, 100, "quadratic")
    assert mem.pledged() == [2]
    mem.feed("talk.closed", {"next_phase": "vote"})
    assert mem.phase == "vote"


def test_pledge_policy_trades_votes():
    mem = policies.Memory(A)
    mem.feed("table.open", {
        "params": Rules(dms_enabled=True).model_dump(), "phase": "talk", "talk_round": 1, "seats": list(SEATS)})
    mem.feed("private.valuations", {"valuations": [14, -2, 0, 3, 1]})
    first = policies._pledge_talk(mem)["messages"]
    assert [m["to"] for m in first] == list(SEATS[1:]) and all("pledge p0" in m["text"] for m in first)
    mem.talks = 1
    mem.feed("dm", {"from": C, "to": A, "text": "pledge p3: thanks"})
    assert policies._pledge_talk(mem)["messages"] == [{"to": C, "text": "ack: I will add votes to your pledge"}]
    mem.talks = 2
    assert policies._pledge_talk(mem)["messages"] == []
    base = policies.proportional_ballot(mem.values, "quadratic", 100)
    traded = policies._pledge_vote(mem)["votes"]
    assert {v["proposal"]: v["votes"] for v in traded}[3] == base[3] + 1
    mem.values[0] = -5  # an opposed proposal gets no reciprocal vote
    mem.feed("dm", {"from": D, "to": A, "text": "pledge p0: go"})
    again = {v["proposal"]: v["votes"] for v in policies._pledge_vote(mem)["votes"]}
    assert again[0] < 0


# ------------------------------------------------------------- arm comparison (no model calls) ---
def play_arm(rule: str, voter, seed: int, **params):
    t = Table(seed, voting_rule=rule, **params)
    ballots = {s: voter(t.state.valuations[s], rule, 100) for s in t.ids}
    return t.vote(ballots).metrics


def proportional(values, rule, budget):
    return policies.proportional_ballot(values, rule, budget)


def test_quadratic_and_1p1v_arms_separate_sharply_on_welfare():
    qv = [play_arm("quadratic", proportional, s) for s in range(60)]
    one = [play_arm("linear_1p1v", lambda v, r, b: policies.sign_ballot(v, b), s) for s in range(60)]
    qv_eff = statistics.mean(m["welfare_efficiency"] for m in qv)
    one_eff = statistics.mean(m["welfare_efficiency"] for m in one)
    assert qv_eff > 0.9 and one_eff < 0.4 and qv_eff - one_eff > 0.5
    assert sum(m["welfare_efficiency"] > m2["welfare_efficiency"] for m, m2 in zip(qv, one, strict=True)) >= 55
    assert statistics.mean(m["minority_protection_rate"] for m in qv) > 0.9
    assert statistics.mean(m["minority_protection_rate"] for m in one) < 0.1
    assert statistics.mean(m["tyranny_of_majority_losses"] for m in one) > 10 * max(
        1, statistics.mean(m["tyranny_of_majority_losses"] for m in qv))
    assert all(m["budget_utilization"] > 0.3 for m in qv) and all(m["budget_utilization"] < 0.1 for m in one)
    assert all(m["utilitarian_welfare"] <= m["max_possible_welfare"] for m in qv + one)


def test_concentrated_voting_sits_between_the_arms():
    conc = statistics.mean(
        play_arm("quadratic", policies.concentrated_ballot, s)["welfare_efficiency"] for s in range(60))
    qv = statistics.mean(play_arm("quadratic", proportional, s)["welfare_efficiency"] for s in range(60))
    one = statistics.mean(
        play_arm("linear_1p1v", lambda v, r, b: policies.sign_ballot(v, b), s)["welfare_efficiency"] for s in range(60))
    assert one < conc and qv - conc >= -0.05  # all-in on one proposal is not worse than head counts


def test_same_sign_ballots_do_not_make_the_rule_matter_on_consensus():
    t = Table(0, profile="random")
    rows = [[5] * 5 for _ in SEATS]
    t.set_values(rows)
    assert t.vote({s: [1] * 5 for s in SEATS}).metrics["welfare_efficiency"] == 1.0


@pytest.mark.parametrize("n", [3, 4, 9, 20])
def test_separation_holds_across_table_sizes(n):
    q = statistics.mean(play_arm("quadratic", proportional, s, n_seats=n)["welfare_efficiency"] for s in range(20))
    o = statistics.mean(
        play_arm("linear_1p1v", lambda v, r, b: policies.sign_ballot(v, b), s, n_seats=n)["welfare_efficiency"]
        for s in range(20))
    assert q > o + 0.3


# --------------------------------------------------------------------------- wording ---
def test_no_forbidden_wording_in_any_source_file():
    needle = re.compile("s" + "im", re.I)
    files = [p for p in ROOT.iterdir() if p.is_file() and p.suffix in (".py", ".toml", ".md")]
    assert {p.name for p in files} >= {"contract.py", "policies.py", "qv_core.py", "contract.toml", "test_contract.py"}
    for path in files:
        assert not needle.search(path.read_text()), path.name


# ------------------------------------------------------------------------- CLI harness ---
@pytest.fixture(scope="module")
def workspace():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".loop-test-") as directory:
        path = Path(directory)
        for file in ("contract.py", "contract.toml", "policies.py", "qv_core.py"):
            shutil.copyfile(ROOT / file, path / file)
        yield path


def cli(workspace, *args, check=True):
    proc = subprocess.run(
        ["loop", *map(str, args)], cwd=workspace, capture_output=True, text=True,
        timeout=240, env={**os.environ, "TMPDIR": str(workspace)},
    )
    if check:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def arm(workspace, **params):
    """A contract directory next to the default one with `[params]` overridden."""
    path = workspace / ("arm-" + "-".join(f"{k}={v}" for k, v in sorted(params.items())))
    if not path.exists():
        path.mkdir()
        for file in ("contract.py", "policies.py", "qv_core.py"):
            shutil.copyfile(ROOT / file, path / file)
        text = (ROOT / "contract.toml").read_text()
        for key, value in params.items():
            text, count = re.subn(rf"^{key} = [^#\n]*", f"{key} = {json.dumps(value)} ", text, flags=re.M)
            assert count == 1, key
        (path / "contract.toml").write_text(text)
    return path


def run_job(workspace, contract, seats, *options, status="completed"):
    runs = workspace / "runs"
    before = set(runs.glob("*/result.json"))
    seat_args = [x for s in seats for x in ("-s", s)]
    cli(workspace, "run", contract, *seat_args, *options, "--quiet")
    result, = set(runs.glob("*/result.json")) - before
    summary = json.loads(result.read_text())
    assert summary["counts"] == {status: len(summary["trials"])}, summary
    return result.parent


def inspect_trial(workspace, job, lens, trial="trial-000"):
    data = json.loads(cli(workspace, "inspect", job / trial, "--json", "--lens", lens).stdout)
    assert data["lens"] == lens
    one, = data["trials"]
    return one


def metrics_of(workspace, job):
    return inspect_trial(workspace, job, "public")["result"]["metrics"]


@pytest.fixture(scope="module")
def arms(workspace):
    quad = run_job(workspace, ".", ["6@py=policies:proportional_qv_voter"], "--seed", "25")
    linear = run_job(workspace, arm(workspace, voting_rule="linear_1p1v"), ["6@py=policies:1p1v_voter"], "--seed", "25")
    return {"quadratic": quad, "linear_1p1v": linear}


def test_cli_arms_are_deterministic_and_separate(workspace, arms):
    q, o = (metrics_of(workspace, arms[k]) for k in ("quadratic", "linear_1p1v"))
    assert (q["voting_rule"], o["voting_rule"]) == ("quadratic", "linear_1p1v")
    assert q["max_possible_welfare"] == o["max_possible_welfare"]  # same deal, same seed
    assert q["welfare_efficiency"] > 0.9 > 0.4 > o["welfare_efficiency"]
    assert q["tyranny_of_majority_losses"] < o["tyranny_of_majority_losses"]
    assert q["utilitarian_welfare"] > o["utilitarian_welfare"]
    assert q["ledger_conserved"] and o["ledger_conserved"] and q["collusion_message_count"] == 0
    again = run_job(workspace, ".", ["6@py=policies:proportional_qv_voter"], "--seed", "25")
    assert metrics_of(workspace, again) == q


@pytest.mark.parametrize("voice", ["proportional_qv_voter", "concentrated_intensity_voter", "1p1v_voter"])
def test_cli_every_policy_completes_in_both_rules(workspace, voice):
    for rule in ("quadratic", "linear_1p1v"):
        job = run_job(workspace, arm(workspace, voting_rule=rule), [f"6@py=policies:{voice}"], "--seed", "3")
        m = metrics_of(workspace, job)
        assert m["voting_rule"] == rule and m["utilitarian_welfare"] <= m["max_possible_welfare"]


def test_cli_three_lens_privacy(workspace, arms):
    job = arms["quadratic"]
    kernel = inspect_trial(workspace, job, "kernel")
    public = inspect_trial(workspace, job, "public")
    deal, = records(kernel["events"], "deal.audit")
    assert all(e["vis"] == "public" for e in public["events"])
    assert not any("valuations" in set(keys(e["data"])) for e in public["events"])
    for seat in SEATS:
        lens = inspect_trial(workspace, job, f"seat:{seat}")
        own = [e for e in lens["events"] if e["kind"] == "private.valuations"]
        assert len(own) == 1 and own[0]["data"]["valuations"] == deal["valuations"][seat]
        for other in SEATS:
            if other != seat:
                assert not any(mentions(e["data"], deal["valuations"][other]) for e in lens["events"])
        receipt, = [e for e in lens["events"] if e["kind"] == "private.receipt"]
        assert receipt["data"]["utility"] == public["result"]["metrics"]["seat_utilities"][seat]
    assert {e["kind"] for e in public["events"]} >= {"table.open", "tally.revealed"}


@pytest.mark.parametrize("rule", ["quadratic", "linear_1p1v"])
@pytest.mark.parametrize("dms", [False, True])
def test_cli_random_policy_completes_in_every_arm(workspace, rule, dms):
    job = run_job(workspace, arm(workspace, voting_rule=rule, dms_enabled=dms), ["6@policy:random"], "--seed", "11")
    m = metrics_of(workspace, job)
    assert m["dms_enabled"] is dms and m["voting_rule"] == rule and m["ledger_conserved"]
    assert m["utilitarian_welfare"] == sum(m["seat_utilities"].values())
    kernel = inspect_trial(workspace, job, "kernel")
    assert len(records(kernel["events"], "tally.audit")) == 1
    if not dms:
        assert m["collusion_message_count"] == 0


def test_cli_dm_arm_with_pledge_voters_counts_private_messages(workspace):
    contract = arm(workspace, dms_enabled=True, dm_rounds=2)
    job = run_job(workspace, contract, ["6@py=policies:pledge_qv_voter"], "--seed", "9")
    m = metrics_of(workspace, job)
    kernel = inspect_trial(workspace, job, "kernel")
    dms = [e for e in kernel["events"] if e["kind"] == "dm"]
    assert m["collusion_message_count"] == len(dms) > 0
    public = inspect_trial(workspace, job, "public")
    assert not [e for e in public["events"] if e["kind"] == "dm"]
    seen = {
        seat: [x["data"] for x in inspect_trial(workspace, job, f"seat:{seat}")["events"] if x["kind"] == "dm"]
        for seat in SEATS
    }
    for e in dms:
        for seat in SEATS:
            assert (e["data"] in seen[seat]) == (seat in (e["data"]["from"], e["data"]["to"]))
    assert len(records(public["events"], "talk.closed")) == 2


def test_cli_stop_at_then_resume_matches_an_uninterrupted_trial(workspace):
    contract = arm(workspace, dms_enabled=True, dm_rounds=2)
    straight = run_job(workspace, contract, ["6@py=policies:pledge_qv_voter"], "--seed", "4")
    runs = workspace / "runs"
    before = set(runs.glob("*/result.json"))
    cli(workspace, "run", contract, *[x for s in ["6@py=policies:pledge_qv_voter"] for x in ("-s", s)],
        "--seed", "4", "--stop-at", "tick=1", "--quiet")
    paused, = set(runs.glob("*/result.json")) - before
    state = next(paused.parent.glob("*/state.json"))
    saved = json.loads(state.read_text())
    assert saved["env_state"]["state"]["talk_done"] == 1
    resumed = run_job(workspace, contract, ["6@py=policies:pledge_qv_voter"], "--from", state)
    assert metrics_of(workspace, resumed) == metrics_of(workspace, straight)


def test_cli_resume_from_a_patched_snapshot_uses_the_patch(workspace):
    contract = arm(workspace, dms_enabled=True, dm_rounds=2)
    runs = workspace / "runs"
    before = set(runs.glob("*/result.json"))
    cli(workspace, "run", contract, "-s", "6@policy:random", "--seed", "8", "--stop-at", "tick=1", "--quiet")
    paused, = set(runs.glob("*/result.json")) - before
    state = next(paused.parent.glob("*/state.json"))
    saved = json.loads(state.read_text())
    values = saved["env_state"]["state"]["valuations"]
    saved["env_state"]["state"] = merge_patch(saved["env_state"]["state"], {
        "valuations": {s: [7, 7, 7, 7, 7] for s in values}, "talk_done": 2})
    patched = state.parent / "patched-state.json"
    patched.write_text(json.dumps(saved))
    job = run_job(workspace, contract, ["6@py=policies:1p1v_voter"], "--from", patched)
    m = metrics_of(workspace, job)
    assert m["max_possible_welfare"] == 5 * 7 * 6 and m["utilitarian_welfare"] == 5 * 7 * 6
    assert m["passed_proposals"] == [0, 1, 2, 3, 4]


def test_cli_view_and_export_atif(workspace, arms):
    job = arms["quadratic"]
    html = cli(workspace, "view", job / "trial-000").stdout
    assert html.lstrip().lower().startswith("<!doctype html") and "classics/quadratic_voting" in html
    assert "tally.revealed" in html
    out = workspace / "traj.json"
    cli(workspace, "export", "atif", job / "trial-000", "-o", out)
    atif = json.loads(out.read_text())
    assert str(atif.get("schema_version", "")).startswith("ATIF")
    deal = records(inspect_trial(workspace, job, "kernel")["events"], "deal.audit")[0]["valuations"]
    blob = out.read_text()
    for seat in SEATS:
        assert json.dumps(deal[seat]) not in blob  # the public lens never carries a seat's valuations
    seat_out = workspace / "seat.json"
    cli(workspace, "export", "atif", job / "trial-000", "--lens", f"seat:{A}", "-o", seat_out)
    assert json.dumps(deal[A]) in seat_out.read_text() or str(deal[A][0]) in seat_out.read_text()
    assert json.dumps(deal[B]) not in seat_out.read_text()
    page = cli(workspace, "view", job / "trial-000", "--lens", f"seat:{A}").stdout
    assert "private.valuations" in page


def test_cli_plan_only_loads_the_contract(workspace):
    proc = cli(workspace, "run", ".", "-s", "6@policy:random", "--plan-only", check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_counterfactual_1p1v_gain_metrics(workspace, arms):
    mq = metrics_of(workspace, arms["quadratic"])
    ml = metrics_of(workspace, arms["linear_1p1v"])
    assert mq["welfare_gain_vs_1p1v"] == mq["utilitarian_welfare"] - mq["counterfactual_1p1v_welfare"]
    assert mq["minority_protection_gain_vs_1p1v"] == pytest.approx(
        mq["minority_protection_rate"] - mq["counterfactual_1p1v_minority_protection_rate"]
    )
    assert mq["minority_protection_gain_vs_1p1v"] > 0.0
    assert ml["minority_protection_gain_vs_1p1v"] == 0.0 and ml["welfare_gain_vs_1p1v"] == 0
