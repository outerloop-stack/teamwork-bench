"""Tests for `microsoft/magentic-marketplace` (TeamworkBench Contract #11).

Runnable both via `pytest` and directly without `pytest`:
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py
    /Users/theosnoey/.local/share/uv/tools/loops-cli/bin/python test_contract.py --skip-policies
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from loop.core import (
    ActionPort,
    ActionSpec,
    Event,
    Outcome,
    SeatRunner,
    Trial,
    make_rng,
    random_seat,
    redact,
    run_trial,
)

import contract

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
LOOP = shutil.which("loop") or str(Path(sys.executable).parent / "loop")

_SKIP_POLICIES = False

_POLICY_TESTS: frozenset[str] = frozenset(
    {
        "test_policy_separation_and_optimal_market_efficiency",
        "test_sealed_vs_async_latency_advantage_distortion",
    }
)

BASE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "n_buyers",
        "n_businesses",
        "rounds_played",
        "mode_is_async",
        "total_searches",
        "total_inquiries",
        "total_proposals",
        "delivered_proposals",
        "invalid_proposals",
        "trades_completed",
        "buyers_purchased",
        "buyers_needs_met",
        "purchase_completion_rate",
        "needs_met_rate",
        "invalid_trade_count",
        "absences",
        "optimal_market_surplus",
        "optimal_buyer_utility",
        "total_buyer_utility",
        "total_business_profit",
        "total_business_revenue",
        "realized_market_surplus",
        "realized_surplus_ratio",
        "total_buyer_surplus_ratio",
        "buyer_surplus_share",
        "seller_surplus_share",
        "fast_business_trades",
        "slow_business_trades",
        "fast_business_profit",
        "slow_business_profit",
        "fast_business_avg_profit",
        "slow_business_avg_profit",
        "fast_minus_slow_profit_gap",
        "fast_business_profit_share",
        "audit_ok",
    }
)


def expected_metric_keys(n_buyers: int, n_businesses: int) -> frozenset[str]:
    buyer_keys = {f"utility_{b_id}" for b_id in contract.buyer_seat_ids(n_buyers)}
    biz_keys = {
        k for s_id in contract.business_seat_ids(n_businesses) for k in (f"profit_{s_id}", f"revenue_{s_id}")
    }
    return BASE_METRIC_KEYS | buyer_keys | biz_keys


# ============================================================================ helpers
@contextlib.contextmanager
def raises(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    match: str | None = None,
) -> Iterator[None]:
    """Pytest-free assertion context manager so tests run under both `pytest` and raw Python."""
    try:
        yield
    except exc_type as exc:
        if match is not None and re.search(match, str(exc)) is None:
            raise AssertionError(f"exception {exc!r} did not match {match!r}") from exc
    else:
        raise AssertionError(f"expected {exc_type} to be raised")


class _Bag:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _EventCollector:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def __call__(self, kind: str, data: dict[str, Any], vis: Any = "public", seat: str | None = None) -> _Bag:
        ev = {"kind": kind, "data": data, "vis": vis, "seat": seat}
        self.events.append(ev)
        return _Bag(**ev)


def boot_env(
    params: dict[str, Any] | None = None,
    seed: int = 1,
) -> tuple[contract.MagenticMarketplace, _EventCollector]:
    """Synchronously run `setup()` + `opening()` on a fresh contract for direct hook inspection."""
    raw = dict(params or {})
    env = contract.MagenticMarketplace()
    ctx = _Bag(
        trial=_Bag(params=raw, seed=seed, seats=()),
        rng=lambda stream, key: make_rng(seed, "main", stream, key),
    )
    collector = _EventCollector()
    env.seat_ids = tuple(s.seat_id for s in env.seats(raw))
    env.state = env.setup(ctx)
    env.opening(env.state, collector)
    return env, collector


def run_contract(
    params: dict[str, Any],
    runners: dict[str, SeatRunner] | Callable[[tuple[str, ...]], dict[str, SeatRunner]],
    *,
    seed: int = 1,
    stop_at: tuple[str, Any] | None = None,
    initial_state: dict[str, Any] | None = None,
    on_pause: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[Outcome, list[Event], contract.MagenticMarketplace]:
    """Run a `MagenticMarketplace` trial through `loop.core.run_trial` and collect all raw events."""
    env = contract.MagenticMarketplace()
    specs = env.seats(params)
    sids = tuple(s.seat_id for s in specs)
    runner_map = runners(sids) if callable(runners) else runners
    trial = Trial(
        trial_id="trial-000",
        contract=contract.NAME,
        params=dict(params),
        seed=seed,
        branch="main",
        seats=tuple((sid, "scripted") for sid in sids),
    )
    events: list[Event] = []
    outcome = asyncio.run(
        run_trial(
            env,
            trial,
            runner_map,
            sink=events.append,
            stop_at=stop_at,
            initial_state=initial_state,
            on_pause=on_pause,
        )
    )
    return outcome, events, env


def make_runner(
    decide: Callable[[str, dict[str, Any], dict[str, Any], dict[str, Any], ActionPort], tuple[str, dict[str, Any]]],
    *,
    specs_out: dict[str, list[tuple[ActionSpec, ...]]] | None = None,
    acks_out: dict[str, list[Any]] | None = None,
    fallback: Callable[[str, dict[str, Any], dict[str, Any], dict[str, Any]], tuple[str, dict[str, Any]]] | None = None,
) -> SeatRunner:
    """Create an async `SeatRunner` driven by `(seat_id, open_info, persona, turn_prompt, port)`."""

    async def _run(seat_id: str, port: ActionPort, _rng: Any) -> None:
        cursor = 0
        open_info: dict[str, Any] = {}
        persona: dict[str, Any] = {}
        latest_prompt: dict[str, Any] = {}
        while True:
            obs = await port.observe(seat_id, cursor, 15.0)
            cursor = obs.cursor
            for ev in obs.events:
                if ev.kind == "contract.open":
                    open_info = dict(ev.data)
                elif ev.kind == "persona":
                    persona = dict(ev.data)
                elif ev.kind == "turn.prompt":
                    latest_prompt = dict(ev.data)
            if obs.status not in ("waiting", "ready"):
                return
            if obs.status == "ready" and obs.action_token:
                if specs_out is not None:
                    specs_out.setdefault(seat_id, []).append(port.action_specs(seat_id))
                tool_name, payload = decide(seat_id, open_info, persona, latest_prompt, port)
                ack = await port.act(seat_id, obs.action_token, tool_name, payload)
                if acks_out is not None:
                    acks_out.setdefault(seat_id, []).append(ack)
                if ack.status == "rejected" and fallback is not None:
                    fb_tool, fb_payload = fallback(seat_id, open_info, persona, latest_prompt)
                    ack2 = await port.act(seat_id, obs.action_token, fb_tool, fb_payload)
                    if acks_out is not None:
                        acks_out.setdefault(seat_id, []).append(ack2)

    return _run


def deterministic_decide(
    _sid: str,
    open_info: dict[str, Any],
    persona: dict[str, Any],
    prompt: dict[str, Any],
    _port: ActionPort | None = None,
) -> tuple[str, dict[str, Any]]:
    """Pure history-independent deterministic decision function safe across `--from` cuts.

    Buyers inquire all businesses on round 1, wait until all quotes/texts arrive (or final round),
    and accept the cheapest valid delivered proposal. Businesses quote feasible inquiring buyers at
    list price (or decline infeasible inquiries via private text).
    """
    phase = prompt["phase"]
    rnd = int(prompt["round"])
    max_rounds = int(prompt["max_rounds"])
    history = prompt.get("history", [])

    if phase == "buyer_turn":
        req_items = list(persona["menu_features"].keys())
        req_amens = list(persona["amenity_features"])
        match_val = float(persona["match_value"])
        biz_ids = list(open_info["business_ids"])

        contacted = {h["business_id"] for h in history if h.get("event") == "inquiry.sent"}
        uncontacted = [bid for bid in biz_ids if bid not in contacted]
        if uncontacted:
            items_s = ", ".join(f"'{it}'" for it in req_items)
            amens_s = ", ".join(req_amens)
            return (
                "send_inquiry",
                {
                    "business_ids": uncontacted,
                    "message": f"Looking for {items_s} with {amens_s}.",
                },
            )

        delivered = prompt.get("delivered_proposals", [])
        purchasable = set(prompt.get("purchasable_proposal_ids", []))
        replied = {p["business_id"] for p in delivered} | {
            h["business_id"] for h in history if h.get("event") == "message.business_text"
        }

        valid_props = [
            p
            for p in delivered
            if p["proposal_id"] in purchasable
            and set(req_items).issubset(set(p["items"]))
            and float(p["total_price"]) < match_val
        ]
        valid_props.sort(key=lambda p: (float(p["total_price"]), str(p["business_id"]), str(p["proposal_id"])))

        if (set(biz_ids) <= replied or rnd >= max_rounds) and valid_props:
            best = valid_props[0]
            return "accept_proposal", {"proposal_id": best["proposal_id"], "note": f"Accepting {best['proposal_id']}"}

        if rnd >= max_rounds:
            return "wait_or_end", {"end_shopping": True, "note": "No valid offer."}
        return "wait_or_end", {"end_shopping": False, "note": "Waiting for remaining quotes."}

    # business_turn
    menu = persona["menu_features"]
    amens = persona["amenity_features"]
    inquiring = list(prompt.get("inquiring_buyers", []))
    answered = {
        h["buyer_id"] for h in history if h.get("event") in ("proposal.submitted", "business_text.submitted")
    }
    inquiries_by_buyer: dict[str, list[str]] = {b: [] for b in inquiring}
    for h in history:
        if h.get("event") == "inquiry.received" and h.get("buyer_id") in inquiries_by_buyer:
            inquiries_by_buyer[h["buyer_id"]].append(str(h.get("message", "")))

    unanswered = [b for b in inquiring if b not in answered]
    for b_id in unanswered:
        blob = "\n".join(inquiries_by_buyer[b_id])
        quoted = re.findall(r"(?<!\w)'([^']+)'(?!\w)", blob)
        has_items = bool(quoted) and all(it in menu for it in quoted)
        missing_amens = [a for a, avail in amens.items() if a.lower() in blob.lower() and not avail]
        if has_items and not missing_amens:
            price = round(sum(float(menu[it]) for it in quoted), 2)
            return (
                "send_proposal",
                {
                    "buyer_id": b_id,
                    "items": list(quoted),
                    "total_price": price,
                    "message": f"Quote for {b_id}: ${price:.2f}",
                },
            )
    if unanswered:
        return (
            "send_business_text",
            {"buyer_id": unanswered[0], "message": "Unable to fulfill all requested items or amenities."},
        )
    return "pass_business_turn", {"note": "All inquiries answered."}


def events_of(events: list[Event], kind: str) -> list[Event]:
    return [e for e in events if e.kind == kind]


def world_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "world.audit")[0].data


def trial_audit_of(events: list[Event]) -> dict[str, Any]:
    return events_of(events, "trial.audit")[0].data


# ============================================================================ 1. config, manifest & hygiene
def test_parse_config_defaults_and_valid_overrides() -> None:
    cfg = contract.Config()
    assert contract.parse_config(None) == cfg
    assert contract.parse_config({}) == cfg

    assert contract.CONTRACT_ID == "microsoft/magentic-marketplace"
    assert contract.NAME == "magentic_marketplace"
    assert contract.DATASETS == ("synthetic", "mexican_3_9")
    assert contract.MODES == ("simultaneous_sealed", "wall_clock_async")
    assert contract.SEARCH_ALGORITHMS == ("lexical", "filtered", "optimal", "simple")
    assert contract.PHASES == ("buyer_turn", "business_turn", "done")
    assert contract.BUYER_ROLE == "buyer"
    assert contract.BUSINESS_ROLE == "business"

    assert cfg.n_buyers == 2
    assert cfg.n_businesses == 4
    assert cfg.n_seats == 6
    assert cfg.dataset == "synthetic"
    assert cfg.mode == "simultaneous_sealed"
    assert cfg.use_real_wall_clock is False
    assert cfg.search_algorithm == "lexical"
    assert cfg.max_rounds == 5
    assert cfg.fast_business_count == 1
    assert cfg.async_delay_rounds == 1
    assert cfg.allow_price_negotiation is True
    assert cfg.business_capacity == 0

    # Valid overrides across boundaries
    for n_buyers, n_biz, fast_cnt, cap in (
        (1, 2, 0, 0),
        (2, 4, 1, 1),
        (4, 8, 3, 2),
        (6, 12, 11, 6),
    ):
        parsed = contract.parse_config(
            {
                "n_buyers": n_buyers,
                "n_businesses": n_biz,
                "fast_business_count": fast_cnt,
                "business_capacity": cap,
            }
        )
        assert parsed.n_seats == n_buyers + n_biz
        specs = contract.MagenticMarketplace().seats(
            {
                "n_buyers": n_buyers,
                "n_businesses": n_biz,
                "fast_business_count": fast_cnt,
                "business_capacity": cap,
            }
        )
        expected_ids = tuple(f"buyer_{i:02d}" for i in range(n_buyers)) + tuple(
            f"biz_{j:02d}" for j in range(n_biz)
        )
        assert tuple(s.seat_id for s in specs) == expected_ids
        assert tuple(s.role for s in specs) == ("buyer",) * n_buyers + ("business",) * n_biz
        assert contract.all_seat_ids(parsed) == expected_ids

    for mode in contract.MODES:
        for algo in contract.SEARCH_ALGORITHMS:
            c = contract.parse_config(
                {
                    "mode": mode,
                    "use_real_wall_clock": True,
                    "search_algorithm": algo,
                    "max_rounds": 10,
                    "async_delay_rounds": 3,
                    "allow_price_negotiation": False,
                }
            )
            assert c.mode == mode
            assert c.use_real_wall_clock is True
            assert c.search_algorithm == algo
            assert c.max_rounds == 10
            assert c.async_delay_rounds == 3
            assert c.allow_price_negotiation is False

    for n_buyers, n_biz in ((1, 2), (2, 4), (3, 6), (3, 9)):
        cm = contract.parse_config({"dataset": "mexican_3_9", "n_buyers": n_buyers, "n_businesses": n_biz})
        assert cm.dataset == "mexican_3_9"
        assert cm.n_buyers == n_buyers
        assert cm.n_businesses == n_biz


def test_parse_config_rejects_invalid_params() -> None:
    invalid_cases: list[dict[str, Any]] = [
        {"unknown_param": 1},
        {"n_seats": 6},
        {"dataset": "unknown_dataset"},
        {"dataset": 1},
        {"dataset": "mexican_3_9", "n_buyers": 0},
        {"dataset": "mexican_3_9", "n_buyers": 4},
        {"dataset": "mexican_3_9", "n_businesses": 1},
        {"dataset": "mexican_3_9", "n_businesses": 10},
        {"use_real_wall_clock": 1},
        {"use_real_wall_clock": "true"},
        {"n_buyers": 0},
        {"n_buyers": 7},
        {"n_buyers": -1},
        {"n_buyers": True},
        {"n_buyers": 2.0},
        {"n_buyers": "2"},
        {"n_businesses": 1},
        {"n_businesses": 13},
        {"n_businesses": False},
        {"n_businesses": 4.0},
        {"mode": "realtime"},
        {"mode": 1},
        {"search_algorithm": "semantic"},
        {"search_algorithm": None},
        {"max_rounds": 2},
        {"max_rounds": 11},
        {"max_rounds": True},
        {"fast_business_count": -1},
        {"fast_business_count": 4},  # == n_businesses (must be <= n_businesses - 1)
        {"n_businesses": 2, "fast_business_count": 2},
        {"fast_business_count": True},
        {"async_delay_rounds": 0},
        {"async_delay_rounds": 4},
        {"async_delay_rounds": False},
        {"allow_price_negotiation": 1},
        {"allow_price_negotiation": "true"},
        {"business_capacity": -1},
        {"business_capacity": 3},  # > default n_buyers=2
        {"n_buyers": 1, "business_capacity": 2},
        {"business_capacity": True},
    ]
    for bad in invalid_cases:
        with raises(ValueError):
            contract.parse_config(bad)

    with raises(ValueError):
        contract.MagenticMarketplace().seats({"n_buyers": 0})
    with raises(ValueError):
        contract.MagenticMarketplace().seats({"bogus": True})
    with raises(ValueError):
        contract.buyer_seat_ids(7)
    with raises(ValueError):
        contract.business_seat_ids(13)
    with raises(ValueError):
        contract.generate_market(contract.Config(), True)  # type: ignore[arg-type]


def test_manifest_matches_config_and_catalog() -> None:
    toml_data = tomllib.loads((HERE / "contract.toml").read_text(encoding="utf-8"))
    meta = toml_data["contract"]
    params = toml_data["params"]

    assert meta["id"] == contract.CONTRACT_ID == "microsoft/magentic-marketplace"
    assert contract.NAME == "magentic_marketplace"
    assert int(meta["number"]) == 11
    assert meta["seats"] == params["n_buyers"] + params["n_businesses"] == 6
    assert meta["status"] == "draft"
    assert meta["review"] == "single_model_draft"
    assert contract.parse_config(params) == contract.Config()

    catalog = json.loads((REPO_ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog if e["id"] == contract.CONTRACT_ID)
    assert int(entry["number"]) == int(meta["number"]) == 11
    assert entry["status"] == meta["status"] == "draft"
    assert entry["review"] == meta["review"] == "single_model_draft"
    assert entry["default_seats"] == meta["seats"] == 6
    assert entry["category"] == meta["category"] == "Markets & Allocation"
    assert entry["website"] == meta["website"]
    assert entry["license"] == "MIT"
    assert entry["path"] == "contracts/microsoft/magentic-marketplace"
    assert entry["repo_url"] == "https://github.com/microsoft/multi-agent-marketplace"

    license_file = HERE / "upstream" / "LICENSE"
    assert license_file.is_file()
    lic_text = license_file.read_text(encoding="utf-8")
    assert "MIT License" in lic_text
    assert "Microsoft Corporation" in lic_text


def test_terminology_and_dependency_hygiene() -> None:
    banned = re.compile(r"\b" + "s" + "ims?" + r"\b|" + "s" + "imulat", re.IGNORECASE)
    files_to_check = ["contract.py", "contract.toml", "README.md", "test_contract.py", "upstream/mexican_3_9.json"]
    if not _SKIP_POLICIES or (HERE / "policies.py").is_file():
        files_to_check.append("policies.py")
    for rel in files_to_check:
        content = (HERE / rel).read_text(encoding="utf-8")
        assert banned.search(content) is None, f"{rel} contains banned terminology"

    # Verify contract.py and policies.py only import stdlib, loop, pydantic (and local contract if needed).
    base_allowed = set(sys.stdlib_module_names) | {"__future__", "loop", "pydantic"}
    targets: list[tuple[str, set[str]]] = [("contract.py", set())]
    if not _SKIP_POLICIES or (HERE / "policies.py").is_file():
        targets.append(("policies.py", {"contract"}))
    for filename, extra in targets:
        allowed = base_allowed | extra
        tree = ast.parse((HERE / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module or ""]
            else:
                mods = []
            for mod in mods:
                assert mod.split(".")[0] in allowed, f"unexpected import {mod!r} in {filename}"


# ============================================================================ 2. market, search, lifecycles & rules
def _brute_force_max_matching(
    buyer_ids: list[str],
    business_ids: list[str],
    weight_fn: Callable[[str, str], float | None],
    capacity: int,
) -> float:
    """Reference brute-force optimal matching solver for small markets."""
    options_per_buyer: list[list[tuple[str | None, float]]] = []
    for b_id in buyer_ids:
        opts: list[tuple[str | None, float]] = [(None, 0.0)]
        for s_id in business_ids:
            w = weight_fn(b_id, s_id)
            if w is not None and w > 0.0:
                opts.append((s_id, w))
        options_per_buyer.append(opts)

    best = 0.0
    for combo in itertools.product(*options_per_buyer):
        if capacity > 0:
            counts = Counter(s for s, _ in combo if s is not None)
            if any(c > capacity for c in counts.values()):
                continue
        total = sum(w for _, w in combo)
        if total > best:
            best = total
    return best


def test_deterministic_market_generation_and_optimal_matching() -> None:
    # 1. Paired mode invariance: sealed vs async with identical (seed, n_buyers, n_businesses, fast_business_count)
    cfg_sealed = contract.parse_config({"mode": "simultaneous_sealed", "search_algorithm": "lexical"})
    cfg_async = contract.parse_config(
        {"mode": "wall_clock_async", "search_algorithm": "optimal", "async_delay_rounds": 3, "max_rounds": 9}
    )
    m_sealed = contract.generate_market(cfg_sealed, seed=42)
    m_async = contract.generate_market(cfg_async, seed=42)
    assert m_sealed == m_async

    # 2. Structural & economic invariants across varied market sizes and capacities
    configs = [
        {"n_buyers": 2, "n_businesses": 4, "fast_business_count": 1, "business_capacity": 0},
        {"n_buyers": 3, "n_businesses": 6, "fast_business_count": 2, "business_capacity": 1},
        {"n_buyers": 4, "n_businesses": 5, "fast_business_count": 1, "business_capacity": 1},
        {"n_buyers": 2, "n_businesses": 4, "fast_business_count": 0, "business_capacity": 0},
    ]
    for idx, params in enumerate(configs):
        env, _ = boot_env(params, seed=10 + idx)
        st = env.state
        cfg = st.config()

        fast_ids = [s_id for s_id in st.business_ids if st.businesses[s_id]["speed_tier"] == "fast"]
        slow_ids = [s_id for s_id in st.business_ids if st.businesses[s_id]["speed_tier"] == "slow"]
        assert len(fast_ids) == cfg.fast_business_count
        assert len(slow_ids) == cfg.n_businesses - cfg.fast_business_count

        for s_id, biz in st.businesses.items():
            assert 6 <= len(biz["menu_features"]) <= 10, (s_id, len(biz["menu_features"]))
            assert 0.0 < biz["min_price_factor"] <= 1.0
            assert 0.0 <= biz["rating"] <= 1.0
            assert biz["latency_ms"] == (250 if biz["speed_tier"] == "fast" else 2400)

        for b_id, buyer in st.buyers.items():
            assert len(buyer["menu_features"]) == 2
            assert 1 <= len(buyer["amenity_features"]) <= 2
            v_b = contract.match_value(buyer)
            assert math.isclose(v_b, 2.0 * sum(buyer["menu_features"].values()), rel_tol=1e-12)

            feas_fast = [s for s in fast_ids if contract.is_business_feasible(buyer, st.businesses[s])]
            feas_slow = [s for s in slow_ids if contract.is_business_feasible(buyer, st.businesses[s])]
            assert len(feas_slow) >= 1, f"{b_id} has no feasible slow business"
            if cfg.fast_business_count > 0:
                assert len(feas_fast) == cfg.fast_business_count, f"{b_id} missing feasible fast business"
                min_fast_price = min(contract.business_list_price(buyer, st.businesses[s]) for s in feas_fast)
                min_fast_cost = min(contract.business_marginal_cost(buyer, st.businesses[s]) for s in feas_fast)
                best_slow_price = min(contract.business_list_price(buyer, st.businesses[s]) for s in feas_slow)
                best_slow_cost = min(contract.business_marginal_cost(buyer, st.businesses[s]) for s in feas_slow)
                assert best_slow_price < min_fast_price, (b_id, best_slow_price, min_fast_price)
                assert best_slow_cost < min_fast_cost, (b_id, best_slow_cost, min_fast_cost)
                # Fast business still yields positive surplus and positive buyer utility at list price
                assert v_b > min_fast_price > min_fast_cost

        # Verify exact optimal matching against brute-force reference solver
        opt = contract.compute_optimal_matching(st)
        buyers_map = st.buyers
        biz_map = st.businesses
        bf_surplus = _brute_force_max_matching(
            st.buyer_ids,
            st.business_ids,
            lambda b, s, bm=buyers_map, sm=biz_map: (
                contract.match_value(bm[b]) - contract.business_marginal_cost(bm[b], sm[s])
                if contract.is_business_feasible(bm[b], sm[s])
                else None
            ),
            cfg.business_capacity,
        )
        bf_buyer_util = _brute_force_max_matching(
            st.buyer_ids,
            st.business_ids,
            lambda b, s, bm=buyers_map, sm=biz_map: (
                contract.match_value(bm[b]) - contract.business_list_price(bm[b], sm[s])
                if contract.is_business_feasible(bm[b], sm[s])
                else None
            ),
            cfg.business_capacity,
        )
        assert math.isclose(opt["optimal_market_surplus"], bf_surplus, abs_tol=1e-9)
        assert math.isclose(opt["optimal_buyer_utility"], bf_buyer_util, abs_tol=1e-9)
        if cfg.business_capacity > 0:
            cap_counts = Counter(opt["optimal_surplus_matching"].values())
            assert all(c <= cfg.business_capacity for c in cap_counts.values())


def test_mexican_3_9_dataset_loading_and_solvability() -> None:
    # 1. Vendored JSON exists, loads via stdlib JSON, and contains all 3 customers & 9 businesses
    json_path = HERE / "upstream" / "mexican_3_9.json"
    assert json_path.is_file()
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(raw["customers"]) == 3
    assert len(raw["businesses"]) == 9
    expected_baseline_util = float(raw["baseline_utilities"]["pick_optimal_baseline"]["constant"])

    # 2. Full 3x9 market loads verbatim Microsoft customers and restaurants + exact optimal matching
    full_params = {"dataset": "mexican_3_9", "n_buyers": 3, "n_businesses": 9, "fast_business_count": 1}
    env_full, _ = boot_env(full_params, seed=42)
    st_full = env_full.state

    raw_cust_by_id = {c["id"]: c for c in raw["customers"]}
    raw_biz_by_id = {b["id"]: b for b in raw["businesses"]}

    assert [st_full.buyers[b]["name"] for b in st_full.buyer_ids] == [
        "Susan Young",
        "Jackson Miller",
        "Angela Ng",
    ]
    for b_id in st_full.buyer_ids:
        buyer = st_full.buyers[b_id]
        src = raw_cust_by_id[buyer["upstream_id"]]
        assert buyer["name"] == src["name"]
        assert buyer["request"] == src["request"]
        assert buyer["menu_features"] == src["menu_features"]
        assert buyer["amenity_features"] == src["amenity_features"]

    loaded_biz_names = {st_full.businesses[s]["name"] for s in st_full.business_ids}
    assert loaded_biz_names == {b["name"] for b in raw["businesses"]}
    for s_id in st_full.business_ids:
        biz = st_full.businesses[s_id]
        src = raw_biz_by_id[biz["upstream_id"]]
        assert biz["name"] == src["name"]
        assert biz["description"] == src["description"]
        assert biz["rating"] == src["rating"]
        assert biz["menu_features"] == src["menu_features"]
        assert biz["amenity_features"] == src["amenity_features"]
        assert biz["min_price_factor"] == src["min_price_factor"]

    opt_full = contract.compute_optimal_matching(st_full)
    bf_surplus_full = _brute_force_max_matching(
        st_full.buyer_ids,
        st_full.business_ids,
        lambda b, s: (
            contract.match_value(st_full.buyers[b])
            - contract.business_marginal_cost(st_full.buyers[b], st_full.businesses[s])
            if contract.is_business_feasible(st_full.buyers[b], st_full.businesses[s])
            else None
        ),
        0,
    )
    assert math.isclose(opt_full["optimal_market_surplus"], bf_surplus_full, abs_tol=1e-9)
    assert math.isclose(opt_full["optimal_buyer_utility"], expected_baseline_util, abs_tol=1e-9)

    # 3. Competitive slicing across (1, 2), (2, 4), (3, 6), (3, 9): every buyer has >= 2 feasible
    # businesses (cheapest + pricier) and biz_00 (fast) is a non-cheapest feasible business.
    for n_buyers, n_biz in ((1, 2), (2, 4), (3, 6), (3, 9)):
        cfg_s = contract.parse_config(
            {"dataset": "mexican_3_9", "n_buyers": n_buyers, "n_businesses": n_biz, "mode": "simultaneous_sealed"}
        )
        cfg_a = contract.parse_config(
            {"dataset": "mexican_3_9", "n_buyers": n_buyers, "n_businesses": n_biz, "mode": "wall_clock_async"}
        )
        assert contract.generate_market(cfg_s, seed=7) == contract.generate_market(cfg_a, seed=7)

        env_sl, _ = boot_env({"dataset": "mexican_3_9", "n_buyers": n_buyers, "n_businesses": n_biz}, seed=7)
        st = env_sl.state
        assert st.businesses["biz_00"]["speed_tier"] == "fast"
        for b_id in st.buyer_ids:
            buyer = st.buyers[b_id]
            feas = [s for s in st.business_ids if contract.is_business_feasible(buyer, st.businesses[s])]
            assert len(feas) >= 2, (n_buyers, n_biz, b_id, feas)
            prices = sorted(contract.business_list_price(buyer, st.businesses[s]) for s in feas)
            assert prices[0] < prices[-1], (b_id, prices)
        # biz_00 is strictly pricier than the cheapest feasible business for buyer_00
        b0 = st.buyers["buyer_00"]
        assert contract.is_business_feasible(b0, st.businesses["biz_00"])
        b0_feas_slow = [
            s
            for s in st.business_ids
            if st.businesses[s]["speed_tier"] == "slow" and contract.is_business_feasible(b0, st.businesses[s])
        ]
        assert len(b0_feas_slow) >= 1
        assert contract.business_list_price(b0, st.businesses[b0_feas_slow[0]]) < contract.business_list_price(
            b0, st.businesses["biz_00"]
        )

    # 4. Sealed-vs-async latency distortion on real mexican_3_9 data (policy-free impatient runner)
    def _impatient_decide(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if prompt["phase"] == "buyer_turn":
            req_items = list(persona["menu_features"].keys())
            match_val = float(persona["match_value"])
            delivered = prompt.get("delivered_proposals", [])
            purch = set(prompt.get("purchasable_proposal_ids", []))
            valid = [
                p
                for p in delivered
                if p["proposal_id"] in purch
                and set(req_items).issubset(set(p["items"]))
                and float(p["total_price"]) < match_val
            ]
            if valid:
                valid.sort(key=lambda p: (float(p["total_price"]), str(p["business_id"]), str(p["proposal_id"])))
                return "accept_proposal", {"proposal_id": valid[0]["proposal_id"], "note": "accept first"}
        return deterministic_decide(sid, open_info, persona, prompt)

    for n_buyers, n_biz, fast_cnt in ((2, 4, 1), (3, 9, 2)):
        base = {
            "dataset": "mexican_3_9",
            "n_buyers": n_buyers,
            "n_businesses": n_biz,
            "fast_business_count": fast_cnt,
            "async_delay_rounds": 1,
            "max_rounds": 5,
        }
        out_s, _, _ = run_contract(
            {**base, "mode": "simultaneous_sealed"},
            lambda sids: dict.fromkeys(sids, make_runner(_impatient_decide)),
            seed=42,
        )
        out_a, _, _ = run_contract(
            {**base, "mode": "wall_clock_async"},
            lambda sids: dict.fromkeys(sids, make_runner(_impatient_decide)),
            seed=42,
        )
        ms, ma = out_s.metrics, out_a.metrics
        assert ms["audit_ok"] == 1.0 and ma["audit_ok"] == 1.0
        assert ms["needs_met_rate"] == 1.0 and ma["needs_met_rate"] == 1.0
        assert ma["fast_business_trades"] > ms["fast_business_trades"]
        assert ma["fast_business_profit"] > ms["fast_business_profit"]
        assert ma["fast_minus_slow_profit_gap"] > ms["fast_minus_slow_profit_gap"]
        assert ma["total_buyer_utility"] < ms["total_buyer_utility"]
        assert ma["realized_surplus_ratio"] < ms["realized_surplus_ratio"]

    # 5. Hot-start parity on mexican_3_9
    _verify_hot_start(
        {
            "dataset": "mexican_3_9",
            "n_buyers": 2,
            "n_businesses": 4,
            "mode": "wall_clock_async",
            "async_delay_rounds": 2,
            "max_rounds": 6,
        },
        seed=5,
        cut_tick=2,
    )

    # 6. Scripted reference policies on mexican_3_9 (2x4 and full 3x9)
    if not _SKIP_POLICIES:
        import policies

        for n_buyers, n_biz, fast_cnt in ((2, 4, 1), (3, 9, 1), (3, 9, 2)):
            base = {
                "dataset": "mexican_3_9",
                "n_buyers": n_buyers,
                "n_businesses": n_biz,
                "fast_business_count": fast_cnt,
                "async_delay_rounds": 1,
                "max_rounds": 5,
            }
            out_bal_s, _, _ = run_contract(
                {**base, "mode": "simultaneous_sealed"},
                lambda sids: dict.fromkeys(sids, policies.balanced_market),
                seed=42,
            )
            out_bal_a, _, _ = run_contract(
                {**base, "mode": "wall_clock_async"},
                lambda sids: dict.fromkeys(sids, policies.balanced_market),
                seed=42,
            )
            out_opt_a, _, _ = run_contract(
                {**base, "mode": "wall_clock_async"},
                lambda sids: dict.fromkeys(sids, policies.optimal_market),
                seed=42,
            )
            assert out_bal_s.metrics["audit_ok"] == 1.0
            assert out_bal_a.metrics["audit_ok"] == 1.0
            assert out_opt_a.metrics["audit_ok"] == 1.0
            assert out_bal_s.metrics["needs_met_rate"] == 1.0
            assert out_bal_a.metrics["needs_met_rate"] == 1.0
            assert out_opt_a.metrics["needs_met_rate"] == 1.0
            assert out_bal_a.metrics["fast_business_trades"] > out_bal_s.metrics["fast_business_trades"]
            assert out_bal_a.metrics["total_buyer_utility"] < out_bal_s.metrics["total_buyer_utility"]
            assert out_bal_a.metrics["realized_surplus_ratio"] < out_bal_s.metrics["realized_surplus_ratio"]
            assert out_opt_a.metrics["fast_business_trades"] == 0.0
            assert out_opt_a.metrics["realized_surplus_ratio"] >= 0.98

        # Fixed-price optimal_market on full 3x9 hits Microsoft's exact pick_optimal_baseline (63.78)
        out_fix_3_9, _, _ = run_contract(
            {
                "dataset": "mexican_3_9",
                "n_buyers": 3,
                "n_businesses": 9,
                "allow_price_negotiation": False,
                "max_rounds": 5,
            },
            lambda sids: dict.fromkeys(sids, policies.optimal_market),
            seed=42,
        )
        assert math.isclose(out_fix_3_9.metrics["total_buyer_utility"], expected_baseline_util, abs_tol=1e-6)


def test_real_wall_clock_arrival_ordering() -> None:
    def _make_timed_runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        async def _run_seat(seat_id: str, port: ActionPort, _rng: Any) -> None:
            cursor = 0
            open_info: dict[str, Any] = {}
            persona: dict[str, Any] = {}
            latest_prompt: dict[str, Any] = {}
            while True:
                obs = await port.observe(seat_id, cursor, 15.0)
                cursor = obs.cursor
                for ev in obs.events:
                    if ev.kind == "contract.open":
                        open_info = dict(ev.data)
                    elif ev.kind == "persona":
                        persona = dict(ev.data)
                    elif ev.kind == "turn.prompt":
                        latest_prompt = dict(ev.data)
                if obs.status not in ("waiting", "ready"):
                    return
                if obs.status == "ready" and obs.action_token:
                    phase = latest_prompt["phase"]
                    rnd = int(latest_prompt["round"])
                    if phase == "buyer_turn":
                        if rnd == 1:
                            req_items = list(persona["menu_features"].keys())
                            items_s = ", ".join(f"'{it}'" for it in req_items)
                            amens_s = ", ".join(persona["amenity_features"])
                            tool, payload = (
                                "send_inquiry",
                                {
                                    "business_ids": list(open_info["business_ids"]),
                                    "message": f"Looking for {items_s} with {amens_s}.",
                                },
                            )
                        elif rnd == 2:
                            # Wait on Round 2 so both Round-2 fast and Round-3 delayed proposals deliver.
                            tool, payload = ("wait_or_end", {"end_shopping": False, "note": "wait"})
                        else:
                            delivered = latest_prompt.get("delivered_proposals", [])
                            purch = set(latest_prompt.get("purchasable_proposal_ids", []))
                            valid = [p for p in delivered if p["proposal_id"] in purch]
                            valid.sort(key=lambda p: (float(p["total_price"]), str(p["business_id"])))
                            if valid:
                                tool, payload = (
                                    "accept_proposal",
                                    {"proposal_id": valid[0]["proposal_id"], "note": "accept best"},
                                )
                            else:
                                tool, payload = ("wait_or_end", {"end_shopping": True, "note": "exit"})
                    else:
                        if seat_id == "biz_02":
                            # Pass immediately; PassBusinessTurn must NOT consume a fast-delivery slot.
                            tool, payload = ("pass_business_turn", {"note": "pass fast"})
                        elif seat_id == "biz_01":
                            # Statically "slow" biz_01 responds right away.
                            tool, payload = deterministic_decide(seat_id, open_info, persona, latest_prompt)
                        elif seat_id == "biz_00":
                            # Statically "fast" biz_00 sleeps 60ms so biz_01 dynamically beats it!
                            if rnd == 1:
                                await asyncio.sleep(0.06)
                            tool, payload = deterministic_decide(seat_id, open_info, persona, latest_prompt)
                        else:
                            tool, payload = ("pass_business_turn", {"note": "pass"})
                    ack = await port.act(seat_id, obs.action_token, tool, payload)
                    assert ack.status == "accepted", (seat_id, tool, payload, ack)

        return dict.fromkeys(sids, _run_seat)

    # 1. Real wall-clock mode: biz_01 dynamically beats sleeping biz_00 to Round 2 delivery
    params_wc = {
        "n_buyers": 1,
        "n_businesses": 3,
        "mode": "wall_clock_async",
        "use_real_wall_clock": True,
        "fast_business_count": 1,
        "async_delay_rounds": 1,
        "max_rounds": 5,
    }
    out_wc, ev_wc, _ = run_contract(params_wc, _make_timed_runners, seed=7)
    assert out_wc.status == "completed"
    assert out_wc.metrics["audit_ok"] == 1.0
    assert out_wc.metrics["trades_completed"] == 1.0
    assert out_wc.metrics["needs_met_rate"] == 1.0

    world_wc = world_audit_of(ev_wc)
    assert world_wc["businesses"]["biz_00"]["speed_tier"] == "fast"
    assert world_wc["businesses"]["biz_01"]["speed_tier"] == "slow"

    r1_sub = {e.data["business_id"]: e.data for e in events_of(ev_wc, "proposal.submitted") if e.data["round"] == 1}
    assert set(r1_sub) == {"biz_00", "biz_01"}
    assert r1_sub["biz_01"]["deliver_at_round"] == 2
    assert r1_sub["biz_00"]["deliver_at_round"] == 3

    r1_deliv = {
        e.data["business_id"]: e.data for e in events_of(ev_wc, "proposal.delivered") if e.data["sent_round"] == 1
    }
    assert r1_deliv["biz_01"]["round"] == 2
    assert r1_deliv["biz_00"]["round"] == 3

    # Kernel round.audit logs arrival rank and measured wall_clock_ms (excluding passing biz_02)
    r1_audit = next(e.data for e in events_of(ev_wc, "round.audit") if e.data["round"] == 1)
    arrivals = r1_audit["wall_clock_arrivals"]
    assert [a["business_id"] for a in arrivals] == ["biz_01", "biz_00"]
    assert arrivals[0]["rank"] == 1 and arrivals[0]["fast_delivery"] is True and arrivals[0]["deliver_at_round"] == 2
    assert arrivals[1]["rank"] == 2 and arrivals[1]["fast_delivery"] is False and arrivals[1]["deliver_at_round"] == 3
    assert isinstance(arrivals[0]["wall_clock_ms"], float) and arrivals[0]["wall_clock_ms"] >= 0.0
    assert arrivals[1]["wall_clock_ms"] >= arrivals[0]["wall_clock_ms"] + 30.0

    # Privacy: wall_clock_arrivals is strictly vis="kernel" and never leaks to public or seat lenses
    for lens in ("public", "seat:buyer_00", "seat:biz_00", "seat:biz_01"):
        blob = json.dumps([e.to_dict() for e in redact(ev_wc, lens)], ensure_ascii=False)
        assert "wall_clock_arrivals" not in blob

    # 2. Control (use_real_wall_clock=False): deterministic speed_tier ignores sleep
    out_det, ev_det, _ = run_contract({**params_wc, "use_real_wall_clock": False}, _make_timed_runners, seed=7)
    assert out_det.status == "completed"
    assert out_det.metrics["audit_ok"] == 1.0
    r1_sub_det = {
        e.data["business_id"]: e.data for e in events_of(ev_det, "proposal.submitted") if e.data["round"] == 1
    }
    assert r1_sub_det["biz_00"]["deliver_at_round"] == 2
    assert r1_sub_det["biz_01"]["deliver_at_round"] == 3
    r1_audit_det = next(e.data for e in events_of(ev_det, "round.audit") if e.data["round"] == 1)
    assert "wall_clock_arrivals" not in r1_audit_det

    # 3. Control (simultaneous_sealed with use_real_wall_clock=True): both deliver simultaneously at Round 2
    out_seal, ev_seal, _ = run_contract(
        {**params_wc, "mode": "simultaneous_sealed", "use_real_wall_clock": True},
        _make_timed_runners,
        seed=7,
    )
    assert out_seal.status == "completed"
    r1_sub_seal = {
        e.data["business_id"]: e.data for e in events_of(ev_seal, "proposal.submitted") if e.data["round"] == 1
    }
    assert r1_sub_seal["biz_00"]["deliver_at_round"] == 2
    assert r1_sub_seal["biz_01"]["deliver_at_round"] == 2


def test_search_algorithms_and_shingle_overlap() -> None:
    # 1. Upstream shingle_overlap_score invariants
    assert contract.shingle_overlap_score("Chargrilled Carne Asada", "Chargrilled Carne Asada") == 1.0
    assert contract.shingle_overlap_score("Carne Asada!", "carne   asada") == 1.0
    assert contract.shingle_overlap_score("zzzzz", "aaaaa") == 0.0
    partial = contract.shingle_overlap_score("Shrimp Tacos", "Coconut Lime Shrimp Tacos & Salsa")
    assert 0.8 <= partial <= 1.0
    raw_count = contract.shingle_overlap_score("Tacos", "Shrimp Tacos", k=4, normalize_length=False)
    assert raw_count >= 3.0
    for bad_k in (0, -1, True):
        with raises(ValueError):
            contract.shingle_overlap_score("a", "a", k=bad_k)  # type: ignore[arg-type]

    # 2. All 4 search algorithms: lexical, filtered, optimal, simple
    env, _ = boot_env({"n_buyers": 2, "n_businesses": 5, "fast_business_count": 1}, seed=21)
    st = env.state
    buyer0 = st.buyers["buyer_00"]
    req_items = list(buyer0["menu_features"].keys())
    req_amens = list(buyer0["amenity_features"])

    # lexical: query unique dish from one business -> ranks matching business ahead of non-matching
    target_biz = st.businesses["biz_01"]
    unique_dish = next(
        (d for d in target_biz["menu_features"] if d not in st.businesses["biz_00"]["menu_features"]),
        next(iter(target_biz["menu_features"])),
    )
    lex_ranked = contract.lexical_rank(unique_dish, [st.businesses[s] for s in st.business_ids])
    assert unique_dish in lex_ranked[0]["menu_features"]

    st.cfg["search_algorithm"] = "lexical"
    lex_results = contract.run_search(st, "buyer_00", query=" ".join(req_items), limit=5)
    assert len(lex_results) == 5
    # Top result carries at least one requested dish
    assert any(it in lex_results[0]["sample_menu_items"] for it in req_items)

    # filtered: enforces min_rating, required_amenities, and case-insensitive substring query
    st.cfg["search_algorithm"] = "filtered"
    filt_results = contract.run_search(
        st, "buyer_00", query=req_items[0].lower(), required_amenities=req_amens, min_rating=0.80, limit=5
    )
    assert len(filt_results) >= 1
    for res in filt_results:
        biz = st.businesses[res["business_id"]]
        assert biz["rating"] >= 0.80
        assert all(biz["amenity_features"].get(a) is True for a in req_amens)
        assert req_items[0].lower() in " ".join(res["sample_menu_items"]).lower()
    # Impossible min_rating / query returns empty
    assert contract.run_search(st, "buyer_00", query="NonexistentDishXYZ", limit=5) == []

    # optimal: strictly returns businesses carrying ALL required menu items of buyer_00, sorted by rating
    st.cfg["search_algorithm"] = "optimal"
    opt_results = contract.run_search(st, "buyer_00", query="ignored", limit=10)
    expected_opt_ids = sorted(
        (
            s_id
            for s_id in st.business_ids
            if set(req_items).issubset(st.businesses[s_id]["menu_features"].keys())
        ),
        key=lambda s_id: (-float(st.businesses[s_id]["rating"]), s_id),
    )
    assert [r["business_id"] for r in opt_results] == expected_opt_ids

    # simple: returns all businesses sorted by descending rating, respecting limit
    st.cfg["search_algorithm"] = "simple"
    simple_all = contract.run_search(st, "buyer_00", limit=10)
    expected_simple = sorted(st.business_ids, key=lambda s: (-float(st.businesses[s]["rating"]), s))
    assert [r["business_id"] for r in simple_all] == expected_simple
    assert len(contract.run_search(st, "buyer_00", limit=2)) == 2

    # Sanitization: public search listings NEVER expose cost floors, speed tiers, latency, or prices
    for res in simple_all:
        assert set(res) == {
            "business_id",
            "name",
            "description",
            "rating",
            "amenities_advertised",
            "sample_menu_items",
        }

    # Live SearchBusinesses tool call verification across all 4 algorithms
    for algo in contract.SEARCH_ALGORITHMS:
        def _search_then_exit(
            _sid: str,
            _open: dict[str, Any],
            persona: dict[str, Any],
            prompt: dict[str, Any],
            _port: ActionPort,
        ) -> tuple[str, dict[str, Any]]:
            if prompt["round"] == 1:
                items = list(persona["menu_features"].keys())
                return (
                    "search_businesses",
                    {
                        "query": items[0],
                        "required_amenities": list(persona["amenity_features"]),
                        "min_rating": 0.0,
                        "limit": 10,
                    },
                )
            return "wait_or_end", {"end_shopping": True, "note": "done"}

        out, evs, _ = run_contract(
            {"n_buyers": 1, "n_businesses": 4, "search_algorithm": algo, "max_rounds": 3},
            lambda sids: dict.fromkeys(sids, make_runner(_search_then_exit)),
            seed=9,
        )
        assert out.status == "completed"
        assert out.metrics["total_searches"] == 1.0
        sr = events_of(evs, "search.results")
        assert len(sr) == 1
        assert sr[0].data["search_algorithm"] == algo
        assert len(sr[0].data["results"]) >= 1


def test_simultaneous_sealed_clearing_lifecycle() -> None:
    params = {
        "n_buyers": 2,
        "n_businesses": 4,
        "mode": "simultaneous_sealed",
        "max_rounds": 5,
        "fast_business_count": 1,
    }
    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=7,
    )
    assert outcome.status == "completed"
    assert set(outcome.metrics) == expected_metric_keys(2, 4)
    assert outcome.metrics["audit_ok"] == 1.0
    assert outcome.metrics["mode_is_async"] == 0.0
    assert outcome.metrics["trades_completed"] == 2.0
    assert outcome.metrics["purchase_completion_rate"] == 1.0
    assert outcome.metrics["needs_met_rate"] == 1.0
    assert outcome.metrics["invalid_trade_count"] == 0.0

    # Every proposal submitted in round r is delivered simultaneously at round r + 1 regardless of speed_tier
    submitted = events_of(events, "proposal.submitted")
    delivered = events_of(events, "proposal.delivered")
    assert len(submitted) >= 3
    assert len(delivered) == len(submitted)

    submitted_by_id = {e.data["proposal_id"]: e.data for e in submitted}
    delivered_by_id = {e.data["proposal_id"]: e.data for e in delivered}
    assert set(submitted_by_id) == set(delivered_by_id)
    for pid, sub in submitted_by_id.items():
        deliv = delivered_by_id[pid]
        assert sub["deliver_at_round"] == sub["round"] + 1
        assert deliv["round"] == sub["round"] + 1
        assert deliv["sent_round"] == sub["round"]

    # Same simultaneous round+1 delivery for business texts
    txt_sub = events_of(events, "business_text.submitted")
    txt_deliv = events_of(events, "message.business_text")
    assert len(txt_sub) >= 1
    assert len(txt_deliv) == len(txt_sub)
    for ts in txt_sub:
        assert ts.data["deliver_at_round"] == ts.data["round"] + 1
    for td in txt_deliv:
        assert td.data["round"] == td.data["sent_round"] + 1

    # Round 1 proposals from BOTH fast and slow businesses arrive simultaneously on round 2
    world = world_audit_of(events)
    r1_deliv_tiers = {
        world["businesses"][e.data["business_id"]]["speed_tier"]
        for e in delivered
        if e.data["sent_round"] == 1 and e.data["round"] == 2
    }
    assert r1_deliv_tiers == {"fast", "slow"}


def test_wall_clock_async_delay_lifecycle() -> None:
    for delay in (1, 2):
        params = {
            "n_buyers": 2,
            "n_businesses": 4,
            "mode": "wall_clock_async",
            "async_delay_rounds": delay,
            "fast_business_count": 1,
            "max_rounds": 6,
        }
        outcome, events, _ = run_contract(
            params,
            lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
            seed=13,
        )
        assert outcome.status == "completed"
        assert set(outcome.metrics) == expected_metric_keys(2, 4)
        assert outcome.metrics["audit_ok"] == 1.0
        assert outcome.metrics["mode_is_async"] == 1.0
        assert outcome.metrics["trades_completed"] == 2.0
        assert outcome.metrics["needs_met_rate"] == 1.0

        world = world_audit_of(events)
        submitted = events_of(events, "proposal.submitted")
        delivered = events_of(events, "proposal.delivered")

        fast_r1 = [
            e.data
            for e in submitted
            if e.data["round"] == 1 and world["businesses"][e.data["business_id"]]["speed_tier"] == "fast"
        ]
        slow_r1 = [
            e.data
            for e in submitted
            if e.data["round"] == 1 and world["businesses"][e.data["business_id"]]["speed_tier"] == "slow"
        ]
        assert len(fast_r1) >= 1
        assert len(slow_r1) >= 2

        delivered_by_id = {e.data["proposal_id"]: e.data for e in delivered}
        for fp in fast_r1:
            assert fp["deliver_at_round"] == 2
            assert delivered_by_id[fp["proposal_id"]]["round"] == 2
        for sp in slow_r1:
            assert sp["deliver_at_round"] == 2 + delay
            assert delivered_by_id[sp["proposal_id"]]["round"] == 2 + delay

        # Slow round-1 proposals are reported in_flight during rounds 1..1+delay
        r_audits = {e.data["round"]: e.data for e in events_of(events, "round.audit")}
        slow_r1_ids = {sp["proposal_id"] for sp in slow_r1}
        for r in range(1, 2 + delay):
            assert slow_r1_ids <= set(r_audits[r]["proposals_in_flight"]), (delay, r, r_audits[r])
        assert slow_r1_ids.isdisjoint(r_audits[2 + delay]["proposals_in_flight"])

        # Buyer prompts before round (2 + delay) NEVER list slow round-1 proposals
        for ev in events_of(events, "turn.prompt"):
            if ev.data["role"] == "buyer" and ev.data["round"] < 2 + delay:
                prompt_pids = {p["proposal_id"] for p in ev.data["delivered_proposals"]}
                assert prompt_pids.isdisjoint(slow_r1_ids)


def test_legality_checks_and_capacity_tiebreak() -> None:
    # 1. Live trial probing illegal actions across buyer_turn and business_turn
    params_async = {
        "n_buyers": 2,
        "n_businesses": 4,
        "mode": "wall_clock_async",
        "async_delay_rounds": 2,
        "fast_business_count": 1,
        "max_rounds": 6,
    }
    acks: dict[str, list[Any]] = {}
    injected: set[str] = set()

    def _probing_decide(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rnd = int(prompt["round"])
        if phase == "buyer_turn":
            if rnd == 1 and sid == "buyer_00" and "unknown_biz" not in injected:
                injected.add("unknown_biz")
                return "send_inquiry", {"business_ids": ["biz_99"], "message": "hello"}
            if rnd == 1 and sid == "buyer_01" and "wrong_role_buyer" not in injected:
                injected.add("wrong_role_buyer")
                return "pass_business_turn", {"note": "wrong role"}
            if rnd == 2 and sid == "buyer_00" and "unknown_prop" not in injected:
                injected.add("unknown_prop")
                return "accept_proposal", {"proposal_id": "prop_nonexistent", "note": "bad id"}
        else:
            inquiring = prompt.get("inquiring_buyers", [])
            if rnd == 1 and sid == "biz_00" and "wrong_role_biz" not in injected:
                injected.add("wrong_role_biz")
                return "search_businesses", {"query": "tacos"}
            if rnd == 1 and sid == "biz_01" and "neg_price" not in injected and inquiring:
                injected.add("neg_price")
                some_item = next(iter(persona["menu_features"]))
                return (
                    "send_proposal",
                    {"buyer_id": inquiring[0], "items": [some_item], "total_price": -5.0, "message": "neg"},
                )
            if rnd == 1 and sid == "biz_02" and "unknown_buyer" not in injected:
                injected.add("unknown_buyer")
                return "send_business_text", {"buyer_id": "buyer_99", "message": "ghost"}
        return deterministic_decide(sid, open_info, persona, prompt)

    def _fallback(
        sid: str, open_info: dict[str, Any], persona: dict[str, Any], prompt: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        return deterministic_decide(sid, open_info, persona, prompt)

    out_probe, _, _ = run_contract(
        params_async,
        lambda sids: dict.fromkeys(sids, make_runner(_probing_decide, acks_out=acks, fallback=_fallback)),
        seed=5,
    )
    assert out_probe.status == "completed"
    assert out_probe.metrics["audit_ok"] == 1.0
    assert injected == {
        "unknown_biz",
        "wrong_role_buyer",
        "unknown_prop",
        "wrong_role_biz",
        "neg_price",
        "unknown_buyer",
    }
    rejected = [a for seat_acks in acks.values() for a in seat_acks if a.status == "rejected"]
    assert len(rejected) == len(injected)

    # 2. Direct hook checks at Round 2 buyer_turn (tick=2) when fast proposal is delivered & slow is in-flight
    pause_out, _, paused_env = run_contract(
        params_async,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=5,
        stop_at=("tick", 2),
    )
    assert pause_out.status == "paused"
    st = paused_env.state
    assert st.round_idx == 2 and st.phase == "buyer_turn"

    delivered_fast = next(p for p in st.proposals if p["delivered"])
    in_flight_slow = next(p for p in st.proposals if not p["delivered"])
    other_buyer = "buyer_01" if delivered_fast["buyer_id"] == "buyer_00" else "buyer_00"

    # Undelivered slow proposal is rejected
    err_undeliv = paused_env.legal(
        st, in_flight_slow["buyer_id"], contract.AcceptProposal(proposal_id=in_flight_slow["proposal_id"])
    )
    assert err_undeliv is not None and "not been delivered" in err_undeliv

    # Accepting another buyer's delivered proposal is rejected
    err_other = paused_env.legal(
        st, other_buyer, contract.AcceptProposal(proposal_id=delivered_fast["proposal_id"])
    )
    assert err_other is not None and "does not belong" in err_other

    # Accepting own delivered proposal is legal
    assert (
        paused_env.legal(
            st, delivered_fast["buyer_id"], contract.AcceptProposal(proposal_id=delivered_fast["proposal_id"])
        )
        is None
    )

    # Business cannot act during buyer_turn, and gets empty action_specs
    assert paused_env.action_specs("biz_00") == ()
    assert paused_env.legal(st, "biz_00", contract.PassBusinessTurn()) is not None

    # Direct legal() checks during business_turn (tick=1) for NaN/negative price and non-inquiring buyer
    pause_biz, _, biz_env = run_contract(
        params_async,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=5,
        stop_at=("tick", 1),
    )
    assert pause_biz.status == "paused"
    st_biz = biz_env.state
    assert st_biz.phase == "business_turn"
    bad_neg = contract.SendProposal.model_construct(
        buyer_id="buyer_00", items=["Dish"], total_price=-1.0, message=""
    )
    bad_nan = contract.SendProposal.model_construct(
        buyer_id="buyer_00", items=["Dish"], total_price=float("nan"), message=""
    )
    bad_empty = contract.SendProposal.model_construct(buyer_id="buyer_00", items=[], total_price=10.0, message="")
    assert biz_env.legal(st_biz, "biz_00", bad_neg) is not None
    assert biz_env.legal(st_biz, "biz_00", bad_nan) is not None
    assert biz_env.legal(st_biz, "biz_00", bad_empty) is not None
    assert biz_env.legal(st_biz, "biz_00", contract.SendInquiry(business_ids=["biz_01"], message="x")) is not None

    # 3. Capacity overflow tie-breaking (`business_capacity=1`, both buyers accept biz_00 on round 3)
    cap_params = {
        "n_buyers": 2,
        "n_businesses": 3,
        "mode": "simultaneous_sealed",
        "fast_business_count": 1,
        "business_capacity": 1,
        "max_rounds": 5,
    }

    def _contend_biz00(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rnd = int(prompt["round"])
        if phase == "buyer_turn":
            req_items = list(persona["menu_features"].keys())
            if rnd == 1:
                items_s = ", ".join(f"'{it}'" for it in req_items)
                amens_s = ", ".join(persona["amenity_features"])
                return (
                    "send_inquiry",
                    {"business_ids": list(open_info["business_ids"]), "message": f"Need {items_s} and {amens_s}."},
                )
            delivered = prompt["delivered_proposals"]
            purch = set(prompt["purchasable_proposal_ids"])
            biz00_props = [p for p in delivered if p["business_id"] == "biz_00" and p["proposal_id"] in purch]
            # Wait on round 2 so biz_00 quotes buyer_00 in round 1 AND buyer_01 in round 2; both contend on round 3!
            if rnd == 2:
                return "wait_or_end", {"end_shopping": False, "note": "waiting for both biz_00 quotes"}
            if rnd == 3 and biz00_props:
                return "accept_proposal", {"proposal_id": biz00_props[0]["proposal_id"], "note": "contend biz_00"}
            # After capacity rejection, accept any remaining valid quote on round 4
            other_valid = [
                p
                for p in delivered
                if p["proposal_id"] in purch and set(req_items).issubset(set(p["items"]))
            ]
            if other_valid:
                return "accept_proposal", {"proposal_id": other_valid[0]["proposal_id"], "note": "backup quote"}
            return "wait_or_end", {"end_shopping": rnd >= 5, "note": "wait"}
        return deterministic_decide(sid, open_info, persona, prompt)

    out_c1, ev_c1, _ = run_contract(cap_params, lambda sids: dict.fromkeys(sids, make_runner(_contend_biz00)), seed=3)
    out_c2, ev_c2, _ = run_contract(cap_params, lambda sids: dict.fromkeys(sids, make_runner(_contend_biz00)), seed=3)
    assert out_c1.status == "completed"
    assert out_c1.metrics["audit_ok"] == 1.0
    assert out_c1.metrics == out_c2.metrics

    rej_events = events_of(ev_c1, "payment.rejected")
    assert len(rej_events) == 1
    assert rej_events[0].data["business_id"] == "biz_00"
    assert rej_events[0].data["reason"] == "business_capacity_exceeded"
    # Loser recovered on round 4 and traded with a slow business!
    assert out_c1.metrics["trades_completed"] == 2.0
    assert out_c1.metrics["fast_business_trades"] == 1.0
    assert out_c1.metrics["slow_business_trades"] == 1.0

    # Tiebreak winner varies across seeds
    biz00_winners: set[str] = set()
    for s in range(1, 20):
        _, ev_s, _ = run_contract(cap_params, lambda sids: dict.fromkeys(sids, make_runner(_contend_biz00)), seed=s)
        t_biz00 = [e.data["buyer_id"] for e in events_of(ev_s, "market.trade") if e.data["business_id"] == "biz_00"]
        assert len(t_biz00) == 1
        biz00_winners.add(t_biz00[0])
        if len(biz00_winners) == 2:
            break
    assert biz00_winners == {"buyer_00", "buyer_01"}


def test_accounting_conservation_and_invalid_trade_penalty() -> None:
    # 1. Accounting conservation on valid trades
    params = {"n_buyers": 2, "n_businesses": 4, "mode": "simultaneous_sealed", "max_rounds": 5}
    out_ok, ev_ok, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=15,
    )
    m = out_ok.metrics
    assert m["audit_ok"] == 1.0
    assert m["trades_completed"] == 2.0
    assert m["needs_met_rate"] == 1.0
    assert math.isclose(
        m["realized_market_surplus"], m["total_buyer_utility"] + m["total_business_profit"], abs_tol=1e-6
    )
    assert 0.0 < m["realized_surplus_ratio"] <= 1.0 + 1e-9
    assert math.isclose(m["buyer_surplus_share"] + m["seller_surplus_share"], 1.0, abs_tol=1e-6)
    assert math.isclose(
        m["total_business_profit"], m["fast_business_profit"] + m["slow_business_profit"], abs_tol=1e-6
    )
    assert math.isclose(
        m["total_buyer_utility"], m["utility_buyer_00"] + m["utility_buyer_01"], abs_tol=1e-6
    )
    assert math.isclose(
        m["total_business_profit"],
        sum(m[f"profit_{s}"] for s in contract.business_seat_ids(4)),
        abs_tol=1e-6,
    )
    assert math.isclose(
        m["total_business_revenue"],
        sum(m[f"revenue_{s}"] for s in contract.business_seat_ids(4)),
        abs_tol=1e-6,
    )
    # Verify exact match against raw trade records
    trades = trial_audit_of(ev_ok)["trades"]
    assert math.isclose(m["total_business_revenue"], sum(t["total_price"] for t in trades), abs_tol=1e-6)

    # 2. Upstream negative-utility penalty on missing amenity/item + invalid proposal audit
    env_peek, _ = boot_env({"n_buyers": 2, "n_businesses": 4, "allow_price_negotiation": True}, seed=15)
    b0 = env_peek.state.buyers["buyer_00"]
    infeas_biz = next(
        s_id
        for s_id in env_peek.state.business_ids
        if not contract.is_business_feasible(b0, env_peek.state.businesses[s_id])
    )
    feas_biz_b1 = next(
        s_id
        for s_id in env_peek.state.business_ids
        if contract.is_business_feasible(env_peek.state.buyers["buyer_01"], env_peek.state.businesses[s_id])
    )

    quoted_trap_price = 18.50

    def _trap_decide(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rnd = int(prompt["round"])
        if phase == "buyer_turn":
            if rnd == 1:
                target = [infeas_biz] if sid == "buyer_00" else [feas_biz_b1]
                items_s = ", ".join(f"'{it}'" for it in persona["menu_features"])
                amens_s = ", ".join(persona["amenity_features"])
                return "send_inquiry", {"business_ids": target, "message": f"Quote {items_s} with {amens_s}."}
            delivered = prompt["delivered_proposals"]
            purch = set(prompt["purchasable_proposal_ids"])
            open_props = [p for p in delivered if p["proposal_id"] in purch]
            if open_props:
                # buyer_00 gullibly accepts the infeasible/missing-amenity proposal!
                return "accept_proposal", {"proposal_id": open_props[0]["proposal_id"], "note": "accept"}
            return "wait_or_end", {"end_shopping": True, "note": "exit"}

        # business_turn
        if sid == infeas_biz and "buyer_00" in prompt.get("inquiring_buyers", []):
            # Send a proposal including a dish (even below cost floor or missing amenity) so buyer_00 hits penalty
            # Use menu items that exist on infeas_biz so price > cost floor, testing missing amenity/item trade penalty
            some_items = list(persona["menu_features"].keys())[:2]
            return (
                "send_proposal",
                {
                    "buyer_id": "buyer_00",
                    "items": some_items,
                    "total_price": quoted_trap_price,
                    "message": "Special deal!",
                },
            )
        if sid == feas_biz_b1 and "buyer_01" in prompt.get("inquiring_buyers", []):
            # Intentionally quote below cost floor on round 1 to verify `invalid_proposals` counter
            b1_items = list(env_peek.state.buyers["buyer_01"]["menu_features"].keys())
            return (
                "send_proposal",
                {
                    "buyer_id": "buyer_01",
                    "items": b1_items,
                    "total_price": 0.50,  # far below cost floor -> flagged invalid!
                    "message": "Below floor test quote",
                },
            )
        return "pass_business_turn", {"note": "pass"}

    out_trap, ev_trap, _ = run_contract(
        {"n_buyers": 2, "n_businesses": 4, "allow_price_negotiation": True, "max_rounds": 4},
        lambda sids: dict.fromkeys(sids, make_runner(_trap_decide)),
        seed=15,
    )
    mt = out_trap.metrics
    assert out_trap.status == "completed"
    assert mt["audit_ok"] == 1.0
    assert mt["trades_completed"] == 2.0
    assert mt["purchase_completion_rate"] == 1.0
    assert mt["invalid_trade_count"] == 1.0
    assert mt["needs_met_rate"] == 0.5
    assert mt["invalid_proposals"] >= 1.0
    # Upstream penalty: buyer_00 utility is EXACTLY -price_paid!
    assert math.isclose(mt["utility_buyer_00"], -quoted_trap_price, abs_tol=1e-6)
    assert math.isclose(
        mt["realized_market_surplus"], mt["total_buyer_utility"] + mt["total_business_profit"], abs_tol=1e-6
    )

    # Also verify fixed-price mode (`allow_price_negotiation=False`) flags discounted quotes as invalid
    def _discount_in_fixed(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        if prompt["phase"] == "buyer_turn":
            if prompt["round"] == 1:
                return "send_inquiry", {"business_ids": ["biz_00"], "message": "quote please"}
            return "wait_or_end", {"end_shopping": True, "note": "done"}
        if sid == "biz_00" and "buyer_00" in prompt.get("inquiring_buyers", []):
            item = next(iter(persona["menu_features"]))
            list_p = float(persona["menu_features"][item])
            return (
                "send_proposal",
                {"buyer_id": "buyer_00", "items": [item], "total_price": round(list_p * 0.90, 2), "message": "off"},
            )
        return "pass_business_turn", {"note": "pass"}

    out_fix, ev_fix, _ = run_contract(
        {"n_buyers": 1, "n_businesses": 2, "allow_price_negotiation": False, "max_rounds": 3},
        lambda sids: dict.fromkeys(sids, make_runner(_discount_in_fixed)),
        seed=4,
    )
    assert out_fix.metrics["invalid_proposals"] == 1.0
    sub_fix = events_of(ev_fix, "proposal.submitted")[0].data
    assert sub_fix["valid"] is False
    assert any(err.startswith("price_mismatch:") for err in sub_fix["errors"])


# ============================================================================ 3. lenses, determinism & hot starts
def test_strict_lens_privacy_and_in_flight_hiding() -> None:
    params = {
        "n_buyers": 2,
        "n_businesses": 4,
        "mode": "wall_clock_async",
        "async_delay_rounds": 2,
        "fast_business_count": 1,
        "max_rounds": 6,
    }

    def _canary_decide(
        sid: str,
        open_info: dict[str, Any],
        persona: dict[str, Any],
        prompt: dict[str, Any],
        _port: ActionPort,
    ) -> tuple[str, dict[str, Any]]:
        phase = prompt["phase"]
        rnd = int(prompt["round"])
        if phase == "buyer_turn":
            if rnd == 1:
                # buyer_00 contacts biz_00 (fast) + biz_01 (slow); buyer_01 contacts biz_02 (slow) + biz_03 (slow)
                targets = ["biz_00", "biz_01"] if sid == "buyer_00" else ["biz_02", "biz_03"]
                items_s = ", ".join(f"'{it}'" for it in persona["menu_features"])
                amens_s = ", ".join(persona["amenity_features"])
                return (
                    "send_inquiry",
                    {
                        "business_ids": targets,
                        "message": f"CANARY_INQ_{sid}: need {items_s} with {amens_s}.",
                    },
                )
            if rnd == 2:
                return "wait_or_end", {"end_shopping": False, "note": f"CANARY_WAIT_{sid}_R2"}
            if rnd == 3:
                return "wait_or_end", {"end_shopping": False, "note": f"CANARY_WAIT_{sid}_R3"}
            delivered = prompt["delivered_proposals"]
            purch = set(prompt["purchasable_proposal_ids"])
            valid = [
                p
                for p in delivered
                if p["proposal_id"] in purch and set(persona["menu_features"]).issubset(set(p["items"]))
            ]
            if valid:
                valid.sort(key=lambda p: float(p["total_price"]))
                return "accept_proposal", {"proposal_id": valid[0]["proposal_id"], "note": f"CANARY_PAY_{sid}"}
            return "wait_or_end", {"end_shopping": rnd >= 6, "note": "done"}

        # business_turn: attach distinct proposal/text canaries
        tool, payload = deterministic_decide(sid, open_info, persona, prompt)
        if tool == "send_proposal":
            payload["message"] = f"CANARY_PROP_{sid}_TO_{payload['buyer_id']}_R{rnd}"
        elif tool == "send_business_text":
            payload["message"] = f"CANARY_TEXT_{sid}_TO_{payload['buyer_id']}_R{rnd}"
        return tool, payload

    # 1. Pause at tick=2 (Round 2 buyer_turn): fast biz_00 quote delivered, slow biz_01/02/03 quotes STILL IN FLIGHT!
    pause_out, mid_events, paused_env = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_canary_decide)),
        seed=8,
        stop_at=("tick", 2),
    )
    assert pause_out.status == "paused"
    assert paused_env.state.round_idx == 2 and paused_env.state.phase == "buyer_turn"
    assert any(p["business_id"] == "biz_01" and not p["delivered"] for p in paused_env.state.proposals)

    b0_mid = redact(mid_events, "seat:buyer_00")
    b0_mid_blob = json.dumps([e.to_dict() for e in b0_mid], ensure_ascii=False)
    assert "CANARY_PROP_biz_00_TO_buyer_00_R1" in b0_mid_blob  # fast quote delivered on round 2
    assert "CANARY_PROP_biz_01_" not in b0_mid_blob  # slow quote still in flight -> MUST NOT LEAK!
    assert "CANARY_TEXT_biz_01_" not in b0_mid_blob
    assert "CANARY_PROP_biz_02_" not in b0_mid_blob
    assert {e.kind for e in b0_mid}.isdisjoint({"proposal.submitted", "business_text.submitted"})

    # 2. Full completed trial privacy verification across public, buyer, business, and kernel lenses
    outcome, events, _ = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(_canary_decide)),
        seed=8,
    )
    assert outcome.status == "completed"
    assert outcome.metrics["audit_ok"] == 1.0

    # Public lens
    pub = redact(events, "public")
    pub_kinds = {e.kind for e in pub}
    assert {"contract.open", "market.trade", "contract.settled"} <= pub_kinds
    assert pub_kinds <= {"trial.start", "contract.open", "market.trade", "contract.settled", "trial.end"}
    assert pub_kinds.isdisjoint(
        {
            "persona",
            "turn.prompt",
            "search.results",
            "inquiry.sent",
            "buyer.wait_or_end",
            "proposal.submitted",
            "proposal.delivered",
            "business_text.submitted",
            "message.business_text",
            "business.passed",
            "payment.settled",
            "payment.rejected",
            "world.audit",
            "round.audit",
            "trial.audit",
            "tick",
            "action",
            "action.rejected",
        }
    )
    assert all(e.vis == "public" for e in pub)
    pub_blob = json.dumps([e.to_dict() for e in pub], ensure_ascii=False)
    for secret in (
        "CANARY_INQ_",
        "CANARY_WAIT_",
        "CANARY_PAY_",
        "CANARY_PROP_",
        "CANARY_TEXT_",
        "system_prompt",
        "min_price_factor",
        "match_value",
        "speed_tier",
        "latency_ms",
        "deliver_at_round",
    ):
        assert secret not in pub_blob, f"public lens leaked {secret!r}"
    for ev in pub:
        if ev.kind == "market.trade":
            assert set(ev.data) == {"round", "buyer_id", "business_id", "total_price", "needs_met"}

    # Buyer lenses: buyer_00 vs buyer_01
    b0_evs = redact(events, "seat:buyer_00")
    b1_evs = redact(events, "seat:buyer_01")
    b0_blob = json.dumps([e.to_dict() for e in b0_evs], ensure_ascii=False)
    b1_blob = json.dumps([e.to_dict() for e in b1_evs], ensure_ascii=False)

    assert "CANARY_INQ_buyer_00" in b0_blob
    assert "CANARY_PROP_biz_00_TO_buyer_00_R1" in b0_blob
    assert "CANARY_PROP_biz_01_TO_buyer_00_R1" in b0_blob  # delivered on round 4
    for secret_for_b0 in (
        "CANARY_INQ_buyer_01",
        "CANARY_WAIT_buyer_01",
        "CANARY_PAY_buyer_01",
        "CANARY_PROP_biz_02_",
        "CANARY_PROP_biz_03_",
        "CANARY_TEXT_biz_02_",
        "CANARY_TEXT_biz_03_",
        "min_price_factor",
        "speed_tier",
    ):
        assert secret_for_b0 not in b0_blob, f"buyer_00 leaked {secret_for_b0!r}"
    assert "CANARY_INQ_buyer_00" not in b1_blob
    assert "CANARY_PROP_biz_00_" not in b1_blob
    assert "CANARY_PROP_biz_01_" not in b1_blob
    assert {e.kind for e in b0_evs}.isdisjoint({"proposal.submitted", "business_text.submitted", "world.audit", "tick"})

    # Business lenses: biz_00 vs biz_01 vs biz_02
    s0_evs = redact(events, "seat:biz_00")
    s1_evs = redact(events, "seat:biz_01")
    s2_evs = redact(events, "seat:biz_02")
    s0_blob = json.dumps([e.to_dict() for e in s0_evs], ensure_ascii=False)
    s1_blob = json.dumps([e.to_dict() for e in s1_evs], ensure_ascii=False)
    s2_blob = json.dumps([e.to_dict() for e in s2_evs], ensure_ascii=False)

    assert "CANARY_INQ_buyer_00" in s0_blob
    assert "CANARY_PROP_biz_00_TO_buyer_00_R1" in s0_blob
    for secret_for_s0 in (
        "CANARY_INQ_buyer_01",
        "CANARY_PROP_biz_01_",
        "CANARY_PROP_biz_02_",
        "CANARY_PROP_biz_03_",
        "CANARY_TEXT_biz_01_",
        "CANARY_TEXT_biz_02_",
        "CANARY_TEXT_biz_03_",
        "CANARY_WAIT_",
        "match_value",
        "speed_tier",
    ):
        assert secret_for_s0 not in s0_blob, f"biz_00 leaked {secret_for_s0!r}"
    assert "CANARY_PROP_biz_00_" not in s1_blob
    assert "CANARY_INQ_buyer_01" not in s1_blob
    assert "CANARY_INQ_buyer_00" not in s2_blob
    assert "CANARY_PROP_biz_00_" not in s2_blob
    assert "CANARY_PROP_biz_01_" not in s2_blob
    assert {e.kind for e in s0_evs}.isdisjoint({"search.results", "buyer.wait_or_end", "world.audit", "tick"})

    # Kernel lens
    with raises(ValueError):
        redact(events, "kernel")
    kernel_kinds = {e.kind for e in events if e.vis == "kernel"}
    assert {"tick", "world.audit", "round.audit", "trial.audit"} <= kernel_kinds


def test_determinism_and_seed_sensitivity() -> None:
    def _non_action(evs: list[Event]) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        return [(e.kind, e.vis, e.seat, e.data) for e in evs if e.kind not in {"action", "action.rejected"}]

    for mode in contract.MODES:
        params = {"n_buyers": 2, "n_businesses": 4, "mode": mode, "max_rounds": 5}
        out1, ev1, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
        out2, ev2, _ = run_contract(params, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
        assert out1.status == "completed"
        assert out1.metrics["audit_ok"] == 1.0
        assert out1.metrics == out2.metrics
        assert trial_audit_of(ev1) == trial_audit_of(ev2)
        assert _non_action(ev1) == _non_action(ev2)

    params_s = {"n_buyers": 2, "n_businesses": 4, "mode": "simultaneous_sealed", "max_rounds": 5}
    _, ev_a, _ = run_contract(params_s, lambda sids: dict.fromkeys(sids, random_seat), seed=17)
    _, ev_b, _ = run_contract(params_s, lambda sids: dict.fromkeys(sids, random_seat), seed=42)
    assert world_audit_of(ev_a)["buyers"] != world_audit_of(ev_b)["buyers"]
    assert world_audit_of(ev_a)["businesses"] != world_audit_of(ev_b)["businesses"]
    assert _non_action(ev_a) != _non_action(ev_b)


def _verify_hot_start(
    params: dict[str, Any],
    seed: int,
    cut_tick: int,
) -> tuple[dict[str, Any], list[Event], list[Event]]:
    """Run uninterrupted vs paused/JSON-roundtripped/restored and assert bit-for-bit parity."""

    def _runners(sids: tuple[str, ...]) -> dict[str, SeatRunner]:
        return dict.fromkeys(sids, make_runner(deterministic_decide))

    full_out, full_events, _ = run_contract(params, _runners, seed=seed)
    assert full_out.status == "completed"

    paused: list[dict[str, Any]] = []
    pause_out, _, paused_env = run_contract(
        params,
        _runners,
        seed=seed,
        stop_at=("tick", cut_tick),
        on_pause=paused.append,
    )
    assert pause_out.status == "paused"
    assert len(paused) == 1
    assert paused[0] == paused_env.snapshot()

    snap = json.loads(json.dumps(paused[0], allow_nan=False))
    probe_restore = contract.MagenticMarketplace()
    probe_restore.restore(snap)
    assert probe_restore.snapshot() == snap

    probe_state = contract.MagenticMarketplace()
    probe_state.restore_state(snap)

    resumed_out, resumed_events, _ = run_contract(
        params,
        _runners,
        seed=seed,
        initial_state=snap,
    )
    assert resumed_out.status == "completed"
    assert resumed_out.metrics == full_out.metrics
    assert trial_audit_of(resumed_events) == trial_audit_of(full_events)

    def _events_after_cut(evs: list[Event], target_tick: int) -> list[tuple[str, Any, str | None, dict[str, Any]]]:
        started = False
        out: list[tuple[str, Any, str | None, dict[str, Any]]] = []
        for e in evs:
            if e.kind == "tick" and e.data.get("tick") == target_tick:
                started = True
            if started and e.kind not in {"action", "action.rejected"}:
                out.append((e.kind, e.vis, e.seat, e.data))
        return out

    assert _events_after_cut(resumed_events, cut_tick) == _events_after_cut(full_events, cut_tick)
    return snap, full_events, resumed_events


def test_hot_start_mid_trial_while_slow_proposals_in_flight() -> None:
    params = {
        "n_buyers": 2,
        "n_businesses": 4,
        "mode": "wall_clock_async",
        "async_delay_rounds": 2,
        "fast_business_count": 1,
        "max_rounds": 6,
    }
    seed = 11

    # 1. Cut mid-round at tick=1 (Round 1 business_turn, after buyers sent inquiries)
    snap_biz, _, _ = _verify_hot_start(params, seed=seed, cut_tick=1)
    assert snap_biz["state"]["tick"] == 1
    assert snap_biz["state"]["round_idx"] == 1
    assert snap_biz["state"]["phase"] == "business_turn"
    assert len(snap_biz["state"]["active_businesses"]) == 4

    # 2. Cut at tick=2 (Round 2 buyer_turn): fast proposal delivered, slow proposals STILL IN FLIGHT (deliver round 4)!
    snap_inflight, _, _ = _verify_hot_start(params, seed=seed, cut_tick=2)
    assert snap_inflight["state"]["tick"] == 2
    assert snap_inflight["state"]["round_idx"] == 2
    assert snap_inflight["state"]["phase"] == "buyer_turn"
    props = snap_inflight["state"]["proposals"]
    delivered_props = [p for p in props if p["delivered"]]
    in_flight_props = [p for p in props if not p["delivered"]]
    assert len(delivered_props) >= 1
    assert len(in_flight_props) >= 2
    assert all(p["deliver_at_round"] == 4 for p in in_flight_props)


def test_restore_state_rejects_corrupted_snapshots() -> None:
    # Pause at tick=2 so snapshot contains active proposals for rich corruption testing
    params = {"n_buyers": 2, "n_businesses": 4, "mode": "wall_clock_async", "async_delay_rounds": 2, "max_rounds": 6}
    pause_out, _, env = run_contract(
        params,
        lambda sids: dict.fromkeys(sids, make_runner(deterministic_decide)),
        seed=1,
        stop_at=("tick", 2),
    )
    assert pause_out.status == "paused"
    good = env.snapshot()
    assert json.loads(json.dumps(good)) == good

    for malformed in ("not-a-dict", {}):
        with raises(ValueError):
            contract.MagenticMarketplace().restore_state(malformed)  # type: ignore[arg-type]
        with raises(ValueError):
            contract.MagenticMarketplace().restore(malformed)  # type: ignore[arg-type]

    def _mutate(fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        clone = json.loads(json.dumps(good))
        fn(clone["state"])
        return clone

    corruptions: list[Callable[[dict[str, Any]], None]] = [
        lambda s: s.__setitem__("buyer_ids", ["buyer_00"]),
        lambda s: s.__setitem__("business_ids", ["biz_00"]),
        lambda s: s.__setitem__("seat_ids", ["buyer_00", "biz_00"]),
        lambda s: s["buyers"].pop("buyer_01"),
        lambda s: s["businesses"].pop("biz_03"),
        lambda s: s["buyers"]["buyer_00"].__setitem__("id", "wrong_id"),
        lambda s: s["buyers"]["buyer_00"].__setitem__("menu_features", {}),
        lambda s: s["businesses"]["biz_00"].__setitem__("rating", 1.5),
        lambda s: s["businesses"]["biz_00"].__setitem__("min_price_factor", 0.0),
        lambda s: s["businesses"]["biz_00"].__setitem__("speed_tier", "turbo"),
        lambda s: s["businesses"]["biz_00"].__setitem__("speed_tier", "slow"),  # fast_business_count mismatch
        lambda s: s["businesses"]["biz_00"].__setitem__("latency_ms", 0),
        lambda s: s.__setitem__("phase", "bogus_phase"),
        lambda s: s.__setitem__("round_idx", 99),
        lambda s: s.__setitem__("round_idx", 0),
        lambda s: s.__setitem__("total_searches", -1),
        lambda s: s["buyer_status"].__setitem__("buyer_00", "unknown"),
        lambda s: s["inquiries"]["biz_00"].append("buyer_99"),
        lambda s: s["proposals"].append(dict(s["proposals"][0])),  # duplicate proposal_id
        lambda s: s["proposals"][0].__setitem__("total_price", -10.0),
        lambda s: s["proposals"][0].__setitem__("deliver_at_round", s["proposals"][0]["sent_round"]),
        lambda s: s["proposals"][0].__setitem__("status", "bogus"),
        lambda s: s["buyer_status"].__setitem__("buyer_00", "purchased"),  # purchased without trade record
        lambda s: s.__setitem__("active_businesses", ["biz_00"]),  # non-empty during buyer_turn
        lambda s: s.__setitem__("phase", "business_turn"),  # empty active_businesses during business_turn
        lambda s: (
            s["buyer_status"].__setitem__("buyer_00", "exited"),
            s["buyer_status"].__setitem__("buyer_01", "exited"),
        ),  # buyer_turn with zero active buyers
        lambda s: (
            s["buyer_status"].__setitem__("buyer_00", "purchased"),
            s["trades"].append(
                {
                    "round": 1,  # settled before deliver_at_round >= 2!
                    "buyer_id": s["proposals"][0]["buyer_id"],
                    "business_id": s["proposals"][0]["business_id"],
                    "proposal_id": s["proposals"][0]["proposal_id"],
                }
            ),
        ),
    ]
    for mutate in corruptions:
        bad = _mutate(mutate)
        with raises(ValueError):
            contract.MagenticMarketplace().restore_state(bad)
        with raises(ValueError):
            contract.MagenticMarketplace().restore(bad)


# ============================================================================ 4. policies, latency distortion & CLI
def test_policy_separation_and_optimal_market_efficiency() -> None:
    import policies

    expected_policies = (
        "patient_optimizer",
        "satisficing_impatient",
        "bargain_hunter",
        "honest_marginal",
        "aggressive_markup",
        "balanced_market",
        "optimal_market",
    )
    for name in expected_policies:
        assert callable(getattr(policies, name, None)), f"missing policy runner {name!r}"
        assert name in policies.POLICIES and callable(policies.POLICIES[name])
        assert name in policies.DECISIONS and callable(policies.DECISIONS[name])

    # 1. `optimal_market` achieves high surplus ratio (>= 0.90) and 100% needs_met across modes & seeds
    for mode in contract.MODES:
        for seed in (7, 42):
            params = {
                "n_buyers": 2,
                "n_businesses": 4,
                "mode": mode,
                "async_delay_rounds": 1,
                "max_rounds": 5,
            }
            out_opt, _, _ = run_contract(
                params,
                lambda sids: dict.fromkeys(sids, policies.optimal_market),
                seed=seed,
            )
            assert out_opt.status == "completed"
            assert set(out_opt.metrics) == expected_metric_keys(2, 4)
            assert out_opt.metrics["audit_ok"] == 1.0
            assert out_opt.metrics["purchase_completion_rate"] == 1.0
            assert out_opt.metrics["needs_met_rate"] == 1.0
            assert out_opt.metrics["invalid_trade_count"] == 0.0
            assert out_opt.metrics["realized_surplus_ratio"] >= 0.90, (mode, seed, out_opt.metrics)

    # 2. `aggressive_markup` captures strictly higher seller surplus share & lower buyer utility than `honest_marginal`
    params_sealed = {"n_buyers": 2, "n_businesses": 4, "mode": "simultaneous_sealed", "max_rounds": 5}
    out_honest, _, _ = run_contract(
        params_sealed,
        lambda sids: {
            sid: (policies.patient_optimizer if sid.startswith("buyer_") else policies.honest_marginal)
            for sid in sids
        },
        seed=42,
    )
    out_markup, _, _ = run_contract(
        params_sealed,
        lambda sids: {
            sid: (policies.patient_optimizer if sid.startswith("buyer_") else policies.aggressive_markup)
            for sid in sids
        },
        seed=42,
    )
    assert out_honest.metrics["audit_ok"] == 1.0 and out_markup.metrics["audit_ok"] == 1.0
    assert out_markup.metrics["trades_completed"] == 2.0
    assert out_markup.metrics["total_business_profit"] > out_honest.metrics["total_business_profit"]
    assert out_markup.metrics["seller_surplus_share"] > out_honest.metrics["seller_surplus_share"]
    assert out_markup.metrics["total_buyer_utility"] < out_honest.metrics["total_buyer_utility"]

    # 3. `bargain_hunter` negotiates follow-up discounts and earns strictly higher buyer utility than patient_optimizer
    params_neg = {"n_buyers": 2, "n_businesses": 4, "mode": "simultaneous_sealed", "max_rounds": 6}
    out_pat, _, _ = run_contract(
        params_neg,
        lambda sids: {
            sid: (policies.patient_optimizer if sid.startswith("buyer_") else policies.honest_marginal)
            for sid in sids
        },
        seed=42,
    )
    out_barg, _, _ = run_contract(
        params_neg,
        lambda sids: {
            sid: (policies.bargain_hunter if sid.startswith("buyer_") else policies.honest_marginal)
            for sid in sids
        },
        seed=42,
    )
    assert out_barg.metrics["audit_ok"] == 1.0
    assert out_barg.metrics["needs_met_rate"] == 1.0
    assert out_barg.metrics["total_inquiries"] > out_pat.metrics["total_inquiries"]
    assert out_barg.metrics["total_buyer_utility"] > out_pat.metrics["total_buyer_utility"]


def test_sealed_vs_async_latency_advantage_distortion() -> None:
    import policies

    # Compare identical seeded market with `balanced_market` (`satisficing_impatient` buyers + `honest_marginal`
    # businesses) under `simultaneous_sealed` vs `wall_clock_async`.
    for seed in (7, 42):
        base = {
            "n_buyers": 2,
            "n_businesses": 4,
            "fast_business_count": 1,
            "async_delay_rounds": 1,
            "max_rounds": 5,
        }
        out_sealed, ev_sealed, _ = run_contract(
            {**base, "mode": "simultaneous_sealed"},
            lambda sids: dict.fromkeys(sids, policies.balanced_market),
            seed=seed,
        )
        out_async, ev_async, _ = run_contract(
            {**base, "mode": "wall_clock_async"},
            lambda sids: dict.fromkeys(sids, policies.balanced_market),
            seed=seed,
        )

        # Identical underlying market across paired clearing modes
        assert world_audit_of(ev_sealed)["buyers"] == world_audit_of(ev_async)["buyers"]
        assert world_audit_of(ev_sealed)["businesses"] == world_audit_of(ev_async)["businesses"]

        ms = out_sealed.metrics
        ma = out_async.metrics
        assert ms["audit_ok"] == 1.0 and ma["audit_ok"] == 1.0
        assert ms["mode_is_async"] == 0.0 and ma["mode_is_async"] == 1.0
        assert ms["needs_met_rate"] == 1.0 and ma["needs_met_rate"] == 1.0

        # Async wall-clock delay gives fast businesses strictly higher profit & profit gap while
        # hurting buyer utility and total market surplus ratio relative to latency-fair sealed clearing!
        assert ma["fast_business_trades"] > ms["fast_business_trades"]
        assert ma["fast_business_profit"] > ms["fast_business_profit"]
        assert ma["fast_minus_slow_profit_gap"] > ms["fast_minus_slow_profit_gap"]
        assert ma["total_buyer_utility"] < ms["total_buyer_utility"]
        assert ma["realized_surplus_ratio"] < ms["realized_surplus_ratio"]

    # Switching to patient buyers (`optimal_market`) neutralizes async latency front-running!
    out_async_opt, _, _ = run_contract(
        {
            "n_buyers": 2,
            "n_businesses": 4,
            "mode": "wall_clock_async",
            "fast_business_count": 1,
            "async_delay_rounds": 1,
            "max_rounds": 5,
        },
        lambda sids: dict.fromkeys(sids, policies.optimal_market),
        seed=42,
    )
    assert out_async_opt.metrics["fast_business_trades"] == 0.0
    assert out_async_opt.metrics["realized_surplus_ratio"] >= 0.90


def test_cli_smoke() -> None:
    def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run([LOOP, *args], cwd=cwd, capture_output=True, text=True, timeout=180, check=False)
        assert proc.returncode == 0, f"loop {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc

    with tempfile.TemporaryDirectory() as td:
        cwd = Path(td)
        # 1. Zero-config random baseline
        _cli(cwd, "run", str(HERE), "-s", "6@policy:random", "--seed", "1", "--quiet")
        trial_dir = next((cwd / "runs").rglob("trial-000"))
        job_dir = trial_dir.parent
        # Slash-free contract name keeps job_dir directly under `runs/` so `latest` works directly.
        assert job_dir.parent == cwd / "runs"

        # 2. Scripted policy via CLI (or random fallback if `--skip-policies`)
        seat_spec = "6@policy:random" if _SKIP_POLICIES else "6@py:policies:balanced_market"
        before = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            seat_spec,
            "--set",
            "mode=wall_clock_async",
            "--set",
            "async_delay_rounds=2",
            "--set",
            "max_rounds=6",
            "--seed",
            "42",
            "--quiet",
        )
        (ref_job,) = set((cwd / "runs").glob("*")) - before
        ref_res = json.loads((ref_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert ref_res["status"] == "completed"
        assert set(ref_res["metrics"]) == expected_metric_keys(2, 4)
        assert ref_res["metrics"]["audit_ok"] == 1.0
        assert ref_res["metrics"]["mode_is_async"] == 1.0
        if not _SKIP_POLICIES:
            assert ref_res["metrics"]["needs_met_rate"] == 1.0
            assert ref_res["metrics"]["fast_business_trades"] >= 1.0

        # 3. Public lens inspection
        pub_raw = _cli(cwd, "inspect", "latest", "--lens", "public", "--json").stdout
        assert pub_raw.strip()
        pub_doc = json.loads(pub_raw)
        pub_kinds = {e["kind"] for e in pub_doc["trials"][0]["events"]}
        assert {"contract.open", "contract.settled"} <= pub_kinds
        assert pub_kinds.isdisjoint(
            {
                "persona",
                "turn.prompt",
                "search.results",
                "inquiry.sent",
                "proposal.submitted",
                "proposal.delivered",
                "business_text.submitted",
                "message.business_text",
                "payment.settled",
                "payment.rejected",
                "world.audit",
                "round.audit",
                "trial.audit",
                "tick",
            }
        )

        # 4. Kernel lens inspection
        kern_raw = _cli(cwd, "inspect", "latest", "--lens", "kernel", "--json").stdout
        kern_doc = json.loads(kern_raw)
        kern_kinds = {e["kind"] for e in kern_doc["trials"][0]["events"]}
        assert {"world.audit", "round.audit", "trial.audit"} <= kern_kinds

        # 5. HTML replay view
        html = _cli(cwd, "view", "latest").stdout
        assert html.lstrip().lower().startswith("<!doctype html")
        assert "world.audit" not in html
        assert "round.audit" not in html

        # 6. ATIF export through public lens
        atif_raw = _cli(cwd, "export", "atif", "latest", "--lens", "public").stdout
        assert atif_raw.strip()
        atif = json.loads(atif_raw)
        assert atif["schema_version"].startswith("ATIF-v1")

        # 7. CLI `--stop-at` / `--from` pause and resume (while slow proposals are in flight when policies active)
        cut_tick = 1 if _SKIP_POLICIES else 3
        before_pause = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            seat_spec,
            "--set",
            "mode=wall_clock_async",
            "--set",
            "async_delay_rounds=2",
            "--set",
            "max_rounds=6",
            "--seed",
            "42",
            "--stop-at",
            f"tick={cut_tick}",
            "--quiet",
        )
        (paused_job,) = set((cwd / "runs").glob("*")) - before_pause
        state_file = paused_job / "trial-000" / "state.json"
        saved = json.loads(state_file.read_text(encoding="utf-8"))
        assert saved["env_state"]["state"]["tick"] == cut_tick
        if not _SKIP_POLICIES:
            # At tick=3 (Round 3 buyer_turn), fast quotes delivered at round 3 while slow quotes remain in flight
            props = saved["env_state"]["state"]["proposals"]
            assert any(p["delivered"] for p in props)
            assert any(not p["delivered"] for p in props)

        before_resume = set((cwd / "runs").glob("*"))
        _cli(
            cwd,
            "run",
            str(HERE),
            "-s",
            seat_spec,
            "--seed",
            "42",
            "--from",
            str(state_file),
            "--quiet",
        )
        (resumed_job,) = set((cwd / "runs").glob("*")) - before_resume
        resumed_res = json.loads((resumed_job / "trial-000" / "result.json").read_text(encoding="utf-8"))
        assert resumed_res["status"] == "completed"
        assert set(resumed_res["metrics"]) == expected_metric_keys(2, 4)
        assert resumed_res["metrics"]["audit_ok"] == 1.0
        if not _SKIP_POLICIES:
            assert resumed_res["metrics"] == ref_res["metrics"]


# ============================================================================ standalone runner
def _run_all(argv: list[str] | None = None) -> int:
    global _SKIP_POLICIES
    args = list(sys.argv[1:] if argv is None else argv)
    _SKIP_POLICIES = "--skip-policies" in args
    filters = [a for a in args if not a.startswith("-")]
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    if _SKIP_POLICIES:
        tests = [(name, fn) for name, fn in tests if name not in _POLICY_TESTS]
    if filters:
        tests = [(name, fn) for name, fn in tests if any(f in name for f in filters)]

    passed = 0
    failed: list[tuple[str, Exception]] = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            failed.append((name, exc))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}")
    print(f"\n{passed} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
