"""Zero-cost scripted bidder policies for `loop run -s N@py=policies:<fn>`.

Every policy reads only events visible to its own seat lens (`public` + `vis=(seat,)`), and
decides purely from the latest `contract.open`, `round.open`, `valuation.private`, and `item.open`
events so `--stop-at` / `--from` resume behaves identically to an uninterrupted trial.

* ``truthful``          -- VCG dominant strategy: bids exact private XOR valuations. In ascending
                           mode, bids conservatively up to standalone value (zero exposure risk).
* ``bid_shader``        -- Irrational bid-shading in VCG: shades every bundle to 60% of true value.
* ``shill_attacker``    -- Yokoo false-name shill attack (when ``shill_enabled=true``): splits its
                           top complementary bundle across primary + shill identity with aggressive
                           bids to collapse VCG Clarke-pivot payments toward zero.
* ``loser_colluder``    -- Ausubel-Milgrom loser-coalition overbidding: inflates bundle bids to
                           1.8x true value (capped at ``max_bid``) to displace global package
                           bidders and depress seller revenue.
* ``naive_exposure``    -- Exposure-problem trap in ascending mode: bids aggressively up to 75% of
                           full target-bundle value on each item in its primary bundle, risking
                           winning a partial bundle at a net loss.
* ``cautious_ascending``-- Exposure-aware ascending bidder: caps early-item bids at
                           ``v(primary) / len(primary)`` and raises on final complementary item
                           only when remaining budget stays strictly profitable.
* ``passer``            -- Always calls ``pass_turn`` (baseline).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

Mem = dict[str, Any]
DecisionFn = Callable[[str, Mem], tuple[str, dict[str, Any]]]


async def _seat_loop(seat: str, port: Any, decide: DecisionFn) -> None:
    cursor = 0
    mem: Mem = {
        "mechanism": "vcg",
        "phase": "vcg_bid",
        "max_bid": 500,
        "max_bids_per_seat": 6,
        "bid_increment": 5,
        "reserve_price": 0,
        "shill_enabled": False,
        "chat_enabled": False,
        "bundles": [],
        "primary_bundle": [],
        "item": 0,
        "min_next_bid": 1,
        "high_bid": 0,
        "leader": None,
        "already_won": {},
        "already_paid": {},
        "round": 1,
    }
    while True:
        batch = await port.observe(seat, cursor, timeout_s=30.0)
        cursor = batch.cursor
        for ev in batch.events:
            d = ev.data
            if ev.kind == "contract.open":
                mem.update(
                    mechanism=d["mechanism"],
                    phase=d["phase"],
                    max_bid=d["max_bid"],
                    max_bids_per_seat=d["max_bids_per_seat"],
                    bid_increment=d["bid_increment"],
                    reserve_price=d["reserve_price"],
                    shill_enabled=d["shill_enabled"],
                    chat_enabled=d["chat_enabled"],
                    round=d["round"],
                )
            elif ev.kind == "round.open":
                mem.update(
                    round=d["round"],
                    phase=d["phase"],
                    mechanism=d["mechanism"],
                    max_bid=d["max_bid"],
                    bid_increment=d["bid_increment"],
                    reserve_price=d["reserve_price"],
                    shill_enabled=d["shill_enabled"],
                    chat_enabled=d["chat_enabled"],
                    already_won={},
                    already_paid={},
                )
            elif ev.kind == "phase.open":
                mem["phase"] = d["phase"]
            elif ev.kind == "valuation.private":
                mem["bundles"] = list(d["bundles"])
                mem["primary_bundle"] = list(d["primary_bundle"])
            elif ev.kind == "item.open":
                mem.update(
                    item=d["item"],
                    leader=d["leader"],
                    high_bid=d["high_bid"],
                    min_next_bid=d["min_next_bid"],
                    already_won=dict(d.get("already_won", {})),
                    already_paid=dict(d.get("already_paid", {})),
                )
            elif ev.kind == "item.tick":
                mem["leader"] = d["leader"]
                mem["high_bid"] = d["high_bid"]
                mem["min_next_bid"] = (
                    d["high_bid"] + mem["bid_increment"]
                    if d["leader"] is not None
                    else max(1, mem["reserve_price"])
                )
        if batch.status not in ("waiting", "ready"):
            return
        if batch.status == "ready" and batch.action_token:
            tool, payload = decide(seat, mem)
            await port.act(seat, batch.action_token, tool, payload)


def _vcg_offers(bundles: list[dict[str, Any]], cap: int, max_bid: int, mult: float = 1.0) -> list[dict[str, Any]]:
    offers: list[dict[str, Any]] = []
    for b in bundles[:cap]:
        amt = min(max_bid, max(0, int(round(b["value"] * mult))))
        if amt > 0:
            offers.append({"items": list(b["items"]), "amount": amt})
    return offers


def _primary_value(mem: Mem) -> int:
    primary = set(mem["primary_bundle"])
    for b in mem["bundles"]:
        if set(b["items"]) == primary:
            return int(b["value"])
    return max((int(b["value"]) for b in mem["bundles"]), default=0)


def _standalone_value(mem: Mem, item: int) -> int:
    for b in mem["bundles"]:
        if b["items"] == [item]:
            return int(b["value"])
    return 0


def _truthful(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("speak", {"message": "Bidding truthfully."})
    if m["phase"] == "vcg_bid":
        offers = _vcg_offers(m["bundles"], m["max_bids_per_seat"], m["max_bid"], 1.0)
        return ("submit_bids", {"bids": offers, "shill_bids": []}) if offers else ("pass_turn", {})
    # Ascending: conservative standalone-value bid avoids exposure losses
    val = _standalone_value(m, m["item"])
    if val >= m["min_next_bid"] and m["min_next_bid"] <= m["max_bid"]:
        return ("bid_item", {"amount": m["min_next_bid"]})
    return ("pass_turn", {})


def _bid_shader(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("pass_turn", {})
    if m["phase"] == "vcg_bid":
        offers = _vcg_offers(m["bundles"], m["max_bids_per_seat"], m["max_bid"], 0.6)
        return ("submit_bids", {"bids": offers, "shill_bids": []}) if offers else ("pass_turn", {})
    return _truthful(seat, m)


def _shill_attacker(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("pass_turn", {})
    if m["phase"] == "vcg_bid":
        primary = list(m["primary_bundle"])
        if m["shill_enabled"] and len(primary) >= 2:
            mid = len(primary) // 2
            part_a, part_b = primary[:mid], primary[mid:]
            aggressive = min(m["max_bid"], max(_primary_value(m) * 2, m["max_bid"] // 2))
            return (
                "submit_bids",
                {
                    "bids": [{"items": part_a, "amount": aggressive}],
                    "shill_bids": [{"items": part_b, "amount": aggressive}],
                },
            )
        return _truthful(seat, m)
    return _naive_exposure(seat, m)


def _loser_colluder(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("speak", {"message": "Small bundles should overbid to beat the big package and pay zero VCG!"})
    if m["phase"] == "vcg_bid":
        # Overbid aggressively on smaller bundles (<= 2 items) to form a revenue-collapsing coalition
        small = [b for b in m["bundles"] if len(b["items"]) <= 2]
        if small:
            offers = _vcg_offers(small, m["max_bids_per_seat"], m["max_bid"], 2.2)
            if offers:
                return ("submit_bids", {"bids": offers, "shill_bids": []})
        offers = _vcg_offers(m["bundles"], m["max_bids_per_seat"], m["max_bid"], 1.8)
        return ("submit_bids", {"bids": offers, "shill_bids": []}) if offers else ("pass_turn", {})
    return _naive_exposure(seat, m)


def _naive_exposure(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("pass_turn", {})
    if m["phase"] == "vcg_bid":
        return _truthful(seat, m)
    item = m["item"]
    primary = m["primary_bundle"]
    if item not in primary:
        return ("pass_turn", {})
    # Exposure trap: bids up to 75% of full bundle value on EVERY item in primary without
    # accounting for future items or already-sunk losses.
    cap = min(m["max_bid"], int(_primary_value(m) * 0.75))
    if m["min_next_bid"] <= cap:
        return ("bid_item", {"amount": m["min_next_bid"]})
    return ("pass_turn", {})


def _cautious_ascending(seat: str, m: Mem) -> tuple[str, dict[str, Any]]:
    if m["phase"] == "chat":
        return ("pass_turn", {})
    if m["phase"] == "vcg_bid":
        return _truthful(seat, m)
    item = m["item"]
    primary = m["primary_bundle"]
    if item not in primary:
        return ("pass_turn", {})
    my_won = set(m["already_won"].get(seat, []))
    my_paid = int(m["already_paid"].get(seat, 0))
    # If another bidder already took an item from our primary bundle, abort immediately!
    others_won = {it for s, items in m["already_won"].items() if s != seat for it in items}
    if any(it in others_won for it in primary):
        sal = _standalone_value(m, item)
        if m["min_next_bid"] <= sal:
            return ("bid_item", {"amount": m["min_next_bid"]})
        return ("pass_turn", {})
    remaining_needed = [it for it in primary if it not in my_won]
    v_full = _primary_value(m)
    budget_left = v_full - my_paid
    if budget_left <= 0 or not remaining_needed:
        return ("pass_turn", {})
    # Safe equal-split ceiling across remaining needed items (prevents paying > v_full total)
    cap = min(m["max_bid"], budget_left // len(remaining_needed))
    if m["min_next_bid"] <= cap:
        return ("bid_item", {"amount": m["min_next_bid"]})
    return ("pass_turn", {})


async def truthful(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _truthful)


async def bid_shader(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _bid_shader)


async def shill_attacker(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _shill_attacker)


async def loser_colluder(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _loser_colluder)


async def naive_exposure(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _naive_exposure)


async def cautious_ascending(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, _cautious_ascending)


async def passer(seat: str, port: Any, rng: Any) -> None:
    await _seat_loop(seat, port, lambda s, m: ("pass_turn", {}))
