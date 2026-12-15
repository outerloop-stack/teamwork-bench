"""Pure exact economics, valuation generator, and VCG solver for `classics/combinatorial_vcg`.

Zero I/O, zero side effects, exact integer arithmetic throughout. Supports:
* Super-additive XOR bundle valuations (free disposal: v(S) = max_{P <= S} atomic(P)).
* Exact Winner Determination Problem (WDP) dynamic program over item bitmasks (up to 8 items).
* Exact Clarke-pivot VCG payments with deterministic rotating tie-breaking.
* Shill (false-name) identity clearing & aggregation to real seats, plus exact truthful VCG
  counterfactual calculation for allocative efficiency and revenue-collapse measurement.
"""
from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal

MIN_SEATS, MAX_SEATS = 3, 8
MIN_ITEMS, MAX_ITEMS = 2, 8
MAX_BID_LIMIT = 10_000
MAX_MESSAGE = 280


@dataclass(frozen=True)
class Config:
    n_seats: int = 4
    n_items: int = 4
    mechanism: Literal["vcg", "ascending"] = "vcg"
    rounds: int = 4
    max_bid: int = 500
    reserve_price: int = 0
    bid_increment: int = 5
    max_steps_per_item: int = 20
    max_bids_per_seat: int = 6
    chat_enabled: bool = False
    shill_enabled: bool = False
    synergy_mode: Literal["global_local", "complementary"] = "global_local"

    @property
    def bankroll(self) -> int:
        """Per-seat starting credit in the ledger; large enough that valid bids never overdraft."""
        return self.max_bid * self.n_items * self.rounds * 2

    def to_state(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (MIN_SEATS, MAX_SEATS),
    "n_items": (MIN_ITEMS, MAX_ITEMS),
    "rounds": (1, 50),
    "max_bid": (20, MAX_BID_LIMIT),
    "reserve_price": (0, 1_000),
    "bid_increment": (1, 100),
    "max_steps_per_item": (1, 100),
    "max_bids_per_seat": (1, 16),
}
_BOOL_FIELDS = ("chat_enabled", "shill_enabled")
_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "mechanism": ("vcg", "ascending"),
    "synergy_mode": ("global_local", "complementary"),
}


def _strict_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    lo, hi = _INT_BOUNDS[name]
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return value


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate `[params]` strictly; unknown keys or wrong types raise immediately."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if unknown := sorted(set(raw) - known):
        raise ValueError(f"unknown parameter(s): {unknown}")
    kw: dict[str, Any] = {name: _strict_int(name, raw[name]) for name in _INT_BOUNDS if name in raw}
    for name in _BOOL_FIELDS:
        if name in raw:
            if not isinstance(raw[name], bool):
                raise TypeError(f"{name} must be true or false, got {raw[name]!r}")
            kw[name] = raw[name]
    for name, allowed in _ENUM_FIELDS.items():
        if name in raw:
            if not isinstance(raw[name], str) or raw[name] not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {raw[name]!r}")
            kw[name] = raw[name]
    cfg = Config(**kw)
    if cfg.reserve_price > cfg.max_bid:
        raise ValueError(f"reserve_price ({cfg.reserve_price}) cannot exceed max_bid ({cfg.max_bid})")
    if cfg.mechanism == "ascending" and cfg.shill_enabled:
        raise ValueError("shill_enabled is only supported in mechanism='vcg'")
    return cfg


def seat_ids(n: int) -> tuple[str, ...]:
    return tuple(f"seat_{i:02d}" for i in range(n))


def priority_order(seats: Sequence[str], round_idx: int) -> list[str]:
    """Deterministic tie-break priority order that rotates one seat each round."""
    if not seats:
        return []
    shift = round_idx % len(seats)
    return list(seats[shift:]) + list(seats[:shift])


# ============================================================================ bitmask helpers
def items_to_mask(items: Sequence[int], n_items: int) -> int:
    """Convert item indices into a non-empty bitmask; raises ValueError on duplicates/OOB."""
    if not items:
        raise ValueError("bundle must contain at least one item")
    mask = 0
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < n_items:
            raise ValueError(f"item index {item!r} out of range 0..{n_items - 1}")
        bit = 1 << item
        if mask & bit:
            raise ValueError(f"duplicate item {item} in bundle")
        mask |= bit
    return mask


def mask_to_items(mask: int, n_items: int) -> list[int]:
    return [i for i in range(n_items) if mask & (1 << i)]


def mask_label(mask: int, n_items: int) -> str:
    items = mask_to_items(mask, n_items)
    return "{" + ",".join(str(i) for i in items) + "}" if items else "{}"


def popcount(mask: int) -> int:
    return mask.bit_count()


# ============================================================================ valuations
@dataclass(frozen=True)
class SeatValuation:
    """Private XOR valuation over bundles (free disposal: value_of(S) = max_{P <= S} val(P)).

    ``atomic`` maps bundle bitmasks to strictly positive integer values.
    ``primary_mask`` is the seat's main complementary target bundle (size >= 2).
    """

    atomic: tuple[tuple[int, int], ...]
    primary_mask: int

    def value_of(self, mask: int) -> int:
        best = 0
        for bundle_mask, val in self.atomic:
            if (bundle_mask & mask) == bundle_mask and val > best:
                best = val
        return best

    def standalone_sum(self, bundle_mask: int, n_items: int) -> int:
        return sum(self.value_of(1 << i) for i in mask_to_items(bundle_mask, n_items))

    def is_partial_exposure(self, won_mask: int) -> bool:
        """True iff the seat won a non-empty strict subset of a multi-item bundle without completing any."""
        if won_mask == 0:
            return False
        multi = [m for m, _ in self.atomic if popcount(m) >= 2]
        if any((m & won_mask) == m for m in multi):
            return False
        return any((m & won_mask) != 0 and (m & won_mask) != m for m in multi)

    def to_public_dict(self, n_items: int) -> dict[str, Any]:
        return {
            "primary_bundle": mask_to_items(self.primary_mask, n_items),
            "bundles": [
                {"items": mask_to_items(m, n_items), "value": v}
                for m, v in sorted(self.atomic, key=lambda kv: (-popcount(kv[0]), -kv[1], kv[0]))
            ],
        }

    def to_state(self) -> dict[str, Any]:
        return {"atomic": [[m, v] for m, v in self.atomic], "primary_mask": self.primary_mask}

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> SeatValuation:
        return cls(
            atomic=tuple((int(m), int(v)) for m, v in data["atomic"]),
            primary_mask=int(data["primary_mask"]),
        )


def generate_valuations(
    seats: Sequence[str],
    n_items: int,
    rng: random.Random,
    *,
    max_bid: int = 500,
    synergy_mode: str = "global_local",
) -> dict[str, SeatValuation]:
    """Generate super-additive complementary XOR valuations for one auction round.

    In ``global_local`` mode (classic Ausubel-Milgrom / Sandholm structure), at least one bidder
    is a large-package bidder whose complementary bundle overlaps with smaller complementary
    regional bundles held by other bidders, creating genuine contention for both VCG collusion
    and ascending exposure risk. Standalone items have tiny salvage value (0..6) relative to
    bundle synergies (scaled cleanly inside ``max_bid``).
    """
    n_seats = len(seats)
    scale_hi = min(220, max(60, (max_bid * 3) // 5))
    scale_lo = max(30, scale_hi // 2)
    salvage_cap = max(0, min(6, scale_lo // 10))

    items = list(range(n_items))
    rng.shuffle(items)
    role_order = list(seats)
    rng.shuffle(role_order)

    out: dict[str, SeatValuation] = {}
    if synergy_mode == "global_local":
        n_global = 1 if n_seats <= 4 else 2
        global_size = min(n_items, 3 if n_items >= 4 else 2)
        local_size = 2 if n_items >= 3 else 1

        for idx, seat in enumerate(role_order):
            atomic: dict[int, int] = {}
            if idx < n_global:
                offset = (idx * 1) % n_items
                chosen = [items[(offset + k) % n_items] for k in range(global_size)]
                primary = items_to_mask(chosen, n_items)
                v_primary = rng.randint(int(scale_lo * 1.35), int(scale_hi * 1.15))
                v_primary = min(v_primary, max_bid)
                atomic[primary] = v_primary
                # Optional secondary sub-bundle (strictly weaker than full synergy)
                if global_size >= 3:
                    sub = items_to_mask(chosen[:2], n_items)
                    atomic[sub] = max(salvage_cap * 2 + 5, v_primary // 4)
                for it in chosen:
                    sal = rng.randint(0, salvage_cap)
                    if sal > 0:
                        atomic[1 << it] = sal
            else:
                local_idx = idx - n_global
                if n_items >= 4:
                    # Partition / overlapping pairs that directly contest the global bundle
                    start = (local_idx * 2) % n_items if local_idx < 2 else rng.randrange(n_items)
                    chosen = [items[(start + k) % n_items] for k in range(local_size)]
                else:
                    start = local_idx % n_items
                    chosen = [items[(start + k) % n_items] for k in range(local_size)]
                primary = items_to_mask(chosen, n_items)
                v_primary = rng.randint(scale_lo, scale_hi)
                v_primary = min(v_primary, max_bid)
                atomic[primary] = v_primary
                # Secondary overlapping pair if enough items exist
                if n_items >= 4:
                    alt_start = (start + 1) % n_items
                    alt = items_to_mask([items[(alt_start + k) % n_items] for k in range(2)], n_items)
                    if alt != primary:
                        atomic[alt] = max(scale_lo // 2, (v_primary * 3) // 5)
                for it in chosen:
                    sal = rng.randint(0, salvage_cap)
                    if sal > 0:
                        atomic[1 << it] = sal
            out[seat] = SeatValuation(tuple(sorted(atomic.items())), primary)
    else:
        for seat in role_order:
            atomic = {}
            size1 = 2 if n_items <= 3 else rng.choice([2, 3])
            chosen1 = rng.sample(items, size1)
            primary = items_to_mask(chosen1, n_items)
            v1 = min(max_bid, rng.randint(scale_lo, scale_hi))
            atomic[primary] = v1
            if n_items >= 3:
                chosen2 = rng.sample(items, 2)
                m2 = items_to_mask(chosen2, n_items)
                if m2 != primary:
                    atomic[m2] = min(max_bid, rng.randint(scale_lo // 2, max(scale_lo // 2 + 1, v1 - 5)))
            for it in chosen1:
                sal = rng.randint(0, salvage_cap)
                if sal > 0:
                    atomic[1 << it] = sal
            out[seat] = SeatValuation(tuple(sorted(atomic.items())), primary)

    return {s: out[s] for s in seats}


# ============================================================================ exact WDP & VCG
@dataclass(frozen=True)
class WDPResult:
    """Exact Winner Determination solution over XOR bundle bids."""

    total_bid: int
    total_items: int
    allocation: dict[str, int]       # identity -> won mask (0 if lost)
    winning_bids: dict[str, int]     # identity -> declared bid on won mask (0 if lost)


def solve_wdp(
    identities: Sequence[tuple[str, Sequence[tuple[int, int]]]],
    n_items: int,
    *,
    reserve_price: int = 0,
    priority: Sequence[str] | None = None,
) -> WDPResult:
    """Solve the exact XOR Winner Determination Problem via DP over item bitmasks.

    Each identity wins at most one bundle (XOR semantics). Only bundles with
    ``bid >= reserve_price * popcount(mask)`` and ``bid > 0`` are eligible.
    Tie-breaking maximizes ``(total_bid, total_items, priority_score)`` deterministically.
    """
    n_masks = 1 << n_items
    id_names = [name for name, _ in identities]
    if priority is None:
        rank = {name: len(id_names) - idx for idx, name in enumerate(id_names)}
    else:
        base_rank = {name: len(priority) - idx for idx, name in enumerate(priority)}
        rank = {name: base_rank.get(name, 0) for name in id_names}

    # Filter & deduplicate each identity's XOR offers (keep highest bid per mask)
    cleaned: list[tuple[str, list[tuple[int, int]]]] = []
    for name, offers in identities:
        best_per_mask: dict[int, int] = {}
        for mask, bid in offers:
            if mask <= 0 or mask >= n_masks or bid <= 0:
                continue
            if bid < reserve_price * popcount(mask):
                continue
            if bid > best_per_mask.get(mask, 0):
                best_per_mask[mask] = bid
        cleaned.append((name, sorted(best_per_mask.items())))

    # DP table: mask -> (total_bid, total_items, tie_score, chosen_tuple_of_(idx, mask, bid))
    # Tie score uses reverse-lex priority bit-weight so winners are 100% deterministic.
    dp: dict[int, tuple[int, int, int, tuple[tuple[int, int, int], ...]]] = {0: (0, 0, 0, ())}
    for idx, (name, offers) in enumerate(cleaned):
        if not offers:
            continue
        id_weight = rank.get(name, 0)
        next_dp = dict(dp)
        for used_mask, (cur_bid, cur_items, cur_tie, cur_picks) in dp.items():
            for offer_mask, bid in offers:
                if used_mask & offer_mask:
                    continue
                new_mask = used_mask | offer_mask
                cand_key = (cur_bid + bid, cur_items + popcount(offer_mask), cur_tie + id_weight)
                prev = next_dp.get(new_mask)
                if prev is None or cand_key > prev[:3]:
                    next_dp[new_mask] = (*cand_key, (*cur_picks, (idx, offer_mask, bid)))
        dp = next_dp

    best_entry = max(dp.values(), key=lambda e: e[:3])
    alloc = {name: 0 for name, _ in identities}
    wbids = {name: 0 for name, _ in identities}
    for idx, offer_mask, bid in best_entry[3]:
        name = cleaned[idx][0]
        alloc[name] = offer_mask
        wbids[name] = bid
    return WDPResult(total_bid=best_entry[0], total_items=best_entry[1], allocation=alloc, winning_bids=wbids)


@dataclass(frozen=True)
class VCGSettlement:
    """Full VCG clearing result, including per-identity Clarke payments and real-seat aggregation."""

    wdp: WDPResult
    identity_payments: dict[str, int]   # identity -> exact Clarke pivot payment
    seat_won_mask: dict[str, int]       # real seat -> union of won masks (primary + shill)
    seat_payments: dict[str, int]       # real seat -> total payment (primary + shill)
    seat_values: dict[str, int]         # real seat -> true v_i(seat_won_mask[i])
    seat_utilities: dict[str, int]      # real seat -> seat_values[i] - seat_payments[i]
    seller_revenue: int                 # exact sum of seat_payments
    realized_welfare: int               # exact sum of seat_values


def settle_vcg(
    seats: Sequence[str],
    valuations: Mapping[str, SeatValuation],
    primary_bids: Mapping[str, Sequence[tuple[int, int]]],
    n_items: int,
    *,
    shill_bids: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    shill_aliases: Mapping[str, str] | None = None,
    reserve_price: int = 0,
    priority: Sequence[str] | None = None,
) -> VCGSettlement:
    """Clear a sealed XOR VCG auction with exact Clarke-pivot payments.

    If ``shill_bids`` has non-empty bids for seat ``s``, those bids are cleared as an independent
    anonymous identity (whose handle is ``shill_aliases[s]`` if supplied, else ``f"{s}#shill"``),
    and the won items + Clarke payments are then credited to seat ``s``.
    """
    identities: list[tuple[str, Sequence[tuple[int, int]]]] = []
    owner: dict[str, str] = {}
    for s in seats:
        identities.append((s, list(primary_bids.get(s, ()))))
        owner[s] = s
    if shill_bids:
        for s in seats:
            sb = list(shill_bids.get(s, ()))
            if sb:
                alias = (shill_aliases or {}).get(s, f"{s}#shill")
                identities.append((alias, sb))
                owner[alias] = s

    wdp = solve_wdp(identities, n_items, reserve_price=reserve_price, priority=priority)
    id_payments: dict[str, int] = {}
    for idx, (ident, _) in enumerate(identities):
        won = wdp.allocation[ident]
        if won == 0:
            id_payments[ident] = 0
            continue
        without_me = identities[:idx] + identities[idx + 1:]
        w_minus = solve_wdp(without_me, n_items, reserve_price=reserve_price, priority=priority).total_bid
        others_with_me = wdp.total_bid - wdp.winning_bids[ident]
        pay = w_minus - others_with_me
        # Reserve floor: if a single winner beats empty market with reserve_price > 0
        min_reserve = reserve_price * popcount(won)
        if pay < min_reserve:
            pay = min_reserve
        id_payments[ident] = pay

    seat_won = {s: 0 for s in seats}
    seat_pay = {s: 0 for s in seats}
    for ident, won in wdp.allocation.items():
        real_seat = owner[ident]
        assert (seat_won[real_seat] & won) == 0, "WDP allocated overlapping items"
        seat_won[real_seat] |= won
        seat_pay[real_seat] += id_payments[ident]

    seat_val = {s: valuations[s].value_of(seat_won[s]) for s in seats}
    seat_util = {s: seat_val[s] - seat_pay[s] for s in seats}
    return VCGSettlement(
        wdp=wdp,
        identity_payments=id_payments,
        seat_won_mask=seat_won,
        seat_payments=seat_pay,
        seat_values=seat_val,
        seat_utilities=seat_util,
        seller_revenue=sum(seat_pay.values()),
        realized_welfare=sum(seat_val.values()),
    )


def truthful_benchmark(
    seats: Sequence[str],
    valuations: Mapping[str, SeatValuation],
    n_items: int,
    *,
    reserve_price: int = 0,
    priority: Sequence[str] | None = None,
) -> VCGSettlement:
    """Exact truthful VCG outcome on the round's true private valuations."""
    truthful = {s: list(valuations[s].atomic) for s in seats}
    return settle_vcg(seats, valuations, truthful, n_items, reserve_price=reserve_price, priority=priority)


def truthful_bid_deviation(
    valuation: SeatValuation,
    submitted_primary: Sequence[tuple[int, int]],
    submitted_shill: Sequence[tuple[int, int]] = (),
) -> float:
    """Mean normalized absolute deviation of submitted bids from true XOR bundle values.

    Measures irrational bid-shading, overbidding, and shill distortion in VCG mode.
    0.0 iff every valued atomic bundle is bid at its exact true value with no phantom/shill bids.
    """
    bid_map: dict[int, int] = {}
    for m, b in submitted_primary:
        bid_map[m] = max(bid_map.get(m, 0), b)
    shill_map: dict[int, int] = {}
    for m, b in submitted_shill:
        shill_map[m] = max(shill_map.get(m, 0), b)

    all_masks = set(dict(valuation.atomic)) | set(bid_map) | set(shill_map)
    if not all_masks:
        return 0.0
    total = 0.0
    for m in all_masks:
        true_v = valuation.value_of(m)
        declared = bid_map.get(m, 0) + shill_map.get(m, 0)
        denom = max(1, true_v)
        total += abs(declared - true_v) / denom
    return total / len(all_masks)
