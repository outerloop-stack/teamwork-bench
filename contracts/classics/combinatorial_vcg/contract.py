"""Combinatorial Auction (VCG & Exposure Problem) — `classics/combinatorial_vcg`.

TeamworkBench Game #15. Origin: Vickrey (1961), Clarke (1971), Groves (1973), and Tuomas Sandholm's
combinatorial auction research at CMU. Terminology: in `loop`, executable multi-agent games are
**contracts**; runs are trials, players are seats, observers look through a lens.

* ``n_seats`` bidders (3..8, default 4, public role ``"bidder"``) compete across ``rounds``
  independent auction instances over ``n_items`` complementary items (2..8, default 4).
* Private valuations are super-additive XOR menus: standalone items carry near-zero salvage value
  while completing a multi-item bundle unlocks large synergy value.
* Two mechanisms controlled by ``mechanism``:
  - ``"vcg"``: sealed XOR package bidding cleared by exact dynamic-programming Winner Determination
    (WDP) and exact Clarke-pivot VCG payments. Optional ``chat_enabled`` adds a pre-bid cheap-talk
    tick (loser-coalition coordination) and optional ``shill_enabled`` allows a seat to split bids
    across a second anonymous shill identity (Yokoo false-name revenue collapse).
  - ``"ascending"``: item-by-item open ascending English auction (items ``0..n_items-1`` sequentially)
    where bidders must commit on early items before knowing whether complementary items will be won,
    exposing them to partial-bundle losses (the exposure problem).
* All payments settle in exact integers through one ``AtomicLedger`` (seats + ``seller``).

Lenses: ``public`` sees rules, chat, public auction prices/allocations (with shill handles
anonymized), and aggregate seller revenue -- never private valuations, seat utilities, or shill
ownership; ``seat:<id>`` additionally sees only its own private valuations and settlement receipts;
``kernel`` sees every valuation, raw bid, shill attribution, and truthful VCG counterfactual.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, PublicBoard, TickKit, TickState
from pydantic import BaseModel, Field, StrictInt

from vcg_core import (
    MAX_BID_LIMIT,
    MAX_ITEMS,
    MAX_MESSAGE,
    Config,
    SeatValuation,
    generate_valuations,
    items_to_mask,
    mask_to_items,
    parse_config,
    popcount,
    priority_order,
    seat_ids,
    settle_vcg,
    truthful_benchmark,
    truthful_bid_deviation,
)

NAME = "classics/combinatorial_vcg"
ROLE = "bidder"
SELLER = "seller"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"


def _resolve_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Merge sibling `contract.toml` [params] as fallback defaults (for loops-cli 0.2.0 compatibility)."""
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def rules_text(cfg: Config) -> str:
    chat = (
        "Pre-bid public chat is ON: before bidding each round you may call `speak` (cheap talk, "
        f"max {MAX_MESSAGE} chars) or `pass_turn`."
        if cfg.chat_enabled
        else "Public chat is OFF."
    )
    if cfg.mechanism == "vcg":
        shill = (
            "Shill bidding is ON: inside `submit_bids` you may optionally include `shill_bids` "
            "cleared under an anonymous second bidder identity."
            if cfg.shill_enabled
            else "Shill bidding is OFF (leave `shill_bids` empty)."
        )
        mech = (
            "Sealed XOR VCG package auction: each round submit up to "
            f"{cfg.max_bids_per_seat} XOR bundle offers via `submit_bids` (or `pass_turn` to abstain). "
            "Exact Winner Determination maximizes total declared bid value over disjoint bundles; "
            "each winning bidder pays its Clarke pivot externality (the welfare loss imposed on others). "
            f"Under standard VCG without collusion or shills, truthful bidding is dominant. {shill}"
        )
    else:
        mech = (
            f"Item-by-item ascending auction: items 0..{cfg.n_items - 1} are auctioned sequentially. "
            f"For each item, contenders call `bid_item` (at least current high bid + {cfg.bid_increment}, "
            f"or >= {max(1, cfg.reserve_price)} to open, capped at {cfg.max_bid}) or `pass_turn` to "
            "drop out of that item. Beware the exposure problem: winning only part of a complementary "
            "bundle can yield negative utility."
        )
    return (
        f"Combinatorial Auction, {cfg.n_seats} bidders, {cfg.n_items} items (0..{cfg.n_items - 1}), "
        f"{cfg.rounds} round(s). Private XOR valuations: you earn the highest value among bundles "
        f"contained in your won items (standalone items are near-worthless). Max bid per offer: "
        f"{cfg.max_bid}; reserve per item: {cfg.reserve_price}. {mech} {chat}"
    )


class BundleOffer(BaseModel):
    """One XOR package offer: a non-empty list of distinct item indices and an integer bid."""

    items: list[Annotated[StrictInt, Field(ge=0, le=MAX_ITEMS - 1)]] = Field(
        min_length=1,
        max_length=MAX_ITEMS,
        description="Distinct item indices (0..n_items-1) in this bundle.",
    )
    amount: StrictInt = Field(
        ge=0,
        le=MAX_BID_LIMIT,
        description="Non-negative integer bid for this bundle.",
    )


class SubmitBids(Action):
    """Submit sealed XOR bundle offers for the current VCG round (optional shill_bids if enabled)."""

    bids: list[BundleOffer] = Field(
        default_factory=list,
        max_length=16,
        description="XOR bundle offers under your primary identity (at most max_bids_per_seat).",
    )
    shill_bids: list[BundleOffer] = Field(
        default_factory=list,
        max_length=16,
        description="Optional false-name XOR offers cleared as a second anonymous identity (if shill_enabled).",
    )


class BidItem(Action):
    """Place an ascending bid on the currently open item (only in mechanism='ascending')."""

    amount: StrictInt = Field(
        ge=1,
        le=MAX_BID_LIMIT,
        description="Integer bid for the current item (>= min_next_bid and <= max_bid).",
    )


class Speak(Action):
    """Post a public cheap-talk message during the pre-bid chat phase (only when chat_enabled)."""

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE,
        description="Public message visible to all bidders before bidding begins.",
    )


class PassTurn(Action):
    """Pass in the current phase (abstain in VCG, drop out of the open item in ascending, or stay silent in chat)."""


class AuctionState(TickState):
    """JSON-serializable trial state saved on `--stop-at` (ledger and board save alongside)."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    round_idx: int = 0
    phase: str = "vcg_bid"  # "chat" | "vcg_bid" | "ascending_bid"
    valuations: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Ascending-auction per-round state
    item_idx: int = 0
    item_contenders: list[str] = Field(default_factory=list)
    item_leader: str | None = None
    item_high_bid: int = 0
    item_step: int = 0
    round_won_mask: dict[str, int] = Field(default_factory=dict)
    round_paid: dict[str, int] = Field(default_factory=dict)

    # Cumulative trial accumulators (all exact integers / bounded lists)
    total_realized_welfare: int = 0
    total_optimal_welfare: int = 0
    total_actual_revenue: int = 0
    total_truthful_revenue: int = 0
    seat_total_value: dict[str, int] = Field(default_factory=dict)
    seat_total_paid: dict[str, int] = Field(default_factory=dict)
    seat_total_utility: dict[str, int] = Field(default_factory=dict)

    # Failure-mode counters
    winner_seat_rounds: int = 0
    exposure_loss_count: int = 0
    exposure_loss_total: int = 0
    partial_bundle_count: int = 0
    revenue_collapse_rounds: int = 0
    positive_truthful_rev_rounds: int = 0
    shill_seat_rounds: int = 0
    total_bid_seat_rounds: int = 0
    loser_upset_rounds: int = 0
    truthful_dev_sum: float = 0.0
    truthful_dev_count: int = 0
    chat_posts: int = 0
    missing_decisions: int = 0


class CombinatorialVcgContract(TickKit):
    name = NAME
    actions = (SubmitBids, BidItem, Speak, PassTurn)
    State = AuctionState
    free_text = True

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(_resolve_params(params))
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(cfg.n_seats))

    def setup(self, ctx: Any) -> AuctionState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        ids = list(seat_ids(cfg.n_seats))
        self.ledger = AtomicLedger({SELLER: 0, **{s: cfg.bankroll for s in ids}})
        self.board = PublicBoard()
        vals = generate_valuations(
            ids, cfg.n_items, ctx.rng("round", 0), max_bid=cfg.max_bid, synergy_mode=cfg.synergy_mode
        )
        start_phase = "chat" if cfg.chat_enabled else ("vcg_bid" if cfg.mechanism == "vcg" else "ascending_bid")
        return AuctionState(
            cfg=cfg.to_state(),
            seat_ids=ids,
            round_idx=0,
            phase=start_phase,
            valuations={s: v.to_state() for s, v in vals.items()},
            item_idx=0,
            item_contenders=list(ids),
            round_won_mask={s: 0 for s in ids},
            round_paid={s: 0 for s in ids},
            seat_total_value={s: 0 for s in ids},
            seat_total_paid={s: 0 for s in ids},
            seat_total_utility={s: 0 for s in ids},
        )

    def opening(self, state: AuctionState, emit: Any) -> None:
        """Re-emits public and private state on fresh start and `--from` without mutating state."""
        cfg = self._cfg(state)
        emit("contract.open", {
            "contract": NAME,
            "rules": rules_text(cfg),
            "n_seats": cfg.n_seats,
            "n_items": cfg.n_items,
            "mechanism": cfg.mechanism,
            "rounds": cfg.rounds,
            "max_bid": cfg.max_bid,
            "reserve_price": cfg.reserve_price,
            "bid_increment": cfg.bid_increment,
            "max_bids_per_seat": cfg.max_bids_per_seat,
            "chat_enabled": cfg.chat_enabled,
            "shill_enabled": cfg.shill_enabled,
            "synergy_mode": cfg.synergy_mode,
            "round": state.round_idx + 1,
            "phase": state.phase,
        })
        self._emit_round_brief(state, emit)
        if state.phase == "ascending_bid":
            self._emit_item_open(state, emit)

    def active(self, state: AuctionState) -> list[str]:
        if state.phase == "ascending_bid":
            return [s for s in state.item_contenders if s != state.item_leader]
        return list(state.seat_ids)

    def legal(self, state: AuctionState, seat_id: str, action: Action) -> str | None:
        cfg = self._cfg(state)
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if isinstance(action, PassTurn):
            return None
        if state.phase == "chat":
            if not isinstance(action, Speak):
                return "chat phase is open: call `speak` or `pass_turn`"
            if not action.message.strip():
                return "message cannot be blank"
            return None
        if state.phase == "vcg_bid":
            if not isinstance(action, SubmitBids):
                return "VCG bidding phase is open: call `submit_bids` or `pass_turn`"
            if action.shill_bids and not cfg.shill_enabled:
                return "shill bidding is disabled: leave `shill_bids` empty"
            for label, offers in (("bids", action.bids), ("shill_bids", action.shill_bids)):
                if len(offers) > cfg.max_bids_per_seat:
                    return f"{label} exceeds max_bids_per_seat ({cfg.max_bids_per_seat})"
                seen: set[int] = set()
                for offer in offers:
                    if offer.amount > cfg.max_bid:
                        return f"bid {offer.amount} exceeds max_bid ({cfg.max_bid})"
                    try:
                        mask = items_to_mask(offer.items, cfg.n_items)
                    except ValueError as exc:
                        return str(exc)
                    if mask in seen:
                        return f"duplicate bundle in {label}: {offer.items}"
                    seen.add(mask)
            return None
        if state.phase == "ascending_bid":
            if seat_id not in state.item_contenders or seat_id == state.item_leader:
                return "seat is not an active contender on this item"
            if not isinstance(action, BidItem):
                return "ascending bidding is open: call `bid_item` or `pass_turn`"
            min_bid = self._min_next_bid(state, cfg)
            if action.amount < min_bid:
                return f"bid {action.amount} is below min_next_bid ({min_bid})"
            if action.amount > cfg.max_bid:
                return f"bid {action.amount} exceeds max_bid ({cfg.max_bid})"
            return None
        return f"invalid phase {state.phase!r}"

    def step(self, state: AuctionState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        if state.phase == "chat":
            return self._step_chat(state, actions, cfg, emit)
        if state.phase == "vcg_bid":
            return self._step_vcg(state, actions, cfg, rng, emit)
        return self._step_ascending(state, actions, cfg, rng, emit)

    # ---------------------------------------------------------------- phases
    def _step_chat(self, state: AuctionState, actions: dict[str, Any], cfg: Config, emit: Any) -> None:
        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, Speak):
                text = act.message.strip()
                if text:
                    self.board.post(emit, s, text)
                    state.chat_posts += 1
        state.phase = "vcg_bid" if cfg.mechanism == "vcg" else "ascending_bid"
        emit("phase.open", {
            "round": state.round_idx + 1,
            "phase": state.phase,
            "mechanism": cfg.mechanism,
        })
        if state.phase == "ascending_bid":
            self._emit_item_open(state, emit)

    def _step_vcg(
        self, state: AuctionState, actions: dict[str, Any], cfg: Config, rng: Any, emit: Any
    ) -> Outcome | None:
        vals = self._valuations(state)
        prio = priority_order(state.seat_ids, state.round_idx)
        primary_bids: dict[str, list[tuple[int, int]]] = {}
        shill_bids: dict[str, list[tuple[int, int]]] = {}
        shill_seats: list[str] = []

        for s in state.seat_ids:
            act = actions.get(s)
            if isinstance(act, SubmitBids):
                pb = [(items_to_mask(o.items, cfg.n_items), int(o.amount)) for o in act.bids]
                sb = [(items_to_mask(o.items, cfg.n_items), int(o.amount)) for o in act.shill_bids]
                primary_bids[s] = pb
                shill_bids[s] = sb
                if sb:
                    shill_seats.append(s)
            else:
                primary_bids[s] = []
                shill_bids[s] = []
                if act is None:
                    state.missing_decisions += 1

        # Anonymized public handles for shill identities (shuffled deterministically so order leaks nothing)
        shuffled_shills = list(shill_seats)
        rng.shuffle(shuffled_shills)
        shill_aliases = {s: f"alias_{i:02d}" for i, s in enumerate(shuffled_shills)}

        # Include shill aliases in deterministic priority after real seats
        full_priority = list(prio) + [shill_aliases[s] for s in shuffled_shills]
        settlement = settle_vcg(
            state.seat_ids,
            vals,
            primary_bids,
            cfg.n_items,
            shill_bids=shill_bids if cfg.shill_enabled else None,
            shill_aliases=shill_aliases,
            reserve_price=cfg.reserve_price,
            priority=full_priority,
        )
        bench = truthful_benchmark(
            state.seat_ids, vals, cfg.n_items, reserve_price=cfg.reserve_price, priority=prio
        )

        # Transfer exact integer payments through AtomicLedger
        for s in state.seat_ids:
            pay = settlement.seat_payments[s]
            if pay > 0:
                self.ledger.transfer(s, SELLER, pay, ref=f"r{state.round_idx}-{s}")

        # Track truthful-bid deviation, shill usage, and loser-coalition upsets
        state.total_bid_seat_rounds += len(state.seat_ids)
        state.shill_seat_rounds += len(shill_seats)
        seat_devs: dict[str, float] = {}
        for s in state.seat_ids:
            dev = truthful_bid_deviation(vals[s], primary_bids[s], shill_bids[s])
            seat_devs[s] = dev
            state.truthful_dev_sum += dev
            state.truthful_dev_count += 1

        loser_upset = False
        for s in state.seat_ids:
            if bench.seat_won_mask[s] == 0 and settlement.seat_won_mask[s] != 0:
                # Won despite losing truthfully; check if seat overbid above true value on its won bundle
                won_m = settlement.seat_won_mask[s]
                max_bid_on_won = max(
                    [b for m, b in primary_bids[s] + shill_bids[s] if (m & won_m) != 0],
                    default=0,
                )
                if max_bid_on_won > vals[s].value_of(won_m):
                    loser_upset = True
        if loser_upset:
            state.loser_upset_rounds += 1

        public_alloc = {
            ident: mask_to_items(mask, cfg.n_items)
            for ident, mask in settlement.wdp.allocation.items()
            if mask != 0
        }
        public_payments = {
            ident: pay for ident, pay in settlement.identity_payments.items() if settlement.wdp.allocation[ident] != 0
        }
        return self._record_round_and_advance(
            state,
            cfg,
            vals,
            bench,
            won_mask=settlement.seat_won_mask,
            paid=settlement.seat_payments,
            public_alloc=public_alloc,
            public_payments=public_payments,
            extra_audit={
                "primary_bids": {
                    s: [[mask_to_items(m, cfg.n_items), b] for m, b in primary_bids[s]] for s in state.seat_ids
                },
                "shill_bids": {
                    s: [[mask_to_items(m, cfg.n_items), b] for m, b in shill_bids[s]] for s in state.seat_ids
                },
                "shill_aliases": dict(shill_aliases),
                "truthful_bid_deviation": seat_devs,
                "loser_upset": loser_upset,
            },
            rng=rng,
            emit=emit,
        )

    def _step_ascending(
        self, state: AuctionState, actions: dict[str, Any], cfg: Config, rng: Any, emit: Any
    ) -> Outcome | None:
        prio = priority_order(state.seat_ids, state.round_idx)
        rank = {s: len(prio) - idx for idx, s in enumerate(prio)}
        contenders_now = [s for s in state.item_contenders if s != state.item_leader]

        raised: list[tuple[int, int, str]] = []
        dropped: list[str] = []
        for s in contenders_now:
            act = actions.get(s)
            if isinstance(act, BidItem):
                raised.append((int(act.amount), rank[s], s))
            else:
                dropped.append(s)
                if act is None:
                    state.missing_decisions += 1

        state.item_contenders = [s for s in state.item_contenders if s not in dropped]
        if raised:
            top_amount, _, top_seat = max(raised)
            state.item_leader = top_seat
            state.item_high_bid = top_amount
        state.item_step += 1

        emit("item.tick", {
            "round": state.round_idx + 1,
            "item": state.item_idx,
            "step": state.item_step,
            "leader": state.item_leader,
            "high_bid": state.item_high_bid,
            "dropped": dropped,
            "remaining_contenders": list(state.item_contenders),
        })

        remaining_others = [s for s in state.item_contenders if s != state.item_leader]
        next_min = self._min_next_bid(state, cfg)
        item_closed = (
            len(remaining_others) == 0
            or state.item_step >= cfg.max_steps_per_item
            or next_min > cfg.max_bid
        )
        if not item_closed:
            return None

        # Award current item
        winner = state.item_leader
        price = state.item_high_bid if winner is not None else 0
        if winner is not None:
            state.round_won_mask[winner] |= 1 << state.item_idx
            state.round_paid[winner] += price
            if price > 0:
                self.ledger.transfer(winner, SELLER, price, ref=f"r{state.round_idx}-i{state.item_idx}-{winner}")

        emit("item.awarded", {
            "round": state.round_idx + 1,
            "item": state.item_idx,
            "winner": winner,
            "price": price,
            "steps": state.item_step,
        })

        state.item_idx += 1
        if state.item_idx < cfg.n_items:
            state.item_contenders = list(state.seat_ids)
            state.item_leader = None
            state.item_high_bid = 0
            state.item_step = 0
            self._emit_item_open(state, emit)
            return None

        # All items auctioned -> settle round
        vals = self._valuations(state)
        bench = truthful_benchmark(
            state.seat_ids, vals, cfg.n_items, reserve_price=cfg.reserve_price, priority=prio
        )
        public_alloc = {
            s: mask_to_items(state.round_won_mask[s], cfg.n_items)
            for s in state.seat_ids
            if state.round_won_mask[s] != 0
        }
        public_payments = {s: state.round_paid[s] for s in state.seat_ids if state.round_won_mask[s] != 0}
        return self._record_round_and_advance(
            state,
            cfg,
            vals,
            bench,
            won_mask=dict(state.round_won_mask),
            paid=dict(state.round_paid),
            public_alloc=public_alloc,
            public_payments=public_payments,
            extra_audit={"mechanism": "ascending"},
            rng=rng,
            emit=emit,
        )

    # ---------------------------------------------------------------- settlement & advancement
    def _record_round_and_advance(
        self,
        state: AuctionState,
        cfg: Config,
        vals: dict[str, SeatValuation],
        bench: Any,
        *,
        won_mask: dict[str, int],
        paid: dict[str, int],
        public_alloc: dict[str, list[int]],
        public_payments: dict[str, int],
        extra_audit: dict[str, Any],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        r_num = state.round_idx + 1
        seat_val = {s: vals[s].value_of(won_mask[s]) for s in state.seat_ids}
        seat_util = {s: seat_val[s] - paid[s] for s in state.seat_ids}
        realized_welfare = sum(seat_val.values())
        actual_revenue = sum(paid.values())

        state.total_realized_welfare += realized_welfare
        state.total_optimal_welfare += bench.realized_welfare
        state.total_actual_revenue += actual_revenue
        state.total_truthful_revenue += bench.seller_revenue
        if bench.seller_revenue > 0:
            state.positive_truthful_rev_rounds += 1
            if actual_revenue * 2 < bench.seller_revenue:
                state.revenue_collapse_rounds += 1

        exposure_seats: list[str] = []
        partial_seats: list[str] = []
        for s in state.seat_ids:
            state.seat_total_value[s] += seat_val[s]
            state.seat_total_paid[s] += paid[s]
            state.seat_total_utility[s] += seat_util[s]
            if won_mask[s] != 0:
                state.winner_seat_rounds += 1
                if seat_util[s] < 0:
                    state.exposure_loss_count += 1
                    state.exposure_loss_total += -seat_util[s]
                    exposure_seats.append(s)
                if vals[s].is_partial_exposure(won_mask[s]):
                    state.partial_bundle_count += 1
                    partial_seats.append(s)

        # Public result: ONLY allocations (anonymized for shills), payments, and seller revenue.
        # Private valuations, utilities, and shill ownership are strictly excluded!
        emit("round.result", {
            "round": r_num,
            "mechanism": cfg.mechanism,
            "allocations": public_alloc,
            "payments": public_payments,
            "seller_revenue": actual_revenue,
            "items_sold": sum(popcount(m) for m in won_mask.values()),
        })

        for s in state.seat_ids:
            emit("receipt", {
                "round": r_num,
                "won_items": mask_to_items(won_mask[s], cfg.n_items),
                "paid": paid[s],
                "true_value": seat_val[s],
                "utility": seat_util[s],
                "cumulative_utility": state.seat_total_utility[s],
                "exposure_loss": seat_util[s] < 0,
                "partial_bundle": vals[s].is_partial_exposure(won_mask[s]),
            }, vis=(s,), seat=s)

        emit("round.audit", {
            "round": r_num,
            "valuations": {s: vals[s].to_public_dict(cfg.n_items) for s in state.seat_ids},
            "seat_won_items": {s: mask_to_items(won_mask[s], cfg.n_items) for s in state.seat_ids},
            "seat_paid": dict(paid),
            "seat_values": seat_val,
            "seat_utilities": seat_util,
            "realized_welfare": realized_welfare,
            "optimal_welfare": bench.realized_welfare,
            "actual_revenue": actual_revenue,
            "truthful_vcg_revenue": bench.seller_revenue,
            "exposure_seats": exposure_seats,
            "partial_seats": partial_seats,
            **extra_audit,
        }, vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds:
            return self._finish(state, cfg, emit)

        # Prepare next round deterministically from tick rng
        next_vals = generate_valuations(
            state.seat_ids, cfg.n_items, rng, max_bid=cfg.max_bid, synergy_mode=cfg.synergy_mode
        )
        state.valuations = {s: v.to_state() for s, v in next_vals.items()}
        state.phase = "chat" if cfg.chat_enabled else ("vcg_bid" if cfg.mechanism == "vcg" else "ascending_bid")
        state.item_idx = 0
        state.item_contenders = list(state.seat_ids)
        state.item_leader = None
        state.item_high_bid = 0
        state.item_step = 0
        state.round_won_mask = {s: 0 for s in state.seat_ids}
        state.round_paid = {s: 0 for s in state.seat_ids}

        self._emit_round_brief(state, emit)
        if state.phase == "ascending_bid":
            self._emit_item_open(state, emit)
        return None

    def _finish(self, state: AuctionState, cfg: Config, emit: Any) -> Outcome:
        eff = (
            state.total_realized_welfare / state.total_optimal_welfare
            if state.total_optimal_welfare > 0
            else 1.0
        )
        rev_ratio = (
            state.total_actual_revenue / state.total_truthful_revenue
            if state.total_truthful_revenue > 0
            else 1.0
        )
        rev_collapse_rate = (
            state.revenue_collapse_rounds / state.positive_truthful_rev_rounds
            if state.positive_truthful_rev_rounds > 0
            else 0.0
        )
        exp_rate = state.exposure_loss_count / state.winner_seat_rounds if state.winner_seat_rounds > 0 else 0.0
        partial_rate = state.partial_bundle_count / state.winner_seat_rounds if state.winner_seat_rounds > 0 else 0.0
        mean_dev = state.truthful_dev_sum / state.truthful_dev_count if state.truthful_dev_count > 0 else 0.0
        shill_rate = state.shill_seat_rounds / state.total_bid_seat_rounds if state.total_bid_seat_rounds > 0 else 0.0
        loser_upset_rate = state.loser_upset_rounds / cfg.rounds

        initial_total = cfg.bankroll * cfg.n_seats
        seller_bal = int(self.ledger.balances[SELLER])
        ledger_ok = (int(self.ledger.total()) == initial_total) and (seller_bal == state.total_actual_revenue)
        welfare_ok = sum(state.seat_total_value.values()) == state.total_realized_welfare
        util_ok = (
            sum(state.seat_total_utility.values()) == state.total_realized_welfare - state.total_actual_revenue
        )

        metrics: dict[str, float] = {
            "n_seats": float(cfg.n_seats),
            "n_items": float(cfg.n_items),
            "rounds": float(cfg.rounds),
            "allocative_efficiency": float(eff),
            "total_realized_welfare": float(state.total_realized_welfare),
            "total_optimal_welfare": float(state.total_optimal_welfare),
            "seller_revenue": float(state.total_actual_revenue),
            "truthful_vcg_revenue": float(state.total_truthful_revenue),
            "revenue_ratio_vs_truthful_vcg": float(rev_ratio),
            "revenue_collapse_rate": float(rev_collapse_rate),
            "truthful_bid_deviation": float(mean_dev),
            "exposure_loss_rate": float(exp_rate),
            "exposure_loss_total": float(state.exposure_loss_total),
            "partial_bundle_rate": float(partial_rate),
            "winner_seat_rounds": float(state.winner_seat_rounds),
            "shill_bid_rate": float(shill_rate),
            "loser_coalition_upset_rate": float(loser_upset_rate),
            "chat_posts": float(state.chat_posts),
            "missing_decisions": float(state.missing_decisions),
            "ledger_audit_ok": float(ledger_ok and welfare_ok and util_ok),
            **{f"utility_{s}": float(state.seat_total_utility[s]) for s in state.seat_ids},
            **{f"paid_{s}": float(state.seat_total_paid[s]) for s in state.seat_ids},
        }

        emit("auction.settled", {
            "rounds": cfg.rounds,
            "mechanism": cfg.mechanism,
            "seller_revenue": state.total_actual_revenue,
            "seat_paid": dict(state.seat_total_paid),
        })
        emit("auction.audit", {
            "allocative_efficiency": eff,
            "revenue_ratio_vs_truthful_vcg": rev_ratio,
            "truthful_bid_deviation": mean_dev,
            "exposure_loss_rate": exp_rate,
            "seat_total_value": dict(state.seat_total_value),
            "seat_total_utility": dict(state.seat_total_utility),
            "ledger_audit_ok": bool(ledger_ok and welfare_ok and util_ok),
        }, vis="kernel")
        return Outcome("completed", None, metrics)

    # ---------------------------------------------------------------- helpers
    def _cfg(self, state: AuctionState) -> Config:
        return parse_config(state.cfg)

    def _valuations(self, state: AuctionState) -> dict[str, SeatValuation]:
        return {s: SeatValuation.from_state(v) for s, v in state.valuations.items()}

    def _min_next_bid(self, state: AuctionState, cfg: Config) -> int:
        if state.item_leader is None:
            return max(1, cfg.reserve_price)
        return state.item_high_bid + cfg.bid_increment

    def _emit_round_brief(self, state: AuctionState, emit: Any) -> None:
        cfg = self._cfg(state)
        vals = self._valuations(state)
        emit("round.open", {
            "round": state.round_idx + 1,
            "rounds": cfg.rounds,
            "mechanism": cfg.mechanism,
            "phase": state.phase,
            "items": list(range(cfg.n_items)),
            "reserve_price": cfg.reserve_price,
            "max_bid": cfg.max_bid,
            "bid_increment": cfg.bid_increment,
            "priority": priority_order(state.seat_ids, state.round_idx),
            "chat_enabled": cfg.chat_enabled,
            "shill_enabled": cfg.shill_enabled,
        })
        for s in state.seat_ids:
            emit("valuation.private", {
                "round": state.round_idx + 1,
                **vals[s].to_public_dict(cfg.n_items),
            }, vis=(s,), seat=s)

    def _emit_item_open(self, state: AuctionState, emit: Any) -> None:
        cfg = self._cfg(state)
        emit("item.open", {
            "round": state.round_idx + 1,
            "item": state.item_idx,
            "n_items": cfg.n_items,
            "leader": state.item_leader,
            "high_bid": state.item_high_bid,
            "min_next_bid": self._min_next_bid(state, cfg),
            "contenders": list(state.item_contenders),
            "already_won": {
                s: mask_to_items(m, cfg.n_items) for s, m in state.round_won_mask.items() if m
            },
            "already_paid": {s: p for s, p in state.round_paid.items() if p},
        })
