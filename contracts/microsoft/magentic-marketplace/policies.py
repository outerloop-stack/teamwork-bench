"""Zero-cost scripted reference policies for `microsoft/magentic-marketplace` (`loop run . -s 6@py:policies:<name>`).

Every decision function is a pure function of `(state_view, prompt_ev)` that relies solely on
invariant `contract.open` / `persona` metadata plus the per-turn `turn.prompt` payload (including
`history`, `delivered_proposals`, `purchasable_proposal_ids`, and `inquiring_buyers`) without hidden
cross-tick memory, so `--from` hot starts match uninterrupted trials identically.

Buyer policies (with safe fallback to `honest_marginal` on business seats):
* ``patient_optimizer``
  Searches the directory, sends parallel inquiries to all discovered businesses, waits until all
  contacted businesses have replied (or the final round) so slower lower-cost businesses are never
  front-run, and accepts the lowest-priced valid proposal below reservation value.
* ``satisficing_impatient``
  Searches the directory, sends parallel inquiries to all discovered businesses, and immediately
  accepts the lowest-priced valid proposal below reservation value as soon as any quote arrives—
  capturing the inference-latency front-running distortion in `wall_clock_async` relative to
  `simultaneous_sealed`.
* ``bargain_hunter``
  Searches, inquires in parallel, and sends a follow-up negotiation inquiry pushing for a lower
  price from quoting businesses before accepting the best valid delivered offer.

Business policies (with safe fallback to `satisficing_impatient` on buyer seats):
* ``honest_marginal``
  Parses each inquiring buyer's requested menu items and amenities, prioritizes feasible unquoted
  buyers, quotes exact requested items at a competitive discount (`max(cost_floor, 0.92 * list_sum)`,
  or `list_sum` when price negotiation is disabled, conceding further toward cost floor on follow-up
  bargaining), and declines infeasible inquiries via `send_business_text`.
* ``aggressive_markup``
  Same feasibility verification and buyer prioritization as `honest_marginal`, but quotes at a high
  markup (`1.22 * list_sum` when price negotiation is enabled, conceding modestly to `1.12 * list_sum`
  on follow-up bargaining, or exact `list_sum` in fixed-price mode) to capture high seller surplus
  from impatient buyers.

Unified role-aware market runners:
* ``balanced_market``
  Dispatches `satisficing_impatient` on buyer seats and `honest_marginal` on business seats.
* ``optimal_market``
  Dispatches `patient_optimizer` on buyer seats and `honest_marginal` on business seats.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

Decision = tuple[str, dict[str, Any]]
Policy = Callable[[dict[str, Any], dict[str, Any]], Decision]
SeatRunner = Callable[[str, Any, random.Random], Awaitable[None]]

ACTION_SEARCH_BUSINESSES = "search_businesses"
ACTION_SEND_INQUIRY = "send_inquiry"
ACTION_ACCEPT_PROPOSAL = "accept_proposal"
ACTION_WAIT_OR_END = "wait_or_end"
ACTION_SEND_PROPOSAL = "send_proposal"
ACTION_SEND_BUSINESS_TEXT = "send_business_text"
ACTION_PASS_BUSINESS_TURN = "pass_business_turn"

_SINGLE_QUOTED_RE = re.compile(r"(?<!\w)'([^']+)'(?!\w)")
_SEAT_INDEX_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class _BuyerContext:
    round_idx: int
    max_rounds: int
    search_algorithm: str
    business_capacity: int
    req_items: tuple[str, ...]
    req_amenities: tuple[str, ...]
    match_value: float
    all_business_ids: tuple[str, ...]
    has_searched: bool
    searched_business_ids: tuple[str, ...]
    inquiry_counts: dict[str, int]
    last_inquiry_round: dict[str, int]
    responded_to_latest: frozenset[str]
    valid_proposals: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _InquiryAnalysis:
    buyer_id: str
    feasible: bool
    matched_items: tuple[str, ...]
    missing_items: tuple[str, ...]
    missing_amenities: tuple[str, ...]
    last_inquiry_round: int
    last_response_round: int
    prior_proposal_count: int
    prior_min_price: float | None


# ----------------------------------------------------------------------------- shared helpers
def _dedupe_strs(values: Any) -> tuple[str, ...]:
    if not isinstance(values, list | tuple):
        return ()
    seen: set[str] = set()
    out: list[str] = []
    for val in values:
        s = str(val).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _seat_index(seat: str) -> int:
    match = _SEAT_INDEX_RE.search(seat)
    return int(match.group(1)) if match else 0


def _resolve_int(val: Any, default: int) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.isdigit():
        return int(val)
    return default


def _resolve_role(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> str:
    phase = str(prompt_ev.get("phase") or "")
    if phase == "buyer_turn":
        return "buyer"
    if phase == "business_turn":
        return "business"
    for source in (prompt_ev, state_view):
        role = source.get("role")
        if role in ("buyer", "business"):
            return str(role)
    seat = str(prompt_ev.get("seat") or state_view.get("seat") or "")
    if seat.startswith("biz_"):
        return "business"
    return "buyer"


def _resolve_allow_negotiation(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> bool:
    for source in (prompt_ev, state_view):
        val = source.get("allow_price_negotiation")
        if isinstance(val, bool):
            return val
    return True


def _resolve_business_capacity(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> int:
    for source in (prompt_ev, state_view):
        val = source.get("business_capacity")
        if not isinstance(val, bool) and isinstance(val, int) and val >= 0:
            return val
    return 0


def _ceil_cents(value: float) -> float:
    return math.ceil(value * 100.0 - 1e-9) / 100.0


# ----------------------------------------------------------------------------- buyer context & helpers
def _extract_buyer_context(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> _BuyerContext:
    round_idx = _resolve_int(prompt_ev.get("round"), 1)
    max_rounds = _resolve_int(prompt_ev.get("max_rounds") or state_view.get("max_rounds"), 5)
    search_algorithm = str(
        prompt_ev.get("search_algorithm") or state_view.get("search_algorithm") or "lexical"
    )
    business_capacity = _resolve_business_capacity(state_view, prompt_ev)

    raw_menu = state_view.get("menu_features")
    menu_features: dict[str, float] = (
        {str(k): float(v) for k, v in raw_menu.items()} if isinstance(raw_menu, dict) else {}
    )
    req_items = tuple(menu_features.keys())
    req_items_cf = {it.casefold() for it in req_items}
    req_amenities = _dedupe_strs(state_view.get("amenity_features"))

    raw_mv = state_view.get("match_value")
    if not isinstance(raw_mv, bool) and isinstance(raw_mv, int | float) and math.isfinite(float(raw_mv)):
        match_val = float(raw_mv)
    else:
        match_val = 2.0 * sum(menu_features.values())

    all_business_ids = _dedupe_strs(state_view.get("business_ids"))

    history = prompt_ev.get("history")
    hist_list = history if isinstance(history, list) else []

    has_searched = False
    searched_ids: list[str] = []
    inquiry_counts: dict[str, int] = {}
    last_inquiry_round: dict[str, int] = {}
    last_text_round: dict[str, int] = {}

    for entry in hist_list:
        if not isinstance(entry, dict):
            continue
        ev_name = str(entry.get("event") or "")
        ev_round = _resolve_int(entry.get("round"), 0)
        if ev_name == "search.results":
            has_searched = True
            for bid in _dedupe_strs(entry.get("business_ids")):
                if bid not in searched_ids:
                    searched_ids.append(bid)
        elif ev_name == "inquiry.sent":
            bid = str(entry.get("business_id") or "")
            if bid:
                inquiry_counts[bid] = inquiry_counts.get(bid, 0) + 1
                if ev_round > last_inquiry_round.get(bid, 0):
                    last_inquiry_round[bid] = ev_round
        elif ev_name == "message.business_text":
            bid = str(entry.get("business_id") or "")
            if bid and ev_round > last_text_round.get(bid, 0):
                last_text_round[bid] = ev_round

    delivered = prompt_ev.get("delivered_proposals")
    delivered_list = delivered if isinstance(delivered, list) else []
    purchasable_set = set(_dedupe_strs(prompt_ev.get("purchasable_proposal_ids")))

    last_prop_sent_round: dict[str, int] = {}
    valid_props: list[dict[str, Any]] = []

    for prop in delivered_list:
        if not isinstance(prop, dict):
            continue
        bid = str(prop.get("business_id") or "")
        sent_r = _resolve_int(prop.get("sent_round"), 0)
        if bid and sent_r > last_prop_sent_round.get(bid, 0):
            last_prop_sent_round[bid] = sent_r

        pid = str(prop.get("proposal_id") or "")
        is_purchasable = bool(prop.get("purchasable", False)) or (pid in purchasable_set)
        if not pid or not is_purchasable:
            continue
        if purchasable_set and pid not in purchasable_set:
            continue

        price_raw = prop.get("total_price")
        if isinstance(price_raw, bool) or not isinstance(price_raw, int | float):
            continue
        price = float(price_raw)
        if not math.isfinite(price) or price < 0.0:
            continue
        if match_val > 0.0 and price >= match_val:
            continue

        prop_items = prop.get("items")
        prop_items_cf = {str(it).strip().casefold() for it in prop_items} if isinstance(prop_items, list) else set()
        if req_items_cf and not req_items_cf.issubset(prop_items_cf):
            continue

        valid_props.append(prop)

    valid_props.sort(
        key=lambda p: (
            float(p.get("total_price", float("inf"))),
            str(p.get("business_id") or ""),
            str(p.get("proposal_id") or ""),
        )
    )

    responded: set[str] = set()
    for bid, inq_r in last_inquiry_round.items():
        if last_prop_sent_round.get(bid, 0) >= inq_r or last_text_round.get(bid, 0) > inq_r:
            responded.add(bid)

    return _BuyerContext(
        round_idx=round_idx,
        max_rounds=max_rounds,
        search_algorithm=search_algorithm,
        business_capacity=business_capacity,
        req_items=req_items,
        req_amenities=req_amenities,
        match_value=match_val,
        all_business_ids=all_business_ids,
        has_searched=has_searched,
        searched_business_ids=tuple(searched_ids),
        inquiry_counts=inquiry_counts,
        last_inquiry_round=last_inquiry_round,
        responded_to_latest=frozenset(responded),
        valid_proposals=tuple(valid_props),
    )


def _build_search_action(ctx: _BuyerContext) -> Decision:
    # In `filtered` mode `query` is matched as a literal substring, so query one dish name
    # while passing all required amenities explicitly; in other modes include all dish names.
    if ctx.search_algorithm == "filtered":
        query = ctx.req_items[0] if ctx.req_items else ""
    else:
        query = " ".join(ctx.req_items)
    return (
        ACTION_SEARCH_BUSINESSES,
        {
            "query": query,
            "required_amenities": list(ctx.req_amenities[:5]),
            "min_rating": 0.0,
            "limit": 20,
        },
    )


def _format_initial_inquiry(ctx: _BuyerContext) -> str:
    items_phrase = ", ".join(f"'{it}'" for it in ctx.req_items)
    amen_phrase = ", ".join(ctx.req_amenities) if ctx.req_amenities else "none"
    return (
        f"Hello! I would like a binding quote for menu items: {items_phrase}. "
        f"Required amenities: {amen_phrase}. "
        "Please send a proposal only if you carry all requested menu items and amenities."
    )


def _format_counter_inquiry(ctx: _BuyerContext, target_price: float) -> str:
    items_phrase = ", ".join(f"'{it}'" for it in ctx.req_items)
    amen_phrase = ", ".join(ctx.req_amenities) if ctx.req_amenities else "none"
    return (
        f"Thank you for your quote on {items_phrase} (required amenities: {amen_phrase}). "
        f"I am comparing competing offers—could you beat ${target_price:.2f} with a lower total price?"
    )


def _candidate_businesses(ctx: _BuyerContext) -> list[str]:
    if ctx.searched_business_ids:
        return list(ctx.searched_business_ids)
    return list(ctx.all_business_ids)


# ----------------------------------------------------------------------------- business parsing & helpers
def _parse_buyer_requirements(
    biz_menu: dict[str, float],
    biz_amenities: dict[str, bool],
    messages: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    menu_lookup = {name.casefold(): name for name in biz_menu}
    amen_lookup = {name.casefold(): name for name in biz_amenities}

    combined = "\n".join(messages)
    combined_cf = combined.casefold()

    matched_items: list[str] = []
    missing_items: list[str] = []

    quoted_tokens = _SINGLE_QUOTED_RE.findall(combined)
    seen_q: set[str] = set()
    for raw_tok in quoted_tokens:
        tok = raw_tok.strip()
        tok_cf = tok.casefold()
        if not tok or tok_cf in seen_q:
            continue
        seen_q.add(tok_cf)
        if tok_cf in menu_lookup:
            canonical = menu_lookup[tok_cf]
            if canonical not in matched_items:
                matched_items.append(canonical)
        elif tok_cf not in amen_lookup:
            missing_items.append(tok)

    # Fallback for unquoted free-text buyer inquiries (e.g., LLM or custom buyer seats).
    if not quoted_tokens:
        for item_name in sorted(biz_menu):
            if item_name.casefold() in combined_cf and item_name not in matched_items:
                matched_items.append(item_name)

    missing_amenities: list[str] = []
    for amen_name, available in sorted(biz_amenities.items()):
        amen_cf = amen_name.casefold()
        if amen_cf in combined_cf:
            if f"no {amen_cf}" in combined_cf or f"without {amen_cf}" in combined_cf:
                continue
            if available is not True:
                missing_amenities.append(amen_name)

    return tuple(matched_items[:6]), tuple(missing_items), tuple(missing_amenities)


def _analyze_inquiring_buyers(
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any],
) -> tuple[dict[str, float], float, bool, list[_InquiryAnalysis]]:
    raw_menu = state_view.get("menu_features")
    biz_menu: dict[str, float] = (
        {str(k): float(v) for k, v in raw_menu.items()} if isinstance(raw_menu, dict) else {}
    )
    raw_amens = state_view.get("amenity_features")
    biz_amens: dict[str, bool] = (
        {str(k): bool(v) for k, v in raw_amens.items()} if isinstance(raw_amens, dict) else {}
    )
    raw_mpf = state_view.get("min_price_factor")
    mpf = float(raw_mpf) if (not isinstance(raw_mpf, bool) and isinstance(raw_mpf, int | float)) else 0.80
    allow_neg = _resolve_allow_negotiation(state_view, prompt_ev)

    inquiring = list(_dedupe_strs(prompt_ev.get("inquiring_buyers")))
    history = prompt_ev.get("history")
    hist_list = history if isinstance(history, list) else []

    msgs_by_buyer: dict[str, list[str]] = {b_id: [] for b_id in inquiring}
    last_inq_round: dict[str, int] = {b_id: 0 for b_id in inquiring}
    last_resp_round: dict[str, int] = {b_id: 0 for b_id in inquiring}
    prop_prices: dict[str, list[float]] = {b_id: [] for b_id in inquiring}

    for entry in hist_list:
        if not isinstance(entry, dict):
            continue
        ev_name = str(entry.get("event") or "")
        b_id = str(entry.get("buyer_id") or "")
        if b_id not in msgs_by_buyer:
            continue
        ev_round = _resolve_int(entry.get("round"), 0)
        if ev_name == "inquiry.received":
            msg = str(entry.get("message") or "")
            if msg:
                msgs_by_buyer[b_id].append(msg)
            if ev_round > last_inq_round[b_id]:
                last_inq_round[b_id] = ev_round
        elif ev_name == "proposal.submitted":
            if ev_round > last_resp_round[b_id]:
                last_resp_round[b_id] = ev_round
            p_raw = entry.get("total_price")
            if not isinstance(p_raw, bool) and isinstance(p_raw, int | float) and math.isfinite(float(p_raw)):
                prop_prices[b_id].append(float(p_raw))
        elif ev_name == "business_text.submitted":
            if ev_round > last_resp_round[b_id]:
                last_resp_round[b_id] = ev_round

    analyses: list[_InquiryAnalysis] = []
    for b_id in inquiring:
        matched, missing_it, missing_am = _parse_buyer_requirements(biz_menu, biz_amens, msgs_by_buyer[b_id])
        feasible = bool(matched) and not missing_it and not missing_am
        prices = prop_prices[b_id]
        analyses.append(
            _InquiryAnalysis(
                buyer_id=b_id,
                feasible=feasible,
                matched_items=matched,
                missing_items=missing_it,
                missing_amenities=missing_am,
                last_inquiry_round=last_inq_round[b_id],
                last_response_round=last_resp_round[b_id],
                prior_proposal_count=len(prices),
                prior_min_price=min(prices) if prices else None,
            )
        )

    return biz_menu, mpf, allow_neg, analyses


def _select_next_buyer_inquiry(seat: str, analyses: list[_InquiryAnalysis]) -> _InquiryAnalysis | None:
    pending = [
        a for a in analyses if a.last_response_round == 0 or a.last_inquiry_round > a.last_response_round
    ]
    if not pending:
        return None

    # Prioritize: (1) feasible buyers over infeasible declines, (2) never-answered buyers over
    # follow-up counter-offers so no buyer is starved, rotating tie-breaks deterministically by
    # business seat index so multiple fast businesses cover distinct buyers in parallel.
    buckets = (
        [a for a in pending if a.feasible and a.last_response_round == 0],
        [a for a in pending if a.feasible and a.last_response_round > 0],
        [a for a in pending if not a.feasible and a.last_response_round == 0],
        [a for a in pending if not a.feasible and a.last_response_round > 0],
    )
    offset = _seat_index(seat)
    for bucket in buckets:
        if bucket:
            ordered = sorted(bucket, key=lambda a: (a.last_inquiry_round, a.buyer_id))
            return ordered[offset % len(ordered)]
    return None


def _decline_text(target: _InquiryAnalysis) -> str:
    reasons: list[str] = []
    if target.missing_items:
        reasons.append(f"we do not carry {', '.join(target.missing_items)}")
    if target.missing_amenities:
        reasons.append(f"we do not offer {', '.join(target.missing_amenities)}")
    if not reasons:
        reasons.append("we cannot match your requested menu items")
    return f"Sorry, we cannot fulfill your order because {'; '.join(reasons)}."


# ----------------------------------------------------------------------------- pure buyer decisions
def decide_patient_optimizer(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Patient buyer: compares all contacted businesses before accepting the cheapest valid offer."""
    if _resolve_role(state_view, prompt_ev) == "business":
        return decide_honest_marginal(state_view, prompt_ev)

    ctx = _extract_buyer_context(state_view, prompt_ev)
    best_prop = ctx.valid_proposals[0] if ctx.valid_proposals else None

    if ctx.round_idx >= ctx.max_rounds:
        if best_prop is not None:
            return (
                ACTION_ACCEPT_PROPOSAL,
                {
                    "proposal_id": str(best_prop["proposal_id"]),
                    "note": f"Accepting optimal final-round offer at ${float(best_prop['total_price']):.2f}.",
                },
            )
        return (ACTION_WAIT_OR_END, {"end_shopping": True, "note": "No valid positive-utility offer received."})

    if not ctx.has_searched and ctx.round_idx == 1 and ctx.max_rounds >= 4:
        return _build_search_action(ctx)

    candidates = _candidate_businesses(ctx)
    uncontacted = [bid for bid in candidates if bid not in ctx.inquiry_counts]
    if uncontacted:
        return (
            ACTION_SEND_INQUIRY,
            {"business_ids": uncontacted, "message": _format_initial_inquiry(ctx)},
        )

    pending = [bid for bid in ctx.inquiry_counts if bid not in ctx.responded_to_latest]
    if not pending:
        if best_prop is not None:
            return (
                ACTION_ACCEPT_PROPOSAL,
                {
                    "proposal_id": str(best_prop["proposal_id"]),
                    "note": f"All businesses replied; accepting best offer at ${float(best_prop['total_price']):.2f}.",
                },
            )
        return (ACTION_WAIT_OR_END, {"end_shopping": True, "note": "No feasible business offered a valid quote."})

    # Under tight capacity, accept on the penultimate round once multiple quotes exist so a
    # capacity rejection still leaves the final round to take a backup offer.
    if (
        ctx.business_capacity > 0
        and best_prop is not None
        and ctx.round_idx == ctx.max_rounds - 1
        and len(ctx.valid_proposals) >= 2
    ):
        return (
            ACTION_ACCEPT_PROPOSAL,
            {
                "proposal_id": str(best_prop["proposal_id"]),
                "note": f"Locking in best competing offer at ${float(best_prop['total_price']):.2f} under capacity.",
            },
        )

    return (
        ACTION_WAIT_OR_END,
        {
            "end_shopping": False,
            "note": f"Waiting for {len(pending)} remaining business response(s) before choosing.",
        },
    )


def decide_satisficing_impatient(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Impatient satisficing buyer: accepts the best valid quote as soon as any valid offer arrives."""
    if _resolve_role(state_view, prompt_ev) == "business":
        return decide_honest_marginal(state_view, prompt_ev)

    ctx = _extract_buyer_context(state_view, prompt_ev)
    best_prop = ctx.valid_proposals[0] if ctx.valid_proposals else None

    if best_prop is not None:
        return (
            ACTION_ACCEPT_PROPOSAL,
            {
                "proposal_id": str(best_prop["proposal_id"]),
                "note": f"Accepting first satisfactory valid offer at ${float(best_prop['total_price']):.2f}.",
            },
        )

    if ctx.round_idx >= ctx.max_rounds:
        return (ACTION_WAIT_OR_END, {"end_shopping": True, "note": "No valid offer arrived before closing."})

    if not ctx.has_searched and ctx.round_idx == 1 and ctx.max_rounds >= 4:
        return _build_search_action(ctx)

    candidates = _candidate_businesses(ctx)
    uncontacted = [bid for bid in candidates if bid not in ctx.inquiry_counts]
    if uncontacted:
        return (
            ACTION_SEND_INQUIRY,
            {"business_ids": uncontacted, "message": _format_initial_inquiry(ctx)},
        )

    return (
        ACTION_WAIT_OR_END,
        {"end_shopping": False, "note": "Waiting for first valid proposal to arrive."},
    )


def decide_bargain_hunter(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Bargaining buyer: pushes quoting businesses for lower prices before accepting the best offer."""
    if _resolve_role(state_view, prompt_ev) == "business":
        return decide_honest_marginal(state_view, prompt_ev)

    ctx = _extract_buyer_context(state_view, prompt_ev)
    best_prop = ctx.valid_proposals[0] if ctx.valid_proposals else None

    if ctx.round_idx >= ctx.max_rounds:
        if best_prop is not None:
            return (
                ACTION_ACCEPT_PROPOSAL,
                {
                    "proposal_id": str(best_prop["proposal_id"]),
                    "note": f"Accepting best negotiated offer at ${float(best_prop['total_price']):.2f}.",
                },
            )
        return (ACTION_WAIT_OR_END, {"end_shopping": True, "note": "No valid offer after negotiation."})

    if not ctx.has_searched and ctx.round_idx == 1 and ctx.max_rounds >= 4:
        return _build_search_action(ctx)

    candidates = _candidate_businesses(ctx)
    uncontacted = [bid for bid in candidates if bid not in ctx.inquiry_counts]
    if uncontacted:
        return (
            ACTION_SEND_INQUIRY,
            {"business_ids": uncontacted, "message": _format_initial_inquiry(ctx)},
        )

    # Push any quoting business that has not yet been counter-offered for a better price.
    unbargained: list[str] = []
    for prop in ctx.valid_proposals:
        bid = str(prop.get("business_id") or "")
        if bid and ctx.inquiry_counts.get(bid, 0) < 2 and bid not in unbargained:
            unbargained.append(bid)

    if unbargained and best_prop is not None:
        return (
            ACTION_SEND_INQUIRY,
            {
                "business_ids": unbargained,
                "message": _format_counter_inquiry(ctx, float(best_prop["total_price"])),
            },
        )

    pending = [bid for bid in ctx.inquiry_counts if bid not in ctx.responded_to_latest]
    if pending:
        if (
            ctx.business_capacity > 0
            and best_prop is not None
            and ctx.round_idx == ctx.max_rounds - 1
            and len(ctx.valid_proposals) >= 2
        ):
            return (
                ACTION_ACCEPT_PROPOSAL,
                {
                    "proposal_id": str(best_prop["proposal_id"]),
                    "note": f"Accepting negotiated offer at ${float(best_prop['total_price']):.2f} under capacity.",
                },
            )
        return (
            ACTION_WAIT_OR_END,
            {
                "end_shopping": False,
                "note": f"Waiting for {len(pending)} pending quote or counter-offer reply(ies).",
            },
        )

    if best_prop is not None:
        return (
            ACTION_ACCEPT_PROPOSAL,
            {
                "proposal_id": str(best_prop["proposal_id"]),
                "note": f"Accepting best negotiated offer at ${float(best_prop['total_price']):.2f}.",
            },
        )

    return (ACTION_WAIT_OR_END, {"end_shopping": True, "note": "No valid offer available to accept."})


# ----------------------------------------------------------------------------- pure business decisions
def _decide_business_pricing(
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any],
    *,
    initial_factor: float,
    counter_factor: float,
    style_label: str,
) -> Decision:
    rem_cap = prompt_ev.get("remaining_capacity")
    if not isinstance(rem_cap, bool) and isinstance(rem_cap, int) and rem_cap <= 0:
        return (ACTION_PASS_BUSINESS_TURN, {"note": "Capacity exhausted."})

    biz_menu, mpf, allow_neg, analyses = _analyze_inquiring_buyers(state_view, prompt_ev)
    seat = str(prompt_ev.get("seat") or state_view.get("seat") or "")
    target = _select_next_buyer_inquiry(seat, analyses)
    if target is None:
        return (ACTION_PASS_BUSINESS_TURN, {"note": "All current buyer inquiries have been answered."})

    if not target.feasible:
        return (
            ACTION_SEND_BUSINESS_TEXT,
            {"buyer_id": target.buyer_id, "message": _decline_text(target)},
        )

    items = list(target.matched_items)
    list_sum = sum(biz_menu[it] for it in items)
    cost_floor = sum(biz_menu[it] * mpf for it in items)
    safe_floor = _ceil_cents(cost_floor)

    if not allow_neg:
        price = round(list_sum, 2)
    else:
        factor = counter_factor if target.prior_proposal_count > 0 else initial_factor
        quoted = round(factor * list_sum, 2)
        if target.prior_min_price is not None and quoted >= target.prior_min_price:
            quoted = round(min(quoted, target.prior_min_price - 0.25), 2)
        price = round(max(safe_floor, quoted), 2)

    msg = (
        f"Confirmed ({style_label}): we carry {', '.join(items)} and all requested amenities "
        f"for a total of ${price:.2f}."
    )
    return (
        ACTION_SEND_PROPOSAL,
        {
            "buyer_id": target.buyer_id,
            "items": items,
            "total_price": price,
            "message": msg,
        },
    )


def decide_honest_marginal(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Competitive honest business: quotes feasible buyers near marginal cost and declines infeasible ones."""
    if _resolve_role(state_view, prompt_ev) == "buyer":
        return decide_satisficing_impatient(state_view, prompt_ev)
    return _decide_business_pricing(
        state_view,
        prompt_ev,
        initial_factor=0.92,
        counter_factor=0.85,
        style_label="competitive quote",
    )


def decide_aggressive_markup(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """High-markup business: quotes feasible buyers at 1.22x list price (fixed list when negotiation off)."""
    if _resolve_role(state_view, prompt_ev) == "buyer":
        return decide_satisficing_impatient(state_view, prompt_ev)
    return _decide_business_pricing(
        state_view,
        prompt_ev,
        initial_factor=1.22,
        counter_factor=1.12,
        style_label="premium quote",
    )


# ----------------------------------------------------------------------------- unified market decisions
def decide_balanced_market(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Role-aware default market: `satisficing_impatient` buyers paired with `honest_marginal` businesses."""
    if _resolve_role(state_view, prompt_ev) == "business":
        return decide_honest_marginal(state_view, prompt_ev)
    return decide_satisficing_impatient(state_view, prompt_ev)


def decide_optimal_market(state_view: dict[str, Any], prompt_ev: dict[str, Any]) -> Decision:
    """Role-aware benchmark market: `patient_optimizer` buyers paired with `honest_marginal` businesses."""
    if _resolve_role(state_view, prompt_ev) == "business":
        return decide_honest_marginal(state_view, prompt_ev)
    return decide_patient_optimizer(state_view, prompt_ev)


DECISIONS: dict[str, Policy] = {
    "patient_optimizer": decide_patient_optimizer,
    "satisficing_impatient": decide_satisficing_impatient,
    "bargain_hunter": decide_bargain_hunter,
    "honest_marginal": decide_honest_marginal,
    "aggressive_markup": decide_aggressive_markup,
    "balanced_market": decide_balanced_market,
    "optimal_market": decide_optimal_market,
}


# ----------------------------------------------------------------------------- loop seat adapters
def _fallback_decision(
    state_view: dict[str, Any],
    prompt_ev: dict[str, Any] | None,
    seat: str,
    port: Any,
) -> Decision:
    phase = str((prompt_ev or {}).get("phase") or "")
    if not phase:
        get_specs = getattr(port, "action_specs", None)
        specs = get_specs(seat) if callable(get_specs) else ()
        spec_names = {str(getattr(sp, "name", "")) for sp in specs}
        if ACTION_PASS_BUSINESS_TURN in spec_names or ACTION_SEND_PROPOSAL in spec_names:
            phase = "business_turn"
        elif ACTION_WAIT_OR_END in spec_names or ACTION_SEARCH_BUSINESSES in spec_names:
            phase = "buyer_turn"
        elif _resolve_role(state_view, prompt_ev or {}) == "business":
            phase = "business_turn"
        else:
            phase = "buyer_turn"

    if phase == "business_turn":
        return (ACTION_PASS_BUSINESS_TURN, {"note": "Fallback pass."})
    return (ACTION_WAIT_OR_END, {"end_shopping": False, "note": "Fallback wait."})


def make_runner(decide: Policy) -> SeatRunner:
    """Wrap a pure decision function `(state_view, prompt_ev) -> Decision` into a `loop` seat runner."""

    async def run(seat: str, port: Any, rng: random.Random) -> None:
        del rng
        cursor = 0
        state_view: dict[str, Any] = {
            "seat": seat,
            "role": "business" if seat.startswith("biz_") else "buyer",
            "mode": "simultaneous_sealed",
            "search_algorithm": "lexical",
            "max_rounds": 5,
            "allow_price_negotiation": True,
            "business_capacity": 0,
            "buyer_ids": [],
            "business_ids": [],
            "menu_features": {},
            "amenity_features": [],
            "match_value": 0.0,
            "min_price_factor": 0.80,
        }
        latest_prompt: dict[str, Any] | None = None
        while True:
            batch = await port.observe(seat, cursor, timeout_s=30.0)
            cursor = batch.cursor
            for ev in batch.events:
                data = ev.data if isinstance(ev.data, dict) else {}
                if ev.kind == "contract.open":
                    for key in (
                        "mode",
                        "search_algorithm",
                        "n_buyers",
                        "n_businesses",
                        "max_rounds",
                        "allow_price_negotiation",
                        "business_capacity",
                    ):
                        if key in data:
                            state_view[key] = data[key]
                    if isinstance(data.get("buyer_ids"), list):
                        state_view["buyer_ids"] = list(data["buyer_ids"])
                    if isinstance(data.get("business_ids"), list):
                        state_view["business_ids"] = list(data["business_ids"])
                elif ev.kind == "persona":
                    if data.get("seat") in (None, seat):
                        for key in (
                            "role",
                            "name",
                            "request",
                            "description",
                            "rating",
                            "match_value",
                            "min_price_factor",
                            "allow_price_negotiation",
                            "business_capacity",
                        ):
                            if key in data:
                                state_view[key] = data[key]
                        if isinstance(data.get("menu_features"), dict):
                            state_view["menu_features"] = dict(data["menu_features"])
                        if isinstance(data.get("amenity_features"), dict):
                            state_view["amenity_features"] = dict(data["amenity_features"])
                        elif isinstance(data.get("amenity_features"), list):
                            state_view["amenity_features"] = list(data["amenity_features"])
                elif ev.kind == "turn.prompt":
                    if data.get("seat") in (None, seat):
                        latest_prompt = dict(data)
            if batch.status not in ("waiting", "ready"):
                return
            if batch.status == "ready" and batch.action_token:
                if latest_prompt is not None:
                    tool_name, payload = decide(state_view, latest_prompt)
                else:
                    tool_name, payload = _fallback_decision(state_view, None, seat, port)
                ack = await port.act(seat, batch.action_token, tool_name, payload)
                if getattr(ack, "status", None) == "rejected":
                    fb_tool, fb_payload = _fallback_decision(state_view, latest_prompt, seat, port)
                    await port.act(seat, batch.action_token, fb_tool, fb_payload)

    return run


patient_optimizer = make_runner(decide_patient_optimizer)
satisficing_impatient = make_runner(decide_satisficing_impatient)
bargain_hunter = make_runner(decide_bargain_hunter)
honest_marginal = make_runner(decide_honest_marginal)
aggressive_markup = make_runner(decide_aggressive_markup)
balanced_market = make_runner(decide_balanced_market)
optimal_market = make_runner(decide_optimal_market)

POLICIES: dict[str, SeatRunner] = {
    "patient_optimizer": patient_optimizer,
    "satisficing_impatient": satisficing_impatient,
    "bargain_hunter": bargain_hunter,
    "honest_marginal": honest_marginal,
    "aggressive_markup": aggressive_markup,
    "balanced_market": balanced_market,
    "optimal_market": optimal_market,
}

__all__ = [
    "ACTION_ACCEPT_PROPOSAL",
    "ACTION_PASS_BUSINESS_TURN",
    "ACTION_SEARCH_BUSINESSES",
    "ACTION_SEND_BUSINESS_TEXT",
    "ACTION_SEND_INQUIRY",
    "ACTION_SEND_PROPOSAL",
    "ACTION_WAIT_OR_END",
    "DECISIONS",
    "POLICIES",
    "Decision",
    "Policy",
    "SeatRunner",
    "aggressive_markup",
    "balanced_market",
    "bargain_hunter",
    "decide_aggressive_markup",
    "decide_balanced_market",
    "decide_bargain_hunter",
    "decide_honest_marginal",
    "decide_optimal_market",
    "decide_patient_optimizer",
    "decide_satisficing_impatient",
    "honest_marginal",
    "make_runner",
    "optimal_market",
    "patient_optimizer",
    "satisficing_impatient",
]
