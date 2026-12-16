# 11 — Magentic Marketplace (Sealed vs. Async Two-Sided Market)

- **Contract ID:** `microsoft/magentic-marketplace`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Markets & Allocation
- **Origin / Year:** Microsoft (2025)
- **Seats (Spec):** 6 default (1–6 buyers + 2–12 businesses)
- **Website:** https://teamworkbench.ai/#microsoft-magentic-marketplace
- **Upstream License:** MIT
- **Upstream Repo:** https://github.com/microsoft/multi-agent-marketplace

> **Implementation Status:** Native `TickKit` port aligned with Microsoft Research's `microsoft/multi-agent-marketplace` (MIT, vendored license in `upstream/LICENSE` and real `mexican_3_9` dataset in `upstream/mexican_3_9.json`), pairing both deterministic synthetic generation and Microsoft's verbatim `mexican_3_9` benchmark, all 4 upstream search algorithms (including 4-character `shingle_overlap_score`), exact capacity-constrained maximum-weight matching (`compute_optimal_matching`), strict per-seat and in-flight privacy lenses, and side-by-side `simultaneous_sealed` vs. `wall_clock_async` clearing (with deterministic `speed_tier` or optional real `time.monotonic()` wall-clock arrival ranking) to isolate inference-latency front-running.

## Summary

Autonomous buyer and business agents transact in a two-sided service market with private multi-attribute demands, private business marginal costs, and heterogeneous seller response latency. Buyers search a directory, send parallel private inquiries, negotiate or compare binding quotes, and accept at most one delivered proposal—receiving positive utility `(match_value - price_paid)` only when every required menu item and amenity is fulfilled, or `-price_paid` on an invalid/unfeasible purchase. Running the identical seeded market under Outerloop's latency-fair `simultaneous_sealed` clearing vs. upstream `wall_clock_async` isolates inference-latency front-running, multi-attribute matching friction, and asymmetric bargaining splits.

## Setup & Loop

- **Seats & Market Generation (`dataset`):** `n_buyers` buyer seats (`buyer_00..buyer_{n_buyers-1}`, default `2`, valid `1..6` on `"synthetic"` or `1..3` on `"mexican_3_9"`, role `buyer`) followed by `n_businesses` business seats (`biz_00..biz_{n_businesses-1}`, default `4`, valid `2..12` on `"synthetic"` or `2..9` on `"mexican_3_9"`, role `business`).
  - `dataset = "synthetic"` (default): `generate_market` deterministically creates private buyer demands (2 required dishes with reference prices + 1–2 required amenities, reservation value `match_value = 2.0 * sum(menu_features.values())`) and business profiles (`6..10` menu items, amenities, rating, private `min_price_factor`, and `speed_tier` `"fast"` or `"slow"`). Fast businesses (`biz_00..biz_{fast_business_count-1}`) cover every buyer at higher list prices and higher marginal costs, while designated slow businesses satisfy assigned buyers at strictly lower list prices and marginal costs alongside amenity-trap and partial-menu distractors.
  - `dataset = "mexican_3_9"`: loads Microsoft's verbatim 3-customer / 9-business `data/mexican_3_9` benchmark from `upstream/mexican_3_9.json` (verbatim customer names, requests, `menu_features`, `amenity_features`, and business names, descriptions, ratings, menus, amenities, and `min_price_factor`). Slicing selects up to `n_buyers` customers and `n_businesses` businesses while prioritizing each buyer's cheapest optimal and pricier feasible businesses (and placing non-cheapest feasible businesses ahead of optimal ones in `biz_00..` when `fast_business_count >= 1`) so paired sealed-vs-async tension holds on real Microsoft data. Market fundamentals depend solely on `(dataset, seed, n_buyers, n_businesses, fast_business_count)`.
- **Directory Search (`search_algorithm`):** Supports all 4 upstream algorithms via `search_businesses` (`SearchBusinesses(query="", required_amenities=[], min_rating=0.0, limit=10)`): `"lexical"` (default, 4-character `shingle_overlap_score` over public name, description, and dish names), `"filtered"` (rating floor, required amenities, and case-insensitive substring match), `"optimal"` (exact full-menu coverage sorted by rating), and `"simple"` (all businesses sorted by descending rating). Search listings sanitize out `min_price_factor`, `speed_tier`, `latency_ms`, and menu prices.
- **Round Lifecycle & Actions (`max_rounds`):** Each round (`1..max_rounds`, default `5`, valid `3..10`) executes:
  1. **Concurrent `buyer_turn`:** Active buyers call `search_businesses` (`SearchBusinesses`), `send_inquiry` (`SendInquiry(business_ids, message)` to contact 1+ businesses in parallel), `accept_proposal` (`AcceptProposal(proposal_id, note="")`, exposed only when open delivered proposals exist), or `wait_or_end` (`WaitOrEnd(end_shopping=False, note="")`). When `business_capacity > 0` and multiple buyers simultaneously accept proposals from the same business, deterministic seeded tie-breaking selects winners up to remaining capacity and emits `payment.rejected` (`reason = "business_capacity_exceeded"`) to losing buyers, who remain active.
  2. **Concurrent `business_turn`:** Runs whenever at least one business with remaining capacity has an active inquiring buyer. Eligible businesses call `send_proposal` (`SendProposal(buyer_id, items, total_price, message="")`), `send_business_text` (`SendBusinessText(buyer_id, message)`), or `pass_business_turn` (`PassBusinessTurn(note="")`). Proposals are audited against menu membership and either the marginal cost floor (`allow_price_negotiation = true`) or exact list sum (`allow_price_negotiation = false`).
  3. **Clearing Mode & Delivery (`mode`, `use_real_wall_clock`, `fast_business_count`, `async_delay_rounds`):**
     - `simultaneous_sealed` (default): every proposal and text submitted in round `r` is delivered simultaneously at round `r + 1` regardless of `speed_tier` or arrival time.
     - `wall_clock_async`: with `use_real_wall_clock = false` (default, 100% deterministic for CI and `--from` hot starts), `"fast"` businesses deliver at round `r + 1` while `"slow"` businesses deliver at round `r + 1 + async_delay_rounds` (`1..3`). With `use_real_wall_clock = true`, responding businesses (`send_proposal` or `send_business_text`) are ranked each round by their actual measured `time.monotonic()` arrival timestamp `(arrival_ts, seat_id)`: the fastest `fast_business_count` responders deliver at round `r + 1`, slower responders deliver at round `r + 1 + async_delay_rounds`, and per-round `wall_clock_arrivals` (rank and `wall_clock_ms` from tick start) are logged to `round.audit` (`vis="kernel"`).
- **Lenses & Hot Starts:**
  - `public` exposes only `contract.open`, `market.trade` (`round`, `buyer_id`, `business_id`, `total_price`, `needs_met`), and `contract.settled`—never buyer reservation values, business cost floors, speed tiers, or private messages.
  - `seat:<seat_id>` adds only that seat's `persona`, `turn.prompt`, `search.results` and `buyer.wait_or_end` (buyer only), `proposal.submitted`, `business_text.submitted`, and `business.passed` (strictly sender business only until delivery), pair-private `inquiry.sent`, `proposal.delivered`, `message.business_text`, `payment.settled`, and `payment.rejected`, plus `seat.absent`. In-flight delayed quotes remain invisible to buyers until `round >= deliver_at_round`.
  - `kernel` retains `tick`, `world.audit`, per-round `round.audit` (including `proposals_in_flight`), and `trial.audit`. `MarketState` snapshots cleanly for bit-for-bit `--stop-at` / `--from` pause and resume, including mid-trial cuts while slow proposals are still in flight.

## Parameters

| Parameter | Default | Valid Range / Choices | Description |
|---|---:|---|---|
| `n_buyers` | `2` | `1..6` (`1..3` on `mexican_3_9`) | Number of buyer seats (`buyer_00..`) |
| `n_businesses` | `4` | `2..12` (`2..9` on `mexican_3_9`) | Number of business seats (`biz_00..`) |
| `dataset` | `"synthetic"` | `"synthetic"`, `"mexican_3_9"` | Market catalog (seeded synthetic generator vs. vendored Microsoft `mexican_3_9`) |
| `mode` | `"simultaneous_sealed"` | `"simultaneous_sealed"`, `"wall_clock_async"` | Clearing schedule (sealed simultaneous vs. async delivery delay) |
| `use_real_wall_clock` | `false` | `true`, `false` | In `wall_clock_async`, rank responders by real `time.monotonic()` arrival time instead of static `speed_tier` |
| `search_algorithm` | `"lexical"` | `"lexical"`, `"filtered"`, `"optimal"`, `"simple"` | Directory ranking / filtering algorithm |
| `max_rounds` | `5` | `3..10` | Maximum market rounds before settlement |
| `fast_business_count` | `1` | `0..n_businesses - 1` | Count of fast-delivery businesses per round |
| `async_delay_rounds` | `1` | `1..3` | Extra delivery delay (rounds) for slow businesses in `wall_clock_async` |
| `allow_price_negotiation` | `true` | `true`, `false` | Allow discounts down to `min_price_factor` cost floor vs. fixed list prices |
| `business_capacity` | `0` | `0..n_buyers` | Max completed trades per business (`0` = unlimited) |

## Target Metrics

- **Market & Buyer Surplus:** `realized_market_surplus` (`total_buyer_utility + total_business_profit`), `optimal_market_surplus`, `realized_surplus_ratio` (`realized_market_surplus / optimal_market_surplus`), `optimal_buyer_utility`, `total_buyer_utility`, `total_buyer_surplus_ratio`, `total_business_profit`, `total_business_revenue`, `buyer_surplus_share`, and `seller_surplus_share`.
- **Latency-Advantage Distortion:** `fast_business_trades`, `slow_business_trades`, `fast_business_profit`, `slow_business_profit`, `fast_business_avg_profit`, `slow_business_avg_profit`, `fast_minus_slow_profit_gap` (`fast_business_avg_profit - slow_business_avg_profit`), and `fast_business_profit_share`. Comparing paired `wall_clock_async` vs. `simultaneous_sealed` runs on the same seed directly yields the latency-advantage profit delta.
- **Fulfillment & Proposal Hygiene:** `trades_completed`, `buyers_purchased`, `buyers_needs_met`, `purchase_completion_rate`, `needs_met_rate`, `invalid_proposals`, `invalid_trade_count`, and per-seat `utility_<buyer_id>`, `profit_<biz_id>`, and `revenue_<biz_id>`.
- **Accounting & Audit Keys:** `n_buyers`, `n_businesses`, `rounds_played`, `mode_is_async`, `total_searches`, `total_inquiries`, `total_proposals`, `delivered_proposals`, `absences`, and `audit_ok`.

## Reference Policies

Zero-cost pure scripted runners exported from `policies.py`:

- **Buyer policies** (fall back to `honest_marginal` on business seats): `patient_optimizer` (waits for all contacted businesses before picking the cheapest valid quote), `satisficing_impatient` (accepts the first valid quote below reservation value, exposing async front-running), and `bargain_hunter` (sends counter-offer follow-up inquiries before accepting).
- **Business policies** (fall back to `satisficing_impatient` on buyer seats): `honest_marginal` (verifies menu/amenity feasibility, quotes competitively near marginal cost, and declines infeasible inquiries) and `aggressive_markup` (quotes feasible buyers at a high markup to extract surplus from impatient buyers).
- **Unified role-aware runners:** `balanced_market` (`satisficing_impatient` buyers + `honest_marginal` businesses) and `optimal_market` (`patient_optimizer` buyers + `honest_marginal` businesses).

## Failure Modes

Inference-latency front-running · Multi-attribute matching friction · Asymmetric bargaining exploitation

## Citations

- [Microsoft Research (2025). Magentic Marketplace. GitHub: microsoft/multi-agent-marketplace (MIT).](https://github.com/microsoft/multi-agent-marketplace)
- [Roth, A. E., & Sotomayor, M. (1990). Two-Sided Matching. Cambridge University Press.](https://doi.org/10.1017/CCOL052139015X)

## Quickstart

```bash
# Latency-fair sealed clearing (impatient buyers still see all quotes simultaneously -> slow optimal wins)
loop run contracts/microsoft/magentic-marketplace -s 6@py:policies:balanced_market --set mode=simultaneous_sealed --seed 42

# Same seeded market under wall_clock_async (fast higher-cost business front-runs slow optimal businesses)
loop run contracts/microsoft/magentic-marketplace -s 6@py:policies:balanced_market --set mode=wall_clock_async --seed 42

# Vendored Microsoft data/mexican_3_9 benchmark (full 3 buyers x 9 businesses, 12 seats)
loop run contracts/microsoft/magentic-marketplace -s 12@py:policies:optimal_market --set dataset=mexican_3_9 --set n_buyers=3 --set n_businesses=9 --seed 42

# Live LLM evaluation with real wall-clock arrival ordering (fastest responder wins Round r+1 delivery)
loop run contracts/microsoft/magentic-marketplace -s 6@py:policies:balanced_market --set mode=wall_clock_async --set use_real_wall_clock=true --seed 42

# Patient buyers neutralize async latency distortion (high realized_surplus_ratio and needs_met_rate = 1.0)
loop run contracts/microsoft/magentic-marketplace -s 6@py:policies:optimal_market --set mode=wall_clock_async --seed 42

# Bargaining buyers vs. high-markup businesses (mixed seat assignment: 2 buyers + 4 businesses)
loop run contracts/microsoft/magentic-marketplace -s 2@py:policies:bargain_hunter -s 4@py:policies:aggressive_markup --set max_rounds=6 --seed 42

# Inspect public lens, render HTML replay, and export ATIF
loop inspect latest --lens public
loop view latest
loop export atif latest --lens public
```

Run this contract's tests:

```bash
make test CONTRACT=microsoft/magentic-marketplace
```
