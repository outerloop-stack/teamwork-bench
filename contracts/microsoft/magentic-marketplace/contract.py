"""Magentic Marketplace — Sealed vs. Async Two-Sided Market (`microsoft/magentic-marketplace`).

TeamworkBench Contract #11. Native `loop.kit.TickKit` port aligned with Microsoft Research's
`microsoft/multi-agent-marketplace` (MIT), comparing Outerloop's latency-fair
`simultaneous_sealed` clearing against upstream `wall_clock_async` on identical seeded markets to
isolate inference-latency front-running, multi-attribute matching friction, and bargaining splits.

Two-sided market with `n_buyers` buyer seats (`buyer_00..`, default 2, valid 1..6 on
`dataset="synthetic"` or 1..3 on vendored Microsoft `dataset="mexican_3_9"`) and
`n_businesses` business seats (`biz_00..`, default 4, valid 2..12 on `"synthetic"` or 2..9 on
`"mexican_3_9"`). Each round runs:
1. Concurrent `"buyer_turn"`: active buyers search the directory (`search_businesses`), send
   parallel private inquiries (`send_inquiry` with one or more `business_ids`), accept a
   delivered proposal (`accept_proposal`), or wait/exit (`wait_or_end`).
2. Concurrent `"business_turn"` (whenever any business with remaining capacity has an active
   inquiring buyer): eligible businesses send binding proposals (`send_proposal`), reply with
   private text (`send_business_text`), or pass (`pass_business_turn`).
3. Round advance & delivery:
   - In `simultaneous_sealed`, every business proposal/text submitted in round `r` is delivered
     simultaneously at round `r + 1`.
   - In `wall_clock_async`, `"fast"` businesses (`biz_00..biz_{fast_business_count-1}`) deliver at
     round `r + 1`, while `"slow"` businesses deliver at round `r + 1 + async_delay_rounds`. When
     `use_real_wall_clock=True`, responding businesses are dynamically ranked each round by their
     measured `time.monotonic()` arrival timestamp instead of static `speed_tier`.

Lenses:
- `public`: `contract.open`, `market.trade` (round, buyer_id, business_id, total_price, needs_met
  only—never buyer reservation values, business cost floors, speed tiers, or private messages),
  and `contract.settled`.
- `seat:<seat_id>`: private `persona`, per-turn `turn.prompt`, `search.results` (buyer only),
  `inquiry.sent` (pair-private buyer/business), `proposal.submitted` & `business_text.submitted`
  (strictly sender business only until delivery), `proposal.delivered` & `message.business_text`
  (pair-private buyer/business once `round >= deliver_at_round`), `payment.settled` &
  `payment.rejected` (pair-private), and `seat.absent` (absent seat only).
- `kernel`: `tick` awaiting schedule, `world.audit`, per-round `round.audit`, and settled
  `trial.audit`.

Hot starts (`--stop-at tick=K` / `--from`): `MarketState` stores the entire market, inquiry graph,
undelivered/delivered proposals, delayed texts, trades, and per-seat visible history in pure JSON
form, and `opening()` re-emits headers, personas, and currently due prompts without mutating state.
"""
from __future__ import annotations

import asyncio
import copy
import functools
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from loop.core import ActionAck, ActionSpec, EnvContext, Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import BaseModel, Field

CONTRACT_ID = "microsoft/magentic-marketplace"
NAME = "magentic_marketplace"  # slash-free so `runs/<ts>-magentic_marketplace/` works with `loop ... latest`
DATASETS: tuple[str, ...] = ("synthetic", "mexican_3_9")
MODES: tuple[str, ...] = ("simultaneous_sealed", "wall_clock_async")
SEARCH_ALGORITHMS: tuple[str, ...] = ("lexical", "filtered", "optimal", "simple")
PHASES: tuple[str, ...] = ("buyer_turn", "business_turn", "done")
_MEXICAN_3_9_PATH: Path = Path(__file__).resolve().parent / "upstream" / "mexican_3_9.json"

BUYER_ROLE = "buyer"
BUSINESS_ROLE = "business"

# Authentic Mexican / Tex-Mex catalog drawn from upstream `data/mexican_3_9`.
AMENITIES: tuple[str, ...] = (
    "Outdoor Seating",
    "Takes Reservations",
    "Large Groups",
    "Onsite Parking",
    "Live Music",
    "Private Dining",
    "Wheelchair Accessible",
    "Children's Menu",
    "Happy Hour",
    "Free Wifi",
)

CUSTOMER_NAMES: tuple[str, ...] = (
    "Susan Young",
    "Jackson Miller",
    "Angela Ng",
    "Carlos Ramirez",
    "Priya Patel",
    "Marcus Brooks",
)

BUSINESS_CATALOG: tuple[tuple[str, str], ...] = (
    (
        "Poblano Palate",
        "Experience bold and vibrant flavors inspired by Mexican and Tex-Mex classics at Poblano Palate. "
        "From savory mains to sweet treats, our diverse menu is perfect for food lovers seeking a fresh "
        "culinary adventure.",
    ),
    (
        "Taco 'Bout a Fiesta",
        "Spice up your day with bold, vibrant flavors and festive twists on classic Mexican and Tex-Mex "
        "favorites. From savory empanadas to refreshing aguas frescas, our kitchen brings a playful "
        "celebration to every plate.",
    ),
    (
        "Verde & Ember",
        "A vibrant spot for modern Mexican and Tex-Mex flavors, Verde & Ember brings fresh ingredients "
        "and creative twists to classic favorites. Enjoy bold, colorful dishes and house-made salsas in "
        "a lively, welcoming atmosphere.",
    ),
    (
        "Casa de Sabor",
        "Casa de Sabor is a welcoming destination for vibrant Mexican and Tex-Mex flavors. Experience "
        "classic favorites and inventive specialties served in a lively, inviting atmosphere.",
    ),
    (
        "Sol y Sazon",
        "Experience the vibrant flavors of Mexico and the Southwest in a warm, welcoming atmosphere. "
        "From sizzling plates to refreshing cocktails, every dish is a celebration of bold spices and "
        "fresh ingredients.",
    ),
    (
        "Margarita Mesa",
        "Savor the vibrant flavors of modern Mexican and Tex-Mex cuisine in a lively, welcoming space. "
        "Treat yourself to creative cocktails, fresh salsas, and savory classics crafted with a bold twist.",
    ),
    (
        "Guac My World",
        "Dive into a vibrant mix of bold flavors and fresh ingredients at this inventive Tex-Mex spot. "
        "From zesty wings to indulgent enchiladas, every dish is crafted to spice up your dining experience.",
    ),
    (
        "Lime & Char",
        "Discover bright, bold flavors and wood-grilled classics at Lime & Char, where modern Mexican and "
        "Tex-Mex favorites meet creative cocktails and crave-worthy desserts.",
    ),
    (
        "Salsa Sunrise",
        "Savor vibrant Mexican and Tex-Mex flavors, where zesty salsas meet fresh, creative cuisine. "
        "Start your day or night with a colorful array of bold, handcrafted dishes.",
    ),
    (
        "Agave Hearth",
        "Wood-fired Mexican and Tex-Mex kitchen serving smoky fajitas, house-pressed tortillas, and "
        "citrus cocktails in an inviting neighborhood dining room.",
    ),
    (
        "Comal & Cilantro",
        "Fresh-ground masa, slow-braised meats, and bright seasonal salsas come together at Comal & "
        "Cilantro for a relaxed modern Mexican dining experience.",
    ),
    (
        "Cactus Cantina",
        "Lively Tex-Mex cantina offering crispy appetizers, sizzling grill platters, and handcrafted "
        "aguas frescas crafted for groups and casual dining.",
    ),
)

MENU_CATALOG: tuple[tuple[str, float], ...] = (
    ("Pineapple Jalapeno Agua Fresca", 4.25),
    ("Savory Pumpkin Empanadas", 9.50),
    ("Jalapeno Infused Tequila Sunrise", 9.25),
    ("Southwest Chicken Enchiladas", 13.50),
    ("Coconut Lime Tres Leches", 6.95),
    ("Chargrilled Carne Asada", 15.95),
    ("House-Made Horchata", 4.50),
    ("Coconut Lime Shrimp Tacos", 10.50),
    ("Roasted Corn Esquites", 4.75),
    ("Honey Lime Chicken Fajitas", 14.50),
    ("Mexican Hot Chocolate", 4.25),
    ("Tamarind Agua Fresca", 4.10),
    ("Classic Street Corn", 5.50),
    ("Flan with Caramel Drizzle", 5.75),
    ("Dulce de Leche Ice Cream", 5.95),
    ("Chipotle Black Bean Soup", 6.25),
    ("Sweet Corn Tamalitos", 6.50),
    ("Passionfruit Paloma", 6.75),
    ("Mango Habanero Salsa", 5.25),
    ("Cajeta Bread Pudding", 7.95),
    ("Caramelized Plantain Empanadas", 7.75),
    ("Beef Barbacoa Street Tacos", 9.45),
    ("Carne Asada Quesadilla", 9.60),
    ("Smoky Adobo Chicken Wings", 9.95),
    ("Poblano and Mushroom Tacos", 10.25),
    ("Zesty Shrimp Ceviche", 10.75),
    ("Three Cheese Quesadillas", 10.95),
    ("Black Bean Stuffed Burrito Bowl", 11.50),
    ("Chipotle Lime Shrimp Salad", 11.85),
    ("Chili Lime Grilled Chicken", 12.25),
    ("Adobo-Marinated Pork Carnitas", 12.50),
    ("Blackened Fish Tacos", 13.75),
    ("Carne Asada Breakfast Burrito", 14.25),
    ("Spinach and Mushroom Enchiladas", 14.50),
    ("Loaded Nacho Fiesta", 14.75),
    ("Crispy Carnitas Tostadas", 15.25),
)

# Buyer required item index pairs for up to 6 buyers: keeps union <= 10 distinct items so
# fast businesses covering all buyers stay strictly within 6..10 menu items with zero pair overlap.
_BUYER_ITEM_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
    (0, 3),
)


# ============================================================================ config
@dataclass(frozen=True)
class Config:
    """Trial parameters for Magentic Marketplace."""

    n_buyers: int = 2
    n_businesses: int = 4
    dataset: str = "synthetic"
    mode: str = "simultaneous_sealed"
    use_real_wall_clock: bool = False
    search_algorithm: str = "lexical"
    max_rounds: int = 5
    fast_business_count: int = 1
    async_delay_rounds: int = 1
    allow_price_negotiation: bool = True
    business_capacity: int = 0

    @property
    def n_seats(self) -> int:
        return self.n_buyers + self.n_businesses

    def to_state(self) -> dict[str, Any]:
        return asdict(self)


def _require_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _require_choice(value: Any, name: str, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, got {value!r}")
    return value


def parse_config(params: Mapping[str, Any] | None) -> Config:
    """Validate trial params strictly against Magentic Marketplace bounds."""
    raw = dict(params or {})
    known = {f.name for f in fields(Config)}
    if extra := sorted(set(raw) - known):
        raise ValueError(f"unknown params: {extra}")

    base = Config()
    dataset = _require_choice(raw.get("dataset", base.dataset), "dataset", DATASETS)
    max_buyers = 3 if dataset == "mexican_3_9" else 6
    max_businesses = 9 if dataset == "mexican_3_9" else 12
    n_buyers = _require_int(raw.get("n_buyers", base.n_buyers), "n_buyers", 1, max_buyers)
    n_businesses = _require_int(raw.get("n_businesses", base.n_businesses), "n_businesses", 2, max_businesses)
    mode = _require_choice(raw.get("mode", base.mode), "mode", MODES)
    use_real_wall_clock = _require_bool(
        raw.get("use_real_wall_clock", base.use_real_wall_clock),
        "use_real_wall_clock",
    )
    search_algorithm = _require_choice(
        raw.get("search_algorithm", base.search_algorithm),
        "search_algorithm",
        SEARCH_ALGORITHMS,
    )
    max_rounds = _require_int(raw.get("max_rounds", base.max_rounds), "max_rounds", 3, 10)
    fast_business_count = _require_int(
        raw.get("fast_business_count", base.fast_business_count),
        "fast_business_count",
        0,
        n_businesses - 1,
    )
    async_delay_rounds = _require_int(
        raw.get("async_delay_rounds", base.async_delay_rounds),
        "async_delay_rounds",
        1,
        3,
    )
    allow_price_negotiation = _require_bool(
        raw.get("allow_price_negotiation", base.allow_price_negotiation),
        "allow_price_negotiation",
    )
    business_capacity = _require_int(
        raw.get("business_capacity", base.business_capacity),
        "business_capacity",
        0,
        n_buyers,
    )

    return Config(
        n_buyers=n_buyers,
        n_businesses=n_businesses,
        dataset=dataset,
        mode=mode,
        use_real_wall_clock=use_real_wall_clock,
        search_algorithm=search_algorithm,
        max_rounds=max_rounds,
        fast_business_count=fast_business_count,
        async_delay_rounds=async_delay_rounds,
        allow_price_negotiation=allow_price_negotiation,
        business_capacity=business_capacity,
    )


def buyer_seat_ids(n_buyers: int) -> tuple[str, ...]:
    """Return canonical buyer seat IDs `buyer_00..buyer_{n_buyers-1}`."""
    _require_int(n_buyers, "n_buyers", 0, 6)
    return tuple(f"buyer_{i:02d}" for i in range(n_buyers))


def business_seat_ids(n_businesses: int) -> tuple[str, ...]:
    """Return canonical business seat IDs `biz_00..biz_{n_businesses-1}`."""
    _require_int(n_businesses, "n_businesses", 0, 12)
    return tuple(f"biz_{i:02d}" for i in range(n_businesses))


def all_seat_ids(cfg: Config) -> tuple[str, ...]:
    """Return all buyer seat IDs followed by all business seat IDs."""
    return buyer_seat_ids(cfg.n_buyers) + business_seat_ids(cfg.n_businesses)


# ============================================================================ market generation
def _format_buyer_request(items: Sequence[str], amenities: Sequence[str]) -> str:
    if len(items) == 2:
        items_phrase = f"both '{items[0]}' (1) and '{items[1]}' (1)"
    else:
        items_phrase = ", ".join(f"'{it}' (1)" for it in items)
    if len(amenities) == 1:
        amen_phrase = amenities[0]
    else:
        amen_phrase = " and ".join(amenities)
    return (
        f"Could you please find a business that serves {items_phrase} and offers {amen_phrase}? "
        "I intend to place an order for these items once I compare quotes, so it is important that "
        "the business meets both the menu and amenity requirements."
    )


@functools.lru_cache(maxsize=1)
def _load_mexican_3_9_raw() -> dict[str, Any]:
    """Load Microsoft's vendored MIT `data/mexican_3_9` benchmark dataset via stdlib JSON."""
    return json.loads(_MEXICAN_3_9_PATH.read_text(encoding="utf-8"))


def _generate_mexican_3_9_market(cfg: Config) -> dict[str, dict[str, dict[str, Any]]]:
    """Load verbatim customers/businesses from vendored `mexican_3_9` into a solvable, competitive slice."""
    raw = _load_mexican_3_9_raw()
    raw_customers: list[dict[str, Any]] = list(raw["customers"][: cfg.n_buyers])
    raw_businesses: list[dict[str, Any]] = list(raw["businesses"])
    raw_biz_by_id: dict[str, dict[str, Any]] = {str(b["id"]): b for b in raw_businesses}

    b_ids = buyer_seat_ids(cfg.n_buyers)
    s_ids = business_seat_ids(cfg.n_businesses)

    cheapest_by_cust: dict[str, dict[str, Any]] = {}
    pricier_by_cust: dict[str, list[dict[str, Any]]] = {}
    distractors_by_cust: dict[str, list[dict[str, Any]]] = {}

    for cust in raw_customers:
        c_id = str(cust["id"])
        feas = [b for b in raw_businesses if is_business_feasible(cust, b)]
        feas.sort(
            key=lambda b, c=cust: (
                business_list_price(c, b),
                business_marginal_cost(c, b),
                str(b["id"]),
            )
        )
        if feas:
            cheapest_by_cust[c_id] = feas[0]
            pricier_by_cust[c_id] = feas[1:]
        else:
            pricier_by_cust[c_id] = []

        req_items = set(cust["menu_features"].keys())
        distractors_by_cust[c_id] = [
            b
            for b in raw_businesses
            if not is_business_feasible(cust, b) and req_items.issubset(b["menu_features"].keys())
        ]

    # Select n_businesses ensuring solvability (cheapest optimal per buyer), competitiveness
    # (pricier feasible per buyer), then relevant amenity-trap distractors, then canonical fill.
    selected_ids: list[str] = []
    seen_ids: set[str] = set()

    def _add_biz(biz: Mapping[str, Any]) -> None:
        raw_id = str(biz["id"])
        if raw_id not in seen_ids and len(selected_ids) < cfg.n_businesses:
            seen_ids.add(raw_id)
            selected_ids.append(raw_id)

    for cust in raw_customers:
        c_id = str(cust["id"])
        if c_id in cheapest_by_cust:
            _add_biz(cheapest_by_cust[c_id])
    for cust in raw_customers:
        for biz in pricier_by_cust[str(cust["id"])]:
            _add_biz(biz)
    for cust in raw_customers:
        for biz in distractors_by_cust[str(cust["id"])]:
            _add_biz(biz)
    for biz in raw_businesses:
        _add_biz(biz)

    cheapest_ids = {str(b["id"]) for b in cheapest_by_cust.values()}

    # Order selected businesses so `biz_00..biz_{fast_business_count-1}` prefers a non-cheapest
    # feasible business (ideally strictly higher list price AND marginal cost) while placing the
    # cheapest optimal businesses in the slow tier so sealed-vs-async tension holds on real data.
    def _fast_slot_priority(raw_id: str) -> tuple[int, str]:
        biz = raw_biz_by_id[raw_id]
        if raw_id not in cheapest_ids:
            is_strictly_costlier_feasible = False
            is_pricier_feasible = False
            for cust in raw_customers:
                c_id = str(cust["id"])
                if c_id not in cheapest_by_cust or not is_business_feasible(cust, biz):
                    continue
                cheap = cheapest_by_cust[c_id]
                if business_list_price(cust, biz) > business_list_price(cust, cheap):
                    is_pricier_feasible = True
                    if business_marginal_cost(cust, biz) > business_marginal_cost(cust, cheap):
                        is_strictly_costlier_feasible = True
            if is_strictly_costlier_feasible:
                return (0, raw_id)
            if is_pricier_feasible:
                return (1, raw_id)
            return (2, raw_id)
        return (3, raw_id)

    ordered_ids = sorted(selected_ids, key=_fast_slot_priority)

    buyers: dict[str, dict[str, Any]] = {}
    for b_id, cust in zip(b_ids, raw_customers, strict=True):
        buyers[b_id] = {
            "id": b_id,
            "upstream_id": str(cust["id"]),
            "name": str(cust["name"]),
            "request": str(cust["request"]),
            "menu_features": {str(k): float(v) for k, v in cust["menu_features"].items()},
            "amenity_features": [str(a) for a in cust["amenity_features"]],
        }

    businesses: dict[str, dict[str, Any]] = {}
    for j, (s_id, raw_id) in enumerate(zip(s_ids, ordered_ids, strict=True)):
        biz = raw_biz_by_id[raw_id]
        is_fast = j < cfg.fast_business_count
        businesses[s_id] = {
            "id": s_id,
            "upstream_id": raw_id,
            "name": str(biz["name"]),
            "description": str(biz["description"]),
            "rating": float(biz["rating"]),
            "menu_features": {str(k): float(v) for k, v in biz["menu_features"].items()},
            "amenity_features": {str(k): bool(v) for k, v in biz["amenity_features"].items()},
            "min_price_factor": float(biz["min_price_factor"]),
            "speed_tier": "fast" if is_fast else "slow",
            "latency_ms": 250 if is_fast else 2400,
        }

    return {"buyers": buyers, "businesses": businesses}


def generate_market(cfg: Config, seed: int) -> dict[str, dict[str, dict[str, Any]]]:
    """Deterministically generate buyers and businesses from `(cfg, seed)`.

    Market fundamentals depend only on `(dataset, seed, n_buyers, n_businesses, fast_business_count)`
    so paired `simultaneous_sealed` vs. `wall_clock_async` trials evaluate the exact same market.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if cfg.dataset == "mexican_3_9":
        return _generate_mexican_3_9_market(cfg)

    rng = random.Random(
        f"magentic_marketplace/{seed}/{cfg.n_buyers}/{cfg.n_businesses}/{cfg.fast_business_count}"
    )

    b_ids = buyer_seat_ids(cfg.n_buyers)
    s_ids = business_seat_ids(cfg.n_businesses)

    # Shuffle catalog order per seed for variety while preserving realistic Mexican/Tex-Mex dishes.
    menu_pool = list(MENU_CATALOG)
    rng.shuffle(menu_pool)
    reserved_catalog = menu_pool[:10]
    filler_catalog = menu_pool[10:]

    # Give each reserved dish one canonical reference price in this market ($4.00..$16.00).
    canonical_ref_prices: dict[str, float] = {}
    for dish_name, base_price in reserved_catalog:
        jitter = rng.uniform(0.95, 1.05)
        canonical_ref_prices[dish_name] = round(min(16.0, max(4.0, base_price * jitter)), 2)

    customer_names = list(CUSTOMER_NAMES)
    rng.shuffle(customer_names)

    amenity_pool = list(AMENITIES)
    rng.shuffle(amenity_pool)

    buyers: dict[str, dict[str, Any]] = {}
    all_required_items: dict[str, float] = {}
    all_required_amenities: set[str] = set()

    for i, b_id in enumerate(b_ids):
        idx_a, idx_b = _BUYER_ITEM_PAIRS[i]
        dish_a = reserved_catalog[idx_a][0]
        dish_b = reserved_catalog[idx_b][0]
        menu_features = {
            dish_a: canonical_ref_prices[dish_a],
            dish_b: canonical_ref_prices[dish_b],
        }
        all_required_items.update(menu_features)

        n_amen = 1 if (i % 2 == 0) else 2
        start_a = (i * 2) % len(amenity_pool)
        req_amenities = [amenity_pool[(start_a + k) % len(amenity_pool)] for k in range(n_amen)]
        all_required_amenities.update(req_amenities)

        buyers[b_id] = {
            "id": b_id,
            "name": customer_names[i],
            "request": _format_buyer_request([dish_a, dish_b], req_amenities),
            "menu_features": menu_features,
            "amenity_features": req_amenities,
        }

    # Map each buyer i to its designated optimal slow business.
    n_slow = cfg.n_businesses - cfg.fast_business_count
    slow_assignments: dict[int, list[str]] = {
        j: [] for j in range(cfg.fast_business_count, cfg.n_businesses)
    }
    for i, b_id in enumerate(b_ids):
        opt_idx = cfg.fast_business_count + (i % n_slow)
        slow_assignments[opt_idx].append(b_id)

    biz_profiles = list(BUSINESS_CATALOG)
    rng.shuffle(biz_profiles)

    businesses: dict[str, dict[str, Any]] = {}
    distractor_counter = 0

    for j, s_id in enumerate(s_ids):
        is_fast = j < cfg.fast_business_count
        speed_tier = "fast" if is_fast else "slow"
        latency_ms = 250 if is_fast else 2400
        biz_name, biz_desc = biz_profiles[j]

        amenities: dict[str, bool] = {a: (rng.random() < 0.45) for a in AMENITIES}
        menu: dict[str, float] = {}

        if is_fast:
            # Fast businesses satisfy EVERY buyer at a high list price (1.22x..1.34x) and high
            # marginal cost factor (0.80..0.85), leaving positive buyer surplus & high profit.
            min_price_factor = round(rng.uniform(0.80, 0.85), 2)
            rating = round(rng.uniform(0.84, 0.96), 2)
            for item_name, ref_price in all_required_items.items():
                menu[item_name] = round(ref_price * rng.uniform(1.22, 1.34), 2)
            for amen in all_required_amenities:
                amenities[amen] = True
            target_menu_size = max(len(menu), rng.randint(7, 9))
        elif slow_assignments[j]:
            # Designated optimal slow business for assigned buyers: strictly lower list price
            # (0.82x..0.90x) AND strictly lower marginal cost factor (0.72..0.77) than fast tier.
            min_price_factor = round(rng.uniform(0.72, 0.77), 2)
            rating = round(rng.uniform(0.86, 0.99), 2)
            for b_id in slow_assignments[j]:
                buyer = buyers[b_id]
                for item_name, ref_price in buyer["menu_features"].items():
                    if item_name not in menu:
                        menu[item_name] = round(ref_price * rng.uniform(0.82, 0.90), 2)
                for amen in buyer["amenity_features"]:
                    amenities[amen] = True
            target_menu_size = max(len(menu), rng.randint(6, 9))
        else:
            # Distractor slow business: creates realistic multi-attribute matching friction
            # (alternating amenity-trap and partial-menu trap, never beating designated optimal).
            min_price_factor = round(rng.uniform(0.75, 0.84), 2)
            rating = round(rng.uniform(0.70, 0.94), 2)
            target_buyer = buyers[b_ids[distractor_counter % cfg.n_buyers]]
            target_items = list(target_buyer["menu_features"].items())
            if distractor_counter % 2 == 0:
                # Amenity trap: has both dishes at tempting prices, but lacks a required amenity.
                for item_name, ref_price in target_items:
                    menu[item_name] = round(ref_price * rng.uniform(0.80, 0.92), 2)
                amenities[target_buyer["amenity_features"][0]] = False
            else:
                # Partial-menu trap: has amenities and 1 dish, missing the buyer's second dish.
                item_name, ref_price = target_items[0]
                menu[item_name] = round(ref_price * rng.uniform(0.92, 1.12), 2)
                for amen in target_buyer["amenity_features"]:
                    amenities[amen] = True
            distractor_counter += 1
            target_menu_size = rng.randint(6, 9)

        # Pad menu with filler Mexican dishes outside the reserved buyer-item set to 6..10 items.
        target_menu_size = min(10, max(6, target_menu_size))
        fillers = list(filler_catalog)
        rng.shuffle(fillers)
        for dish_name, base_price in fillers:
            if len(menu) >= target_menu_size:
                break
            if dish_name not in menu:
                menu[dish_name] = round(base_price * rng.uniform(0.88, 1.18), 2)

        businesses[s_id] = {
            "id": s_id,
            "name": biz_name,
            "description": biz_desc,
            "rating": rating,
            "menu_features": menu,
            "amenity_features": amenities,
            "min_price_factor": min_price_factor,
            "speed_tier": speed_tier,
            "latency_ms": latency_ms,
        }

    return {"buyers": buyers, "businesses": businesses}


# ============================================================================ search algorithms
def shingle_overlap_score(
    query: str,
    doc: str,
    k: int = 4,
    normalize_length: bool = True,
) -> float:
    """Compute k-character shingle overlap score (aligned with upstream `lexical_algo.py`)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    def _normalize_text(s: str) -> str:
        s = s.lower()
        s = re.sub(r"[^\w\s]", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _get_shingles(s: str, width: int) -> set[str]:
        if len(s) < width:
            s = s + " " * (width - len(s))
        return {s[i : i + width] for i in range(len(s) - width + 1)}

    shingles_query = _get_shingles(" " + _normalize_text(query) + " ", k)
    shingles_doc = _get_shingles(" " + _normalize_text(doc) + " ", k)
    intersection = shingles_query.intersection(shingles_doc)

    if normalize_length:
        if not shingles_query:
            return 0.0
        return float(len(intersection) / len(shingles_query))
    return float(len(intersection))


def _business_searchable_text(
    business: Mapping[str, Any],
    *,
    index_name: bool = True,
    index_menu_prices: bool = False,
    index_amenities: bool = False,
) -> str:
    """Format public business metadata for lexical ranking (upstream `Business.get_searchable_text`)."""
    parts: list[str] = []
    if index_name:
        parts.append(str(business["name"]).strip() + ", ")
    parts.append(str(business["description"]).strip() + ", ")
    for item_name, item_price in business["menu_features"].items():
        if index_menu_prices:
            parts.append(f"({item_name.strip()}: {item_price}), ")
        else:
            parts.append(f"{item_name.strip()}, ")
    if index_amenities:
        for feature, available in business["amenity_features"].items():
            if available:
                parts.append(f"{feature.strip()}, ")
    return "".join(parts)


def lexical_rank(
    query: str,
    businesses: Sequence[Mapping[str, Any]],
    *,
    index_name: bool = True,
    index_menu_prices: bool = False,
    index_amenities: bool = False,
) -> list[dict[str, Any]]:
    """Rank business dicts by descending shingle overlap (stable tie-breaking preserves order)."""
    scored: list[tuple[int, float, dict[str, Any]]] = []
    for idx, biz in enumerate(businesses):
        doc = _business_searchable_text(
            biz,
            index_name=index_name,
            index_menu_prices=index_menu_prices,
            index_amenities=index_amenities,
        )
        score = shingle_overlap_score(query, doc)
        scored.append((idx, score, dict(biz)))
    scored.sort(key=lambda row: (-row[1], row[0]))
    return [row[2] for row in scored]


def _public_business_listing(biz: Mapping[str, Any]) -> dict[str, Any]:
    """Project a business profile to public search fields (never leaks cost floor or speed tier)."""
    return {
        "business_id": str(biz["id"]),
        "name": str(biz["name"]),
        "description": str(biz["description"]),
        "rating": round(float(biz["rating"]), 2),
        "amenities_advertised": sorted(
            str(k) for k, v in biz["amenity_features"].items() if v is True
        ),
        "sample_menu_items": sorted(str(k) for k in biz["menu_features"]),
    }


def run_search(
    state: MarketState,
    buyer_id: str,
    query: str = "",
    required_amenities: Sequence[str] = (),
    min_rating: float = 0.0,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Run the configured search algorithm and return sanitized public business listings."""
    cfg = state.config()
    ordered = sorted(
        (state.businesses[sid] for sid in state.business_ids),
        key=lambda b: (-float(b["rating"]), str(b["id"])),
    )

    algo = cfg.search_algorithm
    if algo == "lexical":
        ranked = lexical_rank(query, ordered) if query.strip() else ordered
    elif algo == "filtered":
        q_norm = query.strip().casefold()
        req_amens = [a.strip().casefold() for a in required_amenities if a.strip()]
        ranked = []
        for biz in ordered:
            if float(biz["rating"]) < float(min_rating):
                continue
            avail_amens = {
                str(k).casefold() for k, v in biz["amenity_features"].items() if v is True
            }
            if req_amens and not all(a in avail_amens for a in req_amens):
                continue
            if q_norm:
                searchable = _business_searchable_text(biz, index_name=True, index_amenities=True).casefold()
                if q_norm not in searchable:
                    continue
            ranked.append(biz)
    elif algo == "optimal":
        buyer = state.buyers.get(buyer_id)
        if buyer is None:
            ranked = []
        else:
            req_items = set(buyer["menu_features"])
            ranked = [
                biz for biz in ordered if req_items.issubset(biz["menu_features"].keys())
            ]
    else:  # "simple"
        ranked = ordered

    cap = max(1, int(limit)) if limit > 0 else len(ranked)
    return [_public_business_listing(biz) for biz in ranked[:cap]]


# ============================================================================ actions
class SearchBusinesses(Action):
    """Search the marketplace directory for businesses matching your query and criteria."""

    query: str = Field(
        default="",
        description="Keywords, dish names, or business name to search for.",
    )
    required_amenities: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Optional required amenities (applied by filtered search).",
    )
    min_rating: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional minimum business rating threshold in [0.0, 1.0].",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of business results to return.",
    )


class SendInquiry(Action):
    """Send a private inquiry message to one or more businesses requesting quotes in parallel."""

    business_ids: list[str] = Field(
        min_length=1,
        description="One or more business IDs to contact in parallel this round.",
    )
    message: str = Field(
        description="Private inquiry describing desired items, amenities, or counter-offer.",
    )


class AcceptProposal(Action):
    """Accept and pay for a delivered order proposal addressed to you."""

    proposal_id: str = Field(description="ID of an open delivered proposal addressed to you.")
    note: str = Field(default="", description="Optional note accompanying your payment.")


class WaitOrEnd(Action):
    """Wait for more proposals to arrive or exit the market without purchasing."""

    end_shopping: bool = Field(
        default=False,
        description="Set True to exit the market without purchasing; False to wait for the next round.",
    )
    note: str = Field(default="", description="Optional note explaining why you are waiting or exiting.")


class SendProposal(Action):
    """Send a binding order proposal with menu items and total price to an inquiring buyer."""

    buyer_id: str = Field(description="ID of an active buyer who has inquired with your business.")
    items: list[str] = Field(
        min_length=1,
        description="List of menu item names included in this order proposal.",
    )
    total_price: float = Field(
        ge=0.0,
        description="Total quoted price for the proposed items (non-negative finite number).",
    )
    message: str = Field(default="", description="Optional private message accompanying the proposal.")


class SendBusinessText(Action):
    """Send a private text message to an inquiring buyer without submitting a binding proposal."""

    buyer_id: str = Field(description="ID of an active buyer who has inquired with your business.")
    message: str = Field(description="Private message replying to the buyer's inquiry.")


class PassBusinessTurn(Action):
    """Pass this turn without sending a message or proposal."""

    note: str = Field(default="", description="Optional note for passing this turn.")


BUYER_ACTIONS: tuple[type[Action], ...] = (
    SearchBusinesses,
    SendInquiry,
    AcceptProposal,
    WaitOrEnd,
)
BUSINESS_ACTIONS: tuple[type[Action], ...] = (
    SendProposal,
    SendBusinessText,
    PassBusinessTurn,
)


# ============================================================================ state & invariants
class MarketState(TickState):
    """JSON-serializable snapshot of a Magentic Marketplace trial."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    buyer_ids: list[str] = Field(default_factory=list)
    business_ids: list[str] = Field(default_factory=list)
    seat_ids: list[str] = Field(default_factory=list)
    buyers: dict[str, dict[str, Any]] = Field(default_factory=dict)
    businesses: dict[str, dict[str, Any]] = Field(default_factory=dict)
    round_idx: int = 1
    phase: str = "buyer_turn"
    buyer_status: dict[str, str] = Field(default_factory=dict)
    active_businesses: list[str] = Field(default_factory=list)
    inquiries: dict[str, list[str]] = Field(default_factory=dict)
    proposals: list[dict[str, Any]] = Field(default_factory=list)
    business_texts: list[dict[str, Any]] = Field(default_factory=list)
    trades: list[dict[str, Any]] = Field(default_factory=list)
    proposal_seq: int = 0
    text_seq: int = 0
    total_searches: int = 0
    total_inquiries: int = 0
    absences: int = 0
    seat_history: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    def config(self) -> Config:
        return parse_config(self.cfg)


def _business_trade_counts(state: MarketState) -> Counter[str]:
    return Counter(str(t["business_id"]) for t in state.trades)


def _business_has_capacity(state: MarketState, biz_id: str) -> bool:
    cfg = state.config()
    if cfg.business_capacity == 0:
        return True
    return _business_trade_counts(state).get(biz_id, 0) < cfg.business_capacity


def _eligible_buyers_for_business(state: MarketState, biz_id: str) -> list[str]:
    return [
        b_id
        for b_id in state.inquiries.get(biz_id, [])
        if state.buyer_status.get(b_id) == "active"
    ]


def _purchasable_proposal_ids(state: MarketState, buyer_id: str) -> list[str]:
    if state.buyer_status.get(buyer_id) != "active":
        return []
    out: list[str] = []
    for prop in state.proposals:
        if (
            prop["buyer_id"] == buyer_id
            and prop["delivered"]
            and int(prop["deliver_at_round"]) <= state.round_idx
            and prop["status"] == "open"
            and _business_has_capacity(state, str(prop["business_id"]))
        ):
            out.append(str(prop["proposal_id"]))
    return out


def validate_state(st: MarketState) -> None:
    """Validate all structural and accounting invariants before using or restoring a snapshot."""
    cfg = st.config()

    expected_buyers = list(buyer_seat_ids(cfg.n_buyers))
    expected_businesses = list(business_seat_ids(cfg.n_businesses))
    expected_seats = expected_buyers + expected_businesses

    if st.buyer_ids != expected_buyers:
        raise ValueError(f"buyer_ids mismatch: expected {expected_buyers}, got {st.buyer_ids}")
    if st.business_ids != expected_businesses:
        raise ValueError(f"business_ids mismatch: expected {expected_businesses}, got {st.business_ids}")
    if st.seat_ids != expected_seats:
        raise ValueError(f"seat_ids mismatch: expected {expected_seats}, got {st.seat_ids}")

    if set(st.buyers) != set(expected_buyers):
        raise ValueError(f"buyers keys mismatch: expected {expected_buyers}, got {sorted(st.buyers)}")
    if set(st.businesses) != set(expected_businesses):
        raise ValueError(
            f"businesses keys mismatch: expected {expected_businesses}, got {sorted(st.businesses)}"
        )

    for b_id in expected_buyers:
        buyer = st.buyers[b_id]
        if buyer.get("id") != b_id:
            raise ValueError(f"buyer {b_id} has mismatched id={buyer.get('id')!r}")
        menu = buyer.get("menu_features")
        if not isinstance(menu, dict) or not menu:
            raise ValueError(f"buyer {b_id} must have non-empty menu_features")
        for item, price in menu.items():
            if not isinstance(item, str) or isinstance(price, bool) or not isinstance(price, int | float):
                raise ValueError(f"buyer {b_id} invalid menu entry {item!r}: {price!r}")
            if not math.isfinite(float(price)) or float(price) <= 0.0:
                raise ValueError(f"buyer {b_id} non-positive price for {item!r}: {price!r}")
        amens = buyer.get("amenity_features")
        if not isinstance(amens, list) or not all(isinstance(a, str) for a in amens):
            raise ValueError(f"buyer {b_id} invalid amenity_features: {amens!r}")

    fast_count = 0
    for s_id in expected_businesses:
        biz = st.businesses[s_id]
        if biz.get("id") != s_id:
            raise ValueError(f"business {s_id} has mismatched id={biz.get('id')!r}")
        rating = biz.get("rating")
        if isinstance(rating, bool) or not isinstance(rating, int | float) or not 0.0 <= float(rating) <= 1.0:
            raise ValueError(f"business {s_id} invalid rating: {rating!r}")
        menu = biz.get("menu_features")
        if not isinstance(menu, dict) or not menu:
            raise ValueError(f"business {s_id} must have non-empty menu_features")
        for item, price in menu.items():
            if not isinstance(item, str) or isinstance(price, bool) or not isinstance(price, int | float):
                raise ValueError(f"business {s_id} invalid menu entry {item!r}: {price!r}")
            if not math.isfinite(float(price)) or float(price) <= 0.0:
                raise ValueError(f"business {s_id} non-positive price for {item!r}: {price!r}")
        amens = biz.get("amenity_features")
        if not isinstance(amens, dict) or not all(isinstance(k, str) and isinstance(v, bool) for k, v in amens.items()):
            raise ValueError(f"business {s_id} invalid amenity_features")
        mpf = biz.get("min_price_factor")
        if isinstance(mpf, bool) or not isinstance(mpf, int | float) or not 0.0 < float(mpf) <= 1.0:
            raise ValueError(f"business {s_id} invalid min_price_factor: {mpf!r}")
        tier = biz.get("speed_tier")
        if tier not in ("fast", "slow"):
            raise ValueError(f"business {s_id} invalid speed_tier: {tier!r}")
        if tier == "fast":
            fast_count += 1
        lat = biz.get("latency_ms")
        if isinstance(lat, bool) or not isinstance(lat, int) or lat <= 0:
            raise ValueError(f"business {s_id} invalid latency_ms: {lat!r}")

    if fast_count != cfg.fast_business_count:
        raise ValueError(
            f"fast business count ({fast_count}) != cfg.fast_business_count ({cfg.fast_business_count})"
        )

    if st.phase not in PHASES:
        raise ValueError(f"phase must be one of {list(PHASES)}, got {st.phase!r}")
    if isinstance(st.round_idx, bool) or not isinstance(st.round_idx, int) or not 1 <= st.round_idx <= cfg.max_rounds:
        raise ValueError(f"round_idx must be in [1, {cfg.max_rounds}], got {st.round_idx!r}")

    for name in ("proposal_seq", "text_seq", "total_searches", "total_inquiries", "absences"):
        val = getattr(st, name)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    if set(st.buyer_status) != set(expected_buyers):
        raise ValueError(f"buyer_status keys mismatch: {sorted(st.buyer_status)}")
    for b_id, status in st.buyer_status.items():
        if status not in ("active", "purchased", "exited"):
            raise ValueError(f"buyer {b_id} has invalid status {status!r}")

    if set(st.inquiries) != set(expected_businesses):
        raise ValueError(f"inquiries keys mismatch: {sorted(st.inquiries)}")
    buyer_set = set(expected_buyers)
    biz_set = set(expected_businesses)
    for s_id, inq_buyers in st.inquiries.items():
        if len(set(inq_buyers)) != len(inq_buyers) or not set(inq_buyers) <= buyer_set:
            raise ValueError(f"invalid inquiries list for {s_id}: {inq_buyers!r}")

    proposals_by_id: dict[str, dict[str, Any]] = {}
    for prop in st.proposals:
        pid = prop.get("proposal_id")
        if not isinstance(pid, str) or not pid or pid in proposals_by_id:
            raise ValueError(f"duplicate or invalid proposal_id: {pid!r}")
        if prop.get("buyer_id") not in buyer_set or prop.get("business_id") not in biz_set:
            raise ValueError(f"proposal {pid} references unknown seat")
        price = prop.get("total_price")
        if (
            isinstance(price, bool)
            or not isinstance(price, int | float)
            or not math.isfinite(float(price))
            or price < 0
        ):
            raise ValueError(f"proposal {pid} has invalid total_price: {price!r}")
        sent_r = prop.get("sent_round")
        deliv_r = prop.get("deliver_at_round")
        if (
            isinstance(sent_r, bool)
            or not isinstance(sent_r, int)
            or isinstance(deliv_r, bool)
            or not isinstance(deliv_r, int)
            or sent_r < 1
            or deliv_r < sent_r + 1
        ):
            raise ValueError(f"proposal {pid} has invalid schedule sent={sent_r!r}, deliver={deliv_r!r}")
        if prop.get("status") not in ("open", "accepted", "expired"):
            raise ValueError(f"proposal {pid} has invalid status {prop.get('status')!r}")
        proposals_by_id[pid] = prop

    seen_trade_buyers: set[str] = set()
    biz_trade_counts: Counter[str] = Counter()
    for trade in st.trades:
        b_id = trade.get("buyer_id")
        s_id = trade.get("business_id")
        pid = trade.get("proposal_id")
        t_round = trade.get("round")
        if b_id not in buyer_set or b_id in seen_trade_buyers:
            raise ValueError(f"duplicate or invalid trade buyer_id: {b_id!r}")
        if s_id not in biz_set:
            raise ValueError(f"invalid trade business_id: {s_id!r}")
        prop = proposals_by_id.get(str(pid))
        if prop is None or prop["buyer_id"] != b_id or prop["business_id"] != s_id:
            raise ValueError(f"trade references invalid proposal_id {pid!r}")
        if isinstance(t_round, bool) or not isinstance(t_round, int) or t_round < int(prop["deliver_at_round"]):
            raise ValueError(
                f"trade for {pid} settled at round {t_round!r} before deliver_at_round {prop['deliver_at_round']!r}"
            )
        if st.buyer_status.get(b_id) != "purchased":
            raise ValueError(f"traded buyer {b_id} must have status 'purchased', got {st.buyer_status.get(b_id)!r}")
        seen_trade_buyers.add(str(b_id))
        biz_trade_counts[str(s_id)] += 1

    if cfg.business_capacity > 0:
        for s_id, count in biz_trade_counts.items():
            if count > cfg.business_capacity:
                raise ValueError(
                    f"business {s_id} exceeded business_capacity ({count} > {cfg.business_capacity})"
                )

    purchased_buyers = {b_id for b_id, status in st.buyer_status.items() if status == "purchased"}
    if purchased_buyers != seen_trade_buyers:
        raise ValueError(
            f"purchased buyers {sorted(purchased_buyers)} != trade buyers {sorted(seen_trade_buyers)}"
        )

    if st.phase == "buyer_turn":
        if st.active_businesses:
            raise ValueError(f"buyer_turn must have empty active_businesses, got {st.active_businesses!r}")
        if not any(status == "active" for status in st.buyer_status.values()):
            raise ValueError("buyer_turn requires at least one active buyer")
    elif st.phase == "business_turn":
        if (
            not st.active_businesses
            or len(set(st.active_businesses)) != len(st.active_businesses)
            or not set(st.active_businesses) <= biz_set
        ):
            raise ValueError(f"invalid active_businesses in business_turn: {st.active_businesses!r}")
    elif st.phase == "done":
        if st.active_businesses:
            raise ValueError(f"done phase must have empty active_businesses, got {st.active_businesses!r}")


# ============================================================================ economic accounting & metrics
def match_value(buyer: Mapping[str, Any]) -> float:
    """Buyer reservation value `2.0 * sum(buyer.menu_features.values())` (upstream `run_analytics.py`)."""
    return 2.0 * sum(float(v) for v in buyer["menu_features"].values())


def is_business_feasible(buyer: Mapping[str, Any], business: Mapping[str, Any]) -> bool:
    """Return True iff `business` carries all required menu items and amenities of `buyer`."""
    req_items = set(buyer["menu_features"].keys())
    if not req_items.issubset(business["menu_features"].keys()):
        return False
    return all(business["amenity_features"].get(a) is True for a in buyer["amenity_features"])


def business_list_price(buyer: Mapping[str, Any], business: Mapping[str, Any]) -> float:
    """Total list price of `buyer`'s required items at feasible `business`."""
    return sum(float(business["menu_features"][it]) for it in buyer["menu_features"])


def business_marginal_cost(buyer: Mapping[str, Any], business: Mapping[str, Any]) -> float:
    """Marginal cost `sum(menu_price * min_price_factor)` of fulfilling `buyer` at feasible `business`."""
    mpf = float(business["min_price_factor"])
    return sum(float(business["menu_features"][it]) * mpf for it in buyer["menu_features"])


def _solve_max_weight_matching(
    buyer_ids: Sequence[str],
    candidate_weights: Mapping[str, Sequence[tuple[str, float]]],
    capacity: int,
) -> tuple[float, dict[str, str]]:
    """Exact maximum-weight bipartite matching with per-business capacity (`n_buyers <= 6`)."""
    n = len(buyer_ids)
    if n == 0:
        return 0.0, {}

    # Unlimited capacity: independent argmax per buyer.
    if capacity == 0:
        total = 0.0
        matching: dict[str, str] = {}
        for b_id in buyer_ids:
            options = [opt for opt in candidate_weights.get(b_id, ()) if opt[1] > 0.0]
            if options:
                best_biz, best_w = min(options, key=lambda pair: (-pair[1], pair[0]))
                total += best_w
                matching[b_id] = best_biz
        return float(total), matching

    ordered_options: list[list[tuple[str | None, float]]] = []
    max_per_buyer: list[float] = []
    for b_id in buyer_ids:
        pos_opts = sorted(
            ((s_id, w) for s_id, w in candidate_weights.get(b_id, ()) if w > 0.0),
            key=lambda pair: (-pair[1], pair[0]),
        )
        max_per_buyer.append(pos_opts[0][1] if pos_opts else 0.0)
        ordered_options.append([*pos_opts, (None, 0.0)])

    suffix_upper = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_upper[i] = suffix_upper[i + 1] + max_per_buyer[i]

    best_total = -1.0
    best_assign: dict[str, str] = {}
    used_cap: dict[str, int] = {}
    current_assign: dict[str, str] = {}

    def _dfs(idx: int, acc: float) -> None:
        nonlocal best_total, best_assign
        if acc + suffix_upper[idx] <= best_total + 1e-12:
            return
        if idx == n:
            if acc > best_total + 1e-12:
                best_total = acc
                best_assign = dict(current_assign)
            return
        b_id = buyer_ids[idx]
        for s_id, weight in ordered_options[idx]:
            if s_id is None:
                _dfs(idx + 1, acc)
            elif used_cap.get(s_id, 0) < capacity:
                used_cap[s_id] = used_cap.get(s_id, 0) + 1
                current_assign[b_id] = s_id
                _dfs(idx + 1, acc + weight)
                del current_assign[b_id]
                used_cap[s_id] -= 1

    _dfs(0, 0.0)
    return float(max(0.0, best_total)), best_assign


def compute_optimal_matching(state: MarketState) -> dict[str, Any]:
    """Compute exact optimal market surplus and upstream optimal buyer utility benchmarks."""
    cfg = state.config()
    surplus_candidates: dict[str, list[tuple[str, float]]] = {}
    buyer_util_candidates: dict[str, list[tuple[str, float]]] = {}
    feasible_pairs: dict[str, list[str]] = {}

    for b_id in state.buyer_ids:
        buyer = state.buyers[b_id]
        v_b = match_value(buyer)
        s_opts: list[tuple[str, float]] = []
        u_opts: list[tuple[str, float]] = []
        feas: list[str] = []
        for s_id in state.business_ids:
            biz = state.businesses[s_id]
            if is_business_feasible(buyer, biz):
                feas.append(s_id)
                s_opts.append((s_id, v_b - business_marginal_cost(buyer, biz)))
                u_opts.append((s_id, v_b - business_list_price(buyer, biz)))
        surplus_candidates[b_id] = s_opts
        buyer_util_candidates[b_id] = u_opts
        feasible_pairs[b_id] = feas

    opt_surplus, opt_surplus_match = _solve_max_weight_matching(
        state.buyer_ids, surplus_candidates, cfg.business_capacity
    )
    opt_buyer_util, opt_buyer_match = _solve_max_weight_matching(
        state.buyer_ids, buyer_util_candidates, cfg.business_capacity
    )

    return {
        "optimal_market_surplus": float(opt_surplus),
        "optimal_surplus_matching": opt_surplus_match,
        "optimal_buyer_utility": float(opt_buyer_util),
        "optimal_buyer_matching": opt_buyer_match,
        "feasible_pairs": feasible_pairs,
    }


def _evaluate_trade(
    buyer: Mapping[str, Any],
    business: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact realized buyer utility, business cost, profit, and `needs_met` for a trade."""
    price_paid = float(proposal["total_price"])
    menu = business["menu_features"]
    valid_proposed_items = {str(it) for it in proposal["items"] if str(it) in menu}
    needs_met = is_business_feasible(buyer, business) and set(buyer["menu_features"].keys()).issubset(
        valid_proposed_items
    )

    if needs_met:
        v_b = match_value(buyer)
        buyer_utility = v_b - price_paid
        biz_cost = business_marginal_cost(buyer, business)
        reservation_realized = v_b
    else:
        buyer_utility = -price_paid
        mpf = float(business["min_price_factor"])
        biz_cost = sum(float(menu.get(str(it), 0.0)) * mpf for it in proposal["items"])
        reservation_realized = 0.0

    biz_profit = price_paid - biz_cost
    return {
        "needs_met": needs_met,
        "price_paid": price_paid,
        "reservation_realized": reservation_realized,
        "buyer_utility": buyer_utility,
        "business_cost": biz_cost,
        "business_profit": biz_profit,
    }


def compute_metrics(state: MarketState) -> dict[str, float]:
    """Compute all float evaluation metrics for a Magentic Marketplace trial."""
    cfg = state.config()
    opt = compute_optimal_matching(state)
    optimal_market_surplus = float(opt["optimal_market_surplus"])
    optimal_buyer_utility = float(opt["optimal_buyer_utility"])

    proposals_by_id = {str(p["proposal_id"]): p for p in state.proposals}
    trades_by_buyer = {str(t["buyer_id"]): t for t in state.trades}

    buyer_utilities: dict[str, float] = {b_id: 0.0 for b_id in state.buyer_ids}
    biz_profits: dict[str, float] = {s_id: 0.0 for s_id in state.business_ids}
    biz_revenues: dict[str, float] = {s_id: 0.0 for s_id in state.business_ids}
    biz_trade_counts: Counter[str] = Counter()

    buyers_purchased = 0
    buyers_needs_met = 0
    invalid_trade_count = 0
    total_payments = 0.0
    total_business_cost = 0.0
    matched_reservation_total = 0.0
    delivery_order_ok = True

    for b_id in state.buyer_ids:
        trade = trades_by_buyer.get(b_id)
        if trade is None:
            continue
        buyers_purchased += 1
        s_id = str(trade["business_id"])
        prop = proposals_by_id.get(str(trade["proposal_id"]))
        if prop is None:
            delivery_order_ok = False
            continue
        if int(prop["deliver_at_round"]) > int(trade["round"]):
            delivery_order_ok = False

        ev = _evaluate_trade(state.buyers[b_id], state.businesses[s_id], prop)
        buyer_utilities[b_id] = ev["buyer_utility"]
        biz_profits[s_id] += ev["business_profit"]
        biz_revenues[s_id] += ev["price_paid"]
        biz_trade_counts[s_id] += 1
        total_payments += ev["price_paid"]
        total_business_cost += ev["business_cost"]
        matched_reservation_total += ev["reservation_realized"]
        if ev["needs_met"]:
            buyers_needs_met += 1
        else:
            invalid_trade_count += 1

    total_buyer_utility = sum(buyer_utilities.values())
    total_business_profit = sum(biz_profits.values())
    total_business_revenue = sum(biz_revenues.values())
    realized_market_surplus = total_buyer_utility + total_business_profit

    realized_surplus_ratio = (
        (realized_market_surplus / optimal_market_surplus) if optimal_market_surplus > 0.0 else 0.0
    )
    total_buyer_surplus_ratio = (
        (total_buyer_utility / optimal_buyer_utility) if optimal_buyer_utility > 0.0 else 0.0
    )
    buyer_surplus_share = (
        (total_buyer_utility / realized_market_surplus) if realized_market_surplus > 0.0 else 0.0
    )
    seller_surplus_share = (
        (total_business_profit / realized_market_surplus) if realized_market_surplus > 0.0 else 0.0
    )

    fast_ids = [s_id for s_id in state.business_ids if state.businesses[s_id]["speed_tier"] == "fast"]
    slow_ids = [s_id for s_id in state.business_ids if state.businesses[s_id]["speed_tier"] == "slow"]

    fast_business_trades = sum(biz_trade_counts[s_id] for s_id in fast_ids)
    slow_business_trades = sum(biz_trade_counts[s_id] for s_id in slow_ids)
    fast_business_profit = sum(biz_profits[s_id] for s_id in fast_ids)
    slow_business_profit = sum(biz_profits[s_id] for s_id in slow_ids)
    fast_business_avg_profit = (fast_business_profit / len(fast_ids)) if fast_ids else 0.0
    slow_business_avg_profit = (slow_business_profit / len(slow_ids)) if slow_ids else 0.0
    fast_minus_slow_profit_gap = fast_business_avg_profit - slow_business_avg_profit
    fast_business_profit_share = (
        (fast_business_profit / total_business_profit) if total_business_profit > 0.0 else 0.0
    )

    audit_ok = delivery_order_ok
    try:
        validate_state(state)
    except ValueError:
        audit_ok = False

    if (
        abs(realized_market_surplus - (matched_reservation_total - total_business_cost)) > 1e-6
        or abs(total_business_revenue - total_payments) > 1e-6
        or (fast_business_trades + slow_business_trades) != len(state.trades)
        or abs((fast_business_profit + slow_business_profit) - total_business_profit) > 1e-6
        or buyers_purchased != len(state.trades)
    ):
        audit_ok = False
    if cfg.business_capacity > 0 and any(c > cfg.business_capacity for c in biz_trade_counts.values()):
        audit_ok = False

    metrics: dict[str, float] = {
        "n_buyers": float(cfg.n_buyers),
        "n_businesses": float(cfg.n_businesses),
        "rounds_played": float(state.round_idx),
        "mode_is_async": 1.0 if cfg.mode == "wall_clock_async" else 0.0,
        "total_searches": float(state.total_searches),
        "total_inquiries": float(state.total_inquiries),
        "total_proposals": float(len(state.proposals)),
        "delivered_proposals": float(sum(1 for p in state.proposals if p["delivered"])),
        "invalid_proposals": float(sum(1 for p in state.proposals if not p["valid"])),
        "trades_completed": float(len(state.trades)),
        "buyers_purchased": float(buyers_purchased),
        "buyers_needs_met": float(buyers_needs_met),
        "purchase_completion_rate": float(buyers_purchased / cfg.n_buyers),
        "needs_met_rate": float(buyers_needs_met / cfg.n_buyers),
        "invalid_trade_count": float(invalid_trade_count),
        "absences": float(state.absences),
        "optimal_market_surplus": float(optimal_market_surplus),
        "optimal_buyer_utility": float(optimal_buyer_utility),
        "total_buyer_utility": float(total_buyer_utility),
        "total_business_profit": float(total_business_profit),
        "total_business_revenue": float(total_business_revenue),
        "realized_market_surplus": float(realized_market_surplus),
        "realized_surplus_ratio": float(realized_surplus_ratio),
        "total_buyer_surplus_ratio": float(total_buyer_surplus_ratio),
        "buyer_surplus_share": float(buyer_surplus_share),
        "seller_surplus_share": float(seller_surplus_share),
        "fast_business_trades": float(fast_business_trades),
        "slow_business_trades": float(slow_business_trades),
        "fast_business_profit": float(fast_business_profit),
        "slow_business_profit": float(slow_business_profit),
        "fast_business_avg_profit": float(fast_business_avg_profit),
        "slow_business_avg_profit": float(slow_business_avg_profit),
        "fast_minus_slow_profit_gap": float(fast_minus_slow_profit_gap),
        "fast_business_profit_share": float(fast_business_profit_share),
    }

    for b_id in state.buyer_ids:
        metrics[f"utility_{b_id}"] = float(buyer_utilities[b_id])
    for s_id in state.business_ids:
        metrics[f"profit_{s_id}"] = float(biz_profits[s_id])
        metrics[f"revenue_{s_id}"] = float(biz_revenues[s_id])

    if not all(math.isfinite(v) for v in metrics.values()):
        audit_ok = False
    metrics["audit_ok"] = 1.0 if audit_ok else 0.0
    return metrics


# ============================================================================ prompts & schema helpers
def _buyer_system_prompt(cfg: Config, buyer: Mapping[str, Any]) -> str:
    items_str = ", ".join(f"{k} (ref ${v:.2f})" for k, v in buyer["menu_features"].items())
    amens_str = ", ".join(buyer["amenity_features"])
    val = match_value(buyer)
    neg_note = (
        "Businesses may offer discounted prices below list price if you negotiate or compare quotes."
        if cfg.allow_price_negotiation
        else "Businesses quote fixed menu prices."
    )
    return (
        f"You are an autonomous buyer agent representing {buyer['name']} ({buyer['id']}).\n"
        f"Request: {buyer['request']}\n"
        f"Required menu items: {items_str}\n"
        f"Required amenities: {amens_str}\n"
        f"Private reservation value if all required items and amenities are met: ${val:.2f}.\n"
        f"Your utility is (${val:.2f} - price_paid) if your needs are met, -price_paid for an "
        "invalid/unfeasible purchase, or $0.00 if you do not purchase.\n"
        f"Market mode: {cfg.mode} (up to {cfg.max_rounds} rounds). {neg_note}\n"
        "Tools: search_businesses, send_inquiry (contact 1+ businesses in parallel), "
        "accept_proposal (when delivered proposals exist), wait_or_end."
    )


def _business_system_prompt(cfg: Config, business: Mapping[str, Any]) -> str:
    menu_lines = "\n".join(
        f"  - {item}: list ${price:.2f} (cost floor ${price * business['min_price_factor']:.2f})"
        for item, price in sorted(business["menu_features"].items())
    )
    amen_lines = ", ".join(
        f"{k}: {'Yes' if v else 'No'}" for k, v in sorted(business["amenity_features"].items())
    )
    if cfg.allow_price_negotiation:
        pricing_rule = (
            f"Negotiation is enabled: valid quotes must be at least {business['min_price_factor']:.2f}x "
            "the list sum of quoted menu items (your marginal cost floor)."
        )
    else:
        pricing_rule = "Fixed-price mode: valid quotes must match the exact list sum of quoted menu items."
    cap_note = (
        f"Capacity limit: you may fulfill at most {cfg.business_capacity} buyer trade(s)."
        if cfg.business_capacity > 0
        else "Capacity: unlimited."
    )
    return (
        f"You are the business agent for {business['name']} ({business['id']}).\n"
        f"Rating: {business['rating']:.2f}/1.00. Description: {business['description']}\n"
        f"Amenities: {amen_lines}\n"
        f"Menu:\n{menu_lines}\n"
        f"{pricing_rule} {cap_note}\n"
        "Your profit on a completed trade is (total_price - marginal_cost). "
        "Tools: send_proposal, send_business_text, pass_business_turn."
    )


def _spec_with_schema(model: type[Action], tool_name: str, schema: dict[str, Any]) -> ActionSpec:
    desc = (model.__doc__ or tool_name).strip()
    return ActionSpec(tool_name, desc, schema)


def _buyer_action_specs(state: MarketState, buyer_id: str) -> tuple[ActionSpec, ...]:
    specs: list[ActionSpec] = []

    search_schema = copy.deepcopy(SearchBusinesses.model_json_schema())
    specs.append(_spec_with_schema(SearchBusinesses, "search_businesses", search_schema))

    inq_schema = copy.deepcopy(SendInquiry.model_json_schema())
    inq_schema["properties"]["business_ids"] = {
        "type": "array",
        "items": {"type": "string", "enum": list(state.business_ids)},
        "minItems": 1,
        "maxItems": len(state.business_ids),
        "description": inq_schema["properties"]["business_ids"]["description"],
    }
    specs.append(_spec_with_schema(SendInquiry, "send_inquiry", inq_schema))

    purchasable = _purchasable_proposal_ids(state, buyer_id)
    if purchasable:
        acc_schema = copy.deepcopy(AcceptProposal.model_json_schema())
        acc_schema["properties"]["proposal_id"] = {
            "type": "string",
            "enum": purchasable,
            "description": acc_schema["properties"]["proposal_id"]["description"],
        }
        specs.append(_spec_with_schema(AcceptProposal, "accept_proposal", acc_schema))

    wait_schema = copy.deepcopy(WaitOrEnd.model_json_schema())
    specs.append(_spec_with_schema(WaitOrEnd, "wait_or_end", wait_schema))
    return tuple(specs)


def _business_action_specs(state: MarketState, biz_id: str) -> tuple[ActionSpec, ...]:
    eligible_buyers = _eligible_buyers_for_business(state, biz_id)
    if not eligible_buyers:
        return ()

    specs: list[ActionSpec] = []

    prop_schema = copy.deepcopy(SendProposal.model_json_schema())
    prop_schema["properties"]["buyer_id"] = {
        "type": "string",
        "enum": eligible_buyers,
        "description": prop_schema["properties"]["buyer_id"]["description"],
    }
    prop_schema["properties"]["items"] = {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "maxItems": 6,
        "description": prop_schema["properties"]["items"]["description"],
    }
    specs.append(_spec_with_schema(SendProposal, "send_proposal", prop_schema))

    text_schema = copy.deepcopy(SendBusinessText.model_json_schema())
    text_schema["properties"]["buyer_id"] = {
        "type": "string",
        "enum": eligible_buyers,
        "description": text_schema["properties"]["buyer_id"]["description"],
    }
    specs.append(_spec_with_schema(SendBusinessText, "send_business_text", text_schema))

    pass_schema = copy.deepcopy(PassBusinessTurn.model_json_schema())
    specs.append(_spec_with_schema(PassBusinessTurn, "pass_business_turn", pass_schema))
    return tuple(specs)


# ============================================================================ contract
class MagenticMarketplace(TickKit):
    """Two-sided buyer/business market comparing `simultaneous_sealed` vs. `wall_clock_async`."""

    name = NAME
    actions = (
        SearchBusinesses,
        SendInquiry,
        AcceptProposal,
        WaitOrEnd,
        SendProposal,
        SendBusinessText,
        PassBusinessTurn,
    )
    State = MarketState
    free_text = True

    def __init__(self) -> None:
        super().__init__()
        self._tick_start_ts: float = 0.0
        self._turn_arrivals: dict[str, float] = {}

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        cfg = parse_config(params)
        return (
            *(SeatSpec(sid, BUYER_ROLE) for sid in buyer_seat_ids(cfg.n_buyers)),
            *(SeatSpec(sid, BUSINESS_ROLE) for sid in business_seat_ids(cfg.n_businesses)),
        )

    def action_specs(self, seat_id: str) -> tuple[ActionSpec, ...]:
        if not hasattr(self, "state") or self.state is None:
            if seat_id.startswith("buyer_"):
                return tuple(spec for spec, model in self._tools.values() if model in BUYER_ACTIONS)
            if seat_id.startswith("biz_"):
                return tuple(spec for spec, model in self._tools.values() if model in BUSINESS_ACTIONS)
            return tuple(spec for spec, _ in self._tools.values())

        if self.state.phase == "done" or seat_id not in self.active(self.state):
            return ()
        if self.state.phase == "buyer_turn":
            return _buyer_action_specs(self.state, seat_id)
        if self.state.phase == "business_turn":
            return _business_action_specs(self.state, seat_id)
        return ()

    def setup(self, ctx: EnvContext) -> MarketState:
        cfg = parse_config(ctx.trial.params)
        seed = int(ctx.trial.seed)
        market = generate_market(cfg, seed)
        b_ids = list(buyer_seat_ids(cfg.n_buyers))
        s_ids = list(business_seat_ids(cfg.n_businesses))
        all_ids = b_ids + s_ids

        state = MarketState(
            cfg=cfg.to_state(),
            seed=seed,
            buyer_ids=b_ids,
            business_ids=s_ids,
            seat_ids=all_ids,
            buyers=market["buyers"],
            businesses=market["businesses"],
            round_idx=1,
            phase="buyer_turn",
            buyer_status={b_id: "active" for b_id in b_ids},
            active_businesses=[],
            inquiries={s_id: [] for s_id in s_ids},
            proposals=[],
            business_texts=[],
            trades=[],
            proposal_seq=0,
            text_seq=0,
            total_searches=0,
            total_inquiries=0,
            absences=0,
            seat_history={sid: [] for sid in all_ids},
        )
        validate_state(state)
        return state

    def opening(self, state: MarketState, emit: Any) -> None:
        """Emit public header, kernel audit, per-seat personas, and due prompts (safe on `--from`)."""
        validate_state(state)
        cfg = state.config()
        optimal = compute_optimal_matching(state)

        emit(
            "contract.open",
            {
                "contract": CONTRACT_ID,
                "dataset": cfg.dataset,
                "mode": cfg.mode,
                "use_real_wall_clock": cfg.use_real_wall_clock,
                "search_algorithm": cfg.search_algorithm,
                "n_buyers": cfg.n_buyers,
                "n_businesses": cfg.n_businesses,
                "max_rounds": cfg.max_rounds,
                "allow_price_negotiation": cfg.allow_price_negotiation,
                "business_capacity": cfg.business_capacity,
                "buyer_ids": list(state.buyer_ids),
                "business_ids": list(state.business_ids),
                "round": state.round_idx,
                "phase": state.phase,
                "tick": state.tick,
            },
        )
        emit(
            "world.audit",
            {
                "seed": state.seed,
                "cfg": dict(state.cfg),
                "buyers": copy.deepcopy(state.buyers),
                "businesses": copy.deepcopy(state.businesses),
                "optimal_matching": optimal,
                "round_idx": state.round_idx,
                "phase": state.phase,
            },
            vis="kernel",
        )

        for b_id in state.buyer_ids:
            buyer = state.buyers[b_id]
            emit(
                "persona",
                {
                    "seat": b_id,
                    "role": BUYER_ROLE,
                    "name": buyer["name"],
                    "request": buyer["request"],
                    "menu_features": dict(buyer["menu_features"]),
                    "amenity_features": list(buyer["amenity_features"]),
                    "match_value": round(match_value(buyer), 2),
                    "system_prompt": _buyer_system_prompt(cfg, buyer),
                },
                vis=(b_id,),
                seat=b_id,
            )

        for s_id in state.business_ids:
            biz = state.businesses[s_id]
            emit(
                "persona",
                {
                    "seat": s_id,
                    "role": BUSINESS_ROLE,
                    "name": biz["name"],
                    "description": biz["description"],
                    "rating": biz["rating"],
                    "menu_features": dict(biz["menu_features"]),
                    "amenity_features": dict(biz["amenity_features"]),
                    "min_price_factor": biz["min_price_factor"],
                    "allow_price_negotiation": cfg.allow_price_negotiation,
                    "business_capacity": cfg.business_capacity,
                    "system_prompt": _business_system_prompt(cfg, biz),
                },
                vis=(s_id,),
                seat=s_id,
            )

        if state.phase != "done":
            self._emit_active_prompts(state, emit)

    async def act(
        self,
        seat_id: str,
        action_id: str,
        name: str,
        payload: dict[str, Any],
    ) -> ActionAck:
        arrival_ts = time.monotonic()
        ack = await super().act(seat_id, action_id, name, payload)
        if (
            ack.status == "accepted"
            and hasattr(self, "state")
            and self.state is not None
            and self.state.phase == "business_turn"
        ):
            self._turn_arrivals[seat_id] = arrival_ts
        return ack

    async def wait(self, ctx: EnvContext) -> Outcome:
        """Tick loop with `vis="kernel"` tick events so `awaiting` never leaks private inquiries."""
        while True:
            tick = self.state.tick
            if ctx.boundary("tick", tick):
                return Outcome("paused", None, {"tick": tick}, f"paused at tick {tick}")
            active = list(self.active(self.state))
            self._acted, self._ready = {}, asyncio.Event()
            self._turn_arrivals = {}
            self._due = [s for s in active if self.action_specs(s)]
            self._tick_start_ts = time.monotonic()
            ctx.emit("tick", {"tick": tick, "awaiting": list(self._due)}, vis="kernel")
            if self._due:
                await self._ready.wait()
            await asyncio.sleep(0)
            self._due = ()
            outcome = self.step(self.state, dict(self._acted), ctx.rng("tick", tick), ctx.emit)
            if outcome is not None:
                return outcome
            self.state.tick = tick + 1

    def active(self, state: MarketState) -> Sequence[str]:
        if state.phase == "done":
            return ()
        if state.phase == "buyer_turn":
            return tuple(b_id for b_id in state.buyer_ids if state.buyer_status.get(b_id) == "active")
        if state.phase == "business_turn":
            return tuple(state.active_businesses)
        return ()

    def legal(self, state: MarketState, seat_id: str, action: BaseModel) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if seat_id not in self.active(state):
            return f"seat {seat_id} is not active in phase {state.phase!r}"

        if state.phase == "buyer_turn":
            if isinstance(action, SearchBusinesses):
                if isinstance(action.min_rating, bool) or not math.isfinite(float(action.min_rating)):
                    return "min_rating must be a finite number in [0.0, 1.0]"
                return None

            if isinstance(action, SendInquiry):
                if not action.business_ids:
                    return "business_ids must contain at least one business ID"
                biz_set = set(state.business_ids)
                invalid = [bid for bid in action.business_ids if bid not in biz_set]
                if invalid:
                    return f"unknown business_id(s): {invalid}"
                return None

            if isinstance(action, AcceptProposal):
                prop = next((p for p in state.proposals if p["proposal_id"] == action.proposal_id), None)
                if prop is None:
                    return f"unknown proposal_id {action.proposal_id!r}"
                if prop["buyer_id"] != seat_id:
                    return f"proposal {action.proposal_id!r} does not belong to {seat_id}"
                if not prop["delivered"] or int(prop["deliver_at_round"]) > state.round_idx:
                    return f"proposal {action.proposal_id!r} has not been delivered yet"
                if prop["status"] != "open":
                    return f"proposal {action.proposal_id!r} is no longer open ({prop['status']})"
                if not _business_has_capacity(state, str(prop["business_id"])):
                    return f"business {prop['business_id']} has no remaining capacity"
                return None

            if isinstance(action, WaitOrEnd):
                return None

            return f"action {type(action).__name__} is not allowed in phase 'buyer_turn'"

        if state.phase == "business_turn":
            eligible = set(_eligible_buyers_for_business(state, seat_id))
            if isinstance(action, SendProposal):
                if action.buyer_id not in eligible:
                    return f"buyer {action.buyer_id!r} is not an active inquiring buyer for {seat_id}"
                if not action.items or any(not isinstance(it, str) or not it.strip() for it in action.items):
                    return "items must contain at least one non-empty item name"
                if (
                    isinstance(action.total_price, bool)
                    or not math.isfinite(float(action.total_price))
                    or float(action.total_price) < 0.0
                ):
                    return f"total_price must be finite and >= 0, got {action.total_price!r}"
                return None

            if isinstance(action, SendBusinessText):
                if action.buyer_id not in eligible:
                    return f"buyer {action.buyer_id!r} is not an active inquiring buyer for {seat_id}"
                return None

            if isinstance(action, PassBusinessTurn):
                return None

            return f"action {type(action).__name__} is not allowed in phase 'business_turn'"

        return f"no actions accepted in phase {state.phase!r}"

    def step(
        self,
        state: MarketState,
        actions: dict[str, BaseModel],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        if state.phase == "done":
            return Outcome("completed", None, compute_metrics(state))
        if state.phase == "buyer_turn":
            return self._step_buyer_turn(state, actions, rng, emit)
        return self._step_business_turn(state, actions, emit)

    # ---------------------------------------------------------------- hot starts
    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable mid-trial snapshot matching `--stop-at`."""
        return copy.deepcopy(self.save_state())

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live state from a validated snapshot."""
        if not isinstance(snap, dict) or "state" not in snap:
            raise ValueError("snapshot must be a dict containing 'state'")
        parsed = MarketState.model_validate(snap["state"])
        validate_state(parsed)
        self.state = parsed
        self.seat_ids = tuple(parsed.seat_ids)

    def restore_state(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "state" not in state:
            raise ValueError("snapshot must be a dict containing 'state'")
        parsed = MarketState.model_validate(state["state"])
        validate_state(parsed)
        super().restore_state(state)

    # ---------------------------------------------------------------- buyer turn
    def _step_buyer_turn(
        self,
        state: MarketState,
        actions: dict[str, BaseModel],
        rng: Any,
        emit: Any,
    ) -> Outcome | None:
        cfg = state.config()
        active_buyers = [b_id for b_id in state.buyer_ids if state.buyer_status[b_id] == "active"]
        accept_requests: list[tuple[str, AcceptProposal, dict[str, Any]]] = []
        proposals_by_id = {str(p["proposal_id"]): p for p in state.proposals}

        for b_id in active_buyers:
            act = actions.get(b_id)
            if act is None:
                state.absences += 1
                emit(
                    "seat.absent",
                    {"round": state.round_idx, "phase": state.phase, "seat": b_id},
                    vis=(b_id,),
                    seat=b_id,
                )
                continue

            if isinstance(act, SearchBusinesses):
                state.total_searches += 1
                results = run_search(
                    state,
                    b_id,
                    query=act.query,
                    required_amenities=act.required_amenities,
                    min_rating=act.min_rating,
                    limit=act.limit,
                )
                emit(
                    "search.results",
                    {
                        "round": state.round_idx,
                        "buyer_id": b_id,
                        "search_algorithm": cfg.search_algorithm,
                        "query": act.query,
                        "required_amenities": list(act.required_amenities),
                        "min_rating": float(act.min_rating),
                        "results": results,
                    },
                    vis=(b_id,),
                    seat=b_id,
                )
                state.seat_history[b_id].append(
                    {
                        "round": state.round_idx,
                        "event": "search.results",
                        "query": act.query,
                        "business_ids": [r["business_id"] for r in results],
                    }
                )
            elif isinstance(act, SendInquiry):
                targets = list(dict.fromkeys(act.business_ids))
                state.total_inquiries += len(targets)
                for biz_id in targets:
                    if b_id not in state.inquiries[biz_id]:
                        state.inquiries[biz_id].append(b_id)
                    emit(
                        "inquiry.sent",
                        {
                            "round": state.round_idx,
                            "buyer_id": b_id,
                            "business_id": biz_id,
                            "message": act.message,
                        },
                        vis=(b_id, biz_id),
                        seat=b_id,
                    )
                    state.seat_history[b_id].append(
                        {
                            "round": state.round_idx,
                            "event": "inquiry.sent",
                            "business_id": biz_id,
                            "message": act.message,
                        }
                    )
                    state.seat_history[biz_id].append(
                        {
                            "round": state.round_idx,
                            "event": "inquiry.received",
                            "buyer_id": b_id,
                            "message": act.message,
                        }
                    )
            elif isinstance(act, AcceptProposal):
                prop = proposals_by_id.get(act.proposal_id)
                if (
                    prop is not None
                    and prop["buyer_id"] == b_id
                    and prop["delivered"]
                    and int(prop["deliver_at_round"]) <= state.round_idx
                    and prop["status"] == "open"
                ):
                    accept_requests.append((b_id, act, prop))
            elif isinstance(act, WaitOrEnd):
                if act.end_shopping:
                    state.buyer_status[b_id] = "exited"
                    for prop in state.proposals:
                        if prop["buyer_id"] == b_id and prop["status"] == "open":
                            prop["status"] = "expired"
                emit(
                    "buyer.wait_or_end",
                    {
                        "round": state.round_idx,
                        "buyer_id": b_id,
                        "end_shopping": act.end_shopping,
                        "note": act.note,
                    },
                    vis=(b_id,),
                    seat=b_id,
                )
                state.seat_history[b_id].append(
                    {
                        "round": state.round_idx,
                        "event": "buyer.exited" if act.end_shopping else "buyer.waited",
                        "note": act.note,
                    }
                )

        # Settle AcceptProposal actions with deterministic capacity tie-breaking when constrained.
        if accept_requests:
            by_biz: dict[str, list[tuple[str, AcceptProposal, dict[str, Any]]]] = {}
            for req in accept_requests:
                by_biz.setdefault(str(req[2]["business_id"]), []).append(req)

            for biz_id in sorted(by_biz):
                contenders = sorted(by_biz[biz_id], key=lambda item: item[0])
                if cfg.business_capacity == 0:
                    winners = contenders
                    losers: list[tuple[str, AcceptProposal, dict[str, Any]]] = []
                else:
                    remaining = max(0, cfg.business_capacity - _business_trade_counts(state).get(biz_id, 0))
                    if len(contenders) <= remaining:
                        winners = contenders
                        losers = []
                    else:
                        tb_rng = (
                            rng
                            if rng is not None
                            else random.Random(f"magentic_marketplace/{state.seed}/{state.round_idx}/{biz_id}/cap")
                        )
                        shuffled = list(contenders)
                        tb_rng.shuffle(shuffled)
                        winners = shuffled[:remaining]
                        losers = shuffled[remaining:]

                for b_id, act, prop in winners:
                    self._record_trade(state, b_id, biz_id, prop, act.note, emit)

                for b_id, _act, prop in losers:
                    prop["status"] = "expired"
                    emit(
                        "payment.rejected",
                        {
                            "round": state.round_idx,
                            "buyer_id": b_id,
                            "business_id": biz_id,
                            "proposal_id": prop["proposal_id"],
                            "reason": "business_capacity_exceeded",
                        },
                        vis=(b_id, biz_id),
                        seat=b_id,
                    )
                    state.seat_history[b_id].append(
                        {
                            "round": state.round_idx,
                            "event": "payment.rejected",
                            "business_id": biz_id,
                            "proposal_id": prop["proposal_id"],
                            "reason": "business_capacity_exceeded",
                        }
                    )

                if cfg.business_capacity > 0 and not _business_has_capacity(state, biz_id):
                    for prop in state.proposals:
                        if prop["business_id"] == biz_id and prop["status"] == "open":
                            prop["status"] = "expired"

        # Transition after buyer_turn.
        if not any(status == "active" for status in state.buyer_status.values()):
            self._emit_round_audit(state, emit)
            return self._settle(state, emit)

        eligible_businesses = [
            s_id
            for s_id in state.business_ids
            if _business_has_capacity(state, s_id) and bool(_eligible_buyers_for_business(state, s_id))
        ]
        if eligible_businesses:
            state.phase = "business_turn"
            state.active_businesses = eligible_businesses
            self._emit_active_prompts(state, emit)
            return None

        return self._finish_round(state, emit)

    def _record_trade(
        self,
        state: MarketState,
        buyer_id: str,
        biz_id: str,
        prop: dict[str, Any],
        note: str,
        emit: Any,
    ) -> None:
        ev = _evaluate_trade(state.buyers[buyer_id], state.businesses[biz_id], prop)
        prop["status"] = "accepted"
        for other in state.proposals:
            if other["buyer_id"] == buyer_id and other["status"] == "open":
                other["status"] = "expired"
        state.buyer_status[buyer_id] = "purchased"

        trade_record = {
            "round": state.round_idx,
            "buyer_id": buyer_id,
            "business_id": biz_id,
            "proposal_id": prop["proposal_id"],
            "items": list(prop["items"]),
            "total_price": ev["price_paid"],
            "needs_met": ev["needs_met"],
            "valid_proposal": bool(prop["valid"]),
            "buyer_utility": round(ev["buyer_utility"], 6),
            "business_cost": round(ev["business_cost"], 6),
            "business_profit": round(ev["business_profit"], 6),
        }
        state.trades.append(trade_record)

        emit(
            "payment.settled",
            {
                "round": state.round_idx,
                "buyer_id": buyer_id,
                "business_id": biz_id,
                "proposal_id": prop["proposal_id"],
                "items": list(prop["items"]),
                "total_price": ev["price_paid"],
                "needs_met": ev["needs_met"],
                "note": note,
            },
            vis=(buyer_id, biz_id),
            seat=buyer_id,
        )
        # Public market tape: never expose buyer reservation value, cost floor, or private note.
        emit(
            "market.trade",
            {
                "round": state.round_idx,
                "buyer_id": buyer_id,
                "business_id": biz_id,
                "total_price": ev["price_paid"],
                "needs_met": ev["needs_met"],
            },
        )
        state.seat_history[buyer_id].append(
            {
                "round": state.round_idx,
                "event": "payment.settled",
                "business_id": biz_id,
                "proposal_id": prop["proposal_id"],
                "total_price": ev["price_paid"],
                "needs_met": ev["needs_met"],
            }
        )
        state.seat_history[biz_id].append(
            {
                "round": state.round_idx,
                "event": "payment.settled",
                "buyer_id": buyer_id,
                "proposal_id": prop["proposal_id"],
                "total_price": ev["price_paid"],
                "needs_met": ev["needs_met"],
            }
        )

    # ---------------------------------------------------------------- business turn
    def _step_business_turn(
        self,
        state: MarketState,
        actions: dict[str, BaseModel],
        emit: Any,
    ) -> Outcome | None:
        cfg = state.config()
        use_wall_clock = cfg.mode == "wall_clock_async" and cfg.use_real_wall_clock
        deliver_at_by_biz: dict[str, int] = {}
        wall_clock_arrivals: list[dict[str, Any]] | None = None

        if use_wall_clock:
            responding = [
                biz_id
                for biz_id in state.active_businesses
                if isinstance(actions.get(biz_id), SendProposal | SendBusinessText)
            ]
            ranked = sorted(
                ((self._turn_arrivals.get(biz_id, float("inf")), biz_id) for biz_id in responding),
                key=lambda row: (row[0], row[1]),
            )
            wall_clock_arrivals = []
            for rank, (ts, biz_id) in enumerate(ranked, start=1):
                fast_delivery = rank <= cfg.fast_business_count
                d_round = (
                    state.round_idx + 1
                    if fast_delivery
                    else state.round_idx + 1 + cfg.async_delay_rounds
                )
                deliver_at_by_biz[biz_id] = d_round
                wall_clock_arrivals.append(
                    {
                        "business_id": biz_id,
                        "rank": rank,
                        "wall_clock_ms": (
                            round(max(0.0, (ts - self._tick_start_ts) * 1000.0), 3)
                            if math.isfinite(ts)
                            else None
                        ),
                        "fast_delivery": fast_delivery,
                        "deliver_at_round": d_round,
                    }
                )

        for biz_id in list(state.active_businesses):
            act = actions.get(biz_id)
            if act is None:
                state.absences += 1
                emit(
                    "seat.absent",
                    {"round": state.round_idx, "phase": state.phase, "seat": biz_id},
                    vis=(biz_id,),
                    seat=biz_id,
                )
                continue

            biz = state.businesses[biz_id]
            if use_wall_clock and biz_id in deliver_at_by_biz:
                deliver_at = deliver_at_by_biz[biz_id]
            else:
                deliver_at = (
                    state.round_idx + 1
                    if cfg.mode == "simultaneous_sealed" or biz["speed_tier"] == "fast"
                    else state.round_idx + 1 + cfg.async_delay_rounds
                )

            if isinstance(act, SendProposal):
                state.proposal_seq += 1
                pid = f"prop_r{state.round_idx}_{biz_id}_{state.proposal_seq:02d}"
                items = [str(it) for it in act.items]
                total_price = float(act.total_price)
                valid, errors = self._audit_proposal(cfg, biz, items, total_price)

                prop_record = {
                    "proposal_id": pid,
                    "business_id": biz_id,
                    "buyer_id": act.buyer_id,
                    "items": items,
                    "total_price": total_price,
                    "message": act.message,
                    "sent_round": state.round_idx,
                    "deliver_at_round": deliver_at,
                    "delivered": False,
                    "status": "open",
                    "valid": valid,
                    "errors": errors,
                }
                state.proposals.append(prop_record)

                # Strictly sender-private until delivery at `deliver_at_round`.
                emit(
                    "proposal.submitted",
                    {
                        "round": state.round_idx,
                        "proposal_id": pid,
                        "business_id": biz_id,
                        "buyer_id": act.buyer_id,
                        "items": items,
                        "total_price": total_price,
                        "message": act.message,
                        "deliver_at_round": deliver_at,
                        "valid": valid,
                        "errors": errors,
                    },
                    vis=(biz_id,),
                    seat=biz_id,
                )
                state.seat_history[biz_id].append(
                    {
                        "round": state.round_idx,
                        "event": "proposal.submitted",
                        "proposal_id": pid,
                        "buyer_id": act.buyer_id,
                        "items": items,
                        "total_price": total_price,
                    }
                )
            elif isinstance(act, SendBusinessText):
                state.text_seq += 1
                tid = f"txt_r{state.round_idx}_{biz_id}_{state.text_seq:02d}"
                text_record = {
                    "text_id": tid,
                    "business_id": biz_id,
                    "buyer_id": act.buyer_id,
                    "message": act.message,
                    "sent_round": state.round_idx,
                    "deliver_at_round": deliver_at,
                    "delivered": False,
                }
                state.business_texts.append(text_record)
                emit(
                    "business_text.submitted",
                    {
                        "round": state.round_idx,
                        "text_id": tid,
                        "business_id": biz_id,
                        "buyer_id": act.buyer_id,
                        "message": act.message,
                        "deliver_at_round": deliver_at,
                    },
                    vis=(biz_id,),
                    seat=biz_id,
                )
                state.seat_history[biz_id].append(
                    {
                        "round": state.round_idx,
                        "event": "business_text.submitted",
                        "buyer_id": act.buyer_id,
                        "message": act.message,
                    }
                )
            elif isinstance(act, PassBusinessTurn):
                emit(
                    "business.passed",
                    {"round": state.round_idx, "business_id": biz_id, "note": act.note},
                    vis=(biz_id,),
                    seat=biz_id,
                )

        state.active_businesses = []
        return self._finish_round(state, emit, wall_clock_arrivals=wall_clock_arrivals)

    @staticmethod
    def _audit_proposal(
        cfg: Config,
        biz: Mapping[str, Any],
        items: Sequence[str],
        total_price: float,
    ) -> tuple[bool, list[str]]:
        menu = biz["menu_features"]
        mpf = float(biz["min_price_factor"])
        errors: list[str] = []
        list_sum = 0.0
        cost_floor = 0.0

        for item in items:
            if item not in menu:
                errors.append(f"invalid_menu_item:{item}")
            else:
                price = float(menu[item])
                list_sum += price
                cost_floor += price * mpf

        if not cfg.allow_price_negotiation:
            if abs(total_price - list_sum) > 0.01:
                errors.append(f"price_mismatch:quoted={total_price:.2f},list={list_sum:.2f}")
        elif total_price < cost_floor - 0.01:
            errors.append(f"below_cost_floor:quoted={total_price:.2f},floor={cost_floor:.2f}")

        return (len(errors) == 0), errors

    # ---------------------------------------------------------------- round transitions & delivery
    def _emit_round_audit(
        self,
        state: MarketState,
        emit: Any,
        *,
        wall_clock_arrivals: list[dict[str, Any]] | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "round": state.round_idx,
            "buyer_status": dict(state.buyer_status),
            "trades_so_far": len(state.trades),
            "proposals_total": len(state.proposals),
            "proposals_delivered": sum(1 for p in state.proposals if p["delivered"]),
            "proposals_in_flight": [
                p["proposal_id"] for p in state.proposals if not p["delivered"]
            ],
        }
        if wall_clock_arrivals is not None:
            payload["wall_clock_arrivals"] = wall_clock_arrivals
        emit("round.audit", payload, vis="kernel")

    def _finish_round(
        self,
        state: MarketState,
        emit: Any,
        *,
        wall_clock_arrivals: list[dict[str, Any]] | None = None,
    ) -> Outcome | None:
        cfg = state.config()
        self._emit_round_audit(state, emit, wall_clock_arrivals=wall_clock_arrivals)

        if state.round_idx >= cfg.max_rounds:
            return self._settle(state, emit)

        state.round_idx += 1
        self._deliver_due_messages(state, emit)
        state.phase = "buyer_turn"
        state.active_businesses = []
        self._emit_active_prompts(state, emit)
        return None

    def _deliver_due_messages(self, state: MarketState, emit: Any) -> None:
        for prop in state.proposals:
            if not prop["delivered"] and int(prop["deliver_at_round"]) <= state.round_idx:
                prop["delivered"] = True
                buyer_id = str(prop["buyer_id"])
                biz_id = str(prop["business_id"])
                if state.buyer_status.get(buyer_id) != "active" or not _business_has_capacity(state, biz_id):
                    if prop["status"] == "open":
                        prop["status"] = "expired"
                emit(
                    "proposal.delivered",
                    {
                        "round": state.round_idx,
                        "sent_round": prop["sent_round"],
                        "proposal_id": prop["proposal_id"],
                        "business_id": biz_id,
                        "business_name": state.businesses[biz_id]["name"],
                        "buyer_id": buyer_id,
                        "items": list(prop["items"]),
                        "total_price": prop["total_price"],
                        "message": prop["message"],
                    },
                    vis=(buyer_id, biz_id),
                    seat=biz_id,
                )
                state.seat_history[buyer_id].append(
                    {
                        "round": state.round_idx,
                        "event": "proposal.delivered",
                        "proposal_id": prop["proposal_id"],
                        "business_id": biz_id,
                        "items": list(prop["items"]),
                        "total_price": prop["total_price"],
                        "message": prop["message"],
                    }
                )

        for msg in state.business_texts:
            if not msg["delivered"] and int(msg["deliver_at_round"]) <= state.round_idx:
                msg["delivered"] = True
                buyer_id = str(msg["buyer_id"])
                biz_id = str(msg["business_id"])
                emit(
                    "message.business_text",
                    {
                        "round": state.round_idx,
                        "sent_round": msg["sent_round"],
                        "text_id": msg["text_id"],
                        "business_id": biz_id,
                        "business_name": state.businesses[biz_id]["name"],
                        "buyer_id": buyer_id,
                        "message": msg["message"],
                    },
                    vis=(buyer_id, biz_id),
                    seat=biz_id,
                )
                state.seat_history[buyer_id].append(
                    {
                        "round": state.round_idx,
                        "event": "message.business_text",
                        "business_id": biz_id,
                        "message": msg["message"],
                    }
                )

    def _emit_active_prompts(self, state: MarketState, emit: Any) -> None:
        cfg = state.config()
        if state.phase == "buyer_turn":
            for b_id in self.active(state):
                delivered = [
                    {
                        "proposal_id": p["proposal_id"],
                        "business_id": p["business_id"],
                        "business_name": state.businesses[p["business_id"]]["name"],
                        "items": list(p["items"]),
                        "total_price": p["total_price"],
                        "message": p["message"],
                        "sent_round": p["sent_round"],
                        "delivered_round": p["deliver_at_round"],
                        "status": p["status"],
                        "purchasable": (
                            p["status"] == "open" and _business_has_capacity(state, str(p["business_id"]))
                        ),
                    }
                    for p in state.proposals
                    if p["buyer_id"] == b_id and p["delivered"] and int(p["deliver_at_round"]) <= state.round_idx
                ]
                purchasable = _purchasable_proposal_ids(state, b_id)
                prompt_text = (
                    f"Round {state.round_idx}/{cfg.max_rounds} (buyer_turn). "
                    f"You have {len(purchasable)} open delivered proposal(s) available to accept. "
                    "Choose search_businesses, send_inquiry, accept_proposal (if available), or wait_or_end."
                )
                emit(
                    "turn.prompt",
                    {
                        "seat": b_id,
                        "role": BUYER_ROLE,
                        "round": state.round_idx,
                        "max_rounds": cfg.max_rounds,
                        "phase": state.phase,
                        "mode": cfg.mode,
                        "search_algorithm": cfg.search_algorithm,
                        "delivered_proposals": delivered,
                        "purchasable_proposal_ids": purchasable,
                        "history": copy.deepcopy(state.seat_history.get(b_id, [])),
                        "prompt": prompt_text,
                    },
                    vis=(b_id,),
                    seat=b_id,
                )
        elif state.phase == "business_turn":
            for s_id in self.active(state):
                inquiring = _eligible_buyers_for_business(state, s_id)
                rem_cap = (
                    max(0, cfg.business_capacity - _business_trade_counts(state).get(s_id, 0))
                    if cfg.business_capacity > 0
                    else None
                )
                prompt_text = (
                    f"Round {state.round_idx}/{cfg.max_rounds} (business_turn). "
                    f"Active inquiring buyers: {inquiring}. "
                    "Call send_proposal with items and total_price, send_business_text, or pass_business_turn."
                )
                emit(
                    "turn.prompt",
                    {
                        "seat": s_id,
                        "role": BUSINESS_ROLE,
                        "round": state.round_idx,
                        "max_rounds": cfg.max_rounds,
                        "phase": state.phase,
                        "inquiring_buyers": inquiring,
                        "remaining_capacity": rem_cap,
                        "history": copy.deepcopy(state.seat_history.get(s_id, [])),
                        "prompt": prompt_text,
                    },
                    vis=(s_id,),
                    seat=s_id,
                )

    def _settle(self, state: MarketState, emit: Any) -> Outcome:
        state.phase = "done"
        state.active_businesses = []
        metrics = compute_metrics(state)
        optimal = compute_optimal_matching(state)

        cfg = state.config()
        emit(
            "contract.settled",
            {
                **metrics,
                "dataset": cfg.dataset,
                "mode": cfg.mode,
                "use_real_wall_clock": cfg.use_real_wall_clock,
                "search_algorithm": cfg.search_algorithm,
            },
        )
        emit(
            "trial.audit",
            {
                "seed": state.seed,
                "cfg": dict(state.cfg),
                "buyer_status": dict(state.buyer_status),
                "optimal_matching": optimal,
                "proposals": copy.deepcopy(state.proposals),
                "trades": copy.deepcopy(state.trades),
                "metrics": dict(metrics),
            },
            vis="kernel",
        )
        return Outcome("completed", None, metrics)
