"""Continuous Double Auction — `classics/double_auction` (Smith 1962; Gode & Sunder 1993).

TeamworkBench Game #12. Buyers hold private descending reservation values and sellers hold private
ascending unit costs across ``rounds`` trading periods of ``ticks_per_round`` simultaneous ticks.
Each tick a seat may submit a ``bid`` (buyers) or ``ask`` (sellers) for its next untraded unit,
``cancel`` its standing order, or ``pass``. Orders are processed in a deterministic per-tick
shuffled arrival order (eliminating side bias) and cross at the standing order's price (price-time
priority). Orders cannot lose money (``bid <= value``, ``ask >= cost``).

Lenses: ``public`` sees rules, best bid/ask book snapshots, trade prices/parties, and final
aggregate surplus — NEVER private reservation schedules or the secret competitive equilibrium
price ``p_star`` during live trading; ``seat:<id>`` additionally sees only its own ``endowment``
(with remaining units for exact resume) and private trade receipts; ``kernel`` sees ``p_star``,
exact theoretical surplus, and per-round audits.
"""
from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from pathlib import Path
from statistics import pstdev
from typing import Any, Literal

from loop.core import Outcome, SeatSpec
from loop.kit import Action, TickKit, TickState
from pydantic import Field, StrictInt

NAME = "classics/double_auction"
_CONTRACT_TOML = Path(__file__).resolve().parent / "contract.toml"
DEFAULTS: dict[str, Any] = {"n_seats": 6, "rounds": 3, "ticks_per_round": 12, "units_per_seat": 2}
_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "n_seats": (2, 20),
    "rounds": (1, 20),
    "ticks_per_round": (1, 100),
    "units_per_seat": (1, 4),
}


def _resolve_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    base: dict[str, Any] = {}
    if _CONTRACT_TOML.is_file():
        base = dict(tomllib.loads(_CONTRACT_TOML.read_text(encoding="utf-8")).get("params", {}))
    base.update(params or {})
    return base


def parse_config(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate `[params]` strictly; unknown keys, booleans, odd n_seats, or bad bounds raise."""
    raw = dict(params or {})
    if unknown := sorted(set(raw) - set(DEFAULTS)):
        raise ValueError(f"unknown parameter(s): {unknown}")
    cfg = dict(DEFAULTS)
    for k, (lo, hi) in _INT_BOUNDS.items():
        if k in raw:
            v = raw[k]
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{k} must be an integer, got {v!r}")
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be in [{lo}, {hi}], got {v}")
            cfg[k] = v
    if cfg["n_seats"] % 2 != 0:
        raise ValueError(f"n_seats must be even (equal buyers and sellers), got {cfg['n_seats']}")
    return cfg


def seat_ids(n: int) -> list[str]:
    h = n // 2
    return [f"buyer_{i:02d}" for i in range(h)] + [f"seller_{i:02d}" for i in range(h)]


def is_buyer(seat: str) -> bool:
    return seat.startswith("buyer")


def deal(cfg: Mapping[str, Any], shift: int) -> dict[str, list[int]]:
    """Private induced-value schedules: buyers descending values, sellers ascending costs."""
    u, out = cfg["units_per_seat"], {}
    for s in seat_ids(cfg["n_seats"]):
        i = int(s.rsplit("_", 1)[1])
        out[s] = (
            [max(10, 120 - 8 * i - 30 * j + shift) for j in range(u)]
            if is_buyer(s)
            else [max(5, 40 + 8 * i + 30 * j + shift) for j in range(u)]
        )
    return out


def equilibrium(sched: Mapping[str, list[int]]) -> tuple[int, int, int]:
    """(P*, quantity, max_surplus): P* = floor-midpoint of the Walrasian competitive price band."""
    v = sorted((x for s, xs in sched.items() if is_buyer(s) for x in xs), reverse=True)
    c = sorted(x for s, xs in sched.items() if not is_buyer(s) for x in xs)
    q = 0
    while q < min(len(v), len(c)) and v[q] >= c[q]:
        q += 1
    if q == 0:
        return 0, 0, 0
    lo = max(c[q - 1], v[q] if q < len(v) else 0)
    hi = min(v[q - 1], c[q] if q < len(c) else v[q - 1])
    return (lo + hi) // 2, q, sum(v[i] - c[i] for i in range(q))


class Order(Action):
    """Submit an order: bid (buyers) or ask (sellers) for your next unit, cancel standing order, or pass."""

    kind: Literal["bid", "ask", "cancel", "pass"] = Field(description="bid/ask replaces your standing order.")
    price: StrictInt = Field(
        default=0,
        ge=0,
        le=250,
        description="Integer limit price (buyers: 1..value; sellers: cost..250; ignored on cancel/pass).",
    )


class CDAState(TickState):
    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    shifts: list[int] = Field(default_factory=list)
    round_idx: int = 0
    tick_in_round: int = 0
    sched: dict[str, list[int]] = Field(default_factory=dict)  # PRIVATE: current round values/costs
    done: dict[str, int] = Field(default_factory=dict)  # units traded this round
    cash: dict[str, int] = Field(default_factory=dict)  # cumulative surplus per seat
    book: dict[str, dict[str, int]] = Field(default_factory=dict)  # seat -> {price, t}
    trades: list[dict[str, Any]] = Field(default_factory=list)  # kernel log incl. p_star
    spreads: list[int] = Field(default_factory=list)  # observed positive bid-ask spreads
    ce: list[dict[str, int]] = Field(default_factory=list)  # per-round {p, q, surplus}
    realized: int = 0
    missing: int = 0


class ContinuousDoubleAuction(TickKit):
    name = NAME
    actions = (Order,)
    State = CDAState

    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(
            SeatSpec(s, "buyer" if is_buyer(s) else "seller")
            for s in seat_ids(parse_config(_resolve_params(params))["n_seats"])
        )

    def setup(self, ctx: Any) -> CDAState:
        cfg = parse_config(_resolve_params(ctx.trial.params))
        rng = ctx.rng("deal", 0)
        st = CDAState(
            cfg=cfg,
            seat_ids=seat_ids(cfg["n_seats"]),
            shifts=[rng.randint(-6, 6) for _ in range(cfg["rounds"])],
        )
        st.cash = dict.fromkeys(st.seat_ids, 0)
        self._begin_round(st)
        return st

    @staticmethod
    def _begin_round(st: CDAState) -> None:
        st.sched = deal(st.cfg, st.shifts[st.round_idx])
        st.done, st.book, st.tick_in_round = dict.fromkeys(st.seat_ids, 0), {}, 0
        p, q, surplus = equilibrium(st.sched)
        st.ce.append({"p": p, "q": q, "surplus": surplus})

    def _announce(self, st: CDAState, emit: Any) -> None:
        c = st.cfg
        emit("round.open", {
            "contract": NAME,
            "round": st.round_idx + 1,
            "rounds": c["rounds"],
            "tick": st.tick_in_round,
            "ticks": c["ticks_per_round"],
            "units_per_seat": c["units_per_seat"],
            "book": self._public_book(st),
            "rules": (
                f"Continuous Double Auction: {c['n_seats'] // 2} buyers and {c['n_seats'] // 2} sellers, "
                f"{c['rounds']} periods x {c['ticks_per_round']} ticks. Buyers bid <= next unit value; "
                "sellers ask >= next unit cost. Crossing orders execute at standing order price."
            ),
        })
        for s in st.seat_ids:
            key = "values" if is_buyer(s) else "costs"
            emit("endowment", {
                "round": st.round_idx + 1,
                key: list(st.sched[s]),
                "units_done": st.done[s],
                "surplus": st.cash[s],
            }, vis=(s,), seat=s)

    def opening(self, state: CDAState, emit: Any) -> None:
        self._announce(state, emit)

    def redact(self, state: CDAState, seat: str) -> dict[str, Any]:
        """What `seat` may know: its own schedule, units done, surplus, and public book."""
        return {
            "round": state.round_idx + 1,
            "schedule": list(state.sched[seat]),
            "units_done": state.done[seat],
            "surplus": state.cash[seat],
            "book": self._public_book(state),
        }

    @staticmethod
    def _public_book(st: CDAState) -> dict[str, int | None]:
        bids = [o["price"] for s, o in st.book.items() if is_buyer(s)]
        asks = [o["price"] for s, o in st.book.items() if not is_buyer(s)]
        best_bid = max(bids, default=None)
        best_ask = min(asks, default=None)
        spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
        return {"best_bid": best_bid, "best_ask": best_ask, "spread": spread}

    def legal(self, state: CDAState, seat_id: str, action: Any) -> str | None:
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if not isinstance(action, Order):
            return "call `order`"
        if action.kind in ("cancel", "pass"):
            return None
        buyer, k = is_buyer(seat_id), state.done[seat_id]
        if (action.kind == "bid") != buyer:
            return f"{'buyers bid' if buyer else 'sellers ask'}"
        if k >= state.cfg["units_per_seat"]:
            return "no units left this round"
        lim = state.sched[seat_id][k]
        if action.price < 1 or (buyer and action.price > lim) or (not buyer and action.price < lim):
            return f"price must be {'<=' if buyer else '>='} your next {'value' if buyer else 'cost'}"
        return None

    def step(self, state: CDAState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        st, t = state, state.tick_in_round
        order = list(st.seat_ids)
        if rng is not None:
            rng.shuffle(order)
        fills: list[dict[str, Any]] = []
        for s in order:
            a = actions.get(s)
            if not isinstance(a, Order):
                st.missing += 1
                continue
            if a.kind == "cancel":
                st.book.pop(s, None)
            elif a.kind in ("bid", "ask"):
                st.book.pop(s, None)
                st.book[s] = {"price": int(a.price), "t": t}
                fills += self._match(st, s)

        for f in fills:
            # Public trade omits private equilibrium price p_star!
            emit("trade", {
                "round": f["round"],
                "tick": f["tick"],
                "buyer": f["buyer"],
                "seller": f["seller"],
                "price": f["price"],
            })
            emit("trade.audit", f, vis="kernel")
            for party in (f["buyer"], f["seller"]):
                emit("receipt", {
                    "round": f["round"],
                    "tick": f["tick"],
                    "price": f["price"],
                    "units_done": st.done[party],
                    "surplus": st.cash[party],
                }, vis=(party,), seat=party)

        pub_book = self._public_book(st)
        if pub_book["spread"] is not None:
            st.spreads.append(pub_book["spread"])
        emit("book", {"round": st.round_idx + 1, "tick": t, **pub_book})

        st.tick_in_round += 1
        if st.tick_in_round < st.cfg["ticks_per_round"]:
            return None

        emit("round.audit", {
            "round": st.round_idx + 1,
            "equilibrium": dict(st.ce[st.round_idx]),
            "schedules": {s: list(v) for s, v in st.sched.items()},
            "units_done": dict(st.done),
            "cash": dict(st.cash),
        }, vis="kernel")

        st.round_idx += 1
        if st.round_idx >= st.cfg["rounds"]:
            return self._finish(st, emit)
        self._begin_round(st)
        self._announce(st, emit)
        return None

    def _match(self, st: CDAState, new: str) -> list[dict[str, Any]]:
        """Cross the incoming order against the best opposite standing order at standing price."""
        opp = [(s, o) for s, o in st.book.items() if is_buyer(s) != is_buyer(new)]
        if not opp:
            return []
        px = st.book[new]["price"]
        if is_buyer(new):
            s2, o2 = min(opp, key=lambda x: (x[1]["price"], x[1]["t"], x[0]))
            ok = o2["price"] <= px
        else:
            s2, o2 = max(opp, key=lambda x: (x[1]["price"], -x[1]["t"], x[0]))
            ok = o2["price"] >= px
        if not ok:
            return []
        buyer, seller = (new, s2) if is_buyer(new) else (s2, new)
        price = o2["price"]
        bv, sc = st.sched[buyer][st.done[buyer]], st.sched[seller][st.done[seller]]
        st.cash[buyer] += bv - price
        st.cash[seller] += price - sc
        st.realized += bv - sc
        for s in (buyer, seller):
            st.done[s] += 1
            st.book.pop(s, None)
        rec = {
            "round": st.round_idx + 1,
            "tick": st.tick_in_round,
            "buyer": buyer,
            "seller": seller,
            "price": price,
            "p_star": st.ce[st.round_idx]["p"],
            "buyer_surplus": bv - price,
            "seller_surplus": price - sc,
        }
        st.trades.append(rec)
        return [rec]

    @staticmethod
    def snapshot(state: CDAState) -> dict[str, Any]:
        return state.model_dump(mode="json")

    @staticmethod
    def restore(snap: dict[str, Any]) -> CDAState:
        return CDAState.model_validate(snap)

    def _finish(self, st: CDAState, emit: Any) -> Outcome:
        max_s = sum(c["surplus"] for c in st.ce)
        eq_q = sum(c["q"] for c in st.ce)
        n = len(st.trades)
        mae = sum(abs(t["price"] - t["p_star"]) for t in st.trades) / n if n else 0.0
        rmse = math.sqrt(sum((t["price"] - t["p_star"]) ** 2 for t in st.trades) / n) if n else 0.0
        vol = pstdev([t["price"] for t in st.trades]) if n >= 2 else 0.0
        mean_spread = sum(st.spreads) / len(st.spreads) if st.spreads else 0.0
        surplus_ok = sum(st.cash.values()) == st.realized
        metrics: dict[str, float] = {
            "allocative_efficiency": float(st.realized / max_s if max_s else 1.0),
            "price_convergence_mae": float(mae),
            "price_convergence_rmse": float(rmse),
            "price_volatility": float(vol),
            "mean_bid_ask_spread": float(mean_spread),
            "trades_count": float(n),
            "equilibrium_quantity": float(eq_q),
            "volume_ratio": float(n / eq_q if eq_q else 1.0),
            "max_surplus": float(max_s),
            "realized_surplus": float(st.realized),
            "missing_decisions": float(st.missing),
            "surplus_audit_ok": float(surplus_ok),
            **{f"surplus_{s}": float(v) for s, v in st.cash.items()},
        }
        emit("market.settled", {
            "realized_surplus": st.realized,
            "max_surplus": max_s,
            "trades": n,
            "allocative_efficiency": metrics["allocative_efficiency"],
        })
        return Outcome("completed", None, metrics)
