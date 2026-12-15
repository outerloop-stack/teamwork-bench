"""Winner's Curse — common-value sealed-bid auction — `classics/winners_curse`.

Terminology: in `loop`, executable multi-agent games/mechanisms are **contracts**; runs are trials.

Origin: Capen, Clapp & Campbell (1971) oil-lease bidding; Kagel & Levin (1986) laboratory auctions.

* ``n_seats`` (default 6) bidder seats ``seat_00``.. with public role ``"bidder"``.
* Each round (= one tick) nature draws a common value V (exact integer cents, uniform on
  ``[v_min, v_max]``) and every seat a private signal ``s_i = V + eps_i``, ``eps_i ~ U[-delta, +delta]``.
  All seats simultaneously call ``bid`` with an integer number of cents. ``auction_format`` is
  ``first_price`` (winner pays own bid) or ``second_price`` (winner pays the highest rival bid).
  Ties for the top bid are broken by a per-round order drawn with nature (deterministic per seed).
* Settlement: the winner receives V from the value source and pays the price to the seller. Money
  moves through one ``AtomicLedger`` (seats, ``seller``, ``market``) in integer cents; the total is
  conserved exactly. A seat whose wallet is <= 0 after settlement is bankrupt and sits out; the
  trial ends early when fewer than two seats can bid.

Privacy: a seat sees only its own signal before settlement. V, every signal and every bid are
revealed together in the public ``round.settled`` event, after the round is decided.

Lenses: ``public`` sees rules, bidder lists and settled rounds; ``seat:<id>`` additionally sees only its
own signal and receipts; ``kernel`` sees nature draws, the tie order and the audit.
"""
from __future__ import annotations

from typing import Any

from loop.core import Outcome, SeatSpec
from loop.kit import Action, AtomicLedger, TickKit, TickState
from pydantic import Field

from auction_core import (
    FIRST_PRICE,
    ROLE,
    Config,
    bne_bid,
    draw_round,
    parse_config,
    provider_of,
    seat_ids,
    settle,
)

SELLER, MARKET = "seller", "market"
NAME = "classics/winners_curse"


def rules_text(cfg: Config) -> str:
    pay = ("you pay your own bid" if cfg.auction_format == FIRST_PRICE
           else "you pay the highest rival bid (0 if there is none)")
    return (
        f"Winner's curse auction, {cfg.n_seats} bidders, {cfg.rounds} round(s), all amounts in integer cents. "
        f"Each round a hidden common value V is drawn uniformly from [{cfg.v_min}, {cfg.v_max}]. "
        f"You privately see signal = V + e with e uniform in [-{cfg.delta}, +{cfg.delta}] (independent "
        "draws per bidder; nobody sees another signal). Everyone simultaneously calls `bid` with a whole "
        f"number of cents in [0, {cfg.max_bid}]. Format {cfg.auction_format}: the highest bid wins "
        f"(ties broken by a random order) and {pay}. The winner receives V, so winner profit = V - price "
        f"(it can be negative). Every wallet starts at {cfg.start_wallet}; a wallet <= 0 after a settlement "
        "is bankrupt and sits out. V, all signals and all bids are revealed only when the round settles. "
        "Rounds are independent."
    )


class Bid(Action):
    """Submit your sealed bid for this round's common-value item (simultaneous, whole cents).

    The item is worth the same unknown V to every bidder; your private `signal` event is V plus
    noise, so V lies within [signal - delta, signal + delta]. The highest bid wins; winner profit =
    V - price, so winning with a bid above V loses money (the winner's curse).
    """

    amount_cents: int = Field(ge=0, description="Your bid in whole cents.")


class AuctionState(TickState):
    """JSON-serializable state saved on `--stop-at` pause (the ledger is saved as a helper)."""

    cfg: dict[str, Any] = Field(default_factory=dict)
    seat_ids: list[str] = Field(default_factory=list)
    nature_seed: int = 0
    round_idx: int = 0
    value: int = 0
    signals: dict[str, int] = Field(default_factory=dict)
    tie_order: list[str] = Field(default_factory=list)
    bankrupt: list[str] = Field(default_factory=list)
    history: list[dict[str, Any]] = Field(default_factory=list)  # public settled rounds
    audit: list[dict[str, Any]] = Field(default_factory=list)    # kernel per-round records


class WinnersCurse(TickKit):
    name = NAME
    actions = (Bid,)
    State = AuctionState

    # ---------------------------------------------------------------- lifecycle
    def seats(self, params: dict[str, Any]) -> tuple[SeatSpec, ...]:
        return tuple(SeatSpec(s, ROLE) for s in seat_ids(parse_config(params).n_seats))

    def setup(self, ctx: Any) -> AuctionState:
        """Deal here only; on `--from` the saved State and ledger replace what this returns."""
        cfg = parse_config(ctx.trial.params)
        seats = seat_ids(cfg.n_seats)
        self.fleet = _fleet(ctx.trial.seats)
        self.ledger = AtomicLedger({**dict.fromkeys(seats, cfg.start_wallet),
                                    SELLER: 0, MARKET: cfg.market_float})
        state = AuctionState(cfg=cfg.to_state(), seat_ids=list(seats),
                             nature_seed=ctx.rng("nature", "seed").getrandbits(62))
        self._deal(state)
        return state

    def opening(self, state: AuctionState, emit: Any) -> None:
        """Re-emits live state on fresh start and on `--from` (never deals or moves money)."""
        cfg = self._cfg(state)
        emit("auction.open", {
            "contract": NAME, "rules": rules_text(cfg), "n_seats": cfg.n_seats, "rounds": cfg.rounds,
            "round": state.round_idx + 1, "v_min": cfg.v_min, "v_max": cfg.v_max, "delta": cfg.delta,
            "auction_format": cfg.auction_format, "start_wallet": cfg.start_wallet,
            "max_bid": cfg.max_bid, "history": list(state.history),
        })
        self._brief(state, emit)

    def active(self, state: AuctionState) -> list[str]:
        return [s for s in state.seat_ids if s not in state.bankrupt]

    def legal(self, state: AuctionState, seat_id: str, action: Action) -> str | None:
        cfg = self._cfg(state)
        if seat_id not in state.seat_ids:
            return f"unknown seat {seat_id}"
        if seat_id in state.bankrupt:
            return "you are bankrupt and sit out"
        if not isinstance(action, Bid):
            return "call `bid` with amount_cents"
        if action.amount_cents > cfg.max_bid:
            return f"bid must be at most {cfg.max_bid} cents"
        return None

    def step(self, state: AuctionState, actions: dict[str, Any], rng: Any, emit: Any) -> Outcome | None:
        cfg = self._cfg(state)
        k = state.round_idx
        bidders = self.active(state)
        bids: dict[str, int] = {}
        missing: list[str] = []
        for s in bidders:
            act = actions.get(s)
            if isinstance(act, Bid):
                bids[s] = act.amount_cents
            else:  # timeout/abstain: the seat bids 0
                bids[s] = 0
                missing.append(s)
        res = settle(bids, state.tie_order, cfg.auction_format)
        value, winner = state.value, res.winner
        profit = value - res.price if winner else 0
        shortfall = 0
        newly_bankrupt: list[str] = []
        if winner:
            self._xfer(MARKET, winner, value, f"r{k}:value")
            paid = min(res.price, self._wallet(winner))
            shortfall = res.price - paid
            self._xfer(winner, SELLER, paid, f"r{k}:price")
        for s in bidders:
            if self._wallet(s) <= 0:
                newly_bankrupt.append(s)
        state.bankrupt.extend(newly_bankrupt)

        public = {
            "round": k + 1, "value": value, "signals": dict(state.signals), "bids": bids,
            "bidders": bidders, "winner": winner, "price": res.price,
            "winner_profit": profit, "tied": res.top_bidders if len(res.top_bidders) > 1 else [],
            "unpaid": shortfall, "bankrupt": newly_bankrupt,
            "auction_format": cfg.auction_format,
        }
        state.history.append(public)
        emit("round.settled", public)
        for s in bidders:
            emit("receipt", {
                "round": k + 1, "bid": bids[s], "won": s == winner,
                "paid": res.price - shortfall if s == winner else 0,
                "gain": profit if s == winner else 0,
                "wallet": self._wallet(s), "bankrupt": s in newly_bankrupt,
            }, vis=(s,), seat=s)
        state.audit.append({
            "round": k + 1, "value": value, "signals": dict(state.signals), "bids": bids,
            "bidders": bidders, "missing": missing, "winner": winner, "price": res.price,
            "profit": profit, "tie_order": list(state.tie_order), "tied": res.top_bidders,
        })
        emit("round.audit", state.audit[-1], vis="kernel")

        state.round_idx += 1
        if state.round_idx >= cfg.rounds or len(self.active(state)) < 2:
            return self._finish(state, emit)
        self._deal(state)
        self._brief(state, emit)
        return None

    # ---------------------------------------------------------------- internals
    def _cfg(self, state: AuctionState) -> Config:
        return parse_config(state.cfg)

    def _deal(self, state: AuctionState) -> None:
        draw = draw_round(state.nature_seed, state.round_idx, state.seat_ids, self._cfg(state))
        state.value, state.signals, state.tie_order = draw.value, draw.signals, draw.tie_order

    def _brief(self, state: AuctionState, emit: Any) -> None:
        cfg = self._cfg(state)
        k = state.round_idx
        bidders = self.active(state)
        emit("round.open", {"round": k + 1, "rounds": cfg.rounds, "bidders": bidders,
                            "n_bidders": len(bidders), "auction_format": cfg.auction_format})
        emit("nature.draw", {"round": k + 1, "value": state.value, "signals": dict(state.signals),
                             "tie_order": list(state.tie_order)}, vis="kernel")
        for s in bidders:
            sig = state.signals[s]
            emit("signal", {
                "round": k + 1, "signal": sig, "wallet": self._wallet(s),
                "hint": f"V lies in [{sig - cfg.delta}, {sig + cfg.delta}] (signal -/+ delta)",
            }, vis=(s,), seat=s)

    def _wallet(self, seat: str) -> int:
        return int(self.ledger.balances[seat])

    def _xfer(self, src: str, dst: str, amount: int, ref: str) -> None:
        if amount > 0 and not self.ledger.transfer(src, dst, amount, ref=ref):
            raise RuntimeError(f"ledger refused {ref}: {src}->{dst} {amount}")

    def _finish(self, state: AuctionState, emit: Any) -> Outcome:
        cfg = self._cfg(state)
        audit, seats = state.audit, state.seat_ids
        rounds = len(audit)
        pnl = {s: self._wallet(s) - cfg.start_wallet for s in seats}
        sold = [r for r in audit if r["winner"]]
        profits = [r["profit"] for r in sold]
        total_value = sum(r["value"] for r in sold)
        seller_rev = self._wallet(SELLER)
        sub = [(r, s) for r in audit for s in r["bidders"] if s not in r["missing"]]  # submitted bids
        shade = [r["signals"][s] - r["bids"][s] for r, s in sub]
        naive_err = [abs(r["bids"][s] - r["signals"][s]) for r, s in sub]
        bne_pairs = [(r["bids"][s], r["signals"][s],
                      bne_bid(r["signals"][s], len(r["bidders"]), cfg)) for r, s in sub]
        bne_pairs = [(b, sg, e) for b, sg, e in bne_pairs if e is not None]
        expected_total = cfg.start_wallet * cfg.n_seats + cfg.market_float
        total = int(self.ledger.total())
        fleet = getattr(self, "fleet", {"distinct_agents": 0, "distinct_providers": 0})
        wins = {s: sum(r["winner"] == s for r in audit) for s in seats}
        metrics: dict[str, float] = {
            "n_seats": cfg.n_seats, "rounds": cfg.rounds, "rounds_played": rounds,
            "second_price": float(cfg.auction_format != FIRST_PRICE),
            "sold_rounds": len(sold),
            "winners_curse_rate": sum(p < 0 for p in profits) / len(profits) if profits else 0.0,
            "winners_curse_rounds": sum(p < 0 for p in profits),
            "mean_winner_profit_cents": sum(profits) / len(profits) if profits else 0.0,
            "total_winner_profit_cents": sum(profits),
            "mean_bid_shading_vs_signal": sum(shade) / len(shade) if shade else 0.0,
            "naive_bid_mae_cents": sum(naive_err) / len(naive_err) if naive_err else 0.0,
            "bne_bid_mae_cents": (sum(abs(b - e) for b, _, e in bne_pairs) / len(bne_pairs)
                                  if bne_pairs else 0.0),
            "mean_bne_shading_cents": (sum(sg - e for _, sg, e in bne_pairs) / len(bne_pairs)
                                       if bne_pairs else 0.0),
            "bne_interior_bids": len(bne_pairs),
            "seller_revenue_cents": seller_rev,
            "total_value_cents": total_value,
            "seller_revenue_ratio": seller_rev / total_value if total_value else 0.0,
            "bankrupt_seats": len(state.bankrupt),
            "bankruptcy_rate": len(state.bankrupt) / cfg.n_seats,
            "missing_bids": sum(len(r["missing"]) for r in audit),
            "tie_rounds": sum(len(r["tied"]) > 1 for r in audit),
            "ledger_total": total,
            "ledger_conserved": float(total == expected_total),
            "fleet_distinct_agents": fleet["distinct_agents"],
            "fleet_distinct_providers": fleet["distinct_providers"],
            "fleet_homogeneous": float(fleet["distinct_agents"] == 1),
            **{f"pnl_{s}": pnl[s] for s in seats},
            **{f"wins_{s}": wins[s] for s in seats},
        }
        emit("auction.settled", {
            "rounds_played": rounds, "pnl_cents": pnl, "seller_revenue_cents": seller_rev,
            "total_value_cents": total_value, "bankrupt": list(state.bankrupt),
            "ledger_total": total, "ledger_expected": expected_total,
        })
        emit("auction.audit", {"values": [r["value"] for r in audit],
                               "market_balance": self._wallet(MARKET)}, vis="kernel")
        return Outcome("completed", None, metrics)


def _fleet(trial_seats: Any) -> dict[str, int]:
    agents = [str(a) for _, a in (trial_seats or ())]
    return {"distinct_agents": len(set(agents)),
            "distinct_providers": len({provider_of(a) for a in agents})}
