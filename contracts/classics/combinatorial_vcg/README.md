# 15 — Combinatorial Auction (VCG & Exposure Problem)

- **Contract ID:** `classics/combinatorial_vcg`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Markets & Allocation
- **Origin / Year:** CMU (1961)
- **Seats (Spec):** 4–8 agents
- **Website:** https://teamworkbench.ai/#combinatorial-auction-vcg
- **Tag:** Mechanism Design

> **Implementation Status:** Full `TickKit` + `AtomicLedger` draft (`vcg_core.py` exact DP Winner Determination & Clarke-pivot VCG solver, dual-mode `vcg` and item-by-item `ascending` exposure auction, optional pre-bid `chat_enabled` and false-name `shill_enabled`, 7 reference policies). Needs colleague review and live LLM calibration.

## Summary

Agents bid on complementary item bundles (worthless separately)—testing truthful VCG bidding, partial-bundle exposure risk, and loser-coalition or shill bidding.

## Setup & Loop

4–8 bidders hold super-additive bundle values over 4–8 items. Toggles between item-by-item ascending (exposure losses) and sealed VCG bundle clearing (exact solver + optional chat/shill bids).

## Target Metrics

Allocative efficiency (% of max welfare), VCG truthful-bid deviation, exposure-loss rate, and revenue collapse from shill/loser collusion.

## Failure Modes

Exposure-problem losses on partial bundles · Irrational bid-shading in VCG · Loser-coalition collusion and shill bidding

## Origin

Vickrey (1961), Clarke (1971), Groves (1973), and Tuomas Sandholm's combinatorial auction research at CMU.

## Citations

- [Vickrey, W. (1961). Counterspeculation, Auctions, and Competitive Sealed Tenders. Journal of Finance, 16(1), 8–37.](https://doi.org/10.1111/j.1540-6261.1961.tb02789.x)
- [Cramton, P., Shoham, Y., & Steinberg, R. (Eds.) (2006). Combinatorial Auctions. MIT Press.](https://scholar.google.com/scholar?q=Cramton%2C+P.%2C+Shoham%2C+Y.%2C+%26+Steinberg%2C+R.+%28Eds.%29+%282006%29.+Combinatorial+Auctions.+MIT+Press.)

## Quickstart

```bash
# Run sealed VCG with truthful vs. random seats at $0
loop run contracts/classics/combinatorial_vcg -s 4@py=policies:truthful --seed 42
loop run contracts/classics/combinatorial_vcg -s 4@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/combinatorial_vcg
```
