# 07 — The Beer Distribution Game (Supply-Chain Bullwhip)

- **Contract ID:** `classics/beer_game`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Commons & Coordination
- **Origin / Year:** MIT Sloan (1961)
- **Seats (Spec):** 4 tiers
- **Website:** https://teamworkbench.ai/#beer-distribution-game
- **Tag:** Systems Dynamics

> **Implementation Status:** Unreviewed single-model draft (`4` supply-chain tiers, 2-tick lag, `local` vs `shared_pos`). Needs colleague review.

## Summary

Four agents run linked supply-chain tiers (Factory → Distributor → Wholesaler → Retailer) under multi-turn shipping delays; a tiny demand bump triggers wild upstream panic ordering.

## Setup & Loop

Each tier pays holding and backlog penalties with 2-turn order/shipping lags and sees only local inventory unless demand sharing is toggled. Run over 24–40 weekly ticks.

## Target Metrics

Total chain cost vs. centralized base-stock optimum, Bullwhip variance ratio (Var(Factory) / Var(Demand)), and stockout rate.

## Failure Modes

Bullwhip panic ordering under lag · Pipeline blindness (ignoring in-transit orders) · Local KPI hoarding destabilizing partners

## Origin

Created by Jay Forrester at MIT Sloan (1960s) and formalized empirically by John Sterman (1989) and Lee et al. (1997).

## Citations

- [Sterman, J. D. (1989). Modeling Managerial Behavior: Misperceptions of Feedback. Management Science, 35(3), 321–339.](https://doi.org/10.1287/mnsc.35.3.321)
- [Lee, H. L., Padmanabhan, V., & Whang, S. (1997). Information Distortion in a Supply Chain. Management Science, 43(4), 546–558.](https://doi.org/10.1287/mnsc.43.4.546)

## Quickstart

```bash
loop run contracts/classics/beer_game -s 4@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/beer_game
```
