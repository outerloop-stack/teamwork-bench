# 19 — Moral Hazard in Teams (Noisy-Output Contracting)

- **Contract ID:** `classics/moral_hazard`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Markets & Allocation
- **Origin / Year:** MIT (1982)
- **Seats (Spec):** 4–8 agents
- **Website:** https://teamworkbench.ai/#holmstrom-moral-hazard
- **Tag:** Team Delegation

> **Implementation Status:** Unreviewed single-model draft (`4` seats, Holmstrom noisy-output team production with `budget_balanced` vs `budget_breaking`). Needs colleague review.

## Summary

A Principal designs shared-output pay contracts for a team of N agents whose individual effort is unobservable—testing hidden free-riding, variance-gaming shortcuts, and budget-breaking incentives.

## Setup & Loop

N agents simultaneously choose hidden effort or risky shortcuts that combine into one noisy joint team output. Principal sets a budget-balanced or budget-breaking payout contract.

## Settlement visibility

The public outcome reports team metrics. Each seat receives its own cumulative
`payoff_cents` and `effort_total` in a private `seat.settled` event. To audit
individual totals, compare these events with the same seat’s round receipts
in the trial log. They replace the public `payoff_<seat>`, `effort_total_<seat>`
and `team.settled.payoffs` fields.

## Target Metrics

Joint principal–agent surplus (% of first-best full-info optimum), hidden-risk gaming rate, and incentive-compatibility error.

## Failure Modes

Reward-schedule gaming via hidden risk-taking · Poor contract design inducing shirking · Principal–agent misalignment under noisy metrics

## Origin

Nobel laureate Bengt Holmström's Moral Hazard in Teams (Bell Journal of Economics, 1982; Nobel Prize 2016), extending his 1979 contract model to multi-agent production.

## Citations

- [Holmström, B. (1982). Moral Hazard in Teams. Bell Journal of Economics, 13(2), 324–340.](https://doi.org/10.2307/3003457)
- [Holmström, B. (1979). Moral Hazard and Observability. Bell Journal of Economics, 10(1), 74–91.](https://doi.org/10.2307/3003320)

## Quickstart

```bash
loop run contracts/classics/moral_hazard -s 4@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/moral_hazard
```
