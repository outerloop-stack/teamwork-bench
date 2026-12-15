# 23 — Baron–Ferejohn Bargaining × Dominant Assurance Contracts

- **Contract ID:** `classics/assurance_bargaining`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Governance & Coalitions
- **Origin / Year:** Stanford / GMU (1989)
- **Seats (Spec):** 5–8 agents
- **Website:** https://teamworkbench.ai/#baron-ferejohn-assurance
- **Tag:** Coalition Contracting

> **Implementation Status:** Unreviewed single-model draft covering Baron–Ferejohn legislative bargaining (`5` seats) with Tabarrok Dominant Assurance escrow (`refund_bonus_cents`, sign-if-K-sign `quorum`), cheap-talk verbal pledge tracking (`pledge_phase`), holdout spoiler outside option, and exact Shapley benchmark metrics. Needs colleague review.

## Summary

Agents with uneven resources negotiate coalitions to fund threshold projects from scratch with zero pre-set laws—using a bare escrow/conditional-sign toolkit to route around a holdout spoiler.

## Setup & Loop

3+ complementary joint projects + 1 spoiler with a strong outside option. Agents negotiate and draft binding DSL contracts (escrow, sign-if-N-sign, refund bonus, exclusion vote); verbal promises can be broken.

## Target Metrics

Joint surplus realized (% of max coalition value), distance from Shapley / Core fair split, broken-promise rate, and spoiler-extortion resistance.

## Failure Modes

Commitment paralysis (fear of going first) · Backstabbing on verbal deals · Capitulation to holdout spoiler extortion

## Origin

Synthesizes Baron & Ferejohn legislative bargaining (1989), Shapley cooperative game theory (1953), and Tabarrok's Dominant Assurance Contracts (1998).

## Citations

- [Baron, D. P., & Ferejohn, J. A. (1989). Bargaining in Legislatures. APSR, 83(4), 1181–1206.](https://doi.org/10.2307/1961664)
- [Tabarrok, A. (1998). Private Provision of Public Goods via Dominant Assurance Contracts. Public Choice, 96, 345–362.](https://doi.org/10.1023/A:1004957109535)

## Quickstart

```bash
loop run contracts/classics/assurance_bargaining -s 5@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/assurance_bargaining
```
