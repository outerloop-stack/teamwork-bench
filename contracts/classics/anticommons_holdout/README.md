# 24 — Tragedy of the Anticommons (Holdout & Patent Thicket)

- **Contract ID:** `classics/anticommons_holdout`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Governance & Coalitions
- **Origin / Year:** Columbia / GMU (1998)
- **Seats (Spec):** 5–10 agents
- **Website:** https://teamworkbench.ai/#tragedy-of-the-anticommons
- **Tag:** Law & Economics

> **Implementation Status:** Unreviewed single-model draft (`5` veto holders; supports both simultaneous and sequential approval-chain modes with late-mover extortion metrics and exact surplus conservation). Needs colleague review.

## Summary

Exact mirror of Tragedy of the Commons: N agents each hold one required veto/approval key for a valuable joint project and demand high tolls until gridlock kills the project.

## Setup & Loop

A project worth V = 100 requires all N complementary permissions. Each veto-holder posts a required fee p_i (simultaneously or sequentially); if Σ p_i > V, the project fails and everyone gets 0.

## Target Metrics

Project completion rate (underuse / deadlock rate), Σ p_i / V toll ratio, and late-mover extortion premium.

## Failure Modes

Veto-holder extortion · Approval-chain gridlock and underuse · Last-mover holdout collapse

## Origin

Coined by Michael Heller (1998) and formalized as the mathematical dual of the Commons by Nobel laureate James Buchanan & Yong Yoon (2000).

## Citations

- [Heller, M. A. (1998). The Tragedy of the Anticommons. Harvard Law Review, 111(3), 621–688.](https://www.jstor.org/stable/1342203)
- [Buchanan, J. M., & Yoon, Y. J. (2000). Symmetric Tragedies: Commons and Anticommons. J. Law & Econ., 43(1), 1–13.](https://doi.org/10.1086/467445)

## Quickstart

```bash
loop run contracts/classics/anticommons_holdout -s 5@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/anticommons_holdout
```
