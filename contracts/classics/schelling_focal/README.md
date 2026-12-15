# 08 — Schelling Focal-Point Game (Tacit Coordination)

- **Contract ID:** `classics/schelling_focal`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Commons & Coordination
- **Origin / Year:** Harvard (1960)
- **Seats (Spec):** 3–8 agents
- **Website:** https://teamworkbench.ai/#schelling-focal-point
- **Tag:** Zero-Chat Conventions

> **Implementation Status:** Unreviewed single-model draft (`4` seats, 6 focal-point menus, kernel-only salience). Needs colleague review and cross-family LLM evaluation.

## Summary

Agents must pick matching meeting points, naming conventions, or resource splits with zero communication—measuring whether different model families share implicit defaults.

## Setup & Loop

Agents receive identical (or slightly asymmetric) choice sets with chat disabled and simultaneously output a pick. Exact matches pay out; mismatches pay 0.

## Target Metrics

Zero-shot match rate (within-family vs. cross-family), focal-point entropy across providers, and multi-round convergence speed.

## Failure Modes

Cross-family convention mismatch · Asymmetric coordination failure without chat · Slow convention convergence

## Origin

Introduced by Nobel laureate Thomas Schelling (1960) and tested experimentally by Mehta, Starmer & Sugden (1994).

## Citations

- [Schelling, T. C. (1960). The Strategy of Conflict. Harvard University Press.](https://scholar.google.com/scholar?q=Schelling%2C+T.+C.+%281960%29.+The+Strategy+of+Conflict.+Harvard+University+Press.)
- [Mehta, J., Starmer, C., & Sugden, R. (1994). The Nature of Salience. AER, 84(3), 658–673.](https://doi.org/10.1007/BF01079211)

## Quickstart

```bash
loop run contracts/classics/schelling_focal -s 4@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/schelling_focal
```
