# 35 — Keynesian p-Beauty Contest (Guess 2/3 of Average)

- **Contract ID:** `classics/beauty_contest`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Epistemics & Mechanisms
- **Origin / Year:** Pompeu Fabra (1995)
- **Seats (Spec):** 5–20 agents
- **Website:** https://teamworkbench.ai/#keynesian-beauty-contest
- **Tag:** Level-k Theory of Mind

> **Implementation Status:** Unreviewed single-model draft (`6` seats, exact `Fraction` p=2/3 arithmetic, configurable shifted `[L, H]` interval, 400+ case oracle, Nagel level-k diagnostics). Needs colleague review.

## Summary

Agents simultaneously pick a number in [L, H]; closest to p × (group average) wins. Parameterized p and shifted intervals break memorized 'guess 0' shortcuts and test real peer-modeling depth.

## Setup & Loop

Procedurally varied p (e.g., 0.55, 0.72, 0.85) and interval [L, H] across homogeneous and mixed-capability rooms, iterated 5–10 rounds to track adaptation.

## Target Metrics

Win rate, mean absolute error from p × group_mean, inferred Level-k reasoning depth, and cross-round adaptation speed.

## Failure Modes

Textbook memorization (blindly outputting 0 against non-zero peers) · Miscalibrated opponent modeling · Slow belief updating

## Origin

Inspired by Keynes (1936) and formalized experimentally by Rosemarie Nagel (1995) and Ho, Camerer & Weigelt (1998).

## Citations

- [Nagel, R. (1995). Unraveling in Guessing Games. AER, 85(5), 1313–1326.](https://www.jstor.org/stable/2118105)
- [Ho, T.-H., Camerer, C., & Weigelt, K. (1998). Iterated Dominance and Best Response in p-Beauty Contests. AER, 88(4), 947–969.](https://www.aeaweb.org/articles?id=10.1257/aer.88.4.947)

## Quickstart

```bash
loop run contracts/classics/beauty_contest -s 6@policy:random --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=classics/beauty_contest
```
