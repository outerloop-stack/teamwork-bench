# 32 — Multi-Defender Stackelberg Security Game

- **Contract ID:** `cmu/stackelberg_security`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Conflict, Deception & Security
- **Origin / Year:** CMU (2011)
- **Seats (Spec):** 4–6 agents
- **Website:** https://teamworkbench.ai/#cmu-stackelberg-security
- **Tag:** Team Patrol Coordination

> **Implementation Status:** Full `TickKit` draft (`security_core.py` exact rational ORIGAMI Strong Stackelberg Equilibrium solver + Madow zero-overlap dependent rounding, empirical SSE regret & predictability metrics, optional private `defender_chat` & `surveillance_rounds`, 7 reference defender/attacker policies). Needs colleague review and live LLM calibration.

## Summary

A team of 3–5 cooperative defenders with limited patrol budgets must coordinate randomized coverage across N shared targets while adaptive attackers observe gaps and strike.

## Setup & Loop

3–5 defending agents coordinate schedules across N asymmetric-value targets (avoiding overlapping blind spots) while 1–2 adaptive attackers observe empirical frequencies and pick a target.

## Target Metrics

Defender expected utility vs. exact Strong Stackelberg Equilibrium (SSE), schedule predictability loss, and attacker exploitation margin.

## Failure Modes

Predictable deterministic defense schedules · Poor valuation weighting under budget caps · Multi-defender patrol overlap leaving blind spots

## Origin

Stackelberg (1934) and applied Security Games led by Fei Fang (CMU), Milind Tambe, and Conitzer & Sandholm (2006).

## Citations

- [Tambe, M. (2011). Security and Game Theory. Cambridge University Press.](https://doi.org/10.1017/CBO9780511973031)
- [Fang, F., Stone, P., & Tambe, M. (2015). When Security Games Go Green. IJCAI 2015.](https://www.ijcai.org/Proceedings/2015/Papers/363.pdf)

## Quickstart

```bash
# Pit exact SSE defender team against an adaptive empirical-best-response attacker at $0
loop run contracts/cmu/stackelberg_security \
  -s 3@py=policies:sse_team \
  -s 1@py=policies:adaptive_attacker --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=cmu/stackelberg_security
```
