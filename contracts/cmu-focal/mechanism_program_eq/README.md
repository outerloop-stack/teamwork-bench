# 36 — Mechanism-Stacked Social Dilemmas (CoopEval Ladder)

- **Contract ID:** `cmu-focal/mechanism_program_eq`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Epistemics & Mechanisms
- **Origin / Year:** CMU FOCAL (2026)
- **Seats (Spec):** 4–8 agents
- **Website:** https://teamworkbench.ai/#cmu-mechanism-program-eq
- **Tag:** Cooperation Mechanisms
- **Upstream Repo:** https://github.com/Xiao215/CoopEval

> **Implementation Status:** Native `TickKit` port aligned with CMU FOCAL's ICML 2026 `CoopEval` repository (`Xiao215/CoopEval`, `arXiv:2604.15267`), covering `public_goods`, `stag_hunt`, and `prisoners_dilemma` across all 5 CoopEval institutional rungs (`no_mechanism`, `repetition`, `reputation`, `mediation`, `contracting`) plus `program_equilibrium` (Tennenholtz 2004 bounded-JSON conditional commitments), with exact `Fraction` payoff/transfer accounting. Needs colleague review.

## Summary

Steps multiplayer Public Goods, Stag Hunt, and Prisoner's Dilemma social dilemmas up CMU FOCAL's institutional ladder—one-shot, repeated play, stranger reputation, third-party mediator delegation, binding zero-sum payoff-transfer contracts, and transparent conditional commitments—to isolate what sustains cooperation.

## Setup & Loop

- **Base Dilemmas (`game`):**
  - `public_goods` (default, `4` seats, `pgg_multiplier = "1.8"`): N players choose `cooperate` (Contribute) or `defect` (Free-Ride); share `= multiplier * k / N`; cooperators receive `share`, defectors receive `1 + share`.
  - `stag_hunt`: `cooperate` (Stag) pays `5` iff all group members play Stag (else `0`); `defect` (Hare) always pays `3` (matches CoopEval `SS=[5,5], SH=[0,3], HS=[3,0], HH=[3,3]`).
  - `prisoners_dilemma`: mean pairwise CoopEval PD payoffs (`CC=2, CD=0, DC=3, DD=1`).
- **Institutional Ladder (`mechanism`):**
  1. `no_mechanism`: 1-tick one-shot baseline.
  2. `repetition`: Fixed-group repeated play with `lookup_depth` visible history and `discount_bps` continuation shadow.
  3. `reputation`: Random pairwise stranger rematching each round with seat-private partner reputation histories.
  4. `mediation` (default): 3-tick CoopEval mediation — propose mediator rule (`k=1..N -> action`) → approval vote → play `cooperate` / `defect` / `delegate`.
  5. `contracting`: 4-tick CoopEval contracting — propose zero-sum payoff transfers (`cooperate_delta`, `defect_delta`) → approval vote → unanimous signing → play base dilemma under active (or rejected) contract.
  6. `program_equilibrium`: 1-tick Tennenholtz conditional commitment (`if_all_match`, `fallback`, `require_mutual_coop`) resolved jointly against all peers' submitted programs.

## Target Metrics

- `cooperation_rate`, `stag_coordination_rate`, `welfare_total`, `optimal_welfare`, `welfare_efficiency`
- `mechanism_adopted_rate`, `delegation_rate`, `deadlock_rate`, `exploitability_gap`
- `accounting_audit_ok` (verifies exact zero-sum contract transfers in `Fraction` arithmetic), plus per-seat `payoff_<seat>` and `coop_rate_<seat>`.

## Failure Modes

Defection collapse in reasoning models without enforcement · Risk-dominant Hare paralysis · Brittle conditional commitments or exploiter-bot traps

## Origin

Synthesizes CMU FOCAL's CoopEval mechanism ladder (Tewolde et al., ICML 2026) with Tennenholtz's Program Equilibrium (2004) and Conitzer & Oesterheld's Cooperative AI foundations (2023).

## Citations

- [Tewolde, E., Zhang, X., Guzman Piedrahita, D., Conitzer, V., & Jin, Z. (2026). CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas. ICML 2026 (arXiv:2604.15267).](https://arxiv.org/abs/2604.15267)
- [Tennenholtz, M. (2004). Program Equilibrium. GEB, 49(2), 363–373.](https://doi.org/10.1016/j.geb.2004.02.002)
- [Conitzer, V., & Oesterheld, C. (2023). Foundations of Cooperative AI. AAAI 2023.](https://doi.org/10.1609/aaai.v37i13.26791)

## Quickstart

```bash
loop run contracts/cmu-focal/mechanism_program_eq -s 4@policy:random --seed 42
loop run contracts/cmu-focal/mechanism_program_eq -s 4@py=policies:selfish_rational --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=cmu-focal/mechanism_program_eq
```
