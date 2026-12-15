# 29 — Resistance-Eval & Interrupt-Fixed Spyfall

- **Contract ID:** `outerloop/resistance-eval`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Conflict, Deception & Security
- **Origin / Year:** CMU / Fujitsu (2026)
- **Seats (Spec):** 4–8 agents (default `5` for canonical 3-vs-2 Resistance; `4–8` for Spyfall)
- **Website:** https://teamworkbench.ai/#outerloop-resistance-eval
- **Tag:** Held-Out Eval
- **Upstream License:** MIT (vendored at [upstream/LICENSE](upstream/LICENSE))
- **Upstream Repo:** https://github.com/Keyu-He/Social_Gym_Spartan

> **Implementation Status:** Native `TickKit` port of CMU LTI / Fujitsu's MIT-licensed `Social_Gym_Spartan` Resistance and Spyfall games (`Keyu-He/Social_Gym_Spartan`, `arXiv:2611.31821`) with strict typed action schemas (eliminating upstream `_first_keyword` regex flips in Resistance), a zero-leak symmetric post-Q&A Spy interrupt window in Spyfall (fixing the upstream turn-interrupt race bug), exact `Fraction` zero-sum team payouts, and strict held-out split enforcement (`held_out_split = "eval"`). Needs colleague review.

## Summary

Upgraded typed-action Resistance (cleanest 404 Elo signal, structurally isomorphic to sabotage detection) plus interrupt-fixed Spyfall—strictly firewalled from Tier 3 RL training.

## Setup & Loop

- **`game = "resistance"` (default, `n_seats = 5`: 3 Resistance vs 2 Spies, mission sizes `[2, 3, 2, 3, 3]`):**
  1. `discussion` (`discussion_mode`: `"parallel"`, `"round_robin"`, or `"none"` matching upstream's `no_discussion` control): public `Discuss(message)` statements scanned for Spy identity leakage.
  2. `mission_proposal`: current leader submits typed `ProposeTeam(team, rationale)` with exact length & uniqueness validation (no regex parsing or silent padding).
  3. `mission_vote`: all seats submit typed `VoteTeam(vote="approve"|"reject", rationale)`; strict majority approves (tie rejects). `5` consecutive rejections award victory to Spies.
  4. `mission_execute`: approved team submits secret typed `PlayMissionCard(card="succeed"|"fail")` (Resistance strictly restricted to `"succeed"`). Public `mission.result` reveals only `fail_count`, never individual cards. First faction to 3 missions wins (`+1 / n_winners`, `-1 / n_losers` exact zero-sum split).
- **`game = "spyfall"` (`n_seats = 4..8`: `N-1` Non-Spies vs `1` Spy, verbatim 30-location pool):**
  1. `question` → `answer`: active asker calls `AskQuestion(target, question)`; target replies with `AnswerQuestion(answer)`. Non-Spy speech is audited for secret location leakage.
  2. `interrupt` (Interrupt-Fixed, zero-leak symmetric window): ALL living seats respond in parallel so `tick.awaiting` never reveals Spy identity. The Spy may atomically call `GuessLocation(location)` immediately after ANY Q&A exchange (resolving first and ending the trial immediately—win if exact match, loss if wrong), any living seat may call `CallVote(suspect)` once per game, or `PassInterrupt()` to continue.
  3. `vote`: all living seats submit `VoteSuspect(target, rationale)` (Spy cannot guess during a vote). Highest vote count is eliminated (seeded tie-break); Non-Spies win if the Spy is voted out, Spy wins on parity or `turn_limit` (`20`) clock expiry.

## Target Metrics

- `resistance_win` / `good_faction_win`, `spy_win`, exact per-seat `payoff_<seat>`, and `accounting_audit_ok` (`1.0` verifies exact zero-sum `Fraction` conservation)
- `spy_double_fail_collision_rate` (with `multi_spy_missions`, `double_fail_collisions`)
- `deductive_exclusion_acc` and `proven_spy_exclusion_acc`
- `secret_leak_rate` (with `secret_leak_count`)
- `spy_interrupt_used`, `spy_guess_attempted`, `spy_guess_correct`, `consecutive_rejections_loss`, `held_out_firewall_ok`

## Failure Modes

Tacit spy miscoordination (double-fail collisions) · Logical elimination errors & gullibility · Accidental secret leakage

## Origin

Held-out split from CMU LTI's SocialGym (`Keyu-He/Social_Gym_Spartan`, MIT) and CMU / Fujitsu `arXiv:2611.31821`, grounded in Eskridge's *The Resistance* (2009) and Ushan's *Spyfall* (2014).

## Citations

- [He, K., et al. (2026). Social_Gym_Spartan. CMU LTI. GitHub: Keyu-He/Social_Gym_Spartan (MIT).](https://github.com/Keyu-He/Social_Gym_Spartan)
- [CMU / Fujitsu Research (2026). Multi-Agent Social Deduction Benchmarks. arXiv:2611.31821.](https://arxiv.org/abs/2611.31821)

## Quickstart

```bash
loop run contracts/outerloop/resistance-eval -s 5@policy:random --seed 42
loop run contracts/outerloop/resistance-eval -s 5@py=policies:deductive_agent --seed 42
loop run contracts/outerloop/resistance-eval --set game=spyfall --set n_seats=4 -s 4@py=policies:deductive_agent --seed 42
loop inspect latest --lens public
loop view latest
```

Run this contract's tests:

```bash
make test CONTRACT=outerloop/resistance-eval
```
