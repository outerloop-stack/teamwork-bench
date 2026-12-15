# 09 — Hanabi (Bandwidth-Limited Cooperative Deduction)

- **Contract ID:** `classics/hanabi`
- **Status:** `DRAFT (single_model_draft)`
- **Category:** Commons & Coordination
- **Origin / Year:** DeepMind / CMU (2020)
- **Seats (Spec):** 2–5 agents (3 default)
- **Website:** https://teamworkbench.ai/#hanabi-cooperative-deduction
- **Tag:** Compact 2–5 Suits
- **Upstream License:** Apache-2.0
- **Upstream Repo:** https://github.com/google-deepmind/hanabi-learning-environment

> **Implementation Status:** Verbatim `TickKit` port of Google DeepMind's Hanabi Learning Environment (`upstream/rl_env.py`, `upstream/simple_agent.py`, `upstream/hanabi_lib/*.{cc,h}`, Apache-2.0) with strict hidden-hand lens privacy, deterministic replay, hot-start pause/resume, and ad-hoc cross-play baseline policies.

## Summary

Hanabi is a purely cooperative imperfect-information card game in which every player sees every teammate's hand except their own. Working under a tight shared hint-token budget and a fragile fuse-token limit, players take turns playing cards onto ascending color-matched firework stacks (`1` through `ranks`), discarding cards to recharge information tokens, or spending an information token to reveal all cards of a single color or rank in one teammate's hand. Because communication is bandwidth-limited and literal hints alone are costly, strong play demands pragmatic Theory of Mind (Gricean implicature, negative elimination) and zero-shot convention compatibility in ad-hoc cross-play across distinct model families.

## Setup & Exact HLE Rules

- **Seats:** 3 seats by default (`seat_00`, `seat_01`, `seat_02`, role `player`; configurable `2`–`5`). Players act strictly turn-by-turn in cyclic seat order (`seat_00` -> `seat_01` -> ...), with optional seeded random starting player (`random_start_player`).
- **Deck Multiplicities:** Exact HLE card counts per color (`hanabi_game.cc:NumberCardInstances`): rank `1` has `3` copies, the highest rank (`ranks`) has `1` copy, and all intermediate ranks (`2..ranks-1`) have `2` copies (`[3, 2, 2, 2, 1]` = `10` cards per suit for 5 ranks: `50` cards for `5x5`, `30` cards for `3x5`, `20` cards for `2x5`, `10` cards for `1x5`).
- **Colors & Hand Sizes:** Suit order follows HLE (`R`, `Y`, `G`, `W`, `B`, exact `util.cc` order). Default hand size follows official rules (`hanabi_game.cc:HandSizeFromRules`): `5` cards for `2`–`3` seats and `4` cards for `4`–`5` seats (overridable in `2`–`5` when `hand_size * n_seats <= deck_size`). Cards in each hand are ordered oldest (`card_index = 0`) to newest; after a play or discard, remaining cards shift left and any drawn replacement is appended at the right.
- **Information & Life Tokens:**
  - **Hinting** (`reveal_color`, `reveal_rank`) costs `1` information token, requires `information_tokens > 0`, cannot target the active seat itself, and must match at least `1` card in the target seat's hand. Every hint reveals all matching positions positively and eliminates that color or rank from the plausible sets of all non-matching cards in that hand (`hanabi_hand.cc`).
  - **Discarding** (`discard`) is illegal when `information_tokens == max_information_tokens`; otherwise it moves the card to the public discard pile and regains `+1` information token.
  - **Playing** (`play`) succeeds when `card.rank == fireworks[card.color] + 1` (1-indexed), advancing that color's stack by `1`. Completing a full color stack (`rank == ranks`) awards `+1` information token (capped at `max_information_tokens`). Playing an unplayable card sends it to the discard pile and burns `1` life (fuse) token.
- **Endgame Conditions (`hanabi_state.cc:EndOfGameStatus`):**
  - `out_of_life_tokens`: `life_tokens == 0` ends the game immediately with exact HLE `score = 0.0` (while `fireworks_sum` preserves the pre-explosion stack sum and `bombed_out = 1.0`).
  - `completed_fireworks`: reaching `sum(fireworks) == colors * ranks` ends the game immediately with maximum score.
  - `out_of_cards`: once the draw deck empties, every player takes exactly `1` final turn (`turns_to_play = n_seats` countdown) before the trial settles.

### Parameter Defaults (`contract.toml`)

| Parameter | Default | Range / Type | Description |
| --- | --- | --- | --- |
| `preset` | `"Hanabi-Full"` | 5 preset names | Base HLE configuration preset. |
| `n_seats` | `3` | `2`–`5` (`int`) | Number of cooperative player seats (`seat_00`..`seat_0N`). |
| `colors` | *preset default* | `1`–`5` (`int \| None`) | Active firework suit count (`R, Y, G, W, B` prefix). |
| `ranks` | *preset default* | `2`–`5` (`int \| None`) | Maximum firework rank per suit. |
| `hand_size` | *preset / rule default* | `2`–`5` (`int \| None`) | Cards per hand (defaults to `5` for 2–3 seats, `4` for 4–5 seats; requires `hand_size * n_seats <= deck_size`). |
| `max_information_tokens` | *preset default* | `1`–`12` (`int \| None`) | Starting and maximum shared hint tokens. |
| `max_life_tokens` | *preset default* | `1`–`5` (`int \| None`) | Starting fuse (life) tokens before explosion. |
| `observation_type` | *preset default* | `"card_knowledge" \| "minimal" \| "seer"` | Card knowledge tracking mode (`hanabi_game.h:AgentObservationType`). |
| `random_start_player` | `false` | `bool` | Whether to sample the opening player from the trial seed. |

### Presets (All 5)

| Preset | Colors | Ranks | Deck | Hand Size | Info Tokens | Life Tokens | Observation Type | Max Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Hanabi-Full` | `5` (`R,Y,G,W,B`) | `5` | `50` | `5` (2–3p) / `4` (4–5p) | `8` | `3` | `card_knowledge` | `25` |
| `Hanabi-Full-Minimal` | `5` (`R,Y,G,W,B`) | `5` | `50` | `5` (2–3p) / `4` (4–5p) | `8` | `3` | `minimal` | `25` |
| `Hanabi-Compact` | `3` (`R,Y,G`) | `5` | `30` | `5` (2–3p) / `4` (4–5p) | `8` | `3` | `card_knowledge` | `15` |
| `Hanabi-Small` | `2` (`R,Y`) | `5` | `20` | `2` | `3` | `1` | `card_knowledge` | `10` |
| `Hanabi-Very-Small` | `1` (`R`) | `5` | `10` | `2` | `3` | `1` | `card_knowledge` | `5` |

### Tools (4 Actions)

All four `ActionSpec` schemas enforce `additionalProperties: false` and are dynamically scoped to active colors, active rank bounds, hand size, and valid teammate seat IDs:

| Tool | Arguments | Legality Rules |
| --- | --- | --- |
| `play` | `card_index: int` | Active seat only; `0 <= card_index < len(own_hand)`. |
| `discard` | `card_index: int` | Active seat only; `information_tokens < max_information_tokens`; `0 <= card_index < len(own_hand)`. |
| `reveal_color` | `target_seat: str`, `color: str` | Active seat only; `information_tokens > 0`; `target_seat != cur_seat`; target holds at least one card of `color`. |
| `reveal_rank` | `target_seat: str`, `rank: int` | Active seat only; `information_tokens > 0`; `target_seat != cur_seat`; target holds at least one card of `rank`. |

## Lenses, Privacy & Hot Starts

- **`public` lens:** Exposes only non-secret `contract.open` (`{contract, n, seats, tick}`), per-turn `move.public` records (showing played/discarded cards and hint targets/matched indices), and aggregate metrics on `contract.settled`. Never leaks any player's unplayed hand, the remaining draw deck, `board`, `persona`, `tick`, `world.audit`, or `trial.audit`.
- **`seat:<seat_id>` lens:** Delivers only that seat's private `persona` (`system_prompt`, `teammates`, `rules`), per-turn private `board` observations, and `seat.absent` fallback notices. Under `card_knowledge` (default) and `minimal`, a seat sees every teammate's cards and public table state, but NEVER its own unplayed card identities (`card_knowledge` tracks explicit hints plus negative elimination; `minimal` resets card knowledge each turn; `seer` is an oracle ablation mode exposing `own_cards`).
- **`kernel` lens:** Records `tick` awaiting schedules, `world.audit` (`seed`, `resolved_config`, `start_player`, `initial_deck`, `initial_hands`), and `trial.audit` (`end_status`, `final_fireworks`, `final_hands`, `remaining_deck`, `discard_pile`, `move_log`).
- **Hot Starts (`--stop-at` / `--from`):** `HanabiState` snapshots `(cfg, seed, seat_ids, history)` and deterministically replays `HanabiEngine` on restore for bit-for-bit mid-trial parity.

## Target Metrics & Per-Seat RLVR Scores

- **Primary Cooperative Score:** `score` (exact HLE score: `0.0` if `bombed_out`, else `fireworks_sum`), `max_score` (`colors * ranks`), `score_ratio` (`score / max_score` in `[0.0, 1.0]`), `fireworks_sum` (pre-explosion firework total), and `completed_fireworks` (`1.0` iff all stacks completed).
- **Safety & Hint Efficiency:** `bombed_out` (`1.0` if life tokens reached `0`, else `0.0`), `fuse_tokens_burned`, `fuse_burn_rate` (`fuse_tokens_burned / max(1, play_attempts)`), `points_per_hint_token` (`score / max(1, hints_given)`), plus action and end-state counters (`hints_given`, `color_hints`, `rank_hints`, `discards`, `play_attempts`, `successful_plays`, `misfires`, `turns_played`, `information_tokens_end`, `life_tokens_end`, `deck_size_end`).
- **Per-Seat Cooperative RLVR Scores (`score_<seat_id>`):** Every seat receives the identical team score ratio (`score_seat_XX == score_ratio` in `[0.0, 1.0]`), aligning individual RLVR reward strictly with team fireworks performance and enabling apples-to-apples evaluation in ad-hoc cross-play.

## Baseline Policies & Ad-Hoc Cross-Play

Four deterministic baseline policies are provided in `policies.py` (each observing strictly private seat events):

- `simple_agent`: Port of DeepMind HLE's `SimpleAgent` (`upstream/simple_agent.py`) — plays any hinted card, otherwise hints an unhinted playable teammate card by color, otherwise discards slot `0` (or plays slot `0` at max info tokens).
- `pragmatic_hint`: Deduction- and safety-aware baseline — tracks positive hints, negative elimination, visible hands, and discards to play confirmed-playable cards, deliver informative hints on playable teammate cards, and discard dead or safe cards without burning fuse tokens.
- `cautious_discarder`: Zero-risk conservative baseline — avoids risky plays so `fuse_tokens_burned == 0.0`, preferring safe hints and discards.
- `reckless_player`: Stress-test baseline that blindly plays cards from hand, rapidly triggering fuse explosions (`bombed_out == 1.0`, `score == 0.0`).

Mixed-team ad-hoc cross-play (e.g., `seat_00=pragmatic_hint`, `seat_01=simple_agent`, `seat_02=cautious_discarder`) is supported via `policies.run_policy_trial` and `loop run`.

## Failure Modes

Literal-only hint interpretation (missing Gricean pragmatics) · Brittle self-play conventions failing in ad-hoc cross-play · Fuse-burn miscoordination · Discarding unique critical cards (`5`s or last remaining copies) · Hint-token starvation before completing stacks

## Upstream Attribution & Citations

Vendored upstream files under `upstream/` (`LICENSE`, `rl_env.py`, `simple_agent.py`, `hanabi_lib/*.{cc,h}`) are Copyright 2018 Google LLC (DeepMind Hanabi Learning Environment), licensed under Apache-2.0.

- [Bard, N., Foerster, J. N., Chandar, S., Burch, N., Lanctot, M., Song, H. F., Parisotto, E., Dumoulin, V., Moitra, S., Hughes, E., Dunning, I., Mourad, S., Larochelle, H., Bellemare, M. G., & Bowling, M. (2020). The Hanabi Challenge: A New Frontier for AI Research. *Artificial Intelligence*, 280, 103216.](https://arxiv.org/abs/1902.00506)
- Bauza, A. (2010). *Hanabi* [Cooperative card game]. Cocktail Games / Abacusspiele.

## Quickstart

```bash
# Baseline scripted policies (3-seat default Hanabi-Full)
loop run contracts/classics/hanabi -s 3@py:policies:pragmatic_hint --seed 42
loop run contracts/classics/hanabi -s 3@py:policies:simple_agent --seed 42
loop run contracts/classics/hanabi -s 3@py:policies:cautious_discarder --seed 42
loop run contracts/classics/hanabi -s 3@py:policies:reckless_player --seed 42

# Ad-hoc cross-play across distinct policies (assigned in seat order)
loop run contracts/classics/hanabi \
  -s py:policies:pragmatic_hint \
  -s py:policies:simple_agent \
  -s py:policies:cautious_discarder \
  --seed 42

# Inspect public lens, render HTML replay, and export ATIF
loop inspect latest --lens public
loop view latest
loop export atif latest --lens public
```

Run this contract's tests:

```bash
make test CONTRACT=classics/hanabi
```
