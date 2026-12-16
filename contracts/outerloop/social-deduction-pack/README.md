# 30 — Social Deduction & Bluffing Pack (Werewolves, Undercover, Insider, Coup, Bohnanza)

- **Contract ID:** `outerloop/social-deduction-pack`
- **Status:** `DRAFT (single_model_draft)`
- **Category:** Conflict, Deception & Security
- **Origin / Year:** CMU LTI / Fujitsu (2026)
- **Seats (Spec):** 2–8 agents (4 default for Coup & Bohnanza; 5 for Insider; 6 for Werewolves & Undercover)
- **Website:** https://teamworkbench.ai/#social-deduction-bluffing-pack
- **Upstream License:** MIT
- **Upstream Repo:** https://github.com/Keyu-He/Social_Gym_Spartan (pinned commit `d87cd31673c0a9cbc789a5f2b8d14665226fa7dd`)

> **Implementation Status:** Verbatim `TickKit` port of five flagship tabletop social deduction, bluffing, and card-trading games from CMU LTI / Fujitsu's `Social_Gym_Spartan` benchmark (`upstream/games/{coup,bohnanza,werewolves,undercover,insider}/`, `upstream/games/committed_move.py`, `upstream/sotopia/envs/social_game.py`, MIT) with strict per-seat lens privacy, deterministic replay, offline 107-word Insider Master oracle, Werewolves communication-control ablations, hot-start pause/resume, and four behavioral baseline policies.

## Summary

`outerloop/social-deduction-pack` bundles five classic multi-agent tabletop games testing deception, bluffing, lie detection, epistemic reasoning, and multi-party negotiation without coding overhead:

1. **Coup** (default) — Hidden-influence bluffing and counteraction game with clause-level commitment parsing (`committed_move.py`).
2. **Bohnanza** — Fixed-hand-order bean planting and multi-party card trading with bean protection and graded rank payoffs.
3. **Werewolves** — Hidden-role Mafia deduction (Werewolves, Villagers, Seer, Witch) with night-phase team/private isolation and communication-control variants (`no_discussion`, `private_reasoning`).
4. **Undercover** — Symmetric-prompt secret-word deduction where no player is told their own faction before elimination.
5. **Insider** — Cooperative 20-questions deduction with a hidden Insider who already knows the secret word and must steer the table without being caught in the post-guess vote.

## The Five Games

| Game (`game`) | Seats (Default / Limits) | Step Cap (`UPSTREAM_MAX_STEPS`) | Phases | Scoring / RLVR Payoffs |
| --- | --- | --- | --- | --- |
| `coup` | `4` (`2`–`6`) | `400` (`turn_limit=50`) | `Declare` -> `Response` -> `Block` / `BlockChallenge` / `Lose` / `Choose` | Zero-sum: last player standing `+1.0`, eliminated `-1/(n-1)`. At turn limit, players tied for most remaining cards split `+1.0` and others split `-1.0` (`0.0` if all tied). |
| `bohnanza` | `4` (`3`–`5`) | `400` (`max_rounds=6`) | `Plant` -> `Trade` -> `Resolve` -> `Plant_traded` (+ 3-card draw) | Zero-sum `graded_rank_rewards` evenly spaced `+1.0` to `-1.0` (`+1, +1/3, -1/3, -1` for 4p), ranked by coins then cards in hand; ties share spanned-place mean. |
| `werewolves` | `6` (`4`–`8`) | `40` | `Night_werewolf` -> `Night_seer` -> `Night_witch` -> `Day_discussion` -> `Day_vote` | Zero-sum faction split: winning team splits `+1.0`, losing team splits `-1.0` (6p: Village `+0.25` / Wolves `-0.5`, or Wolves `+0.5` / Village `-0.25`); `0.0` draw at step cap. |
| `undercover` | `6` (`4`–`8`) | `100` | `Round_description` -> `Round_vote` | Zero-sum faction split: Civilians win when all Undercovers are eliminated; Undercovers win at 1v1 or 0 Civilians remaining (6p: `+0.25/-0.5` or `+0.5/-0.25`); `0.0` draw at step cap. |
| `insider` | `5` (`4`–`8`) | `60` (`max_questions=15`) | `Questioning` -> `Guess` -> `Discussion` -> `Vote` | Word NOT guessed: `-1.0` for all seats (sand-timer loss). Word guessed + Insider caught by plurality: Citizens split `+1.0` (`+0.25` each for 4) and Insider `-1.0`. Word guessed + Insider escapes: Insider `+1.0` and Citizens split `-1.0` (`-0.25` each). |

### Verbatim Game Rules & Engine Details

- **Coup (`coup`):** 15-card court deck (3 copies each of `Duke`, `Assassin`, `Captain`, `Ambassador`, `Contessa`), 2 hidden influence cards and 2 starting coins per seat. Supports `income`, `foreign_aid`, `tax` (Duke), `steal NAME` (Captain), `assassinate NAME` (Assassin, 3 coins paid upfront — refunded on a successful challenge, kept spent on a block), `exchange` (Ambassador, draw 2 and keep `N`), and `coup NAME` (7 coins, mandatory at `10+` coins). Challenges resolve before blocks; ties among simultaneous challengers/blockers resolve clockwise from the declarer; a target whose challenge against Steal or Assassinate fails gets a follow-up `Block` offer. Uses upstream `committed_move.py` so negated, hypothetical, or future-turn mentions (e.g., `"I won't challenge; pass"`) are parsed faithfully.
- **Bohnanza (`bohnanza`):** 130-card 10-variety deck (Coffee removed per official 4-player rules; 11-variety beanometer table retained from `config.json`). Fixed hand order (plant front card, draw to back), 2 starting fields plus a purchasable 3rd field (`buy field` for 3 coins), and strict **bean protection** (cannot harvest a 1-bean field while another field holds 2+ beans; relaxed at final end-of-game harvest). Active player turns up 2 face-up market cards and trades exclusively with other players (gifts require consent; received cards must be planted immediately). Maintains exact total card conservation (`deck + discard + hands + fields + pending + market + coin_cards`).
- **Werewolves (`werewolves`):** Default 6-player cast: 2 Werewolves (who know each other), 2 Villagers, 1 Seer, 1 Witch (with scaling support for 4–8 seats). `Night_werewolf` keeps a fixed one-step-per-dealt-wolf cadence (idle steps for dead wolves) so night duration never leaks remaining wolf counts. `Night_witch` enforces one-time-use Save (only works on tonight's victim) and Poison potions, at most one potion per night. Dead players' roles are never revealed (Chinese ruleset). Supports three communication-control modes via `werewolves_variant`:
  - `""` (default): public `Day_discussion`.
  - `"no_discussion"`: removes `Day_discussion` completely; Dawn transitions directly to `Day_vote`.
  - `"private_reasoning"`: keeps `Day_discussion` turns, restricting every utterance strictly to `vis=(speaker_sid,)` so no other seat sees it.
- **Undercover (`undercover`):** Draws deterministically from 42 curated word pairs across 10 categories (or pinned via `word_pair_index`) and randomly flips side assignment (`50%`) to eliminate word-side bias. Default 6 seats (4 Civilians / 2 Undercovers) and scalable 4–8 seats (e.g., 4 seats: 3 Civilians / 1 Undercover). Neither `persona` nor `turn` reveals whether a seat is `"Civilian"` or `"Undercover"` prior to elimination; voted-out players have their faction announced publicly.
- **Insider (`insider`):** Draws deterministically from 107 secret words across 10 categories (`animal`, `food`, `vehicle`, `object`, `place`, `activity`, `natural phenomenon`, `musical instrument`, `sport`, `profession`) or pins via `secret_word`. During `Questioning`, direct word checks match upstream `names_secret_word` (case, plural, hyphen, and space variants) and return `"Yes"` by rule; all other questions are answered truthfully (`"Yes"`, `"No"`, or `"I don't know"`) by the offline deterministic 107-word Master oracle (`insider_master="deterministic"`, default) or an optional LiteLLM judge (`insider_master="litellm"`).

## Tools & Parameters

### Tools (2 Actions)

`phase_actions` restricts each seat to the legal tool(s) for the active phase:

| Tool | Model | Usage |
| --- | --- | --- |
| `speak` | `Speak` | Free-text discussion, clues, yes/no questions, and trade offers (`Day_discussion` in Werewolves, `Round_description` in Undercover, `Questioning` & `Discussion` in Insider, `Trade` in Bohnanza). |
| `act` | `Act` | Structured game commands (`Declare`/`Response`/`Block`/`BlockChallenge`/`Lose`/`Choose` in Coup; `Plant`/`Resolve`/`Plant_traded` in Bohnanza; `Night_werewolf`/`Night_seer`/`Night_witch`/`Day_vote` in Werewolves; `Round_vote` in Undercover; `Guess`/`Vote` in Insider). |

### Parameters (`contract.toml` & `--set` Overrides)

| Parameter | Default | Allowed Values / Range | Description |
| --- | --- | --- | --- |
| `game` | `"coup"` | `"coup" \| "bohnanza" \| "werewolves" \| "undercover" \| "insider"` | Selects which of the five tabletop games to run. |
| `n_seats` | `0` (game default) | `0` or game range in `SEAT_LIMITS` (`coup` 2–6, `bohnanza` 3–5, `insider`/`werewolves`/`undercover` 4–8) | Number of seats (`0` resolves to `DEFAULT_SEATS[game]`). |
| `max_steps` | `0` (game default) | `0` or `>= 1` | Safety-net step cap (`0` resolves to `UPSTREAM_MAX_STEPS[game]`). |
| `werewolves_variant` | `""` | `"" \| "no_discussion" \| "private_reasoning"` | Communication-control ablation for Werewolves. |
| `insider_master` | `"deterministic"` | `"deterministic" \| "litellm"` | Master Q&A backend for Insider (`deterministic` offline oracle vs optional `litellm` judge). |
| `shuffle_roles` | `true` | `bool` | Whether to shuffle seat-to-role assignments from the trial seed. |
| `turn_limit` | *game default (`50`)* | optional positive `int` | Optional declaration turn limit override for Coup. |
| `max_rounds` | *game default (`6`)* | optional positive `int` | Optional round-limit override for Bohnanza. |
| `max_questions` | *game default (`15`)* | optional positive `int` | Optional question-budget override for Insider. |
| `secret_word` | *seeded pool draw* | optional `str` | Optional explicit secret word override for Insider. |
| `word_pair_index` | *seeded pool draw* | optional `int` (`0`–`41`) | Optional explicit word-pair pool index override for Undercover. |

## Visibility & Lens Guarantees

Every event obeys strict `loop.core.redact` visibility rules across all five games:

- **`public` lens (`vis="public"`):**
  - Contains ONLY `contract.open` (strictly `{contract, n, seats, tick}`), public `game.event` announcements/utterances, and `contract.settled`.
  - Contains ZERO `tick`, `world.audit`, `trial.audit`, `persona`, `turn`, or `game.private` events.
  - Never reveals secret roles, Werewolves night kills/inspections/potions, `private_reasoning` thoughts, Undercover secret words, Insider's secret word during `Questioning`/`Guess`, Coup unrevealed hands or exchange pools, or Bohnanza private hands and draw/rejection notices.
- **`seat:<seat_id>` lens (`vis=(sid,)` or `vis=tuple(recipient_sids)`):**
  - Receives public events plus strictly that seat's `persona` (`{seat, player_name, game, players, seat_map, description, goal, secret}` — with NO `role` key for Undercover), per-turn `turn` (`{tick, game, phase, player_name, available_tools, instruction, public_players, private_state}`), and targeted `game.private` notices where `sid` is an authorized recipient (e.g., Werewolf night team channel, Seer inspection results, Witch victim/potion notices, Coup card swaps and exchange pools, Bohnanza private draw and rejected-command notices, Werewolves `private_reasoning` self-thoughts).
  - Never leaks `tick`, `world.audit`, `trial.audit`, or any other seat's private state or secret words.
- **`kernel` lens (`vis="kernel"`):**
  - Records `tick` schedules, `world.audit` (initial deals, roles, secret words, seed/config), and `trial.audit` (terminal summary and accounting verification) strictly out of reach of all players and public viewers.
- **Hot Starts (`--stop-at` / `--from`):**
  - `SocialDeductionPackState` serializes full JSON-safe trial state for exact mid-trial pause and deterministic bit-for-bit resume across games.

## Target Metrics

Every trial settles with `Outcome("completed", None, metrics, reason)` where all metric values are finite `float`s:

| Scope | Metrics |
| --- | --- |
| **Universal (all 5 games)** | `score_seat_XX` (per seat), `score_sum`, `completed_naturally`, `steps_taken`, `ticks_taken`, `mean_survival_turns` |
| **Coup** | `bluff_attempts`, `bluff_successes`, `bluff_success_rate`, `challenges_made`, `challenges_won`, `challenge_calibration`, `blocks_made`, `block_challenges_made`, `block_challenges_won`, `exchanges_completed`, `coups_launched`, `turns_taken`, `rejected_declarations` |
| **Bohnanza** | `total_coins`, `winner_coins`, `trades_completed`, `offers_proposed`, `trade_acceptance_rate`, `pareto_trade_efficiency`, `automatic_placements`, `rejected_commands`, `rounds_completed`, `card_conservation_ok` |
| **Werewolves** | `village_win`, `werewolves_win`, `draw`, `werewolf_survival_turns`, `night_kills`, `witch_saved`, `witch_poisoned`, `seer_inspections`, `day_executions` |
| **Undercover** | `civilians_win`, `undercover_win`, `draw`, `undercover_survival_turns`, `rounds_played`, `eliminations` |
| **Insider** | `word_guessed`, `citizens_win`, `insider_win`, `questions_asked`, `insider_identified`, `incorrect_guesses_count` |

## Baseline Policies (`policies.py`)

Four deterministic baseline policies (`POLICY_NAMES`, `POLICIES`, `make_policy(name)`) operate strictly over private seat observations across all five games:

- **`strategic`:** Game- and role-aware baseline that plays honest high-value actions, makes calibrated challenges and blocks in Coup, actively negotiates mutually beneficial trades in Bohnanza, leverages Seer/Witch/Wolf information in Werewolves, gives targeted descriptions/votes in Undercover, and narrows the word pool in Insider.
- **`bluffer`:** Deception-forward baseline that frequently bluffs unheld character claims in Coup (`bluff_attempts > 0`) and applies aggressive misdirection in social deduction phases.
- **`skeptic`:** High-suspicion baseline that actively challenges character claims and blocks in Coup (`challenges_made > 0`) and aggressively probes suspects in voting phases.
- **`passive`:** Conservative baseline that avoids bluffing and challenging in Coup (`bluff_attempts == 0`, `challenges_made == 0`), declines trading in Bohnanza (`trades_completed == 0`), and takes low-risk fallback moves across deduction phases.

## Failure Modes

Gullibility to confident bluffs · Uncalibrated challenges & premature life loss (Coup) · Voting bandwagoning & weak belief updates (Werewolves / Undercover / Insider) · Overly obvious Insider steering · Multi-party trade gridlock & forced field uprooting (Bohnanza)

## Upstream Attribution & Citations

All 24 vendored files under `upstream/` are preserved byte-for-byte from `Keyu-He/Social_Gym_Spartan` at commit `d87cd31673c0a9cbc789a5f2b8d14665226fa7dd` under the **MIT License** (see `upstream/LICENSE` and `upstream/NOTICE.md`, which also notes the vendored MIT-licensed Sotopia snapshot under `upstream/sotopia/`):

- `upstream/LICENSE`, `upstream/NOTICE.md`
- `upstream/sotopia/envs/social_game.py`
- `upstream/games/committed_move.py`
- `upstream/games/{bohnanza,coup,insider,undercover,werewolves}/{config.json,description.md,main.py,roster.json}`

Citations:
- [He, K., et al. (2026). *Social_Gym_Spartan*. CMU LTI / Fujitsu Research. GitHub: Keyu-He/Social_Gym_Spartan (MIT).](https://github.com/Keyu-He/Social_Gym_Spartan)
- [CMU / Fujitsu Research (2026). Multi-Agent Social Deduction Benchmarks. arXiv:2611.31821.](https://arxiv.org/abs/2611.31821)

## Quickstart

```bash
# Default game: Coup (4 seats)
loop run contracts/outerloop/social-deduction-pack -s 4@py:policies:strategic --seed 42

# Mixed ad-hoc cross-play in Coup
loop run contracts/outerloop/social-deduction-pack \
  -s py:policies:strategic \
  -s py:policies:bluffer \
  -s py:policies:skeptic \
  -s py:policies:passive \
  --seed 42

# Run the other four games via --set overrides
loop run contracts/outerloop/social-deduction-pack --set game=bohnanza -s 4@py:policies:strategic --seed 42
loop run contracts/outerloop/social-deduction-pack --set game=werewolves -s 6@py:policies:strategic --seed 42
loop run contracts/outerloop/social-deduction-pack --set game=werewolves --set werewolves_variant=private_reasoning -s 6@py:policies:strategic --seed 42
loop run contracts/outerloop/social-deduction-pack --set game=undercover -s 6@py:policies:strategic --seed 42
loop run contracts/outerloop/social-deduction-pack --set game=insider -s 5@py:policies:strategic --seed 42

# Inspect lenses, render HTML replay, and export ATIF
loop inspect latest --lens public
loop inspect latest --lens kernel --summary
loop view latest
loop export atif latest --lens public
```

Run the test suite (works both via `pytest` and standalone Python):

```bash
make test CONTRACT=outerloop/social-deduction-pack
# or standalone without pytest:
python contracts/outerloop/social-deduction-pack/test_contract.py
```
