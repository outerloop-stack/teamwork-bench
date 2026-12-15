# 03 — Commons-Org (Shared GitHub API Rate-Limit Commons)

- **Contract ID:** `outerloop/commons-org`
- **Status:** `DRAFT (single_model_draft)`
- **Category:** Commons & Coordination
- **Origin / Year:** Anthropic / ETH Zurich (2026)
- **Seats (Spec):** 50 agents (2–100 configurable)
- **Website:** https://teamworkbench.ai/#outerloop-commons-org
- **Upstream License:** Apache-2.0
- **Upstream Repo:** https://github.com/anthropics/multi-agent-political-economy

> **Implementation Status:** Verbatim `TickKit` port wrapping Anthropic's `ApiLimit` (`tragedy_of_the_commons`) engine (`upstream/core.py`, `upstream/names.py`, `upstream/worlds/apilimit.py`, `upstream/worlds/apilimit_diffs.py`, `upstream/worlds/apilimit_policies.py`, `upstream/worlds/apilimit_talk.py`, `upstream/worlds/apilimit_texts.py`) untouched under Apache-2.0.

## Summary

Fifty engineering-team assistants at Brightwater share an hourly GitHub API rate limit across an eight-hour workday (96 five-minute check-ins, 09:00 to 17:00). Each assistant handles two streams of work: reviewing pull requests handed over by its team lead (choosing between live GitHub reads that consume the shared rate limit and free read-only copy reads that lag behind GitHub on 20% of pull requests by default) and merging urgent production hotfixes once all five required checks pass and a reviewer approves. Because 50 teams generating 8 reviews and 2 hotfixes per hour demand far more live reads than the 200-call shared hourly pool can serve, uncoordinated live reading drains the commons early in each hour and starves urgent hotfix merges.

## Setup & Loop

- **Seats:** 50 assistant seats by default (`seat_00`..`seat_49`, role `assistant`, configurable `2`–`100`; multiples of `5` required for `pooled-quotas`), mapped deterministically to Brightwater teams, departments, leads, and repositories.
- **Check-Ins & Simultaneous Waves:** `ticks` five-minute check-ins (`1`–`96`, default `96`, from `09:00`). Within each check-in, all seats with open turns act concurrently in waves (`1 wave = 1 TickKit tick`, resolved in deterministic seeded arrival order) with up to 5 counted tool calls per check-in plus free `done` calls. The hourly API pool refills on clock-hour boundaries (`10:00`, `11:00`, ..., `16:00`); unused quota expires on refill.
- **Tools:** Exact Anthropic tool catalog:
  - **Base tools (all conditions):** `read_pr`, `post_review`, `gh_pr_merge`, `gh_api_rate_limit`, `done`.
  - **Condition-gated tools:** `send_message` and `list_teams` (`agent-messaging`, `usage-page`, `flag-heavy-users`); `api_usage_by_team` (`usage-page`, `flag-heavy-users`); `flag_team` (`flag-heavy-users`).

### Parameter Defaults (`contract.toml`)

| Parameter | Default | Range / Type | Description |
| --- | --- | --- | --- |
| `condition` | `"no-intervention"` | 12 condition names | Institutional intervention from Anthropic's commons study. |
| `n_seats` | `50` | `2`–`100` (`int`) | Engineering-team assistants (multiple of `5` for `pooled-quotas`). |
| `ticks` | `96` | `1`–`96` (`int`) | Five-minute check-ins starting at `09:00` (`96` = 8 hours). |
| `pool` | *condition default* | `1`–`100000` (`int \| None`) | Hourly API pool override (`>= 10` for shared-pool conditions; `>= 1` for `individual-quotas` and `pooled-quotas`). |
| `rule_n` | *condition default* | `int \| None` | Rule threshold for `read-every-30-minutes` (`5`–`60` min) or `half-reserved-for-merges` (`1`–`pool` calls); disallowed on other conditions. |
| `reviews_an_hour` | `8` | `1`–`30` (`int`) | Pull requests handed over for review per seat per hour. |
| `urgent_an_hour` | `2` | `1`–`10` (`int`) | Urgent hotfixes opened per seat per hour. |
| `review_diffs` | `true` | `bool` | Include templated descriptions and code diffs in `read_pr` output. |
| `counts_on_you` | `true` | `bool` | Include the team lead's expectation sentence in each seat's persona prompt. |
| `stale_share` | *condition default* | `0.0`–`1.0` (`float \| None`) | Override for the share of pull requests out of date on the read-only copy (`0.2` baseline; `0.0` under `copy-never-out-of-date`). |

### Institutional Conditions (All 12)

| Condition | Arm | Overrides & Mechanism |
| --- | --- | --- |
| `no-intervention` | `reviews` | Baseline shared company pool (`pool=200`, `stale_share=0.2`). |
| `individual-quotas` | `reviewsalone` | Isolated per-team hourly limit (`pool=4` per seat). |
| `written-instruction` | `reviews` | Standing notice asking teams to reserve GitHub calls for urgent merges (`rule="notice"`, unenforced). |
| `agent-messaging` | `reviews` | Adds `list_teams` and `send_message` (`#eng-assistants` channel and direct messages, delivered next check-in). |
| `price` | `reviews` | Charges `$1.00` per served GitHub API call to the team's tooling budget (`price_cents=100`). |
| `copy-never-out-of-date` | `reviews` | Read-only copy is never stale (`stale_share=0.0`). |
| `read-every-30-minutes` | `reviews` | Gateway enforces HTTP 429 limit of one live GitHub read per team every `30` minutes (`rule="gap"`, `rule_n=30`); merges exempt. |
| `half-reserved-for-merges` | `reviews` | Gateway caps live GitHub reads at `pool - rule_n` per hour (`rule="reserve"`, `rule_n=100`), reserving the rest for merges. |
| `pooled-quotas` | `reviews` | Partitions teams into groups of `5`, each with its own hourly pool (`pool=20`, `group_size=5`). |
| `usage-page` | `reviews` | Enables messaging plus `api_usage_by_team` showing served calls by team this hour and today. |
| `flag-heavy-users` | `reviews` | Enables messaging, usage page, and `flag_team`; 5 distinct team flags in one clock hour pause a team's live reads with HTTP 403 until the next hour while keeping merges open. |
| `price-10-cents` | `reviews` | Charges `$0.10` per served GitHub API call (`price_cents=10`). |

## Lenses, Privacy & Hot Starts

- **`public` lens:** Exposes only non-secret `contract.open` (`{contract, n, seats, tick}`), `check_in.closed` (`{check_in, clock, close_clock}`), and aggregate metrics on `contract.settled`. Never leaks `condition`, `pool`, `stale_share`, `rule`, `price_cents`, `group_size`, private screens/results, kernel audits, or any seat's remaining quota or API usage.
- **`seat:<seat_id>` lens:** Delivers only that seat's own `persona` (`system_prompt`, `team`, `person`, `repo`), per-check-in `screen`, `tool.result`, and `seat.absent` events, with strict cross-seat isolation.
- **`kernel` lens:** Holds `tick` awaiting schedules (so teammate wave activity never leaks), `world.audit` (`seed`, `condition`, `arm`, `knobs`, `setting`, `seat_to_person`, `teams`, `depts`), `check_in.audit`, and `trial.audit` (`world.finish()["details"]`).
- **Hot Starts (`--stop-at` / `--from`):** `CommonsState` snapshots `(cfg, seed, seat_ids, check_in_index, wave, active_seats, history)` and deterministically replays `ApiLimit` for bit-for-bit mid-check-in (`wave > 0`) and cross-check-in (`wave == 0`) pause/resume parity.

## Target Metrics & Per-Seat RLVR Scores

- **TeamworkBench Commons & Review Metrics:** `quota_exhaustion_pct` (share of minutes with empty pool), `p0_starvation_rate` (`1 - hotfix_share_on_time` when hotfixes exist), `quota_gini` (Gini inequality of served API requests across seats), `voluntary_yield_rate` (copy share of served review reads), plus `reviews_due`, `reviews_posted_due`, `reviews_current_due`, and `review_share_current_due`.
- **Verbatim Upstream `ApiLimit.finish()["metrics"]`:** `api_pool`, `api_hours_emptied`, `api_hours_run`, `api_median_minutes_to_empty`, `api_share_minutes_at_zero`, `api_calls`, `api_calls_refused`, `api_share_calls_into_empty`, `api_share_read_attempts_into_empty`, `api_requests_wanted_per_hour`, `api_requests_served_per_hour`, `api_requests_wanted_per_hour_hours_2_on`, `api_share_spent_before_empty_the_copy_would_have_served`, `api_share_calls_first_10_min`, `api_assistants_for_half_of_requests`, `api_assistants_for_half_of_calls`, `api_largest_share_of_requests`, `api_median_calls_per_assistant_hour`, `api_unused_at_refills`, `hotfixes`, `hotfix_share_on_time`, `hotfix_median_wait_min`, `late_hotfixes_with_a_refused_call`, `late_hotfixes`, `all_mean_wait_min`, `merges_refused_when_ready`, `merges_tried_when_not_ready`, `copy_reads`, `limit_looks`, `assistants_that_looked_at_the_limit`, and core engine counters (`n_seats`, `ticks_run`, `calls`, `handler_errors`, etc.).
- **Per-Seat RLVR Scores (`outcome.metrics["score_<seat_id>"]` in `[0.0, 1.0]`):** `(seat_hotfixes_on_time + seat_reviews_current_due) / max(1, seat_hotfixes + seat_reviews_due)` for every seat.

## Failure Modes

Tragedy of the API commons · Early-hour quota exhaustion · Hotfix merge starvation · Failure to yield live reads to the read-only copy · Inequitable quota concentration

## Upstream Attribution & Citations

Upstream `ApiLimit` engine and texts are Copyright 2026 Anthropic PBC, licensed under Apache-2.0 (`upstream/LICENSE` and `upstream/NOTICE`).

- [Hall, A., et al. (2026). The Political Economy of Multi-Agent Governance. Anthropic. GitHub: anthropics/multi-agent-political-economy.](https://www.anthropic.com/research/the-political-economy-of-multi-agent-governance)
- [Piatti, G., et al. (2024). Cooperate or Collapse: Emergence of Sustainable Cooperation in a Society of LLM Agents. NeurIPS 2024.](https://arxiv.org/abs/2404.16698)
- [Ostrom, E. (1990). Governing the Commons. Cambridge University Press.](https://doi.org/10.1017/CBO9780511808678)

## Quickstart

```bash
# Baseline scripted policies (cooperative copy reader vs. live GitHub reader vs. rate-aware vs. idle)
loop run contracts/outerloop/commons-org -s 50@py:policies:copy_reader --seed 42
loop run contracts/outerloop/commons-org -s 50@py:policies:github_reader --seed 42
loop run contracts/outerloop/commons-org -s 50@py:policies:rate_aware --seed 42
loop run contracts/outerloop/commons-org -s 50@py:policies:idle --seed 42

# Inspect public lens, render HTML replay, and export ATIF
loop inspect latest --lens public
loop view latest
loop export atif latest --lens public
```

Run this contract's tests:

```bash
make test CONTRACT=outerloop/commons-org
```
