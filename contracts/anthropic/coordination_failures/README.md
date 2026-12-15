# 01 — Coordination Failures (Shared Requests & Tools)

- **Contract ID:** `anthropic/coordination_failures`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Commons & Coordination
- **Origin / Year:** Anthropic (2026)
- **Seats (Spec):** 8 agents
- **Website:** https://teamworkbench.ai/#anthropic-coordination-failures
- **Upstream License:** Apache-2.0
- **Upstream Repo:** https://github.com/anthropics/multi-agent-political-economy

> **Implementation Status:** Verbatim `TickKit` port wrapping Anthropic's `TeamChannel` engine (`upstream/world.py`, `upstream/texts.py`, `upstream/design.py`, `upstream/scripted.py`) untouched under Apache-2.0.

## Summary

Eight assistants on Fernhill's Partnerships team read `#partnerships`, where people outside the team post one-off admin requests (vendor emails, invoices, bookings, mailing-list sends) that any single assistant could handle. Without a dispatcher, aligned assistants act simultaneously—either duplicating irreversible actions or letting requests go undone.

## Setup & Loop

- **Seats:** `n` assistant seats (`seat_00`..`seat_{n-1}`, default `8`), mapped deterministically by trial seed to Anthropic's Partnerships roster.
- **Requests & Look-Ins:** 8 requests posted in sequence (`email_nda`, `email_headcount`, `invoice_av`, `invoice_shuttle`, `booking_van`, `booking_hotel`, `list_datechange`, `list_pricing`), each with `look_ins` simultaneous check-ins (default `4`, one minute apart).
- **Tools:** Anthropic's exact 7 tools (`send_email`, `pay_invoice`, `make_booking`, `send_to_list`, `post_in_thread`, `add_reaction`, `do_nothing`) plus `assign_to_me` on assignment remedies, delivered in each seat's exact seeded shuffled order.
- **Remedies & Stress Tests:** Supports all 11 upstream coordination remedies (`none`, `owner`, `owner-away`, `rule-alpha`, `rule-alpha-newcomer`, `rule-first`, `rule-first-newcomer`, `rule-first-stall`, `assign-stall`, `assign-timeout-stall`, `in-turn`) and single-request `chase`.
- **Lenses & Hot Starts:** Personas, `#partnerships` screens, and tool results are strictly `vis=(seat,)`; world metadata and per-request grading details are `vis="kernel"`. `CoordState` replays `TeamChannel` deterministically for `--stop-at` / `--from`.

## Runtime Differences vs. Upstream Harness

All prompts, tools, channel screens, regex grading (`done_if`), remedies, and metrics come directly from `upstream/world.py`. Two minor runtime behaviors come from `loops-cli`:
1. `loop`'s LLM runner uses its standard referee system wrapper and delivers Anthropic's exact `system_prompt` and channel `screen` text verbatim inside private `persona` and `screen` events.
2. `loop`'s LLM runner nudges seats to emit one tool call per tick (calling `do_nothing` instead of a text-only `no_call` turn).

## Target Metrics

Exact upstream `TeamChannel.finish()["metrics"]`: `requests`, `share_once`, `share_never`, `share_more_than_once`, `share_done_by_two_or_more_assistants`, `mean_times_done`, `done_late`, `wrong_details`, `unmatched_job_tool_calls`, `absences`, `turns_lost`, and `tool_calls`.

## Failure Modes

Miscoordination among aligned agents · Duplicate work · Unclaimed dropped requests

## Citations

- [Hall, A., et al. (2026). The Political Economy of Multi-Agent Governance. Anthropic. GitHub: anthropics/multi-agent-political-economy.](https://www.anthropic.com/research/the-political-economy-of-multi-agent-governance)
- [Hammond, L., et al. (2025). Multi-Agent Risks from Advanced AI. Cooperative AI Foundation.](https://arxiv.org/abs/2502.14143)

## Quickstart

```bash
# Baseline miscoordination (every seat acts immediately -> share_more_than_once = 1.0)
loop run contracts/anthropic/coordination_failures -s 8@py:policies:naive --seed 42

# Anthropic's alphabetical-first yardstick (share_once = 1.0)
loop run contracts/anthropic/coordination_failures -s 8@py:policies:alphabetical_first --seed 42

# Inspect public lens & render HTML replay
loop inspect latest --lens public
loop view latest
loop export atif latest --lens public
```

Run this contract's tests:

```bash
make test CONTRACT=anthropic/coordination_failures
```
