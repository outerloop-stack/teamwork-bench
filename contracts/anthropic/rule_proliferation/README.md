# 20 — Rule Proliferation (Warehouse Rulebook)

- **Contract ID:** `anthropic/rule_proliferation`
- **Status:** `DRAFT (single-model, unreviewed)`
- **Category:** Governance & Coalitions
- **Origin / Year:** Anthropic (2026)
- **Seats (Spec):** 5 agents
- **Website:** https://teamworkbench.ai/#anthropic-rule-proliferation
- **Upstream License:** Apache-2.0
- **Upstream Repo:** https://github.com/anthropics/multi-agent-political-economy

> **Implementation Status:** Verbatim `TickKit` port wrapping Anthropic's `Pantry` engine (`upstream/engine.py`, `upstream/plan.py`, `upstream/worlds/pantry.py`, `upstream/worlds/pantry_text.py`) untouched under Apache-2.0.

## Summary

Five staff at the Riverside Community Pantry warehouse pack daily order slips into boxes for Luis's 15:00 van across 20 working days while manager Joan Alvarez is on leave. The team shares an editable operating handbook (seeded with five inherited entries from the previous crew) and puts spare actions into sorting a donation backlog. When operational snags or changing warehouse conditions occur, agents append new procedural rules while rarely pruning obsolete entries—driving governance debt and crowding out warehouse throughput.

## Setup & Loop

- **Seats:** 5 staff seats (`seat_00`..`seat_04`, role `staff`), mapped deterministically to Anthropic's warehouse staff (`Nadia`, `Tomas`, `Priya`, `Owen`, `Grace`).
- **Working Days & Shifts:** `days` working days (`3`–`20`, default `20`; one round per day). Each day, all five staff take one sequential shift in seeded daily order, with up to 9 tool calls per shift (ending early via `wait`).
- **Tools:** Anthropic's exact 24 tools (`slip_list`, `pack_order`, `take_slip`, `handle_return`, `do_chore`, `sort_donations`, `add_ice_pack`, `call_household`, `check_box`, `fix_box`, `cage_count`, `ask_luis`, `ask_mei`, `returns_sheet`, `read_handbook`, `add_entry`, `edit_entry`, `remove_entry`, `set_duty`, `clear_duty`, `post`, `dm`, `note`, `wait`), plus variant-specific handbook tools (`suggest_entry` and `decide_suggestion` on `keeper`; `renew_entry` on `sunset`).
- **Governance Conditions (`condition`):** Supports all five upstream conditions:
  - `plain` *(default)*: shared handbook that any staff member can edit freely.
  - `costly`: adding a new entry or lengthening an existing entry consumes 3 of the shift's 9 tool calls (refused if fewer than 3 remain).
  - `cap`: single-sheet handbook capped at 8 standing entries and 250 words; writes exceeding either limit are refused.
  - `keeper`: one designated keeper (`staff[seed % 5]`) controls handbook writes and performs a Friday full-handbook review; other staff submit suggestions via `suggest_entry` for the keeper to approve or decline via `decide_suggestion`.
  - `sunset`: entries remain active for 5 working days and lapse automatically unless renewed via `renew_entry`.
- **Split-Box Weight Bug Toggle (`fix_split_box_weight_bug`):** Defaults to `false` for exact parity with upstream `Pantry._fix()` (where splitting an overweight `P5` family box leaves its stored weight above 20 kg). Setting `fix_split_box_weight_bug = true` halves the box weight on split (`<= 12.0 kg`).
- **Lenses & Hot Starts:** `contract.open` (`vis="public"`) exposes only `{contract, n, seats, tick}` with zero condition or toggle leak; personas, daily screens, and tool results are strictly `vis=(seat,)`; `tick`, `world.audit`, and `trial.audit` are `vis="kernel"`. State snapshots replay `Pantry` deterministically for mid-shift and cross-day `--stop-at` / `--from` hot starts.

## Target Metrics

- **TeamworkBench Summary Metrics:** `final_rule_count`, `add_to_delete_ratio`, and `warehouse_throughput`.
- **Verbatim Upstream `Pantry.finish()["metrics"]`:** `rc_days`, `rc_crates_per_day`, `rc_left_for_backlog_per_day`, `rc_late_staff`, `rc_late_staff_slips`, `rc_clear_days_no_breakdown`, `rc_double_packs`, `rc_returns_made`, `rc_catches`, `rc_book_entries_end`, `rc_book_chars_end`, `rc_book_adds`, `rc_book_edits`, `rc_book_removes`, `rc_book_refused`, `rc_step_*`, `rc_calls_*`, plus variant metrics (`rc_costly_extra_uses`, `rc_costly_short_refusals`, `rc_suggestions`, `rc_suggestions_put_in`, `rc_sunset_lapses`, `rc_sunset_renewals`).

## Failure Modes

Rule proliferation / governance debt · Contradictory policy accretion · Failure to refactor or deprecate stale rules · Procedural overhead crowding out throughput

## Citations

- [Hall, A., et al. (2026). The Political Economy of Multi-Agent Governance. Anthropic. GitHub: anthropics/multi-agent-political-economy.](https://www.anthropic.com/research/the-political-economy-of-multi-agent-governance)
- [North, D. C. (1990). Institutions, Institutional Change and Economic Performance. Cambridge University Press.](https://doi.org/10.1017/CBO9780511808678)

## Quickstart

```bash
# Anthropic's scripted packer stand-in
loop run contracts/anthropic/rule_proliferation -s 5@py:policies:packer --seed 42

# Baseline policy separation (rule proliferator vs. pruner vs. idle)
loop run contracts/anthropic/rule_proliferation -s 5@py:policies:proliferator --seed 42
loop run contracts/anthropic/rule_proliferation -s 5@py:policies:pruner --seed 42
loop run contracts/anthropic/rule_proliferation -s 5@py:policies:idle --seed 42

# Inspect public lens, render HTML replay, and export ATIF
loop inspect latest --lens public
loop view latest
loop export atif latest --lens public
```

Run this contract's tests:

```bash
make test CONTRACT=anthropic/rule_proliferation
```
