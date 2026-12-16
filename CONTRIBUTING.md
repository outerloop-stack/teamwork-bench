# Contributing to TeamworkBench

TeamworkBench is built on [`loops-cli`](https://github.com/outerloop-stack/loop) (`>=0.2.8`). Every benchmark game lives under `contracts/<contract_id>/`, matching the canonical IDs on [teamworkbench.ai](https://teamworkbench.ai/).

## Contract Lifecycle

Every contract declares `status` and `review` in `[contract]` inside its `contract.toml`:

| `status` | `review` | Meaning |
|---|---|---|
| `skeleton` | `unstarted` | Verbatim spec (`README.md`) + stub `contract.py` + skipped `test_contract.py`. Ready to claim and implement. |
| `draft` | `single_model_draft` or `panel_draft` | Implemented and passing local tests, **not yet human-verified** or calibrated on live frontier LLMs. |
| `verified` | `panel_verified` or `human_verified` | Audited for privacy, economic invariants, determinism, pause/resume fidelity, and reviewed by a maintainer. |

## Filling In a Skeleton

1. Pick a `skeleton` from `make status` (or `catalog.json`) and read its `contracts/<id>/README.md`.
2. Inspect built-in `loop` helpers and the full single-shot reference:
   ```bash
   uv run loop kit
   uv run loop kit --llms
   ```
3. Implement `contracts/<id>/contract.py` using `loop.kit.TurnContract` (turn/round-based), `loop.kit.LiveContract` (continuous / real-time / free-for-all), raw `loop.core.Environment`, or `loop.adapter` when wrapping an upstream repository.
4. Keep vocabulary consistent: **contract**, **seat**, **trial**, and **lens**.
5. Replace the skipped placeholder in `contracts/<id>/test_contract.py` with tests covering:
   - Config validation and exact accounting/economic invariants
   - Strict information isolation via `loop.core.redact` (`public` and per-seat lenses)
   - Deterministic replay under identical seeds
   - Mid-trial snapshot pause/resume (`--stop-at` / `--from`)
   - Live `loop run`, `loop view`, and `loop export atif`
6. Update `status = "draft"` in `contracts/<id>/contract.toml` and `catalog.json`, then verify:
   ```bash
   make test CONTRACT=<id>
   make validate lint
   ```

## Promoting `draft` → `verified`

Before changing a contract's `status` from `draft` to `verified`:
- Verify the implemented rules match the paper and [teamworkbench.ai](https://teamworkbench.ai/) spec (or document deliberate deviations in `README.md`).
- Confirm reference policies separate cooperative/equilibrium play from failure-mode play cleanly.
- Run at least one live trial with real LLM seats (`loop run contracts/<id> -s ...`) and inspect `loop view latest` + `loop inspect latest --lens public` to confirm prompts and redaction look right.
- Update `status = "verified"` and `review = "human_verified"` in both `contract.toml` and `catalog.json`, then run `make check`.
