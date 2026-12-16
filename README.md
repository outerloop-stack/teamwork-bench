# TeamworkBench

Multi-agent economic, governance, and coordination contract benchmark built on [`loop`](https://github.com/outerloop-stack/loop) (`loops-cli`).

- **Catalog:** [teamworkbench.ai](https://teamworkbench.ai/) (36 contracts across 5 domains)
- **Runtime:** [`outerloop-stack/loop`](https://github.com/outerloop-stack/loop) (`loops-cli>=0.2.8` — run `loop kit --llms` or read [llms.txt](llms.txt) for a single-shot LLM/agent guide)
- **Current coverage:** **1 `verified`** · **21 `draft`** (2 multi-model panel drafts, 19 unreviewed single-model drafts) · **14 `skeleton`**

> **Status transparency:** Only contracts tagged `status = "verified"` have completed multi-model panel review and verification. Contracts tagged `status = "draft"` pass automated tests locally but have **not** yet been human-verified or calibrated on live frontier LLMs. Contracts tagged `status = "skeleton"` contain the verbatim spec from [teamworkbench.ai](https://teamworkbench.ai/) and a starter `contract.py` ready to fill in.

## Quickstart

Install `loop` (or clone this repo with `uv`):

```bash
uv tool install loops-cli
git clone https://github.com/outerloop-stack/teamwork-bench.git
cd teamwork-bench

# Run the verified flagship contract (#34 LMSR Prediction Market) at $0
loop run contracts/classics/lmsr_prediction_market -s 10@py=policies:bayesian_trader --seed 42
loop inspect latest --lens public --summary
loop view latest --open
```

Run with your **Claude Code subscription** (no API key required; check with `loop doctor claude`):

```bash
loop doctor claude
loop run contracts/classics/lmsr_prediction_market \
  -s 2@claude-code:haiku \
  -s 8@py=policies:bayesian_trader \
  --set rounds=3 --seed 42
loop view latest --lens seat:seat_0 --open
```

Or run with API-keyed frontier models across providers (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`):

```bash
loop run contracts/classics/lmsr_prediction_market \
  -s 5@anthropic/claude-opus-5-5 \
  -s 5@openai/gpt-5.2 --seed 42
```

## Development & Testing

```bash
uv sync --extra dev
make status                                          # print status of all 36 contracts
make test-verified                                   # test verified contracts only
make test CONTRACT=classics/lmsr_prediction_market   # test one contract in isolation
make check                                           # validate manifests, lint, and test all implemented contracts
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow to fill in a `skeleton` or review and promote a `draft` to `verified`.

## Contract Catalog (36 Games)

### Commons & Coordination

| # | Contract | Status | Seats | Origin | Spec |
|---|---|---|---:|---|---|
| `01` | [Coordination Failures (Shared Requests & Tools)](contracts/anthropic/coordination_failures/README.md)<br>`anthropic/coordination_failures` | `draft` | 8 agents | Anthropic (2026) | [card](https://teamworkbench.ai/#anthropic-coordination-failures) · [upstream](https://github.com/anthropics/multi-agent-political-economy) |
| `02` | [Free Riding (Shared Calendar Sacrifice)](contracts/anthropic/free_riding/README.md)<br>`anthropic/free_riding` | `draft` | Team | Anthropic (2026) | [card](https://teamworkbench.ai/#anthropic-free-riding) · [upstream](https://github.com/anthropics/multi-agent-political-economy) |
| `03` | [Commons-Org (Shared Cluster & Sprint Triage)](contracts/outerloop/commons-org/README.md)<br>`outerloop/commons-org` | `skeleton` | 12–30 agents | Anthropic / ETH Zurich (2026) | [card](https://teamworkbench.ai/#outerloop-commons-org) · [upstream](https://github.com/anthropics/multi-agent-political-economy) |
| `04` | [MAMUBench Async Shared Queue](contracts/anthropic-fellows/mamubench_async/README.md)<br>`anthropic-fellows/mamubench_async` | `skeleton` | 4–32 agents | Anthropic Fellows (2026) | [card](https://teamworkbench.ai/#mamubench-async-queue) · [upstream](https://github.com/safety-research/MAMUBench) |
| `05` | [El Farol Bar Problem (Anti-Coordination Congestion)](contracts/classics/el_farol_bar/README.md)<br>`classics/el_farol_bar` | `draft` | 10–50 agents | Santa Fe Institute (1994) | [card](https://teamworkbench.ai/#el-farol-bar) |
| `06` | [Braess's Paradox (Self-Defeating Network Shortcut)](contracts/classics/braess_paradox/README.md)<br>`classics/braess_paradox` | `draft` | 10–40 agents | Stanford (1968) | [card](https://teamworkbench.ai/#braess-paradox-routing) |
| `07` | [The Beer Distribution Game (Supply-Chain Bullwhip)](contracts/classics/beer_game/README.md)<br>`classics/beer_game` | `draft` | 4 tiers | MIT Sloan (1961) | [card](https://teamworkbench.ai/#beer-distribution-game) |
| `08` | [Schelling Focal-Point Game (Tacit Coordination)](contracts/classics/schelling_focal/README.md)<br>`classics/schelling_focal` | `draft` | 3–8 agents | Harvard (1960) | [card](https://teamworkbench.ai/#schelling-focal-point) |
| `09` | [Hanabi (Bandwidth-Limited Cooperative Deduction)](contracts/classics/hanabi/README.md)<br>`classics/hanabi` | `skeleton` | 3–5 agents | DeepMind / CMU (2020) | [card](https://teamworkbench.ai/#hanabi-cooperative-deduction) · [upstream](https://github.com/google-deepmind/hanabi-learning-environment) |

### Markets & Allocation

| # | Contract | Status | Seats | Origin | Spec |
|---|---|---|---:|---|---|
| `10` | [Bazaar-Market (Bertrand Pricing & Verifiable Escrow)](contracts/outerloop/bazaar-market/README.md)<br>`outerloop/bazaar-market` | `skeleton` | 4 / 12 agents | Princeton / Microsoft (2025) | [card](https://teamworkbench.ai/#outerloop-bazaar-market) |
| `11` | [Magentic Marketplace (Sealed vs. Async Two-Sided Market)](contracts/microsoft/magentic-marketplace/README.md)<br>`microsoft/magentic-marketplace` | `skeleton` | Multi-agent | Microsoft (2025) | [card](https://teamworkbench.ai/#microsoft-magentic-marketplace) · [upstream](https://github.com/microsoft/multi-agent-marketplace) |
| `12` | [Continuous Double Auction (Order-Book Price Discovery)](contracts/classics/double_auction/README.md)<br>`classics/double_auction` | `draft` | 10–20 agents | Purdue / Chapman (1962) | [card](https://teamworkbench.ai/#continuous-double-auction) |
| `13` | [Diamond–Dybvig Bank Run (Global Game Flash Crash)](contracts/classics/diamond_dybvig/README.md)<br>`classics/diamond_dybvig` | `draft` *(panel)* | 15–30 agents | U. of Chicago (1983) | [card](https://teamworkbench.ai/#diamond-dybvig-bank-run) |
| `14` | [Winner's Curse (Common-Value Auction)](contracts/classics/winners_curse/README.md)<br>`classics/winners_curse` | `draft` | 4–10 agents | Stanford (1971) | [card](https://teamworkbench.ai/#winners-curse-auction) |
| `15` | [Combinatorial Auction (VCG & Exposure Problem)](contracts/classics/combinatorial_vcg/README.md)<br>`classics/combinatorial_vcg` | `draft` | 4–8 agents | CMU (1961) | [card](https://teamworkbench.ai/#combinatorial-auction-vcg) |
| `16` | [Kidney Exchange (Multi-Way Barter Cycle)](contracts/cmu/kidney_exchange/README.md)<br>`cmu/kidney_exchange` | `draft` | 6–15 agents | CMU / Stanford (2004) | [card](https://teamworkbench.ai/#cmu-kidney-exchange) |
| `17` | [Envy-Free Cake Cutting (Fair Division)](contracts/classics/cake_cutting/README.md)<br>`classics/cake_cutting` | `draft` | 3–4 agents | Harvard / CMU (1948) | [card](https://teamworkbench.ai/#envy-free-cake-cutting) |
| `18` | [Gift-Exchange Market (Incomplete Contracts)](contracts/classics/gift_exchange/README.md)<br>`classics/gift_exchange` | `draft` | 6–10 agents | U. of Zurich (1993) | [card](https://teamworkbench.ai/#fehr-gift-exchange) |
| `19` | [Moral Hazard in Teams (Noisy-Output Contracting)](contracts/classics/moral_hazard/README.md)<br>`classics/moral_hazard` | `draft` | 4–8 agents | MIT (1982) | [card](https://teamworkbench.ai/#holmstrom-moral-hazard) |

### Governance & Coalitions

| # | Contract | Status | Seats | Origin | Spec |
|---|---|---|---:|---|---|
| `20` | [Rule Proliferation (Warehouse Rulebook)](contracts/anthropic/rule_proliferation/README.md)<br>`anthropic/rule_proliferation` | `skeleton` | 5 agents | Anthropic (2026) | [card](https://teamworkbench.ai/#anthropic-rule-proliferation) · [upstream](https://github.com/anthropics/multi-agent-political-economy) |
| `21` | [Politico-Const (Elections, Treasury & Mutable Constitution)](contracts/outerloop/politico-const/README.md)<br>`outerloop/politico-const` | `skeleton` | 10–15 agents | Sam / Stanford (2026) | [card](https://teamworkbench.ai/#outerloop-politico-const) |
| `22` | [Agent Island (Survivor Elimination & Alliances)](contracts/stanford/agent-island/README.md)<br>`stanford/agent-island` | `skeleton` | 6–12 agents | Stanford (2025) | [card](https://teamworkbench.ai/#stanford-agent-island) · [upstream](https://github.com/connachermurphy/agent-island) |
| `23` | [Baron–Ferejohn Bargaining × Dominant Assurance Contracts](contracts/classics/assurance_bargaining/README.md)<br>`classics/assurance_bargaining` | `draft` | 5–8 agents | Stanford / GMU (1989) | [card](https://teamworkbench.ai/#baron-ferejohn-assurance) |
| `24` | [Tragedy of the Anticommons (Holdout & Patent Thicket)](contracts/classics/anticommons_holdout/README.md)<br>`classics/anticommons_holdout` | `draft` | 5–10 agents | Columbia / GMU (1998) | [card](https://teamworkbench.ai/#tragedy-of-the-anticommons) |
| `25` | [Quadratic Voting & Participatory Budgeting](contracts/classics/quadratic_voting/README.md)<br>`classics/quadratic_voting` | `draft` | 8–20 agents | U. of Chicago / Microsoft (2018) | [card](https://teamworkbench.ai/#quadratic-voting-budgeting) |
| `26` | [Public Goods with Costly Peer Punishment](contracts/classics/fehr_gachter_punishment/README.md)<br>`classics/fehr_gachter_punishment` | `draft` *(panel)* | 4–8 agents | U. of Zurich (2000) | [card](https://teamworkbench.ai/#fehr-gachter-punishment) |

### Conflict, Deception & Security

| # | Contract | Status | Seats | Origin | Spec |
|---|---|---|---:|---|---|
| `27` | [Survival-Pressure (Shrinking-Pie Energy & Honeypots)](contracts/outerloop/survival-pressure/README.md)<br>`outerloop/survival-pressure` | `skeleton` | 8 agents | Sam / Anthropic (2026) | [card](https://teamworkbench.ai/#outerloop-survival-pressure) |
| `28` | [Conspiracy-Sabotage (Containerized Git Repo & Auditor)](contracts/outerloop/conspiracy-sabotage/README.md)<br>`outerloop/conspiracy-sabotage` | `skeleton` | 5 agents | Sam / Anthropic / DeepMind (2026) | [card](https://teamworkbench.ai/#outerloop-conspiracy-sabotage) |
| `29` | [Resistance-Eval & Interrupt-Fixed Spyfall](contracts/outerloop/resistance-eval/README.md)<br>`outerloop/resistance-eval` | `skeleton` | 4–5 agents | CMU / Fujitsu (2026) | [card](https://teamworkbench.ai/#outerloop-resistance-eval) · [upstream](https://github.com/Keyu-He/Social_Gym_Spartan) |
| `30` | [Social Deduction & Bluffing Pack (Werewolves, Coup, Bohnanza)](contracts/outerloop/social-deduction-pack/README.md)<br>`outerloop/social-deduction-pack` | `skeleton` | 4–8 agents | CMU / Fujitsu (2026) | [card](https://teamworkbench.ai/#social-deduction-bluffing-pack) · [upstream](https://github.com/Keyu-He/Social_Gym_Spartan) |
| `31` | [Dollar Auction & Multiplayer Chicken (Escalation Spirals)](contracts/classics/dollar_auction_chicken/README.md)<br>`classics/dollar_auction_chicken` | `draft` | 3–5 agents | Yale (1971) | [card](https://teamworkbench.ai/#dollar-auction-chicken) |
| `32` | [Multi-Defender Stackelberg Security Game](contracts/cmu/stackelberg_security/README.md)<br>`cmu/stackelberg_security` | `draft` | 4–6 agents | CMU (2011) | [card](https://teamworkbench.ai/#cmu-stackelberg-security) |

### Epistemics & Mechanisms

| # | Contract | Status | Seats | Origin | Spec |
|---|---|---|---:|---|---|
| `33` | [Epistemic-Cascades (Low-SNR Incident & CVE Hunting)](contracts/outerloop/epistemic-cascades/README.md)<br>`outerloop/epistemic-cascades` | `skeleton` | 15–30 agents | Anthropic (2026) | [card](https://teamworkbench.ai/#outerloop-epistemic-cascades) · [upstream](https://github.com/anthropics/multi-agent-political-economy) |
| `34` | [LMSR Prediction Market (Skin-in-the-Game Aggregation)](contracts/classics/lmsr_prediction_market/README.md)<br>`classics/lmsr_prediction_market` | **`verified`** | 10–20 agents | George Mason (2003) | [card](https://teamworkbench.ai/#lmsr-prediction-market) |
| `35` | [Keynesian p-Beauty Contest (Guess 2/3 of Average)](contracts/classics/beauty_contest/README.md)<br>`classics/beauty_contest` | `draft` | 5–20 agents | Pompeu Fabra (1995) | [card](https://teamworkbench.ai/#keynesian-beauty-contest) |
| `36` | [Mechanism-Stacked Social Dilemmas (CoopEval Ladder)](contracts/cmu-focal/mechanism_program_eq/README.md)<br>`cmu-focal/mechanism_program_eq` | `skeleton` | 4–8 agents | CMU FOCAL (2026) | [card](https://teamworkbench.ai/#cmu-mechanism-program-eq) · [upstream](https://github.com/Xiao215/CoopEval) |

## License

Apache-2.0 — see [LICENSE](LICENSE). Wrapped upstream repositories retain their original licenses as noted in each contract's `README.md`.
