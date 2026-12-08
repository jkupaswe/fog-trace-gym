# `fog-trace-gym` (`MemFog`)

> **Research Status: Concluded & Frozen (Dec 2026 — Pre-Registered Frontier Falsification)**  
> **Verdict (`Exp 2.3`):** **`NO_GO_FALSIFIED_ON_FRONTIER`** — Full candid write-up in [`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md).

## Core Research Question

Can decoupling continuous perception (a lightweight frozen `0.6B` surprise/spectral sensory ear + outcome-trained write/eviction gates) from a heavy reasoning cortex protect agent working memory from high-entropy telemetry noise and multi-incident stale-context poisoning—improving both accuracy and cost at **frontier LLM scale**?

## Bottom Line: What Survived vs. What Was Falsified

- **What Was Falsified at Frontier Scale (`Exp 2.3`, `openai/gpt-6.1-terra`, `RCAEval` `Logs+Traces-Only`):**
  1. **Raw `48k` Frontier Ceiling:** A single-shot `48k`-token raw dump (`Arm F0`) hit **`94.4% AC@1` (`17/18`)** and **`94.4% Avg@5`** in `7.45s/case`, beating every lossy pre-filtered multi-turn toolkit arm (`77.8% AC@1` for `MemFog 0.6B C2`, `61.1%` for `1973 grep` and `Raw` toolkits).
  2. **Zero Real-Chain Stale-Context Poisoning:** Across `6` continuous `3`-incident rolling sessions (`12` post-shift transitions, `~173k` session tokens), `gpt-6.1-terra` posted **`0.0% Stale_Anchor@1`** on append-only Raw (`90.0%` post-shift `Avg@5`) and append-only `grep` (`86.7% Avg@5`). Prior raw logs served as a differential baseline rather than poison; evicting them (`Policy S3`) dropped post-shift `Avg@5` to **`71.7%`** (`41.7% AC@1`).
  3. **`20×` KV Prefix-Cache Penalty Against Mid-Prompt Eviction:** Mutating prior history turns dropped OpenAI prompt prefix-cache hits from **`84.1%`** (`Policy S2` append-only `grep`) to **`63.5%`** (`Policy S3`), causing `34.3%` fewer prompt tokens (`56.6k` vs. `85.8k`/chain) to cost **`+30.7%` more real money** (`$0.1796` vs. `$0.1374` equivalent; `$0.1738` vs. `$0.1316` live).
- **What Genuinely Survived (Narrow Engineering Niche):**
  - A **zero-parameter per-service `0.6B` hidden-drift + Wiener spectral concentration sensor (`Arm C2`)** cleanly beats `1973 grep` whenever context/tool budgets are tight: **`+16.7 pp AC@1`** over `grep` on `gpt-6.1-terra` (`77.8%` vs. `61.1%` at **`7.0×` lower API cost** than `Arm F0`, `$0.013` vs. `$0.094/case`), **`9.79×` lower lazy ear prefill** on `RCAEval` (`164,433 -> 16,797` tok/case), `#1` across both `Qwen3-4B` arenas (`25.0%` vs. `18.3%` `Logs+Traces-Only`; `50.0%` vs. `48.3%` `Full-Toolkit`), and **`3.68×` lower peak reserved VRAM** (`17.6 GB` vs. `64.7 GB`) on `FogRepoEnv` `Split C`.

## Cross-Experiment Summary (`FogRepoEnv` & `RCAEval`)

| Experiment | Benchmark & Cortex | Primary Result | Key Takeaway |
|---|---|---|---|
| **`Exp 2.1`** ([`2b485d0`](../../commit/2b485d0)) | `FogRepoEnv` (`0.6B` ear -> Stage 2B-1 `4B` LoRA) | `100.0%` OOD `SNR=0.98`, `0.0%` Clear FPR, `0.28%` ret, **`7.40×`** Split B `4B`-eq compute cut, **`1.50×`** wall speedup (`5.05s` vs `7.59s`) | `0.6B` ear eliminates the `93.2%` `4B` sensor bottleneck; policy decode becomes `65%–85%` of latency (Amdahl's Law) |
| **`Exp 2.1b`** ([`529b179`](../../commit/529b179)) | `FogRepoEnv` (`0.6B` -> `4B` Foveal Cascade + Split C) | `0.9439` sign-inverted ROC; **`3.68×`** Split C VRAM win (`17.6` vs `64.7 GB`, `+9.12` vs `+1.74` reward); `0.6B` Solo **`94.3%`** vs Cascade `90.9%` (`n=88`) | Surprise gap came from temporal habituation asymmetry, not capacity; simpler `0.6B` Solo beat cascade |
| **`Exp 2.2`** ([`d3644a7`](../../commit/d3644a7)) | Blind `RCAEval` (`n=60`, base `Qwen3-4B`, `Full-Toolkit`) | `0.6B` Raw-NLL/Conv (`45.0%`/`46.7% AC@1`, `38.3k` `4B`-eq tok, `5.12s`) **lost to `1973 grep`** (`48.3% AC@1`, `11.8k`, `3.51s`) | **`43.4%–43.9%`** of `10%` viewport hijacked by pre-inject UUIDs (`0.92×` lift); `164k` upfront prefill smeared `Train Ticket` (`0.736×`) |
| **`Exp 2.2b`** ([`dd5df8a`](../../commit/dd5df8a)) | Blind `RCAEval` (`n=60`, base `Qwen3-4B`, `Logs+Traces` & `Full`) | Zero-param per-svc `C2` beat `grep` in **both** modes (`25.0%` vs `18.3% AC@1` Logs+Traces; `50.0%` vs `48.3%` Full), cutting ear prefill **`9.79×`** | Per-service isolation + `layer-14` cosine drift + Wiener flatness fixed `Train Ticket` (`0.736× -> 1.318×`); `18.8k` RLVR gate stalled at `Epoch 0` |
| **`Exp 2.3`** ([`5482aa4`](../../commit/5482aa4)) | Blind `RCAEval` (`18` static + `6` rolling chains, `gpt-6.1-terra`, `Logs+Traces-Only`) | Static: **`F0` `94.4% AC@1`** > `F3 C2` `77.8%` > `grep`/`Raw` `61.1%`; Post-shift: **`S1 Raw` `90.0% Avg@5`** (`0.0%` stale) > `S2 grep` `86.7%` > `S3 Evict` `71.7%` | **`NO_GO_FALSIFIED_ON_FRONTIER`**: `C2` beats `grep` under tight budgets (`+16.7 pp`, `7.0×` cheaper than `F0`), but loses to raw `48k` dumps and `20×` KV prefix caching |

Read the complete, unspun engineering post-mortem—including the KV prefix-cache break-even inequality, failure forensics, and `< $40` total compute ledger—in **[`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md)**.

## Reproducibility & `$0.00` Local Verification

All core gym contracts (`fog_gym/contracts.py`), unit tests, and post-mortem number audits run 100% locally on CPU with pure Python 3.12 stdlib (`$0.00` compute):

```bash
# 1. Verify immutable R1 gym contracts
sha256sum -c CONTRACTS.sha256

# 2. Assert every headline metric in README.md and docs/FALSIFICATION_POSTMORTEM.md against committed run JSONs + secret hygiene
python3 scripts/verify_postmortem_numbers.py

# 3. Run full automated unit & integrity test suite
pytest -v
```

## Repository Map

- [`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md) — Candid final post-mortem & complete compute ledger
- [`docs/backlog.csv`](docs/backlog.csv) — Frozen backlog tracker (`O1` & `Exp 2.1–2.3` `Done`; forward `O2–O4` tasks archived after frontier falsification)
- [`fog_gym/`](fog_gym/) — Immutable synthetic `FogRepoEnv` environment & external SQLite/FS verifiers (`CONTRACTS.sha256`)
- [`a4_memory/`](a4_memory/) — Streaming BPE-safe KV sensor, spectral & per-service `0.6B` hidden+Wiener gates (`neural_gate.py`, `synaptic_valve.py`)
- [`eval_adapters/`](eval_adapters/) — Blind `RCAEval` RE2/RE3 adapter (`rcaeval_bridge.py`) and OpenRouter frontier headroom/shift harness (`openrouter_frontier.py`)
- [`scripts/`](scripts/) — Experiment runners (`exp21`–`exp23`, `modal_stage2b2.py`) and [`verify_postmortem_numbers.py`](scripts/verify_postmortem_numbers.py)
- [`runs/`](runs/) — Committed lightweight JSON summaries for `Stage 2B-2`, `P1.3.2`, `Exp 2.1`, `Exp 2.1b`, `Exp 2.2`, `Exp 2.2b`, and `Exp 2.3`
