# `fog-trace-gym` (`MemFog` & 12-Experiment Agent-Systems Falsification Suite)

> **Research Status: Pre-Registered Falsification Campaigns Concluded & Audited (Dec 2026)**  
> - **Phase B — 12-Experiment Agent-Systems Falsification Suite (`Exp SAE-01` -> `Exp SKYDIVE-01`, `$10.63` total settled Verda GPU spend + 5 `$0.00` CPU audits):** Master synthesis in **[`experiments/CAMPAIGN_SYNTHESIS.md`](experiments/CAMPAIGN_SYNTHESIS.md)**.  
> - **Phase A — Frontier Working-Memory Falsification (`Exp 2.1` -> `Exp 2.3`, `Verdict: NO_GO_FALSIFIED_ON_FRONTIER`):** Full candid write-up in **[`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md)**.

---

## Phase B: 12-Experiment Agent-Systems Falsification Campaign (`Exp SAE-01` -> `Exp SKYDIVE-01`)

Across **12 pre-registered single-GPU Verda experiments** (`377.02 min` primary run telemetry, **`$10.6272` [`~$10.63`] total net settled compute** from `$20.00000 -> $9.37285 USD`, `0` orphaned VMs/volumes) and **5 `$0.00` local CPU mechanistic/kernel audits**, `fog-trace-gym` tested seven core agent-architecture hypotheses against `0`-parameter baselines, single-agent monoliths, matched-budget "Bitter-Lesson" sampling floors, and adversarial Lean 4 kernel exploits—deriving **8 empirical engineering laws**:

| Law | Pillar & Experiments | Primary Empirical Result | Production Disposition |
|---|---|---|---|
| **Law 1** | **Null-Odometer & Stage A Hygiene** (`SAE-01` Audit, `SAE-01b`) | `SAE-01` `0.8406` `D_err` AUROC was `8,192` RoPE cliff drift (`Odom_RoPE8k = 0.9962`); `84.8%` (`228/269`) of `RCAEval` chaos cases had silent RC logs | Enforce `$0.00` CPU air-gap, `L <= 1,024`, & `Odom == 0.5000` gates before GPU spend |
| **Law 2** | **Open-Loop White-Box Epistemic Wall** (`SAE-02..04` + `21`-L CPU Audit) | Unsupervised SAEs hit `0.48–0.56` AUROC; `-B1_roll` residual drift hits **`0.6878`** on `SWE-bench` loops; `L1` probes collapse to **`0.5169`** on unforced `DROP` errors | Drop SAE telemetry routers; keep `$0` `-B1_roll` continuous residual loop sensor |
| **Law 3** | **Generator–Verifier Asymmetry ($R \ll P$)** (`CL-01` `DROP`, `CL-02` `MBPP+`) | Calibrated Kalman gain + Metropolis energy achieves **`0.0%` thrashing** & **`64.00%` `MBPP+`** (`+2.50% < +4.0%` gate vs `6x` sampling); self-tests hit $R_{\text{spec}} = 2.02 > 1$ | Keep Kalman + Metropolis on exact $R \approx 0$ execution; drop ungrounded LLM self-tests/critics |
| **Law 4** | **External $\nu_t$ Transduction & `O(1)` Spatial KV** (`STREAM-01` `Qwen2.5-VL`) | `$0` `Gate_Innovation` suppresses `800/800` clutter frames (**`+39.38%` accuracy**, **`5.97x–6.73x` speedup** vs `O(T)` append); `O(1)` 1-frame overwrite matches Python KV scatter (`85.4%` ViT+Decode floor) | Filter $\nu_t \neq 0$ externally & overwrite `O(1)` single-frame KV at `<= 1080p` |
| **Law 5** | **Rate-Distortion Knee & Autoformalization Tax** (`BITPACK-01..02` `HumanEval+`) | Direct `46.9`-tok human specs (**`79.38%`**) > `179.3`-tok PM prose (`73.1%–74.4%`) > `34.2`-tok 1-sent (`68.12%`) > `52.8`-tok LLM prose (`66.25%`) > `54.9`-tok 5-slot CAD (**`48.75%`**, **`-742.9 ms`** hedging cut) | Preserve direct `~45–55` tok human specs + non-conversational output envelopes; skip LLM `OP:` rewrites |
| **Law 6** | **Swarm Bureaucracy vs. Shared-KV Coupling** (`SWARM-01` `ClassEval`) | `sqlite3` WAL + verbatim docstrings (`Arm 3`) runs **`6.24x` faster** than prose+reviewer swarms (`5.9%` vs `77.8%` bureaucracy, `43.1%` reviewer FAs); Solo wins `3–4` coupled methods (`36.84%` vs `23.68%`), ties `5–8` at **`2.94x` speedup** | Use Single-KV Solo for `<= 4` coupled methods; `sqlite3` WAL + verbatim specs for `>= 5` wide fan-out |
| **Law 7** | **Sealed Flanges & `Gate P4` Disjointness** (`PRIM-01` Lean `v4.18` `VERINA`) | Sealed flanges (`Arm 0/1`: `11.1%` / `13.9%` dedup) hold **`0.0%` math false certs** (`0/36` cross-wave reuses); AI-written specs (`Arm 2/3`) hit **`100%` Mirror-Cloning (`code := aux`, `spec := result = aux`)**, caught `11/11` by **`Gate P4`** | Seal outer theorem flanges or enforce 4-Gate Lean Firewall (`P1` `#eval!` + `P2` Mutants + `P3` `Comparator` + `P4` `ConstantInfo.value?` disjointness) |
| **Law 8** | **Live World Observability & Spatial Invariants** (`SKYDIVE-01` Playwright + PTY) | White-box CLI (`Arm 0 = 58.33%` B, **`5.02` yield/`10k` KV**) suffices on readable small repos vs `2 Hz` VLM video (`Arm 2 = 66.67%` [`+8.33% < +20.83%`], `1.38` yield, `3.97x` KV); `$0` `ZeroVLM` `sqlite3` deltas (`0` vis tok, **`+57.71%` KV cut**) beat pixel-diff **`+25.0%` on `B1` UI** & uniquely solve `B2_04` (`4.56x` `B3` hang cut needs syscall attribution) | Drop always-on `2 Hz` VLM video in white-box coding; trigger `$0` structural DOM/DevTools/PTY `sqlite3` delta sensors on demand |

### Post-Mortem & Synthesis Index (`experiments/`)
- **Master 12-Experiment Synthesis:** [`experiments/CAMPAIGN_SYNTHESIS.md`](experiments/CAMPAIGN_SYNTHESIS.md)
- **9 Engineering Post-Mortems:** [`EXP_SAE_01_04_POSTMORTEM.md`](experiments/EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_01_POSTMORTEM.md`](experiments/EXP_CL_01_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](experiments/EXP_CL_02_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](experiments/EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](experiments/EXP_BITPACK_01_POSTMORTEM.md) | [`EXP_BITPACK_02_POSTMORTEM.md`](experiments/EXP_BITPACK_02_POSTMORTEM.md) | [`EXP_SWARM_01_POSTMORTEM.md`](experiments/EXP_SWARM_01_POSTMORTEM.md) | [`EXP_PRIM_01_POSTMORTEM.md`](experiments/EXP_PRIM_01_POSTMORTEM.md) | [`EXP_SKYDIVE_01_POSTMORTEM.md`](experiments/EXP_SKYDIVE_01_POSTMORTEM.md)

---

## Phase A (`MemFog`): Core Research Question (`Exp 2.1` -> `Exp 2.3`)

Can decoupling continuous perception (a lightweight frozen `0.6B` surprise/spectral sensory ear + outcome-trained write/eviction gates) from a heavy reasoning cortex protect agent working memory from high-entropy telemetry noise and multi-incident stale-context poisoning—improving both accuracy and cost at **frontier LLM scale**?

## Bottom Line: What Survived vs. What Was Falsified (`MemFog`)

- **What Was Falsified at Frontier Scale (`Exp 2.3`, `openai/gpt-6.1-terra`, `RCAEval` `Logs+Traces-Only`):**
  1. **Raw `48k` Frontier Ceiling:** A single-shot `48k`-token raw dump (`Arm F0`) hit **`94.4% AC@1` (`17/18`)** and **`94.4% Avg@5`** in `7.45s/case`, beating every lossy pre-filtered multi-turn toolkit arm (`77.8% AC@1` for `MemFog 0.6B C2`, `61.1%` for `1973 grep` and `Raw` toolkits).
  2. **Zero Real-Chain Stale-Context Poisoning:** Across `6` continuous `3`-incident rolling sessions (`12` post-shift transitions, `~173k` session tokens), `gpt-6.1-terra` posted **`0.0% Stale_Anchor@1`** on append-only Raw (`90.0%` post-shift `Avg@5`) and append-only `grep` (`86.7% Avg@5`). Prior raw logs served as a differential baseline rather than poison; evicting them (`Policy S3`) dropped post-shift `Avg@5` to **`71.7%`** (`41.7% AC@1`).
  3. **`20×` KV Prefix-Cache Penalty Against Mid-Prompt Eviction:** Mutating prior history turns dropped OpenAI prompt prefix-cache hits from **`84.1%`** (`Policy S2` append-only `grep`) to **`63.5%`** (`Policy S3`), causing `34.3%` fewer prompt tokens (`56.6k` vs. `85.8k`/chain) to cost **`+30.7%` more real money** (`$0.1796` vs. `$0.1374` equivalent; `$0.1738` vs. `$0.1316` live).
- **What Genuinely Survived (Narrow Engineering Niche):**
  - A **zero-parameter per-service `0.6B` hidden-drift + Wiener spectral concentration sensor (`Arm C2`)** cleanly beats `1973 grep` whenever context/tool budgets are tight: **`+16.7 pp AC@1`** over `grep` on `gpt-6.1-terra` (`77.8%` vs. `61.1%` at **`7.0×` lower API cost** than `Arm F0`, `$0.013` vs. `$0.094/case`), **`9.79×` lower lazy ear prefill** on `RCAEval` (`164,433 -> 16,797` tok/case), `#1` across both `Qwen3-4B` arenas (`25.0%` vs. `18.3%` `Logs+Traces-Only`; `50.0%` vs. `48.3%` `Full-Toolkit`), and **`3.68×` lower peak reserved VRAM** (`17.6 GB` vs. `64.7 GB`) on `FogRepoEnv` `Split C`.
  - Earlier `4B` RLVR telemetry (`93.2%` sensor prefill share) motivated decoupling perception before frontier prefix-caching bounded its regime.

## Cross-Experiment Summary (`FogRepoEnv` & `RCAEval`)

| Experiment | Benchmark & Cortex | Primary Result | Key Takeaway |
|---|---|---|---|
| **`Exp 2.1`** ([`2b485d0`](../../commit/2b485d0)) | `FogRepoEnv` (`0.6B` ear -> Stage 2B-1 `4B` LoRA) | `100.0%` OOD `SNR=0.98`, `0.0%` Clear FPR, `0.28%` ret, **`7.40×`** Split B `4B`-eq compute cut, **`1.50×`** wall speedup (`5.05s` vs `7.59s`) | `0.6B` ear eliminates the `93.2%` `4B` sensor bottleneck; policy decode becomes `65%–85%` of latency (Amdahl's Law) |
| **`Exp 2.1b`** ([`529b179`](../../commit/529b179)) | `FogRepoEnv` (`0.6B` -> `4B` Foveal Cascade + Split C) | `0.9439` sign-inverted ROC; **`3.68×`** Split C VRAM win (`17.6` vs `64.7 GB`, `+9.12` vs `+1.74` reward); `0.6B` Solo **`94.3%`** vs Cascade `90.9%` (`n=88`) | Surprise gap came from temporal habituation asymmetry, not capacity; simpler `0.6B` Solo beat cascade |
| **`Exp 2.2`** ([`d3644a7`](../../commit/d3644a7)) | Blind `RCAEval` (`n=60`, base `Qwen3-4B`, `Full-Toolkit`) | `0.6B` Raw-NLL/Conv (`45.0%`/`46.7% AC@1`, `38.3k` `4B`-eq tok, `5.12s`) **lost to `1973 grep`** (`48.3% AC@1`, `11.8k`, `3.51s`) | **`43.4%–43.9%`** of `10%` viewport hijacked by pre-inject UUIDs (`0.92×` lift); `164k` upfront prefill smeared `Train Ticket` (`0.736×`) |
| **`Exp 2.2b`** ([`dd5df8a`](../../commit/dd5df8a)) | Blind `RCAEval` (`n=60`, base `Qwen3-4B`, `Logs+Traces` & `Full`) | Zero-param per-svc `C2` beat `grep` in **both** modes (`25.0%` vs `18.3% AC@1` Logs+Traces; `50.0%` vs `48.3%` Full), cutting ear prefill **`9.79×`** | Per-service isolation + `layer-14` cosine drift + Wiener flatness fixed `Train Ticket` (`0.736× -> 1.318×`); `18.8k` RLVR gate stalled at `Epoch 0` |
| **`Exp 2.3`** ([`5482aa4`](../../commit/5482aa4)) | Blind `RCAEval` (`18` static + `6` rolling chains, `gpt-6.1-terra`, `Logs+Traces-Only`) | Static: **`F0` `94.4% AC@1`** > `F3 C2` `77.8%` > `grep`/`Raw` `61.1%`; Post-shift: **`S1 Raw` `90.0% Avg@5`** (`0.0%` stale) > `S2 grep` `86.7%` > `S3 Evict` `71.7%` | **`NO_GO_FALSIFIED_ON_FRONTIER`**: `C2` beats `grep` under tight budgets (`+16.7 pp`, `7.0×` cheaper than `F0`), but loses to raw `48k` dumps and `20×` KV prefix caching |

Read the complete Phase A frontier post-mortem in **[`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md)** and the 12-experiment Phase B agent-systems synthesis in **[`experiments/CAMPAIGN_SYNTHESIS.md`](experiments/CAMPAIGN_SYNTHESIS.md)**.

## Reproducibility & `$0.00` Local Verification

All core gym contracts (`fog_gym/contracts.py`), Stage A zero-leakage CPU gates, Lean 4 `Gate P4` disjointness checks, unit tests, and post-mortem number audits run 100% locally on CPU (`$0.00` compute):

```bash
# 1. Verify immutable R1 gym contracts
sha256sum -c CONTRACTS.sha256

# 2. Assert every headline metric in README.md and docs/FALSIFICATION_POSTMORTEM.md against committed run JSONs + secret hygiene
python3 scripts/verify_postmortem_numbers.py

# 3. Run full automated unit & integrity test suite (plus any experiment's Stage A $0.00 CPU gate)
pytest -v
```

## Repository Map

- [`experiments/CAMPAIGN_SYNTHESIS.md`](experiments/CAMPAIGN_SYNTHESIS.md) — 12-experiment agent-systems synthesis (`Exp SAE-01` -> `Exp SKYDIVE-01`), 8 empirical laws, & `$10.63` Verda ledger
- [`experiments/`](experiments/) — Self-contained harnesses, Stage A `$0.00` CPU unit-test gates, immutable `results.json`/`report.md`, and `EXP_*_POSTMORTEM.md` memos across `exp_sae_01..04`, `exp_cl_01..02`, `exp_stream_01`, `exp_bitpack_01..02`, `exp_swarm_01`, `exp_prim_01`, and `exp_skydive_01`
- [`docs/FALSIFICATION_POSTMORTEM.md`](docs/FALSIFICATION_POSTMORTEM.md) — Phase A (`MemFog`) frontier post-mortem & `< $40` OpenRouter/Modal ledger
- [`docs/backlog.csv`](docs/backlog.csv) — Frozen Phase A backlog tracker (`O1` & `Exp 2.1–2.3` `Done`)
- [`fog_gym/`](fog_gym/), [`a4_memory/`](a4_memory/), [`eval_adapters/`](eval_adapters/), [`scripts/`](scripts/), [`runs/`](runs/) — Core `FogRepoEnv` gym (`CONTRACTS.sha256`), `0.6B` streaming KV/Wiener gates, `RCAEval` adapters, and `Exp 2.1–2.3` run summaries
