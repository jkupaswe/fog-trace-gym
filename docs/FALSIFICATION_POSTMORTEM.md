# MemFog (`fog-trace-gym`) — Candid Falsification Post-Mortem

**Status:** Research Arc Concluded & Frozen (`v0.2.0-falsification-freeze`, December 2026)  
**Pre-Registered Frontier Gate Verdict (`Exp 2.3`):** **`NO_GO_FALSIFIED_ON_FRONTIER`**  
**Audit Script:** [`scripts/verify_postmortem_numbers.py`](../scripts/verify_postmortem_numbers.py) (every metric, token count, latency, VRAM figure, cache-hit rate, and dollar figure below is programmatically asserted against the committed run JSONs).

---

## 1. Executive Verdict

The core `MemFog` hypothesis was that decoupling continuous perception—an always-on frozen `0.6B` surprise/spectral sensory ear paired with outcome-trained synaptic write and eviction gates—from a heavier reasoning cortex would shield working memory from broadband telemetry static and multi-incident stale-context poisoning, yielding both accuracy and efficiency headroom even at frontier model scale.

**That frontier-scale hypothesis is falsified (`NO_GO_FALSIFIED_ON_FRONTIER`).** In Greenfield Experiment `2.3` on uncurated third-party microservice incidents (`RCAEval` `RE2` infra/network + `RE3` code exceptions across `Online Boutique`, `Sock Shop`, and `68`-service `Train Ticket`, strictly `Logs+Traces-Only` with OS metrics disabled), an un-crippled `1M`-context frontier model (`openai/gpt-6.1-terra`) given a single-shot `48k`-token raw dump (`Arm F0`) hit **`94.4% AC@1` (`17/18`)** and **`94.4% Avg@5`** in `7.45s/case`. That raw long-context pass beat every lossy pre-filtered multi-turn toolkit arm—including our best `MemFog 0.6B C2-Uncapped` sensor (`Arm F3`, **`77.8% AC@1` / `87.8% Avg@5`**) as well as `1973 grep` (`Arm F2`, `61.1% AC@1` / `83.3% Avg@5`) and raw tool-use (`Arm F1`, `61.1% AC@1` / `75.6% Avg@5`). Worse for the working-memory eviction thesis, across `6` continuous `3`-incident rolling chains (`12` post-shift transitions, `~173k` session tokens), `gpt-6.1-terra` exhibited **`0.0% Stale_Anchor@1`** poisoning on append-only Raw (`Policy S1`, **`90.0%` post-shift `Avg@5`**) and append-only `grep` (`Policy S2`, **`86.7% Avg@5`**). Mid-prompt unsupervised eviction (`Policy S3`) **degraded post-shift accuracy to `71.7% Avg@5` (`41.7% AC@1`)** and **increased real API spend by `+30.7%`** over append-only `grep` (`$0.1796` vs. `$0.1374` equivalent; `$0.1738` vs. `$0.1316` live) because mutating prior turns invalidated OpenAI's **`20×`** autoregressive KV prefix-cache discount (`84.1%` -> `63.5%` prompt cache hit rate).

What *did* survive falsification is narrower and concrete: a zero-parameter per-service `0.6B` hidden-drift + Wiener spectral concentration sensor (`Arm C2`) genuinely beats `1973 grep` whenever an agent operates under tight per-step context/tool budgets (`+16.7 pp AC@1` on `gpt-6.1-terra` at `7.0×` lower API cost than raw `48k` dumps, and `#1` across both `Qwen3-4B` arenas while cutting cluster ear prefill `9.79×`). We are freezing the repository here rather than chasing synthetic tweaks to rescue an invalidated frontier-eviction premise.

---

## 2. Act I — How a Self-Curated Gym (`FogRepoEnv`) and `4B`-vs.-`4B` Ablations Created Illusory Headroom (`Stage 2B` -> `Exp 2.1` & `2.1b`)

### 2.1 What Genuinely Worked Inside `FogRepoEnv` (`Stage 2B-2`, `P1.3.2`, `Exp 2.1`)

Within our custom `FogRepoEnv` benchmark (`CONTRACTS.sha256` immutable throughout), the architectural mechanics worked cleanly and reproducibly:

- **Streaming `O(N)` BPE-Safe KV Sensor & Label-Free RLVR (`O1` / `P1.3.2`):** After fixing the `Stage 2B-2` Path B `0.0%` shut-gate collapse (`eval_a4_rlvr_canonical` = `50.0%` overall, `0.0%` foggy) via isolated `fog_repo` GRPO with an `R5`-safe observable sparsity ramp, the label-free `1,059`-parameter `SynapticValve` hit **`95.0%` unseen Canonical pass** (`+10.708` reward, `0.0%` Clear FPR) and **`100.0%` OOD `SNR=0.98` pass** (`+12.037` reward, `0.0%` Clear FPR). However, the `T1.1.1b` matched GPU stopwatch audit revealed a glaring systems bottleneck: at `SNR=0.98`, **`475,760 / 510,435` (`93.2%`)** of combined forward tokens on the 12-episode slice sat inside the `Qwen3-4B` sensor prefill, limiting wall-clock speedup over raw `A2-LoRA` to `7.010s` vs. `7.570s` (`-7.4%`).
- **Decoupled Asymmetric `Qwen3-0.6B` Ear (`Exp 2.1`):** Swapping the frozen `4B` ear for a **`6.7×` smaller frozen `Qwen/Qwen3-0.6B` ear** feeding the exact unchanged Stage 2B-1 `Qwen3-4B` LoRA cortex (zero cortex retraining) preserved **`100.0%` OOD `SNR=0.98` pass** at **`0.0%` Clear FPR** and **`0.28%` line retention** (`Phase 2` RLVR `eval_ood98_rlvr`), while delivering three genuine local systems wins:
  1. **Compute:** **`7.40×` lower `4B`-equivalent tokens** on the 24-episode OOD `SNR=0.98` Split B (`217,333.0` vs. `1,609,121.0` for `A2-LoRA`; `7.25×` on the 12-episode `Phase 3` `SNR=0.98` matched slice: `106,039.0` vs. `768,263.0`).
  2. **Wall-Clock & Amdahl's Law:** **`1.50×` faster wall-clock episodes** on matched `RTX PRO 6000` hardware at `SNR=0.98` (`5.053s` vs. `7.594s` for `A2-LoRA`), immediately exposing Amdahl's Law: once sensor prefill dropped to `1.503s` (`SNR=0.98`) and `0.321s` (`SNR=0.95`), `4B` policy decode accounted for **`64.9%`** (`3.281s / 5.053s` at `SNR=0.98`) to **`85.1%`** (`3.368s / 3.957s` at `SNR=0.95`) of total latency.
  3. **VRAM Cliff:** On `Split C` (`OOD SNR=0.98 + Structured Confounders`), raw `A2-LoRA` overflowed past `40,960` tokens, spiking peak reserved CUDA memory to **`64,690 MB` (`64.7 GB` decimal / `63.2 GiB`)** and crashing to **`+1.738` mean reward** (`87.5%` pass), whereas `0.6B Solo` held peak reserved VRAM at **`17,558 MB` (`17.6 GB` / `17.1 GiB`, `3.68×` smaller)** and **`+9.116` mean reward** (`91.7%` pass).

### 2.2 The `Exp 2.1b` Sign-Inversion Lesson

In `Exp 2.1b` (Peripheral `0.6B` -> Anchor-Cached `4B` Foveal Verifier via `disable_adapter()`), we predicted that benign SRE idioms would surprise `0.6B` but be predictable to `4B` (`Delta_NLL = NLL_0.6B - NLL_4B >> 0`). The actual physics inverted completely:

- Unseen benign SRE banners gave mean `NLL_0.6B = 1.8035` vs. anchor-clamped `NLL_4B = 2.9687` (`Delta_NLL = -1.1652`), whereas true causal faults gave `NLL_0.6B = 2.7346` vs. `NLL_4B = 2.5677` (`Delta_NLL = +0.1669`).
- Reversing the sign gave **`0.9439` ROC-AUC** (`1 - 0.0561`)—not from `4B` knowing more idioms than `0.6B`, but from **temporal reference-frame asymmetry**: streaming `0.6B` habituated to repeated benign banners inside its KV cache, while anchor-clamped `4B` stayed unhabituated at the calibration prefix.
- Despite that clean diagnostic signal, the added foveal cascade complexity lost overall across the 88-episode evaluation matrix (`Split A + B + C`): plain **`Exp 2.1 0.6B Solo` scored `94.3%` (`83/88`)** vs. **`90.9%` (`80/88`)** for `Exp 2.1b Foveal Cascade` (and `95.5%`, `84/88`, for raw `A2-LoRA` before the VRAM cliff hit reward).

### 2.3 The Self-Curated Environment Trap

Why did `FogRepoEnv` make MemFog look universally necessary? Because `FogRepoEnv` cleanly segmented telemetry into three synthetic seams:
1. Repetitive healthy daemon templates,
2. Synthetic 3-UUID broadband noise lines, and
3. Single-line English causal fault shocks.

Even our earliest frontier canary (`canary8_google_gemini-4-hydrogen_a1_stale`, `100.0%` Clear FPR paranoia on `A1` stale-snapshot vs. `100.0%` pass / `0.0%` FPR on `A2` raw daemon logs) only showed paranoia when traces were withheld (`A1`), NOT when a frontier model read raw logs (`A2`). Meanwhile, every `Stage 2B -> Exp 2.1b` win pitted a `4B` cortex with MemFog against a `4B` cortex without MemFog on synthetic noise. Real production telemetry was the missing falsifier.

---

## 3. Act II — Contact With Uncurated Production Telemetry (`RCAEval` `Exp 2.2` -> `Exp 2.2b`): The `44%` UUID Hijack & Zero-Parameter Per-Service Rescue

### 3.1 The `$1.45` Bitter-Lesson Reality Check (`Exp 2.2`)

In `Exp 2.2`, we locked a strictly blind stratified split across all 6 multi-source `RCAEval` suites (`15` calibration cases, `60` blind test cases across `RE2-{OB,SS,TT}` and `RE3-{OB,SS,TT}`, zero answer leakage) and stripped away every hand-crafted sensory equation: frozen `Qwen3-0.6B` ear -> raw `W=64` BPE block mean NLL (`Arm C`) or a `2,498`-param 1D Causal ConvNet (`Arm D`, `RawNLLConvGate`) -> clean base `Qwen3-4B` cortex (`zero LoRA`, `R4`).

The bitter lesson bit hard:

| `Exp 2.2` Blind Arm (`n=60`, `Full-Toolkit`, `Qwen3-4B`) | AC@1 | AC@3 | Avg@5 | Mean `4B`-Eq Tok/Case | Mean `0.6B` Ear Tok/Case | Mean Wall (`s/case`) | Overall Conc. Lift | Pre-Inject UUID Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm A`: Raw Telemetry | 48.3% | 63.3% | 60.3% | 27,351 | 0 | 4.153 | — | — |
| `Arm B`: 1973 SRE `grep` | **48.3%** | 61.7% | 60.0% | **11,769** | 0 | **3.510** | **1.656×** | 32.26% |
| `Arm C`: `0.6B` Raw-NLL Top-10% | 45.0% | 63.3% | 60.7% | 38,522 | 164,433 | 5.163 | 0.916× | **43.41%** |
| `Arm D`: `0.6B` 1D-ConvNet Top-10% (`2,498` params) | 46.7% | 63.3% | 61.3% | 38,264 | 164,433 | 5.124 | 1.007× | **43.89%** |

Three concrete failure modes surfaced immediately:
1. **Upfront Cluster Prefill Waste & Multi-Service Smearing:** Streaming all services through one concatenated `0.6B` KV cache burned **`164,433` `0.6B` tokens/case** (`38,264` `4B`-equiv tokens vs. `grep`'s `11,769`, and `5.124s` vs. `3.510s` wall clock) and smeared `68`-service `Train Ticket` baselines down to **`0.736×`** hidden-drift lift (`0.876×` raw-NLL lift)—worse than uniform random sampling.
2. **`43.4%–43.9%` Pre-Inject UUID/Hex Hijack:** Raw 1D token NLL cannot distinguish unpredictable high-entropy trace IDs/UUIDs from structured outage shocks; **`43.41%` (`Arm C`) to `43.89%` (`Arm D`)** of the retained `10%` viewport was pre-fault random UUID/hex static (`0.916×` overall signal concentration on `Arm C`).
3. **Flat RLVR Collapse & Metric Masking:** Plackett-Luce sampling at `temp=1.0` over `~2,000` blocks produced near-uniform entropy (`ent_0 = 7.4806 nats`), stalling `RawNLLConvGate` at **`best_epoch = 0`**. Simultaneously, unmasked `get_metric_anomalies` hid the log bottleneck on `RE2` infra faults—where `1973 grep` itself fell below random guessing (**`0.960×` lift**, failing to capture any root-cause span on `13.3%` of `RE2` cases and **`14.3%`** of all `56` span-bearing blind cases: `1 - 0.8571`).

### 3.2 What Actually Survived Physically (`Exp 2.2b`)

`Exp 2.2b` isolated two architectural fixes without adding any regexes or trained parameters (`Arm C2`):
1. **Strict Per-Service Lazy Isolation:** Each service runs in its own clean `0.6B` KV context with fresh Welford/EMA baselines, charged lazily only when touched.
2. **Zero-Parameter Orthogonal Anti-UUID Physics (`Arm C2`):** Combining per-service `0.6B` `layer-14` residual cosine drift (`z_cos_svc`), intra-block Wiener spectral concentration (`1 - spectral_flatness` of zero-meaned `W=64` `rfft` power, `z_struct_svc`), and structured NLL innovation (`z_nll_svc`):
   `score_c2[b] = z_cos_svc[b] + 0.5 * z_struct_svc[b] + 0.5 * max(0, z_nll_svc[b]) * sigmoid(z_struct_svc[b])`.

Meanwhile, training an `18,809`-parameter learned residual gate (`Arm D2`) over `15` calibration cases (only `7–8` active non-zero-variance groups per epoch) overfit immediately and retained **`best_epoch = 0`**—proving again that zero-parameter sensory physics beat RLVR gate learning in low-episode regimes.

On `Qwen3-4B` across all `60` blind cases, zero-parameter `Arm C2` genuinely beat `1973 grep` in **both** arenas:

| `Exp 2.2b` Arena (`n=60` Blind Cases, `Qwen3-4B`) | Arm | AC@1 | AC@3 | Avg@5 | `TT` Avg@5 | `4B`-Eq Tok/Case | `0.6B` Ear Tok/Case | Lazy Svcs Scanned |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode 1: `Logs+Traces-Only`** *(OS metrics stripped)* | `Arm A`: Raw | 13.3% | 30.0% | 30.0% | 2.0% | 55,197 | 0 | 0.00 |
| **Mode 1: `Logs+Traces-Only`** | `Arm B`: 1973 `grep` | 18.3% | 38.3% | 42.0% | 34.0% | **17,075** | 0 | 0.00 |
| **Mode 1: `Logs+Traces-Only`** | **`Arm C2/D2`: Per-Svc `0.6B`** | **25.0%** | **51.7%** | **44.7%** | **44.0%** | 24,567 | 51,173 | 4.08 |
| **Mode 2: `Full-Toolkit`** *(OS metrics enabled)* | `Arm A`: Raw | 46.7% | 66.7% | 61.3% | 31.0% | 26,150 | 0 | 0.00 |
| **Mode 2: `Full-Toolkit`** | `Arm B`: 1973 `grep` | 48.3% | 66.7% | 62.7% | **37.0%** | **12,243** | 0 | 0.00 |
| **Mode 2: `Full-Toolkit`** | **`Arm C2/D2`: Per-Svc `0.6B`** | **50.0%** | **68.3%** | **65.0%** | **37.0%** | 15,544 | **16,797** | **1.72** |

Key physical improvements from `Exp 2.2` -> `Exp 2.2b`:
- **Lazy Ear Reduction:** **`9.79×` fewer `0.6B` ear tokens** in `Full-Toolkit` (`164,433 -> 16,797` tok/case, `1.72` services touched; total `4B`-equiv tokens fell `38,264 -> 15,544`).
- **Train Ticket Rescue:** Per-service `10%`-quota `Train Ticket` concentration lift jumped from **`0.736×` (`Exp 2.2` hidden drift) -> `1.318×`** (`1.162×` under global top-10, with overall global top-10 lift jumping `0.916× -> 1.371×`), rescuing `Logs+Traces-Only` `Train Ticket` `Avg@5` to **`44.0%`** vs. `grep`'s `34.0%` and Raw's `2.0%` collapse.
- **Two Remaining `Exp 2.2b` Defects Fixed for `Exp 2.3`:** The heuristic `M=4` candidate pre-filter only included the true root-cause service on **`50.0%` (`30/60`)** of cases, and Welford cold-start at block `b=1` (`z_cos[1] == +1.0`) leaked opening prefixes. Both were fixed at `$0` GPU cost in `Exp 2.3`.

---

## 4. Act III — The Decisive Frontier Falsification (`Exp 2.3` on `openai/gpt-6.1-terra`, `$3.24` CPU Run)

`Exp 2.3` eliminated the `4B`-vs.-`4B` blind spot by running a genuine current `1M`-context flagship model (**`openai/gpt-6.1-terra`**, `ctx=1,050,000`, `$1.00/1M` input, `$5.00/1M` output, `$0.050/1M` cache read) locally on CPU (`$0.00` Modal GPU) across:
- **Part A:** `18` deterministic stratified blind cases (`[0, 3, 6]` per suite across `RE2/RE3 × OB/SS/TT`, strictly `Logs+Traces-Only`), comparing a single-shot `48k`-token raw dump (`Arm F0`) against `5`-step tool-use arms (`F1` Raw, `F2` `grep`, `F3` `MemFog C2-Uncapped` with `2`-block burn-in and all-service `0.6B` triage).
- **Part B:** `6` same-system `3`-incident continuous on-call chains (`18` windows / `12` post-shift transitions with `rc_1 != rc_2` and `rc_2 != rc_3`, zero oracle human reset), comparing append-only Raw (`S1`), append-only `grep` (`S2`), and MemFog `C2-Uncapped` + unsupervised subspace-shift eviction (`S3`, `shift_t = 1 - cos(v_k, v_{k-1}) > tau_shift`, with `tau_shift = 0.0740` calibrated strictly on `Cal-OB` & `Cal-TT`).

### 4.1 Part A — Static Single-Incident Frontier Headroom (`18` Blind Cases, `Logs+Traces-Only`)

| Arm | AC@1 | AC@3 | AC@5 | Avg@5 | Lift@5 | RE2 / RE3 Avg@5 | OB / SS / TT Avg@5 | Cortex Tok/Case | `0.6B` Ear Tok/Case | API USD (Equiv / Live) |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Ref: `Qwen3-4B` Raw (`$0` local) | 11.1% | 33.3% | 50.0% | 34.4% | +16.2pp | 35.6% / 33.3% | 86.7% / 16.7% / 0.0% | 58,793 | 0 | `$0.00` |
| Ref: `Qwen3-4B` `grep` (`$0` local) | 22.2% | 44.4% | 77.8% | 51.1% | +32.9pp | 53.3% / 48.9% | 46.7% / 60.0% / 46.7% | 16,598 | 0 | `$0.00` |
| Ref: `Qwen3-4B` `C2` (`$0` local) | 33.3% | 55.6% | 61.1% | 48.9% | +30.7pp | 51.1% / 46.7% | 60.0% / 10.0% / 76.7% | 16,975 | 50,008 | `$0.00` |
| **`Arm F0`: Frontier `48k` Raw Dump** | **94.4%** | **94.4%** | **94.4%** | **94.4%** | **+76.2pp** | **88.9% / 100.0%** | **100.0% / 100.0% / 83.3%** | 74,484 | 0 | `$1.6850` / `$1.6850` |
| `Arm F1`: Frontier + Raw Toolkit | 61.1% | 77.8% | 83.3% | 75.6% | +57.4pp | 66.7% / 84.4% | 96.7% / 76.7% / 53.3% | 46,881 | 0 | `$0.5851` / `$0.5851` |
| `Arm F2`: Frontier + `grep` Toolkit | 61.1% | 88.9% | 94.4% | 83.3% | +65.1pp | 80.0% / 86.7% | 96.7% / 76.7% / 76.7% | **16,980** | 0 | `$0.1894` / `$0.1627` |
| **`Arm F3`: Frontier + MemFog `C2`-Uncapped** | **77.8%** | **88.9%** | **94.4%** | **87.8%** | **+69.6pp** | **86.7% / 88.9%** | **96.7% / 83.3% / 83.3%** | 21,542 | 72,962 *(7,237 skim + 65,725 deep)* | `$0.2413` / `$0.2146` |

### 4.2 Part B — Multi-Incident Continuous On-Call Drift & Stale-Anchor (`6` Chains / `12` Post-Shift Transitions)

| Policy | W1 AC@1 / Avg@5 | Post-Shift AC@1 | Post-Shift AC@3 | Post-Shift Avg@5 | Insp@root | **Stale_Anchor@1** | **Stale_Anchor@3** | Shift Trigger | Mean Sess Cortex Tok | Prompt Cache Hit | API USD (Equiv / Live) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Policy S1`: Append-Only Raw** | **66.7%** / 86.7% | **66.7%** | **91.7%** | **90.0%** | **75.0%** | **0.0%** | **8.3%** | 0.0% | 173,098 | 81.9% | `$0.2911` / `$0.2911` |
| `Policy S2`: Append-Only `grep` | 50.0% / 86.7% | **66.7%** | **91.7%** | 86.7% | **75.0%** | **0.0%** | 33.3% | 0.0% | 85,759 | **84.1%** | **`$0.1374`** / `$0.1316` |
| `Policy S3`: MemFog `C2` + Eviction | 50.0% / 83.3% | 41.7% | 75.0% | 71.7% | 25.0% | 16.7% | 33.3% | 83.3% *(10/12)* | **56,572** | 63.5% | `$0.1796` / `$0.1738` |

### 4.3 The Honest Split

- **Where `0.6B C2` genuinely worked:** Inside a constrained `5`-step tool budget (`F1–F3`), removing the `M=4` cap and damping the `2`-block burn-in turned `Arm F3` into the best multi-turn triage sensor by a wide margin—**`77.8% AC@1` / `87.8% Avg@5`**, beating both `Frontier + grep` (`61.1% AC@1 / 83.3% Avg@5`) and `Frontier + Raw Toolkit` (`61.1% AC@1 / 75.6% Avg@5`) by **`+16.7 pp AC@1`** while costing **`7.0×` less** in frontier API spend than `Arm F0` (`$0.013/case` equiv vs. `$0.094/case`).
- **Why the frontier intelligence-headroom & eviction thesis still failed:**
  1. **Lossy `10%` clipping lowers the frontier accuracy ceiling:** Single-shot `48k` raw dump (`Arm F0`) hit **`94.4% AC@1` (`17/18`)**, missing only one silent `RE2-TT` CPU incident (`exp22-re2-tt-ac0ae18c`). Dense frontier attention correlates subtle cross-service timing shifts across raw background logs that `10%` block truncation throws away.
  2. **Prior raw telemetry is a differential baseline, not stale poison:** Across `12` post-shift transitions (`~173k` session tokens), `gpt-6.1-terra` posted **`0.0% Stale_Anchor@1`** on both append-only `S1` and `S2`. Keeping prior windows actually **lifted** Raw toolkit accuracy from `75.6% Avg@5` (`F1` static) to **`90.0% Avg@5` (`S1` post-shift)** by giving the frontier model a free cross-window healthy baseline diff. Evicting prior context (`S3`) destroyed that baseline, suffered a Sock Shop `front-end` cosine-shift blind spot (`SS-1` shifts `0.015` & `0.020 < 0.074`), and left only 1 `inspect` step per window (`Inspected@root = 25.0%` vs. `75.0%` for `S1`/`S2`), dropping post-shift `Avg@5` to **`71.7%`**.

---

## 5. The Autoregressive KV Prefix-Cache Inequality & Surviving Niche Boundary

### 5.1 Exact Systems Cost Arithmetic (`20×` Prefix-Cache Discount)

On modern inference APIs and KV-cached self-hosted engines (`openai/gpt-6.1-terra`: `c_in = $1.00/1M` uncached input, `c_cache = $0.05/1M` cached prefix read, discount ratio $\gamma = c_{\text{cache}} / c_{\text{in}} = 0.05$, i.e., **`20×` cheaper cached reads**), raw token count is the wrong objective function for memory eviction.

Look at the exact `Part B` billing telemetry from [exp23_summary.json](../runs/stage2b2_exp23_frontier_headroom/exp23_summary.json):

| Policy | Total Prompt Tokens | Cached Prompt Tokens | Uncached Prompt Tokens | Cache Hit Rate (`h`) | Completion Tokens | Equiv USD | Live USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Policy S1` (Append-Only Raw) | 1,035,443 | 848,216 | 187,227 | 81.9% | 3,142 | `$0.2911` | `$0.2911` |
| `Policy S2` (Append-Only `grep`) | 511,465 | 430,240 | **81,225** | **84.1%** | 3,089 | **`$0.1374`** | **`$0.1316`** |
| `Policy S3` (Shift Eviction `C2`) | **335,889** (`-34.3%` vs `S2`) | 213,182 | **122,707** (`+51.1%` vs `S2`) | 63.5% | 3,540 | `$0.1796` (`+30.7%`) | `$0.1738` (`+32.1%`) |

Because `Policy S3` mutated earlier history turns on `10/12` transitions (`83.3%`), it **invalidated the provider KV prefix cache** (`84.1% -> 63.5%`), forcing `122,707` uncached prompt tokens vs. `81,225` for append-only `S2` (`+51.1%` more full-price tokens!)—so sending **`34.3%` fewer total tokens cost `+30.7%` more real money** (`$0.1796` vs. `$0.1374` equivalent; `+32.1%` live: `$0.1738` vs. `$0.1316`).

### 5.2 The Prefix-Cache Break-Even Inequality

For any mid-history eviction/compaction policy (total prompt tokens $T_{\text{evict}}$, cache hit rate $h_{\text{evict}}$) to beat an append-only policy ($T_{\text{append}}$, hit rate $h_{\text{append}}$) on prompt cost under prefix-cache discount $\gamma = c_{\text{cache}} / c_{\text{in}}$:

$$T_{\text{evict}} \cdot \big((1 - h_{\text{evict}}) + \gamma \, h_{\text{evict}}\big) \;<\; T_{\text{append}} \cdot \big((1 - h_{\text{append}}) + \gamma \, h_{\text{append}}\big)$$

Equivalently, the required token compression ratio $R = T_{\text{append}} / T_{\text{evict}}$ must satisfy:

$$R \;>\; \frac{(1 - h_{\text{evict}}) + \gamma \, h_{\text{evict}}}{(1 - h_{\text{append}}) + \gamma \, h_{\text{append}}}$$

Plugging in real production parameters ($\gamma = 0.05$, $h_{\text{append}} = 0.841 \Rightarrow$ effective per-token price factor $0.201$):
- If eviction destroys the prefix cache completely ($h_{\text{evict}} = 0$), eviction must shrink total prompt tokens by **$>4.98\times$ (`>79.9%` reduction)** just to break even on dollars (and $>5.19\times$ at $h_{\text{append}} = 0.85$).
- Even with partial intra-window cache recovery ($h_{\text{evict}} = 0.635 \Rightarrow$ effective factor $0.397$), eviction still requires $R > 1.97\times$ (`>49.3%` token cut) to break even—which is why `S3`'s `1.52×` token reduction (`-34.3%`) lost money.

Any future agent-memory compaction system that rewrites earlier prompt prefixes **must** either (i) clear this break-even ratio by `5×+`, (ii) preserve prefix immutability (e.g., append-only tombstones/pointers without rewriting prior tokens), or (iii) operate strictly beyond the context/KV-cache ceiling.

### 5.3 Surviving Niche Boundary (Without Over-Claiming)

1. **Non-Destructive Continuous Wake-Up Routing:** Run zero-parameter per-service `0.6B C2` cheaply on quiet production telemetry streams to decide *when* and *which services* deserve escalation—then hand the frontier model a **lossless** raw context dump (`Arm F0` style) rather than clipping the escalated view to `10%` or mutating live prompt prefixes.
2. **Strict On-Device Small-Cortex (`<= 4B`) & Hard VRAM Overflow Regimes:** Where a `1M`-context frontier API is unavailable or raw streams physically overflow local GPU memory (as proven in `Exp 2.1` Split C: `17.6 GB` vs. `64.7 GB` reserved VRAM, and `Exp 2.2b` `Qwen3-4B` `Logs+Traces-Only`: `25.0%` vs. `18.3% AC@1` over `grep`).

---

## 6. Methodological Rules We Wish We Had Enforced on Day 1 + Complete Project Compute Ledger

### 6.1 Four Rules for Independent AI Systems Research

1. **Never extrapolate frontier headroom from a self-curated gym or a `4B`-vs.-`4B` proxy.** Run an un-crippled frontier baseline (`Arm F0` raw dump) on uncurated third-party data (`RCAEval`, SWE-bench, etc.) on **Day 1** before designing multi-stage memory gates. Spending `$1.69` on `Arm F0` first would have surfaced the `94.4%` raw frontier ceiling immediately.
2. **Account for KV prefix-cache invalidation alongside raw token counts.** Token count is not dollar cost or prefill latency when cached reads are `20×` cheaper than uncached writes. Always report `prompt_cache_hit_rate`, uncached tokens, and actual API/prefill dollars together.
3. **Audit parameter-to-episode sample complexity before launching multi-turn RLVR.** Both `Exp 2.2` (`2,498` params over `15` cal cases, flat `7.48`-nat entropy) and `Exp 2.2b` (`18,809` params over `7–8` active cal groups) stalled at `best_epoch = 0`, while zero-parameter orthogonal physics (`Arm C2`) delivered every real gain.
4. **Pre-register kill criteria and commit to publishing negative verdicts verbatim.** Locking `R1`–`R8` invariants, blind splits, and Go/No-Go bars *before* looking at outputs prevented post-hoc threshold fishing and yielded an actionable scientific answer for under `$40`.

### 6.2 Complete Project Compute & API Spend Ledger

All GPU runtimes are extracted directly from committed summary JSONs; Modal USD estimates apply published on-demand rates (`A100-80GB`: `$2.50/hr`, `RTX PRO 6000`: `$3.00/hr`); `Exp 2.3` OpenRouter spend is exact provider-reported `usage.cost`. `1,396.31` Colab CU remained untouched across the entire Modal + CPU arc.

| Stage / Experiment | Commit | Hardware | Verified Elapsed | Est. Modal GPU USD | Exact OpenRouter API USD | Headline Outcome |
|---|---|---|---:|---:|---:|---|
| `Stage 2B-2` Unified (`S1`+`S2`+`S3`) | `49f6658` | Modal `A100-80GB` | `7,312.4s` (`2.03 hr`) | `$5.08` | `$0.00` | KV-crop parity (`0.0227`); `A2-LoRA` OOD `95.8%`; exposed Path B `0%` collapse |
| `O1 / P1.3.2` + `T1.1.1b` Audit | `79fdd3e` | Modal `RTX PRO 6000` | `4,215.2s` (`1.17 hr`) | `$3.51` | `$0.00` | Fixed `fog_repo` RLVR (`95.0%` Canon, `100.0%` OOD `0.98`); exposed `93.2%` `4B` ear bottleneck |
| `Exp 2.1` Asymmetric `0.6B`/`1.7B` Ear | `2b485d0` | Modal `RTX PRO 6000` | `5,140.5s` (`1.43 hr`) | `$4.28` | `$0.00` | `100.0%` OOD `0.98`, `0.28%` ret, `7.40×` Split B compute cut, `1.50×` wall speedup |
| `Exp 2.1b` Foveal Cascade + Split C | `529b179` | Modal `RTX PRO 6000` | `11,042.8s` (`3.07 hr`) | `$9.20` | `$0.00` | `0.9439` sign-inverted ROC; `3.68×` VRAM win (`17.6` vs `64.7 GB`); `0.6B` Solo beat cascade (`94.3%` vs `90.9%`) |
| `Exp 2.2` Bitter Lesson (`RCAEval`) | `d3644a7` | Modal `RTX PRO 6000` | `1,718.4s` (`0.48 hr`) | `$1.43` | `$0.00` | Raw 1D NLL lost to `grep` (`46.7%` vs `48.3%`); exposed `43.9%` UUID hijack & `164k` upfront prefill |
| `Exp 2.2b` Surgical Per-Svc `C2/D2` | `dd5df8a` | Modal `A100-80GB` | `6,329.8s` (`1.76 hr`) | `$4.40` | `$0.00` | Zero-param `C2` cut ear prefill `9.79×` & beat `grep` in both `4B` arenas (`25.0%` vs `18.3%`, `50.0%` vs `48.3%`) |
| `Exp 2.3` Frontier Headroom & Shift | `5482aa4` | Local CPU + OpenRouter (`gpt-6.1-terra`) | `354.2s` (`5.9 min`) | `$0.00` | **`$3.2440`** | **`NO_GO_FALSIFIED_ON_FRONTIER`**: `F0` `94.4%` > `F3` `77.8%`; `0.0%` stale anchor on `S1`/`S2`; `+30.7%` eviction cache penalty |
| **Total Research Arc** | `49f6658..5482aa4` | **9.94 Modal GPU-hrs + CPU** | **`36,113.3s`** | **`~$27.90`** | **`$3.2440`** | **Combined `< $32` (`< $40` budget), `0` Colab CU spent** |
