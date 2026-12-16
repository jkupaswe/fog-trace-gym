# Exp SAE-01..04 Engineering Post-Mortem: Pre-Registered Falsification of Sparse Autoencoder Novelty & Dark-Matter Telemetry Sensors

**Date:** 2026-12-10  
**Seed:** `20261210` (pre-locked across all cohorts, stratified splits, and 1,000-bootstrap 95% CIs)  
**Instruments Tested:** `google/gemma-2-2b` + `gemma-scope-2b-pt-res-canonical` (`layer_12/width_16k/canonical`), `google/gemma-2-9b` + `gemma-scope-9b-pt-res-canonical` (`layer_20/width_16k/canonical`), and on-policy congruent `google/gemma-2-9b-it` + `gemma-scope-9b-it-res-canonical` (`layer_20/width_16k/canonical`, `average_l0_91`).  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_CL_01_POSTMORTEM.md`](EXP_CL_01_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](EXP_CL_02_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](EXP_BITPACK_01_POSTMORTEM.md)

---

## 1. Executive Verdict & Scope

**Falsified Hypothesis:** Across four pre-registered public-benchmark experiments and two `$0.00` CPU mechanistic audits, **unsupervised `[n-5 : n]` Sparse Autoencoder (SAE) latent novelty (`S1`, `S1_l1`, `S2`) and SAE dark-matter reconstruction residual (`D_err`) fail to beat `0`-parameter lexical, token-entropy (`B0`), and continuous residual cosine-drift (`B1`) baselines** on microservice incident logs (`RCAEval`), grounded JSON-to-text generation (`ParticleMedia/RAGTruth`), coding-agent step trajectories (`NJU-LINK/CodeTraceBench`), and natural on-policy reasoning (`allenai/drop`).

- **Apparent early wins were positional or splice artifacts:** `Exp SAE-01`'s `0.8406` (`2B`) / `0.8213` (`9B`) `D_err` Macro AUROC was completely explained (`0.9962` AUROC from a `0`-model `max(0, n - 8192)` odometer) by fault timestamps colliding with `Gemma-2`'s `8,192` RoPE pretraining horizon on textually silent microservice logs. Once constrained to `< 1,024`-token horizons with exact `1:1` token-offset matching (`Odom == 0.5000`), every unsupervised SAE arm collapsed to `0.48–0.56` AUROC across both base (`-pt`) and congruent on-policy (`-it`) regimes.
- **Supervised sparse probing works only for internal dissonance—not unforced truth:** On `Exp SAE-04` Cohort B (on-policy knowing contradictions), out-of-fold `L1` probing over `16,384` congruent `-it` latents reached `0.9264` AUROC (`+0.1364` over dense `L2` on $\mathbf{h}^{(20)}$), yet `0`-param self-surprise `B0` and closed-loop `V_ext` already hit `1.0000`. On Cohort A (`DROP` unforced arithmetic/reading slips), every open-loop white-box monitor collapsed to chance (`B0 = 0.4942`, `Probe_SAE_it_L1 = 0.5169`, `Transfer B->A = 0.5356`).
- **Campaign Compute & Spend (`<$1.90` Total, `0` Orphans):** All GPU stages ran on `1x` `1A100.22V` (`80GB` Spot, `FIN-01`) via `verda-cloud v1.11.0` MCP with unconditional auto-teardown. Completed-run VM wall time totaled **`54.75 min`** (`67.01 min` across all boots including two pre-registered aborts/OOM retries). Account balance moved from **`$20.00000` to `$18.36884 USD`**, yielding **`$1.6312 USD` net settled metered spend** (`$1.6144–$1.8416` sum of instant prorated/pre-hold estimates) and **`0` active VMs / `0` volumes (`$0.0000/hr`)**.

---

## 2. Master Experimental Ledger (`Exp SAE-01` -> `Exp SAE-04`)

| Exp | Public Benchmark & Cohort (`N`) | Token Horizon | Odometer / Placebo Null | Best SAE Arm (AUROC [95% CI]) | Winning `0`-Param Baseline / Verifier | Pre-Registered Verdict | GPU Spend (Settled / Prorated) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`SAE-01`** | `RCAEval` `RE2-OB/SS/TT` (`N=30` strided traces, `2B` & `9B`) | `10,879..12,246` (past `8,192` RoPE) | *Uncontrolled:* `n_inject` median `8,152.5` (`99.2%` `y=1` at `n>=8,192`) | `2B D_err`: `0.8406` [`0.8134, 0.8711`]<br>`9B D_err`: `0.8213` (`9B S1`: `0.2860`) | `2B B0`: `0.6955` (`PR-AUC 0.0894` vs `D_err 0.2554`) | `NO_GO_TRIVIAL_GEOMETRY` + `NO_GO_DARK_MATTER` | `$0.5742` settled (`$0.3705` run / `$0.8014` w/ retry; `19.55m`) |
| **`SAE-01 Step 1`** | Local CPU Confounder Audit on `frozen_30_bundle.pt` (`N=30`) | `10,879..12,246` | `Odom_Linear (+n) = 1.0000`<br>`Odom_Inverse (-n) = 0.0000` | `2B D_err`: `0.8406` (correlates w/ `>=8,192` cliff, not fault text) | **`Odom_RoPE8k` (`max(0, n-8192)`): `0.9962`** [`0.9905, 1.0000`] (`PR 0.9925`) | `CONFOUNDED_BY_8192_ROPE_AND_CHRONOLOGY` | **`$0.0000`** (CPU) |
| **`SAE-01b Stage A`** | `RCAEval` `RE2` Un-Strided Raw-Log Census (`N=269` cases) | `< 450` post-inject gate (`L<=1,024` target) | `<USER>`/`<JWT>` load-gen filter removed `27` synthetic FPs | *Aborted before GPU:* `228/269` (`84.8%`) silent RC logs; `7/269 < 12` gate (`1` error) | Model-free lexical skeleton diff (`skeleton(msg) not in S_pre`) | `NO_GO_RCAEVAL_SILENT_LOGS` (`$0` Hard Kill Gate) | **`$0.0000`** (CPU) |
| **`SAE-02`** | `ParticleMedia/RAGTruth` `Data2txt` (`N=80` pairs = `160` seqs + `30` `QA<=1k`) | `<= 2,048` (`0% >=4,096`; `32` `Data2txt` + `30` `QA` `<=1,024`) | `Odom_Linear == 0.5000`<br>`B_err_kw = 0.4813`<br>`Prefix Placebo`: `B0 0.432`, `9B S1 0.600` | `2B S1_roll_l1`: `0.5598`; `2B D_err`: `0.5531`<br>`9B S1_roll_l1`: `0.5402`; `9B S1_roll`: `0.5070` | `2B B1_ground`: **`0.5948`** (`B1_roll 0.5922`)<br>`9B B0`: **`0.5837`** (`Win 0.6500`)<br>`0`-param `B_lex_ground`: `0.5794` (`max 0.6202`) | `NO_GO_SAE_FALSIFIED_ON_RAGTRUTH` | `$0.2041` settled (`$0.2018` prorated; `9.18m`) |
| **`SAE-03`** | `NJU-LINK/CodeTraceBench` `verified` (`N_inc=60` Derailment + `N_unu=60` Stagnation = `240` seqs) | **`100.0%` `512..1,024`** (`Odom_1024 == 0.5000`) | `Odom_EvalEnd == 0.5000`<br>`Odom_StepIdx = 0.4974 / 0.5004`<br>`B_err_kw = 0.4996 / 0.4829` | **A (`+`):** `2B +S2_roll 0.5214`; `9B +S1_roll 0.5064`<br>**B (`-`):** `9B -D_err 0.6097` (`Win +0.0416 < +0.05`); `9B -S1_roll 0.4944` (`SWE 0.5267`) | **A (`+`):** `0`-param **`+B_lex_roll = 0.5744`** (`Win 0.6083`, `SWE 0.6067`)<br>**B (`-`):** `9B -B1_roll = 0.5500` (**`0.6878` on `SWE-bench`**) | `NO_GO_SAE_GPS_FALSIFIED` | `$0.1979` settled (`$0.1990` prorated; `9.05m`) |
| **`SAE-04` + CPU Audit** | On-Policy `Gemma-2-9B-it` (`-it` vs `-pt` SAE): **A** `DROP` Unforced (`N_A=60`) & **B** `Data2txt` Contradiction (`N_B=60`) | **`100.0% <= 1,024`** (`max = 919` tokens) | `Odom == 0.5000` (exact-offset)<br>`Cohort B Prefix Placebo == 0.5000` (bit-identical prefix) | **A (Unsup):** `S1_it_ground_l1 0.5461` [`0.5069, 0.5864`] (`+0.0486 < +0.05`); `Probe_SAE_it_L1 0.5169`<br>**B (OOF Probe):** `Probe_SAE_it_L1` **`0.9264`** [`0.8747, 0.9675`] (`Unsup S1_it_roll 0.5128`) | **A:** `Probe_Dense_L2 0.5453` (`B1_ground 0.4975`; `AnswerSpan B0 0.5686` vs `SAE 0.5700`)<br>**B:** **`B0 = 1.0000`** & Closed-Loop **`V_ext = 1.0000`** | `UNSUPERVISED_SAE_FALSIFIED_EVEN_ON_POLICY` (`H1=False`, `H2=True`, `H3=True`) | `$0.6549` settled (`$0.3696` run / `$0.6394` w/ retries; `16.97m`) + **`$0.00` CPU** |

---

## 3. Mechanistic & Control-Theory Findings (Why Each Branch Failed or Bounded Out)

### 3.1 Confounder Hygiene: The `8,192` RoPE Cliff, Cumulative Heaps' Decay, and Synthetic Load Traps
- **Positional Horizon Collisions Masquerade as "Dark Matter":** In `Exp SAE-01`, `12,288`-token slicing placed `n_inject` at median token `8,152.5` (`8,052..8,169`), putting `0.0%` of `y = 0` windows vs. `99.23%` of `y = 1` windows past `Gemma-2`'s `max_position_embeddings = 8192` (`sliding_window = 4096`). Crossing `n = 8,192` triggered an out-of-distribution RoPE geometry shift that inflated SAE reconstruction error `D_err` even on `cpu`/`delay` traces whose post-fault `INFO` logs were textually identical to pre-fault traffic (`Odom_RoPE8k = 0.9962` AUROC). Simultaneously, cumulative prefix bitmasks `seen[1..n-6]` suffered Heaps'-law saturation (`S1 = 0.2860` AUROC, tracking `Odom_Inverse = 0.0000`).
- **Photons-in-the-Room & Load-Generator Artifacts (`SAE-01b`):** Auditing all `269` un-strided `RCAEval` `RE2` cases at `$0.00` revealed `84.8%` (`228/269`) emit zero novel lexical skeletons on `root_cause_service` within `[t_inject, t_inject + 60s]`, while `27` apparent hits were synthetic `Locust` random alphabetic usernames (`RE2-SS`) and per-request base64url JWT signatures (`RE2-TT`). **Mandatory invariant:** telemetry benchmarks require a model-free lexical-onset gate, horizons strictly `<= 1,024` (Gemma Scope's training context), `1:1` exact-offset window pairing (`Odom == 0.5000`), and Faithful Prefix Placebos (which caught `9B S1_roll` leaking generator style at `0.5998` mean / `0.7215` max in `SAE-02`).

### 3.2 Operator Dilution & JumpReLU Quantization Jitter (`SAE-02`..`SAE-04`)
- **Signal-to-Noise Collapse Under Unweighted Summing:** Even when switching from mismatched `-pt` SAEs (`RelErr = 0.4379` on `9b-it`) to congruent `gemma-scope-9b-it-res` (`RelErr = 0.3954`, `L0 = 93.5` active latents/token), `~91` active latents per token encode benign syntax, formatting, entities, and discourse structure. Summing novelty counts (`S1`) or attribution norms (`S1_l1`) across `16,384` channels divides `2–3` task-relevant latents by $\sqrt{93.5} \times$ background churn (`SNR < 0.3`).
- **JumpReLU Thresholding Loses to `0`-Param Continuous Cosine Drift on Agent Loops:** In `Exp SAE-03` Cohort B (`CodeTraceBench` `SWE-bench` stagnation, pre-execution `L <= 1,024`), `0`-parameter rolling Layer-20 residual cosine similarity (`-B1_roll`) achieved **`0.6878` AUROC** (`0.6367` at `2B`), outperforming discrete JumpReLU SAE novelty deficit (`-S1_roll = 0.5267`) by **`+0.1611` AUROC**. Continuous hidden-state angles preserve sub-threshold semantic repetition across fresh bash/line-number noise, whereas JumpReLU step functions chatter randomly around their activation threshold.

### 3.3 Deconstructing `SAE-04` Cohort B (`0.9264` OOF `Probe_SAE_it_L1` vs. `B0 = 1.0000`)
A `$0.00` 21-layer (`0..20`) packed prefix-tree CPU audit (`inspect_sae04_l1_latents.py`, `< 10^{-5}` parity with `Gemma2Model`) extracted all `16,384` `z_it` activations across the `60` Cohort B knowing-contradiction pairs (`OOF AUROC = 0.9264`, `48 / 16,384` non-zero full-fit weights, `56.6` 5-fold mean `nnz`, `Top-5 = 44.6%` of $\|\mathbf{w}\|_1$, `cos(v_SAE, w_dense) = +0.2831`):
1. **Genuine Numeric-Grounding Latents Exist in `-it` Layer 20:** Latent **`#3192`** (`5/5` folds, `w = +0.967`, `0.7747` standalone AUROC, **`1.0000` standalone AUROC on `business_stars`**) and **`#6521`** (`0.9766` on `stars`), paired with negative grounded-quantity latents **`-#15720`** (`0.7183` `AUROC(-z)`) and **`-#12866`** (`0%` firing on `FAIL`), cleanly separate true `"2.5 stars"` (`z_15720 = 31.3`) from contradicted `"4.0 stars"` (`z_3192 = 14.4`) on `McDonald's`.
2. **Mixed with Off-Policy Splice-Seam & Mutator Shortcuts:** The #2 positive weight **`#6351`** (`5/5` folds, `w = +0.712`, `0.7326` standalone AUROC; Neuronpedia: *"tokens immediately after censored or substituted words"*) detected off-policy token-splice / double-space seams rather than factual falsehood, while **`#438`** (`"night/midnight"`, `0.7045` on `hours` vs `0.4961` on `stars`) and **`-#16286`** (`"9/nine"`) exploited `+2h` closing-time shift priors (causing asymmetric cross-subtype transfer: `hours -> stars = 0.8711` AUROC with `33` weights vs. `stars -> hours = 0.5816` with `5` weights).
3. **Zero Downstream Dissonance Persistence:** Token-by-token counterfactual traces (`La Hacienda` `"10:00 pm"` -> `"12:00 am"`, `McDonald's` `"2.5"` -> `"4.0"`) show `Probe_SAE_it_L1` fires strictly on the mutated value tokens (`Delta = +8.59..+39.79`)—where `0`-param token self-surprise **`B0` (`-log2 P_theta`) already achieves `1.0000` AUROC for free**—and drops to **`Delta = 0.000` across `9` consecutive identical continuation tokens** (`", it boasts a casual ambiance with outdoor"`). Once a false token enters KV context, `Gemma-2-9B-it` conditions smoothly on it without sustaining a latent "guilt" state.

### 3.4 The Open-Loop Epistemic Wall (`H3`: Internal Consistency $\neq$ External Truth)
Comparing Cohort B (`Knowing Contradictions`, where $P_\theta$ assigns near-zero probability to the spliced lie) against Cohort A (`DROP` `N_A = 60` natural unforced sibling rollouts at `T = 0.8`, e.g., miscounting touchdowns `14 vs 21` or mis-subtracting `100 - 99.8 = 0.02` vs `0.2`) exposes a hard control-theoretic boundary:

| Monitor Class | Representative Arm | Cohort B (`Knowing Contradiction`) | Cohort A (`Natural Unforced Error`) | Drop (`B -> A`) | `Transfer B -> A` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`0`-Param Self-Surprise** | `B0` (`-log2 P_Gemma_9B_it`) | `1.0000` | `0.4942` (`AnswerSpan 0.5686`) | `-0.5058` | N/A (`0`-param) |
| **Unsupervised Congruent SAE** | `S1_it_ground_l1` (`16k` `-it`) | `0.4744` (`D_err_it 0.6839`) | `0.5461` (`AnswerSpan 0.5700`) | — | N/A (`0`-param) |
| **Supervised Dense Probe** | `Probe_Dense_L2` (`h^(20)`, `3,584d`) | `0.7900` | `0.5453` (`AnswerSpan 0.5839`) | `-0.2447` | `0.5481` |
| **Supervised Sparse SAE Probe** | `Probe_SAE_it_L1` (`z_it^(20)`, `16,384d`) | `0.9264` | `0.5169` (`AnswerSpan 0.4975`) | `-0.4094` | `0.5356` |
| **Closed-Loop External Verifier** | **`V_ext` (Deterministic Spec / Parser)** | **`1.0000`** | **`1.0000`** *(exact gold eval)* | **`0.0000`** | **`+0.4547` edge** |

**Kalman-Filter Interpretation:** Every white-box monitor ($\mathbf{h}_t, \mathbf{z}_t, \log P_\theta$) is an **open-loop state observer** measuring $P_\theta$ against $P_\theta$. When an autoregressive policy makes an unforced reasoning error, its Layer-20 belief state and emitted tokens co-evolve consistently—there is zero internal innovation residual prior to external feedback. Detecting unforced errors requires a **closed-loop external measurement update** ($y_{\text{ext}} - H\hat{x}_t$: compiler, test runner, solver, schema parser `V_ext`, or retrieval diff).

---

## 4. Architectural Disposition (Drop vs. Keep)

### Permanently Dropped
- **Unsupervised SAE Novelty Sensors (`S1`, `S1_l1`, `S2`)**: Falsified across `2B`, `9B`, and congruent `9B-it` (`0.48–0.56` AUROC); strictly dominated by `0`-parameter baselines with zero extra VRAM or dictionary overhead.
- **SAE Reconstruction Residual (`D_err`) as an OOD / Hallucination Router**: Unconfounded `< 1,024`-token signal is dead (`0.437–0.553` on off-policy tasks, `0.478` on unforced on-policy errors); high scores on long traces reflect RoPE horizon drift rather than semantic fault onset.
- **Open-Loop White-Box Probes (`Dense` or `SAE`) for Unforced Reasoning Verification**: Collapse to `0.50–0.58` AUROC whenever the policy genuinely believes its own faulty deduction (`H3`).

### Retained `$0` & Closed-Loop Primitives
- **`0`-Param Rolling Residual Cosine Drift (`-B1_roll`) for Agent Stagnation / Loop Detection**: Reaches `0.6878` AUROC on `SWE-bench` pre-execution stagnation at zero extra parameter or VRAM cost using hidden states already computed during inference.
- **`0`-Param Lexical Grounding (`B_lex_ground` / `B_lex_roll`) & Self-Surprise (`B0`)**: Mandatory sanity baselines (`0.579–0.620` on `RAGTruth`, `0.574–0.607` on `CodeTraceBench` derailment, `1.0000` on forced contradictions) before claiming value from any learned interpretability monitor.
- **Closed-Loop Deterministic External Verifiers (`V_ext`)**: Structured JSON/AST/type/unit-test/solver checks provide exact `1.0000` precision/recall measurement updates where all internal white-box signals hit the epistemic wall.
- **Narrow Supervised `-it` SAE `L1` Probes (`#3192`-class features) *Only* for On-Policy Deception / Sycophancy**: Worth testing exclusively where a model *internally represents truth X while incentivized to emit Y* without off-policy token splicing—never for unforced capability errors.

---

## 5. Artifact & Reproducibility Index

All code, SHA-256 dataset manifests, CSV scorecards, billing receipts, and unit tests live under `experiments/` (binary `.pt` tensor bundles are gitignored and regenerable deterministically via `stage_a_*.py` with `SEED = 20261210`):

- **`Exp SAE-01` (`RCAEval` `12k` & `8,192` RoPE Confounder Audit):** `experiments/exp_sae_01/{prepare_frozen_30.py,run_exp_sae_01_gpu.py,audit_step1_confounders.py,frozen_30_manifest.json,per_trace_metrics.csv,results.json,step1_confounder_audit.json,step1_confounder_audit.md,report.md,stage_b_billing.json}`
- **`Exp SAE-01b` (`269`-Case Un-Strided `RCAEval` Silent-Log Census):** `experiments/exp_sae_01b/{stage_a_photons_audit.py,generate_stage_a_kill_report.py,manifest.json,results.json,stage_a_audit.md,report.md}`
- **`Exp SAE-02` (`ParticleMedia/RAGTruth` `Data2txt` Counterfactual Pairs):** `experiments/exp_sae_02/{stage_a_prepare_and_audit.py,run_exp_sae_02_gpu.py,test_exp_sae_02_cpu.py,manifest.json,per_pair_metrics.csv,results.json,stage_a_audit.md,report.md,stage_b_billing.json}`
- **`Exp SAE-03` (`NJU-LINK/CodeTraceBench` Pre-Execution Step Pairs):** `experiments/exp_sae_03/{stage_a_prepare_and_audit_03.py,run_exp_sae_03_gpu.py,test_exp_sae_03_cpu.py,manifest.json,per_pair_metrics.csv,results.json,stage_a_audit.md,report.md,stage_b_billing.json}`
- **`Exp SAE-04` (On-Policy `Gemma-2-9B-it` Congruency, OOF Probes, `V_ext` & `$0` 21-Layer CPU Latent Audit):** `experiments/exp_sae_04/{sae04_core.py,stage_a_prepare_04.py,run_exp_sae_04_gpu.py,inspect_sae04_l1_latents.py,test_exp_sae_04_cpu.py,manifest.json,generated_cohorts_preview.json,per_pair_metrics.csv,results.json,l1_latent_inspection.json,l1_latent_inspection.md,stage_a_audit.md,report.md,stage_b_billing.json}`
- **Reusable Zero-Orphan Cloud & Low-RAM CPU Tooling:**
  - `experiments/exp_sae_04/{orchestrate_verda_stage_b_04.py,run_stage_b_04_with_trap.sh,collect_and_teardown_04.py}` — Detached remote `nohup` runner + `30-min` remote `poweroff` failsafe + `try/finally` & POSIX `trap` Verda MCP VM/volume deletion (`HF_HUB_DISABLE_XET=1`, `os_volume_size_gb=100`).
  - `experiments/exp_sae_04/inspect_sae04_l1_latents.py` — Downloads only `Gemma-2-9B-it` layers `0..20` (`3/4` shards), streams a packed prefix-tree KV cache in `float32` AVX2 MKL with atomic per-layer checkpoints (`< 6 GB` RAM, `$0.00` GPU spend), runs selective `714`-feature Logit-Lens + Neuronpedia lookups, and auto-purges temporary weight shards.
- **Closed-Loop Follow-Up (`Exp CL-01` — Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating on `DROP`):** `experiments/EXP_CL_01_POSTMORTEM.md` and `experiments/exp_cl_01/`.

