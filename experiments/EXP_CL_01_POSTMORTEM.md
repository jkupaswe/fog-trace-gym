# Exp CL-01 Engineering Post-Mortem: Closed-Loop Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating vs. Matched-Budget Sampling

**Date:** 2026-12-10  
**Seed:** `20261210` (pre-locked across passage-disjoint splits, rollouts, and 1,000-bootstrap 95% CIs)  
**Backbone:** `google/gemma-2-9b-it` (`bfloat16`, `attn_implementation="eager"`, `1x` `1A100.22V` `80GB` Spot)  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_SAE_01_04_POSTMORTEM.md`](EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](EXP_CL_02_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](EXP_BITPACK_01_POSTMORTEM.md) | [`EXP_BITPACK_02_POSTMORTEM.md`](EXP_BITPACK_02_POSTMORTEM.md) | [`EXP_SWARM_01_POSTMORTEM.md`](EXP_SWARM_01_POSTMORTEM.md) | [`EXP_PRIM_01_POSTMORTEM.md`](EXP_PRIM_01_POSTMORTEM.md) | [`EXP_SKYDIVE_01_POSTMORTEM.md`](EXP_SKYDIVE_01_POSTMORTEM.md)

---

## 1. Pre-Registered Verdict, Anti-Leakage Hygiene & Compute Ledger

- **Pre-Registered Verdict (Immutable):** **`NO_GO_BITTER_LESSON_SAMPLING_WINS`** (`Kill Gate 1` failed).
  - On `N_eval = 200` (`Eval_Boundary_60` + `Eval_Unbiased_140`), calibrated Kalman-gated closed-loop verification (**`Arm 3 = 60.50%` EM** [`54.0%, 67.0%`], `99,099` gen tokens) outperformed token-matched `15x` open-loop free-prose majority voting (**`Arm 1@K*=15 = 57.50%` EM** [`51.0%, 64.0%`], `109,612` gen tokens) by **`+3.00%` EM** [`-5.5%, +10.5%`], falling short of the pre-registered **`>= +5.00%`** `Kill Gate 1` bar, and scored **`43.33%` vs. `Arm 0`'s `51.67%` (`-8.33%`)** on `Eval_Boundary_60` (`Exp SAE-04` Cohort A).
  - **Simultaneous Internal Control Win (`Kill Gate 2` Margins Cleared):** Within the typed-ledger architecture, `Arm 3` beat naive infinite-gain retry (**`Arm 2b_3init = 54.50%`**, $K_t = 1$) by **`+6.00%` EM** [`-0.5%, +12.5%`] (`2x` the `+3.00%` bar) using `9,466` fewer generated tokens with lower `PASS_0 -> FAIL` loss (`27.2% < 33.3%`), beat zero-noisy-sensor symbolic ensembling (**`Arm 2a_ens = 53.00%`**) by **`+7.50%` EM** [`+1.5%, +14.5%`] (`5x` the `+1.50%` bar), and beat `Arm 1@K*=15` by **`+8.57%` EM** (`67.86%` vs `59.29%`) on unfiltered **`Eval_Unbiased_140`**.
- **Zero-Leakage & Passage-Disjoint Guarantees (`Stage A` `$0.00` CPU Gates):**
  - Python `ast` + `inspect.signature` audit across all `21` functions in `cl01_verifiers.py` verified that external sensors `y_exec`, `y_ground`, and `y_cover` accept **strictly `(passage, question, raw_model_output)`** with zero ground-truth parameters.
  - Grouping `ucinlp/drop` validation by `sha256(passage)` enforced **`0` cross-split passage overlaps** across `Cal_40` (`40` items / `40` passages), `Eval_Boundary_60` (`60` items / `50` passages), and `Eval_Unbiased_140` (`140` items / `140` passages).
- **Verda Compute & Post-Teardown Status (`< $1.00` Hard Cap, `0` Orphans):**
  - Completed `1A100.22V` Spot run (`FIN-01`, Peak VRAM `26.26 GiB`): **`38.28 min`** (`2,296.6s`; `2,172.7s` GPU runner) = **`$0.8334` prorated** (`$0.9194` cumulative prorated including `$0.0860` `3.95-min` `sdpa` config check; settled account delta `$18.36884 -> $17.42938 USD` = **`$0.9395 USD`**). Verified **`0` active VMs, `0` volumes, `$0.0000/hr` burn**.

---

## 2. Emergent Sensor Noise Hierarchy & Pre-Registered 7-Arm Scorecard

### 2.1 `Cal_40` Calibration (Fit Strictly on `Cal_40`, Frozen Before `N_eval = 200`)
Empirical `t = 0` false-alarm-to-true-catch ratios across `40 x 3 = 120` `Cal_40` ledgers organically reproduced the theoretical noise hierarchy without ordering constraints:
$$R_{\text{cover}} = 0.868852 \; (\text{FA}=26, \text{TC}=30) \;>\; R_{\text{ground}} = 0.272727 \; (\text{FA}=1, \text{TC}=5) \;>\; R_{\text{schema}} = 0.01 \;>\; R_{\text{exec}} = 0.0, \quad \tau^* = 0.20$$
(`Cal_40` EM across $\tau \in \{0.20, 0.35, 0.50, 0.65\}$: **`57.5%`**, `55.0%`, `50.0%`, `50.0%`).

### 2.2 Full Matched-Budget Comparison (`N_eval = 200`, `Eval_Boundary_60`, `Eval_Unbiased_140`)

| Arm | `N_eval = 200` EM [95% CI] | `N_eval` F1 | Gen Tokens | `Eval_200` `FAIL_0->PASS` | `Eval_200` `PASS_0->FAIL` | `Boundary_60` EM | `Unbiased_140` EM [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0` (1-Pass Prose CoT, `T=0.2`)** | **`57.00%`** [`50.5%, 64.0%`] | `68.87%` | `7,301` | `0/86` (`0.0%`) | `0/114` (`0.0%`) | `51.67%` | `59.29%` [`51.4%, 67.1%`] |
| **`Arm 1@K*=15` (Matched Prose Vote)** | **`57.50%`** [`51.0%, 64.0%`] | `68.65%` | `109,612` | `5/86` (`5.8%`) | `4/114` (`3.5%`) | **`53.33%`** | `59.29%` [`51.4%, 66.4%`] |
| **`Arm 2a_1pass` (1-Init `y_exec` Only)** | **`55.00%`** [`48.0%, 61.0%`] | `56.00%` | `38,223` | `35/86` (`40.7%`) | `39/114` (`34.2%`) | `41.67%` | `60.71%` [`51.4%, 68.6%`] |
| **`Arm 2a_ens` (`m=3` `y_exec` Vote)** | **`53.00%`** [`46.0%, 59.5%`] | `54.00%` | `73,339` | `33/86` (`38.4%`) | `41/114` (`36.0%`) | `43.33%` | `57.14%` [`48.6%, 65.0%`] |
| **`Arm 2b_1init` (1-Init All-Sensor `K=1`)** | **`57.00%`** [`50.0%, 63.5%`] | `58.00%` | `67,043` | `35/86` (`40.7%`) | `35/114` (`30.7%`) | `41.67%` | `63.57%` [`55.7%, 71.4%`] |
| **`Arm 2b_3init` (`m=3` All-Sensor `K=1`)** | **`54.50%`** [`47.5%, 61.5%`] | `55.50%` | `108,565` | `33/86` (`38.4%`) | `38/114` (`33.3%`) | `43.33%` | `59.29%` [`51.4%, 67.1%`] |
| **`Arm 3` (Kalman-Gain Gated Loop)** | **`60.50%`** [`54.0%, 67.0%`] | `62.63%` | `99,099` | **`38/86` (`44.2%`)** | `31/114` (`27.2%`) | `43.33%` | **`67.86%`** [`59.3%, 75.0%`] |

- **Crossing the Open-Loop Wall vs. Sampling Flatline:** `Arm 1` majority voting stayed flat across `K = 1..15` (`53.0%` at `K=1`, `57.0%` at `K=3`, `55.5%` at `K=10`, `57.5%` at `K*=15`), recovering only **`5 / 86` (`5.8%`)** of `Arm 0` unforced errors (`80 / 86 = 93.0%` repeated the identical wrong answer at `K*=15`). Closed-loop `Arm 3` recovered **`38 / 86` (`44.2%`, `7.6x` higher)**.
- **Verbatim Kalman Gain-Gating Contrast (`decoded_closed_loop_traces.json`):**
  - *Damping false alarms (`686f8c83`, first two FGs = `53 + 44 = 97`):* Unanimous `3/3` agreement ($D_0 = 0 \implies P_0 = 0.0505$) produced $K_0 = 0.0549 < \tau^* (0.20)$, **damping** `y_cover`'s alarm on later-quarter FGs (`29, 40, 35, 26`) (`49 / 197` alarms damped across `N_eval`) while naive `Arm 2b_3init` added `29` and **thrashed `97 -> 126` (`PASS -> FAIL`)**.
  - *Accepting high-prior alarms (`336ba303`, shortest FG in Q1–Q2 = `23`):* Initial modal ledger missed Q2's `23`-yard FG (`"27"`), **but** `m = 3` disagreement ($D_0 = 0.6667 \implies P_0 = 0.6031$) raised $K_0 = 0.4097 \ge 0.20$, **accepting** `y_cover` and recovering **`27 -> 23` (`FAIL -> PASS`)**.

---

## 3. Post-Hoc `$0.00` CPU Ablation Findings (`EXPLORATORY_POST_HOC_ABLATION`)

Executed offline via `ablate_cl01_cpu.py` (`cl01_cpu_ablation.json`) with SHA-256 immutability verified on `results.json` and `report.md`:

| Exploratory Diagnostic / Policy (`N_eval = 200`) | `Eval_200` EM [95% CI] | `Boundary_60` EM | `Unbiased_140` EM | Gen Tokens | Token-Matched `Arm 1@K_eq` | `FAIL_0->PASS` | `PASS_0->FAIL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 3_no_highR_inflate`** *(suppress `0<D0<1` schema-valid Turn-2 reset)* | `56.00%` [`49.0%, 62.5%`] | `45.00%` | `60.71%` | `84,837` | `K_eq=12` (`56.00%`) | `19/86` (`22.1%`) | **`21/114` (`18.4%`)** |
| **`C1: Router_ProseDispersion_Proxy -> Arm 3`** *(`arm0 == arm1_vote`)* | `58.00%` [`51.0%, 65.0%`] | `53.33%` | `60.00%` | `27,982` | `K_eq=4` (`55.50%`) | `2/86` (`2.3%`) | **`0/114` (`0.0%`)** |
| **`C2: Router_CrossModal_1Prose_1Ledger -> Arm 3`** *(`arm0 == arm2a_1pass`)* | **`64.50%`** [`57.5%, 71.0%`] | **`50.00%`** | **`70.71%`** | `87,324` | `K_eq=12` (`56.00%`) | **`36/86` (`41.9%`)** | `21/114` (`18.4%`) |

1. **Diagnostic A — Turn-2 Covariance Inflation Is a High-Variance Exploration Tradeoff (`+20` Recoveries vs. `-11` Thrashes):** `11 / 14` (`78.6%`) of `Arm 3`'s within-loop `t0 -> final` thrashes occurred in the `N = 75` schema-valid `0 < D_0 < 1` `y_cover`-admitted inflation bucket (`0 / 40` thrashes on `N = 50` `exec_schema_err` [$R = 0.01$] and `N = 5` unanimous `y_ground` inflation). However, suppressing Turn-2 inflation on those `75` items (`Arm 3_no_highR_inflate`, cutting within-loop thrash `4.7x` from `13.46% -> 2.88%`) lowers overall EM from `60.50% -> 56.00%` (`56.50%` under `T = 0.2` continuation proxy) because the `T = 0.6` decomposition reset simultaneously drove **`20` genuine `FAIL -> PASS` recoveries** (`+20 - 11 = +9` net items; e.g., Trace 1 Robbie Gould dropping the missed `45`-yard FG `150 -> 105`).
2. **Diagnostic B — The `27.2%` Translation Tax Is *Semantic DSL Mis-Formulation*, Not JSON Syntax Error:** `Arm 3` achieved **`62.58%` EM** on `number` (`N = 155`, `68.57%` on `Unbiased_140` `number`, recovering `50.8%` [`33/65`] of `Arm 0` errors) vs. `53.33%` on `span` (`N = 45`, `10.0%` [`1/10`] on `Boundary_60` `span`, `5 / 31` of `PASS_0->FAIL`). Crucially, **`26 / 31` (`83.9%`) of `PASS_0 -> FAIL` losses occurred on `t = 0` schema-VALID JSON ledgers** (`D_0 < 1.0`, `N = 142`, EM `54.23%`), whereas `0/3` schema-error items (`D_0 == 1.0`, `N = 58`) scored **`75.86%` EM** (`84.85%` on `number`). When compressing multi-clause temporal/negation qualifiers into an 8-op flat JSON ledger, `Gemma-2-9B-it` emits syntactically valid JSON encoding an over-inclusive `category` or wrong operator, and exact `y_exec` ($R_{\text{exec}} = 0$) faithfully executes the wrong program.
3. **Diagnostic C — Cross-Modal Dispersion Breaks Open-Loop Overconfidence (`+7.00%` over `Arm 1@K*=15`, `+8.50%` over `Arm 1@K_eq=12`):** Pure open-loop prose dispersion (`C1`) fails to route **`80 / 86` (`93.0%`)** of `Arm 0` errors because `Gemma-2-9B-it` repeats the same prose mistake across `15` samples ($P_\theta == P_\theta$). Comparing **`1` Free-Prose CoT (`arm0_pred`) against `1` Symbolic `y_exec` Ledger (`arm2a_1pass_pred`)** (`C2`) reaches **`94.9%` (`93/98`) accuracy** whenever both representations agree, while routing **`81 / 86` (`94.2%`)** of `Arm 0` errors to `Arm 3`—achieving **`64.50%` EM** (`70.71%` on `Unbiased_140`) at `87,324 < 109,612` generated tokens.

---

## 4. Pre-Registered Architectural Rules for `Exp CL-02`

1. **Eliminate or Gate the Prose-to-DSL Semantic Translation Tax:**
   - **Primary Domain Shift:** Test Kalman-gated closed-loop control in **native executable AST domains** (Python code synthesis, SQL, bash/tool-use trajectories) where the policy's native output *is* the executable artifact (`0%` prose-to-DSL translation tax, direct compiler/test-suite/schema sensors with distinct noise levels $R_{\text{syntax}} \ll R_{\text{linter}} < R_{\text{heuristic}}$).
   - **Natural-Language Fallback Rule:** Whenever verifying natural-language reasoning via an auxiliary symbolic DSL, never unconditionally overwrite prose with DSL output; gate closed-loop DSL intervention strictly on **cross-representation dispersion** ($a_{\text{prose}} \neq y_{\text{exec}}(L_0)$), never on homogeneous prose self-consistency.
2. **Decouple Covariance Inflation from Static High-$R$ Background Alarms:**
   - Trigger covariance inflation ($P_t \leftarrow P_{\text{hi}}$) strictly on **low-$R$ execution/grounding failures** or **non-stationary innovation shifts** ($\Delta \nu_t \neq 0$), never on invariant high-$R$ `y_cover` background flags (`dates/ordinals/precinct IDs`), and require stochastic $T = 0.6$ reset proposals to **strictly reduce sensor innovation penalty** ($\sum_{s \in \text{active}} R_s^{-1} \mathbb{I}[s(L_2)] < \sum_{s \in \text{active}} R_s^{-1} \mathbb{I}[s(L_1)]$) before overwriting a schema-valid $t = 1$ `y_exec` state.

---

## 5. Artifact Index (`experiments/exp_cl_01/`)

- **Zero-Leakage Verifiers & Kalman Controller:** `experiments/exp_cl_01/{cl01_verifiers.py,cl01_kalman_and_eval.py,test_exp_cl_01_cpu.py}`
- **Split Preparation, Stage B GPU Runner & Verda Orchestrator:** `experiments/exp_cl_01/{stage_a_prepare_cl01.py,run_exp_cl_01_gpu.py,orchestrate_verda_stage_b_cl01.py,run_stage_b_cl01_with_trap.sh}`
- **Immutable Pre-Registered Results & Verbatim Traces:** `experiments/exp_cl_01/{manifest.json,stage_a_audit.md,calibration_fit.json,per_item_metrics.csv,decoded_closed_loop_traces.json,results.json,report.md,stage_b_billing.json}`
- **Exploratory `$0.00` CPU Diagnostic Ablations:** `experiments/exp_cl_01/{ablate_cl01_cpu.py,cl01_cpu_ablation.json,cl01_cpu_ablation.md}`
