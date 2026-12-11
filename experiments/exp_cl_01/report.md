# Exp CL-01 — Closed-Loop Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating

- **Primary Pre-Registered Verdict**: **`NO_GO_BITTER_LESSON_SAMPLING_WINS`**
- **Backbone**: `google/gemma-2-9b-it` (`bfloat16`, `SEED = 20261210`)
- **Calibrated on `Cal_40` ONLY (Frozen Before `N_eval = 200`)**: `R_exec = 0.0`, `R_schema = 0.01`, `R_ground = 0.272727`, `R_cover = 0.868852`, `tau* = 0.2`
- **Matched-Budget Lock (`Arm 1@K*`)**: `K* = 15` (`109,612` gen tokens >= heaviest closed-loop `Arm_2b_3init` at `108,565` gen tokens)

## 1. Primary Scorecard — `N_eval = 200` (`Eval_Boundary_60` + `Eval_Unbiased_140`)

| Arm | Exact Match [95% CI] | Token F1 [95% CI] | Gen Tokens (Mean/Item) | `FAIL_0 -> PASS` Recovery | `PASS_0 -> FAIL` Thrashing | Within-Loop `t0 -> final` Thrash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 (Open-Loop 1-Pass Prose CoT)** | **`57.00%`** [`50.5%, 64.0%`] | `68.87%` [`63.0%, 74.7%`] | `7,301` (`36.5`) | `0/86` (`0.0%`) | `0/114` (`0.0%`) | — |
| **Arm 1@K*=15 (Matched-Budget Prose Vote)** | **`57.50%`** [`51.0%, 64.0%`] | `68.65%` [`63.1%, 74.3%`] | `109,612` (`548.1`) | `5/86` (`5.8%`) | `4/114` (`3.5%`) | — |
| **Arm 2a_1pass (1-Init Exact Symbolic y_exec Only)** | **`55.00%`** [`48.0%, 61.0%`] | `56.00%` [`49.0%, 62.3%`] | `38,223` (`191.1`) | `35/86` (`40.7%`) | `39/114` (`34.2%`) | `3/109` (`2.8%`) |
| **Arm 2a_ens (m=3 Pool Exact Symbolic y_exec Vote)** | **`53.00%`** [`46.0%, 59.5%`] | `54.00%` [`47.0%, 60.3%`] | `73,339` (`366.7`) | `33/86` (`38.4%`) | `41/114` (`36.0%`) | — |
| **Arm 2b_1init (1-Init Naive All-Sensor Retry K=1)** | **`57.00%`** [`50.0%, 63.5%`] | `58.00%` [`51.0%, 64.3%`] | `67,043` (`335.2`) | `35/86` (`40.7%`) | `35/114` (`30.7%`) | `4/109` (`3.7%`) |
| **Arm 2b_3init (m=3 Pool Naive All-Sensor Retry K=1)** | **`54.50%`** [`47.5%, 61.5%`] | `55.50%` [`48.7%, 62.3%`] | `108,565` (`542.8`) | `33/86` (`38.4%`) | `38/114` (`33.3%`) | `3/104` (`2.9%`) |
| **Arm 3 (Calibrated Kalman-Gain Gated Loop)** | **`60.50%`** [`54.0%, 67.0%`] | `62.63%` [`55.9%, 69.2%`] | `99,099` (`495.5`) | `38/86` (`44.2%`) | `31/114` (`27.2%`) | `14/104` (`13.5%`) |

## 2. Sub-Cohort Breakdown — `Eval_Boundary_60` (`Exp SAE-04` Cohort A) vs. `Eval_Unbiased_140`

| Arm | `Eval_Boundary_60` EM [95% CI] | `Boundary_60` `FAIL_0->PASS` | `Boundary_60` `PASS_0->FAIL` | `Eval_Unbiased_140` EM [95% CI] | `Unbiased_140` `PASS_0->FAIL` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 (Open-Loop 1-Pass Prose CoT)** | **`51.67%`** [`40.0%, 65.0%`] | `0/29` (`0.0%`) | `0/31` (`0.0%`) | **`59.29%`** [`51.4%, 67.1%`] | `0/83` (`0.0%`) |
| **Arm 1@K*=15 (Matched-Budget Prose Vote)** | **`53.33%`** [`41.7%, 66.7%`] | `2/29` (`6.9%`) | `1/31` (`3.2%`) | **`59.29%`** [`51.4%, 66.4%`] | `3/83` (`3.6%`) |
| **Arm 2a_1pass (1-Init Exact Symbolic y_exec Only)** | **`41.67%`** [`30.0%, 55.0%`] | `8/29` (`27.6%`) | `14/31` (`45.2%`) | **`60.71%`** [`51.4%, 68.6%`] | `25/83` (`30.1%`) |
| **Arm 2a_ens (m=3 Pool Exact Symbolic y_exec Vote)** | **`43.33%`** [`31.6%, 55.0%`] | `9/29` (`31.0%`) | `14/31` (`45.2%`) | **`57.14%`** [`48.6%, 65.0%`] | `27/83` (`32.5%`) |
| **Arm 2b_1init (1-Init Naive All-Sensor Retry K=1)** | **`41.67%`** [`30.0%, 56.7%`] | `7/29` (`24.1%`) | `13/31` (`41.9%`) | **`63.57%`** [`55.7%, 71.4%`] | `22/83` (`26.5%`) |
| **Arm 2b_3init (m=3 Pool Naive All-Sensor Retry K=1)** | **`43.33%`** [`30.0%, 55.0%`] | `8/29` (`27.6%`) | `13/31` (`41.9%`) | **`59.29%`** [`51.4%, 67.1%`] | `25/83` (`30.1%`) |
| **Arm 3 (Calibrated Kalman-Gain Gated Loop)** | **`43.33%`** [`30.0%, 55.0%`] | `10/29` (`34.5%`) | `15/31` (`48.4%`) | **`67.86%`** [`59.3%, 75.0%`] | `16/83` (`19.3%`) |

## 3. Open-Loop Majority-Vote Scaling Curve (`Arm 1`, `K = 1..K_max` on `N_eval = 200`)

| `K` Rollouts | `N_eval = 200` EM | `Eval_Boundary_60` EM | `Eval_Unbiased_140` EM | Cumulative Generated Tokens |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `53.00%` | `45.00%` | `56.43%` | `7,265` |
| `2` | `53.00%` | `45.00%` | `56.43%` | `14,640` |
| `3` | `57.00%` | `48.33%` | `60.71%` | `22,006` |
| `4` | `55.50%` | `51.67%` | `57.14%` | `29,297` |
| `5` | `56.00%` | `50.00%` | `58.57%` | `36,601` |
| `6` | `55.50%` | `48.33%` | `58.57%` | `43,863` |
| `7` | `57.50%` | `51.67%` | `60.00%` | `51,237` |
| `8` | `56.00%` | `48.33%` | `59.29%` | `58,576` |
| `9` | `56.00%` | `48.33%` | `59.29%` | `65,794` |
| `10` | `55.50%` | `48.33%` | `58.57%` | `73,027` |
| `11` | `55.50%` | `48.33%` | `58.57%` | `80,323` |
| `12` | `56.00%` | `51.67%` | `57.86%` | `87,728` |
| `13` | `57.00%` | `51.67%` | `59.29%` | `95,040` |
| `14` | `56.00%` | `51.67%` | `57.86%` | `102,326` |
| `15` *(K*)* | `57.50%` | `53.33%` | `59.29%` | `109,612` |

## 4. Pre-Registered Verdict Gates

- **Kill Gate 1 (Closed-Loop Symbolic Verifier vs. Matched-Budget Sampling)**: **`FAIL`** — Best closed-loop arm `Arm_3` (`60.50%`) minus `Arm 1@K*` (`57.50%`) = **`+3.00%`** (gate `>= +5.00%`); `Eval_Boundary_60` lift over `Arm 0` = **`-8.33%`** (gate `>= +10.00%`).
- **Kill Gate 2 (Kalman Gain Gating vs. Naive Retry & Symbolic-Only Floor)**: **`FAIL`** — `Arm 3` (`60.50%`) minus `Arm 2b_3init` (`54.50%`) = **`+6.00%`** (gate `>= +3.00%`, lower thrashing=`True`); `Arm 3` minus `Arm 2a_ens` (`53.00%`) = **`+7.50%`** (gate `>= +1.50%`).
