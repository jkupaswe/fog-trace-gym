# Exp CL-02 — Closed-Loop Kalman-Gain & Metropolis Code Control vs. Matched-Budget `MBR-Exec` (`MBPP+`)

- **Primary Pre-Registered Verdict**: **`NO_GO_BITTER_LESSON_CODE_SAMPLING_WINS`**
- **Backbone & Benchmark**: `google/gemma-2-9b-it` (`bfloat16`, `SEED = 20261210`) on `evalplus/mbppplus` (`Cal_50` + `Eval_200`)
- **Calibrated Strictly on `Cal_50` (Frozen)**: `R_public = 0.0`, `R_fuzz = 1.074074`, `R_spec = 2.021277`, `tau* = 0.5`
- **Matched-Budget Lock (`Arm 1@K*`)**: `K* = 6` (`80,623` gen tokens >= heaviest closed-loop `Arm_2b` at `70,673` gen tokens, explicitly including `y_spec` tokens)

## 1. Primary Scorecard — `Eval_200` (`MBPP+` `35x` Adversarial Hidden Suite & `MBPP-base`)

| Arm | `MBPP+` Pass [95% CI] | `MBPP-base` Pass | `Base->Plus` Drop | Gen Tokens (`y_spec` incl.) | `FAIL_0->PASS` | `PASS_0->FAIL` | Within-Loop `t0->final` Thrash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 (Open-Loop 1-Pass Python, T=0.2)** | **`58.50%`** [`52.5%, 65.5%`] | `75.00%` | `35/200` (`17.5%`) | `13,625` | `0/83` (`0.0%`) | `0/117` (`0.0%`) | — |
| **Arm 1_PublicFirst@K*=6 (Exec-Filtered Retry)** | **`61.50%`** [`55.5%, 68.5%`] | `79.50%` | `38/200` (`19.0%`) | `80,623` | `7/83` (`8.4%`) | `1/117` (`0.9%`) | — |
| **Arm 1_MBR_Exec@K*=6 (Behavioral Cluster Vote)** | **`61.00%`** [`55.0%, 68.0%`] | `79.50%` | `39/200` (`19.5%`) | `80,623` | `6/83` (`7.2%`) | `1/117` (`0.9%`) | — |
| **Arm 2a_1pass (1-Init Exact y_public Only)** | **`61.00%`** [`55.0%, 68.0%`] | `77.00%` | `35/200` (`17.5%`) | `20,852` | `5/83` (`6.0%`) | `0/117` (`0.0%`) | `0/117` (`0.0%`) |
| **Arm 2a_ens (m=3 Modal Exact y_public Only)** | **`63.00%`** [`56.5%, 69.5%`] | `79.50%` | `36/200` (`18.0%`) | `46,860` | `9/83` (`10.8%`) | `0/117` (`0.0%`) | `0/120` (`0.0%`) |
| **Arm 2b (m=3 Naive All-Sensor Retry K=1 + y_spec)** | **`62.50%`** [`56.5%, 69.5%`] | `77.50%` | `33/200` (`16.5%`) | `70,673` (`13,078`) | `8/83` (`9.6%`) | `0/117` (`0.0%`) | `0/120` (`0.0%`) |
| **Arm 3 (Kalman-Gated + Metropolis Code Control + y_spec)** | **`64.00%`** [`57.5%, 71.0%`] | `81.00%` | `36/200` (`18.0%`) | `60,191` (`13,078`) | `11/83` (`13.3%`) | `0/117` (`0.0%`) | `0/120` (`0.0%`) |

## 2. Open-Loop Sampling Scaling Curve (`Arm 1`, `K = 1..K*` on `Eval_200`)

| `K` Samples | `PublicFirst@K` `MBPP+` | `MBR-Exec@K` `MBPP+` | `MBR-Exec@K` `MBPP-base` | Cumulative Generated Tokens |
| :---: | :---: | :---: | :---: | :---: |
| `1` | `59.00%` | **`59.00%`** | `73.50%` | `13,485` |
| `2` | `60.50%` | **`60.00%`** | `76.50%` | `26,823` |
| `3` | `60.50%` | **`60.00%`** | `76.50%` | `40,195` |
| `4` | `60.50%` | **`60.00%`** | `77.00%` | `53,580` |
| `5` | `61.00%` | **`60.50%`** | `78.00%` | `67,101` |
| `6` *(K*)* | `61.50%` | **`61.00%`** | `79.50%` | `80,623` |
| `7` | `61.50%` | **`62.00%`** | `80.00%` | `94,207` |
| `8` | `61.50%` | **`61.50%`** | `79.50%` | `107,810` |

## 3. Pre-Registered Stage C Verdict Gates

- **Kill Gate 1 (`Arm 3` vs. Token-Matched `max(MBR-Exec@K*, PublicFirst@K*)`)**: **`FAIL`** — `Arm 3` (`64.00%`) minus `Arm_1_PublicFirst_at_K_star` (`61.50%`) = **`+2.50%`** (gate `>= +4.00%`).
- **Kill Gate 2 (`Arm 3` vs. `Arm 2a_ens` & Naive `Arm 2b`)**: **`FAIL`** — `Arm 3` minus `Arm 2a_ens` (`63.00%`) = **`+1.00%`** (gate `>= +2.50%`); `Arm 3` minus `Arm 2b` (`62.50%`) = **`+1.50%`** (gate `>= +3.00%`, strictly lower thrashing=`False`).
