# Exp CL-01 — Post-Hoc `$0.00` CPU Diagnostic Ablations (`EXPLORATORY_POST_HOC_ABLATION`)

> **Epistemic Hygiene Notice (`EXPLORATORY_POST_HOC_ABLATION`)**: `Exp CL-01`'s pre-registered primary verdict (**`NO_GO_BITTER_LESSON_SAMPLING_WINS`**) in `results.json` (`SHA-256: 77faab67396d6f6e...`) and `report.md` (`SHA-256: f7d41aa270b8bc21...`) is **100% immutable**. All analyses below are zero-spend (`$0.00`, `0` Verda VMs/volumes) post-hoc diagnostics for pre-registering `Exp CL-02`.

## 1. Diagnostic A — Turn-2 Covariance-Inflation Thrash Audit

| `Arm 3` Inflation & Sensor Regime (`N_eval = 200`) | `N` | `t=0` Modal EM | `Arm 2b_3init` EM (`T=0.2`) | `Arm 3` EM | `Arm 3` `t0->final` Rec | `Arm 3` `t0->final` Thrash | Net Loop $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `All_N_eval_200` | `200` | `104` (`52.0%`) | `109` | **`121`** (`60.5%`) | `+31` | `-14` | **`+17`** |
| `No_Cov_Inflation (N=70: 49 t0-damped + 21 non-stagnant/0-alarm)` | `70` | `30` (`42.9%`) | `34` | **`32`** (`45.7%`) | `+5` | `-3` | **`+2`** |
| `Cov_Inflated_All (N=130)` | `130` | `74` (`56.9%`) | `75` | **`89`** (`68.5%`) | `+26` | `-11` | **`+15`** |
| `Cov_Inflated & D0==1.0 [t0 exec_schema_err=True, R=0.01] (N=50)` | `50` | `38` (`76.0%`) | `38` | **`41`** (`82.0%`) | `+3` | `-0` | **`+3`** |
| `Cov_Inflated & D0==0.0 [3/3 unanimous + y_ground active] (N=5)` | `5` | `2` (`40.0%`) | `2` | **`5`** (`100.0%`) | `+3` | `-0` | **`+3`** |
| `Cov_Inflated & 0<D0<1.0 [t0 schema-valid, y_cover-admitted] (N=75)` | `75` | `34` (`45.3%`) | `35` | **`43`** (`57.3%`) | `+20` | `-11` | **`+9`** |
| `  -> Sub-bucket D0=0.333 [2/3 majority schema-valid] (N=37)` | `37` | `17` (`45.9%`) | `18` | **`20`** (`54.1%`) | `+11` | `-8` | **`+3`** |
| `  -> Sub-bucket D0=0.667 [1/3 split schema-valid] (N=38)` | `38` | `17` (`44.7%`) | `17` | **`23`** (`60.5%`) | `+9` | `-3` | **`+6`** |

- **`Arm 3_no_highR_inflate`** (holding `t=1` verbatim trace / `t=0` stagnant answer on the `N=75` schema-valid `0 < D_0 < 1` `y_cover`-admitted inflation items): cuts within-loop thrashing **4.7x** (`14/104 = 13.46%` $\rightarrow$ **`3/104 = 2.88%`**) and saves `~7,171` generated tokens (`84,837` vs `99,099`), **yet lowers `N_eval = 200` EM from `60.50%` to `56.00%`** (`56.50%` under `T=0.2` continuation proxy) because the same `T=0.6` reset recovered `20` stagnant errors (`+20 - 11 = +9` net items). Zero thrashes (`0/40`) occurred when low-noise `exec_schema_err` (`N=50`) or unanimous `y_ground` (`N=5`) drove inflation.

## 2. Diagnostic B — Prose-to-DSL Translation Tax (`number` vs. `span` & `t=0` Schema Validity)

| Sub-Cohort | `N` | `Arm 0` Prose | `Arm 1@K*=15` | `Arm 2a_ens` (`y_exec`) | `Arm 2b_3init` | `Arm 3` (Kalman) | `Arm 3` `FAIL_0->PASS` | `Arm 3` `PASS_0->FAIL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Eval_200_number`** | `155` | `58.06%` | `58.71%` | `53.55%` | `55.48%` | **`62.58%`** | `33/65` (`50.8%`) | `26/90` (`28.9%`) |
| **`Eval_200_span`** | `45` | `53.33%` | `53.33%` | `51.11%` | `51.11%` | **`53.33%`** | `5/21` (`23.8%`) | `5/24` (`20.8%`) |
| **`Boundary_60_number`** | `50` | `56.00%` | `60.00%` | `46.00%` | `46.00%` | **`50.00%`** | `10/22` (`45.5%`) | `13/28` (`46.4%`) |
| **`Boundary_60_span`** | `10` | `30.00%` | `20.00%` | `30.00%` | `30.00%` | **`10.00%`** | `0/7` (`0.0%`) | `2/3` (`66.7%`) |
| **`Unbiased_140_number`** | `105` | `59.05%` | `58.10%` | `57.14%` | `60.00%` | **`68.57%`** | `23/43` (`53.5%`) | `13/62` (`21.0%`) |
| **`Unbiased_140_span`** | `35` | `60.00%` | `62.86%` | `57.14%` | `57.14%` | **`65.71%`** | `5/14` (`35.7%`) | `3/21` (`14.3%`) |
| **`t0_Modal_Schema_Valid`** | `142` | `56.34%` | `57.75%` | `45.07%` | `46.48%` | **`54.23%`** | `23/62` (`37.1%`) | `26/80` (`32.5%`) |
| **`t0_All3_Schema_Err`** | `58` | `58.62%` | `56.90%` | `72.41%` | `74.14%` | **`75.86%`** | `15/24` (`62.5%`) | `5/34` (`14.7%`) |

- **Key Finding**: `26 / 31` (`83.9%`) of `Arm 3`'s `PASS_0 -> FAIL` losses occurred on **`t=0` schema-VALID JSON ledgers** (`D_0 < 1.0`, `N=142`), whereas `0/3` schema-error items (`D_0 == 1.0`, `N=58`) jumped to **`75.86%` EM** (`84.85%` on `number`). The `27.2%` translation tax is **semantic DSL formulation loss** (valid JSON encoding an over-inclusive category or wrong operator on multi-clause conditions), not JSON syntax failure.

## 3. Diagnostic C — Asymmetric Dispersion-Gated Prose-to-DSL Routing (`EXPLORATORY`)

| Policy (`N_eval = 200`) | `Eval_200` EM [95% CI] | `Boundary_60` EM | `Unbiased_140` EM | Gen Tokens | Token-Matched `Arm 1@K_eq` | `FAIL_0->PASS` | `PASS_0->FAIL` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm 0` (1-Pass Prose) | `57.00%` [`50.5%, 64.0%`] | `51.67%` | `59.29%` | `7,301` | `K=1` (`53.00%`) | `0/86` (`0.0%`) | `0/114` (`0.0%`) |
| `Arm 1@K*=15` (Full-Budget Prose Vote) | `57.50%` [`51.0%, 64.0%`] | `53.33%` | `59.29%` | `109,612` | `K*=15` (`57.50%`) | `5/86` (`5.8%`) | `4/114` (`3.5%`) |
| `Arm 3` (Always-DSL Kalman Loop) | `60.50%` [`54.0%, 67.0%`] | `43.33%` | `67.86%` | `99,099` | `K=14` (`56.00%`) | `38/86` (`44.2%`) | `31/114` (`27.2%`) |
| **`C1: Router_ProseDispersion_Proxy -> Arm 3`** | **`58.00%`** [`51.0%, 65.0%`] | `53.33%` | `60.00%` | `27,982` | `K_eq=4` (`55.50%`) | `2/86` (`2.3%`) | **`0/114` (`0.0%`)** |
| **`C2: Router_CrossModal_1Prose_1Ledger -> Arm 3`** | **`64.50%`** [`57.5%, 71.0%`] | **`50.00%`** | **`70.71%`** | `87,324` | `K_eq=12` (`56.00%`) | **`36/86` (`41.9%`)** | `21/114` (`18.4%`) |

- **Why Cross-Modal Dispersion (`C2`, `64.50%`) Beats Pure-Prose Self-Consistency (`C1`, `58.00%`) by `+6.50%`**: Open-loop free-prose sampling is overconfident on its own unforced mistakes (`arm0_pred == arm1_kstar_pred` on **`80 / 86 = 93.0%`** of `Arm 0`'s errors, routing only `6` errors to `Arm 3`!). Requiring agreement between **1 Prose CoT and 1 Symbolic `y_exec` Ledger** (`93/98 = 94.9%` accurate when they agree!) breaks representation symmetry, catching **`81 / 86` (`94.2%`)** of `Arm 0` errors while cutting `Arm 3`'s `PASS_0->FAIL` tax from `31 -> 21` (`87,324 < 109,612` tokens, **`+7.00%` over `Arm 1@K*=15`** and **`+8.50%` over token-matched `Arm 1@K_eq=12`**).
