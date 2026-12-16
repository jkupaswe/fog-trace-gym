# Exp SWARM-01 — Multi-Agent Coordination, Prose Bureaucracy & Transactional `sqlite3` Ledgers

- **Pre-Registered Verdict**: **`NO_GO_SOLO_BEATS_SWARM_COORDINATION_OVERHEAD`**
- **Rationale**: Neither transactional SQLite swarm arm achieved both required critical-path parallel speedup (Team_Scaling_Factor >= 1.20x overall or >= 1.35x on Stratum L) and held-out quality parity against single-agent sequential Arm_0_Solo_Seq.
- **Coder Model**: `Qwen/Qwen2.5-Coder-7B-Instruct` (`bfloat16`, `sdpa`, `T = 0.0` greedy, `batch_size = 1` CUDA-event timed turns)
- **Hardware & Billing**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`1RTXPRO6000.30V` `96 GiB` Spot in `FIN-03`, `$1.6584/hr`), VM wall runtime `49.58 min` (`2975.0 s`), prorated GPU compute **`$1.3705`** (`<= $1.40` prorated cap; settled Verda delta `$1.3956` incl. tax/surcharge, `$12.50889 -> $11.11326`), post-teardown `0` active VMs / `0` volumes / `$0.0000/hr`
- **Evaluated Balanced Cohort (`SEED = 20261216`)**: `N = 38` coupled `FudanSELab/ClassEval` classes (`19` Stratum M `3-4` workers + `19` Stratum L `5-8` workers; `174` target methods; `174` visible `y_ci` smoke tests vs. `780` held-out `y_eval_hidden` tests [`736` held-out unit + `44` class-level `Main` integration tests], `0%` overlap; finalized at `$0.00` extra spend from the `38/40` budget-guard checkpoint)

## 1. Overall 5-Arm Scorecard (`N = 38` Classes, `174` Methods)

| Arm | Visible `y_ci` Method % | Held-Out Method % | Held-Out Integration `Pass@1` | Held-Out Class `Pass@1` [95% CI] | `CI -> Hidden` Drop | Mean `T_crit` (ms) | Team Scaling Factor | Mean Gen Tok | Bureaucracy Ratio | Oracle Yield (`/1k` tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Solo_Seq` | `84.48%` | `63.79%` | `57.89%` | **`36.84%`** [`23.7%, 52.6%`] | `+20.69%` | `10570.7` | **`1.00x`** | `773.7` | `21.9%` | `3.78` |
| `Arm_1_Prose_Swarm` | `79.31%` | `62.07%` | `47.37%` | **`21.05%`** [`7.9%, 34.2%`] | `+17.24%` | `24869.3` | **`0.43x`** | `2757.5` | `77.8%` | `1.03` |
| `Arm_2_Paraphrase_Exec` | `77.01%` | `48.85%` | `47.37%` | **`21.05%`** [`10.5%, 34.2%`] | `+28.16%` | `5173.2` | **`2.04x`** | `642.9` | `26.7%` | `3.48` |
| `Arm_3_SQLite_Verbatim` | `78.74%` | `56.90%` | `55.26%` | **`23.68%`** [`10.5%, 36.9%`] | `+21.84%` | `3987.6` | **`2.65x`** | `660.3` | `5.9%` | `3.95` |
| `Arm_4_SQLite_ZeroProse` | `74.14%` | `42.53%` | `36.84%` | **`10.53%`** [`2.6%, 21.1%`] | `+31.61%` | `3652.3` | **`2.89x`** | `610.0` | `6.9%` | `3.19` |

## 2. Team-Size Scaling Breakdown: Stratum M (`3-4` Workers, `N = 19`) vs. Stratum L (`5-8` Workers, `N = 19`)

| Arm | Stratum M Held-Out Method % | Stratum M Held-Out Class `Pass@1` | Stratum M `T_crit` (ms) | Stratum M Scaling | Stratum L Held-Out Method % | Stratum L Held-Out Class `Pass@1` | Stratum L `T_crit` (ms) | Stratum L Scaling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Solo_Seq` | `77.61%` | `57.89%` | `7000.6` | `1.00x` | `55.14%` | `15.79%` | `14140.7` | **`1.00x`** |
| `Arm_1_Prose_Swarm` | `68.66%` | `36.84%` | `24145.6` | `0.29x` | `57.94%` | `5.26%` | `25592.9` | **`0.55x`** |
| `Arm_2_Paraphrase_Exec` | `55.22%` | `31.58%` | `4651.6` | `1.51x` | `44.86%` | `10.53%` | `5694.9` | **`2.48x`** |
| `Arm_3_SQLite_Verbatim` | `71.64%` | `31.58%` | `3170.9` | `2.21x` | `47.66%` | `15.79%` | `4804.3` | **`2.94x`** |
| `Arm_4_SQLite_ZeroProse` | `46.27%` | `10.53%` | `3354.9` | `2.09x` | `40.19%` | `10.53%` | `3949.6` | **`3.58x`** |

## 3. Control-Theory & Coordination Hygiene (`Metropolis`, `Reviewer False Alarms`, `Within-Loop Thrash`)

| Arm | Mean Prefill Tok | Mean Gen Tok (`AST` / `Prose`) | Mean LLM Calls | Mean Repair Rounds | Reviewer False Alarms (`E=0` Rejected) | SQL/Metropolis Rejections | Within-Loop `y_ci` Method Thrash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Solo_Seq` | `1582.8` | `773.7` (`604.1` / `169.6`) | `1.84` | `0.84` | `0/0` (`0.0%`) | `30` | `0/140` (`0.00%`) |
| `Arm_1_Prose_Swarm` | `9811.8` | `2757.5` (`611.8` / `2145.7`) | `11.95` | `1.76` | `31/72` (`43.1%`) | `0` | `14/144` (`9.72%`) |
| `Arm_2_Paraphrase_Exec` | `2924.5` | `642.9` (`471.0` / `171.9`) | `8.05` | `1.05` | `0/0` (`0.0%`) | `33` | `0/121` (`0.00%`) |
| `Arm_3_SQLite_Verbatim` | `2608.1` | `660.3` (`621.4` / `38.9`) | `6.53` | `0.90` | `0/0` (`0.0%`) | `34` | `0/137` (`0.00%`) |
| `Arm_4_SQLite_ZeroProse` | `2059.9` | `610.0` (`568.0` / `41.9`) | `7.03` | `1.13` | `0/0` (`0.0%`) | `41` | `0/127` (`0.00%`) |

## 4. Paired Bootstrap Scientific Contrasts (`1,000` Resamples, `SEED = 20261216`)

| Contrast (`A - B`) | $\Delta$ Held-Out Class `Pass@1` [95% CI] | $\Delta$ Held-Out Method % [95% CI] | $\Delta$ Held-Out Integration `Pass@1` | $\Delta T_{\text{crit}}$ (ms) | $\Delta$ Mean Gen Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm3_SQLiteVerbatim_minus_Arm0_SoloSeq` | `-13.16%` [`-26.3%, -2.6%`] | `-6.90%` [`-15.2%, +1.1%`] | `-2.63%` | `-6583.1` | `-113.3` |
| `Arm3_SQLiteVerbatim_minus_Arm1_ProseSwarm` | `+2.63%` [`-13.2%, +18.4%`] | `-5.17%` [`-18.5%, +8.2%`] | `+7.89%` | `-20881.7` | `-2097.2` |
| `Arm3_SQLiteVerbatim_minus_Arm2_ParaphraseExec` | `+2.63%` [`-5.3%, +10.5%`] | `+8.05%` [`+0.0%, +16.3%`] | `+7.89%` | `-1185.6` | `+17.4` |
| `Arm4_SQLiteZeroProse_minus_Arm3_SQLiteVerbatim` | `-13.16%` [`-23.7%, -2.6%`] | `-14.37%` [`-23.1%, -5.6%`] | `-18.42%` | `-335.3` | `-50.4` |
| `Arm4_SQLiteZeroProse_minus_Arm0_SoloSeq` | `-26.32%` [`-42.1%, -10.5%`] | `-21.26%` [`-31.0%, -10.8%`] | `-21.05%` | `-6918.4` | `-163.7` |
