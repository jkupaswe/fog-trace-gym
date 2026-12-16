# Exp BITPACK-01 — Prompt Information Density, Functional Entropy, `HumanEval+` Quality & Turn Latency

- **Primary Pre-Registered Verdict**: **`NO_GO_COMPRESSION_LOSES_FIDELITY`**
- **Cross-Model Air-Gap**: `google/gemma-2-9b-it` (Phase 1 Blinded Prompt Compiler) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (Phase 2 Synthesis, Latency & Self-Information)
- **Benchmark**: `N = 160` stratified `Orchid-HEval` x `evalplus/humanevalplus` (`80x` hidden adversarial suite; `40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`)

## 1. Overall 4-Arm Information Density, Functional Entropy, `HumanEval+` & Latency Scorecard (`N = 160`)

| Arm | `L_tok` | `h_tok` (`bits/tok`) | `H_func` (`bits`) | `HumanEval+` Greedy `Pass@1` [95% CI] | `m=8` `Pass@1` | `HE-base` `Pass@1` | `TTFT_ms` (Med) | `Total_Turn_ms` (Med) | `Gen` / `AST` Tok | `Util / 100 Tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** | `46.9` | `2.55` | `0.557` | **`79.38%`** [`73.1%, 85.0%`] | `76.41%` | `85.62%` | `16.17` (`15.92`) | `1289.9` (`1175.2`) | `97.2` / `65.6` | `1.69` |
| **`Arm_A_WordyAmb`** | `166.3` | `2.91` | `0.767` | **`63.12%`** [`55.6%, 70.6%`] | `62.73%` | `69.38%` | `18.58` (`18.60`) | `1611.1` (`1397.7`) | `121.0` / `63.8` | `0.38` |
| **`Arm_B_WordyClear`** | `179.3` | `2.18` | `0.650` | **`73.12%`** [`66.2%, 79.4%`] | `70.78%` | `81.25%` | `19.01` (`19.06`) | `1623.6` (`1397.3`) | `121.9` / `67.2` | `0.41` |
| **`Arm_C_DenseSpec`** | `34.2` | `1.70` | `0.643` | **`68.12%`** [`60.6%, 75.0%`] | `68.67%` | `75.00%` | `15.89` (`15.72`) | `1369.9` (`1226.1`) | `103.4` / `64.2` | `1.99` |

## 2. Paired Bootstrap Falsification Gates (`1,000` Resamples)

- **`Arm C - Arm B` `HumanEval+` Greedy `Pass@1`**: **`-5.00%`** [`-11.27%, +1.25%`] (parity gate `>= -2.0%`: `False`; superior gate `>= +2.5%` or CI `> 0`: `False`)
- **`Arm C - Arm A` `HumanEval+` Greedy `Pass@1`**: **`+5.00%`** [`-2.50%, +12.50%`] (gate `>= +8.0%`: `False`)
- **`Arm C - Arm A` Functional Entropy `H_func`**: **`-0.1234` bits** [`-0.2335, -0.0197`] (`95% CI < 0`: `True`)
- **`Utility_per_100_Tok` Ratio (`Arm C / Arm B`)**: **`4.89x`** (gate `>= 2.50x`: `True`) | **`Utility_per_100_Bits` Ratio**: **`6.35x`**
- **`Arm C - Arm B` `TTFT_ms`**: **`-3.12 ms`** [`-3.19, -3.03`] | **`Total_Turn_ms`**: **`-253.7 ms`** [`-347.2, -160.7`]

## 3. `N_sub = 40` Code-Only Latency Isolation (`"Output ONLY raw Python code, no prose"`)

- **Code-Only `TTFT_ms` (`Arm A` / `Arm B` / `Arm C`)**: `18.39` / `18.83` / **`15.77 ms`** (`Arm C - Arm B = -3.06 ms`)
- **Code-Only `Total_Turn_ms` (`Arm A` / `Arm B` / `Arm C`)**: `996.6` / `935.1` / **`823.5 ms`** (`Arm C - Arm B = -111.6 ms`)

