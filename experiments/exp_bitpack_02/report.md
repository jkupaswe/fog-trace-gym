# Exp BITPACK-02 — Orthogonal 5-Slot CAD Flange Specs vs. Rate-Matched Dense Prose (`Orchid-HEval` x `HumanEval+`)

- **Primary Pre-Registered Verdict**: **`NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS`**
- **Cross-Model Air-Gap**: `google/gemma-2-9b-it` (Phase 1 Blinded Compiler) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (Phase 2 Synthesis, Same-GPU Latency & Functional Entropy)
- **Locked Benchmark**: `N = 160` stratified `Orchid-HEval` x `evalplus/humanevalplus` (`80x` hidden adversarial suite; `40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`)

## 1. Overall 6-Arm Information Density, Functional Entropy, `HumanEval+` & Latency Scorecard (`N = 160`, Same-GPU `batch_size=1` Latency on `N_sub=40`)

| Arm | `L_tok` | `h_tok` (`bits/tok`) | `H_func` (`bits`) | `HumanEval+` Greedy `Pass@1` [95% CI] | `m=8` `Pass@1` | `HE-base` `Pass@1` | `TTFT_ms` (Med) | `Total_Turn_ms` (Med) | `Gen` / `AST` Tok | `Util / 100 Tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** *(BP-01)* | `46.9` | `2.55` | `0.557` | **`79.38%`** (`127/160`) [`73.1%, 85.0%`] | `76.41%` | `85.62%` | `26.40` (`26.09`) | `2463.3` (`2270.1`) | `97.2` / `65.6` | `1.69` |
| **`Arm_A_WordyAmb`** *(BP-01)* | `166.3` | `2.91` | `0.767` | **`63.12%`** (`101/160`) [`55.6%, 70.6%`] | `62.73%` | `69.38%` | `18.48` (`18.58`) | `1638.0` (`1457.0`) | `121.0` / `63.8` | `0.38` |
| **`Arm_B_WordyClear`** | `179.3` | `2.18` | `0.650` | **`74.38%`** (`119/160`) [`67.5%, 80.6%`] | `70.78%` | `80.62%` | `27.76` (`27.10`) | `3190.5` (`2649.9`) | `137.4` / `67.5` | `0.41` |
| **`Arm_C_DenseSpec`** *(BP-01)* | `34.2` | `1.69` | `0.643` | **`68.12%`** (`109/160`) [`60.6%, 75.0%`] | `68.67%` | `75.00%` | `26.26` (`26.10`) | `2471.9` (`2031.6`) | `103.4` / `64.2` | `1.99` |
| **`Arm_C2_Prose50`** | `52.8` | `1.51` | `0.646` | **`66.25%`** (`106/160`) [`58.8%, 73.8%`] | `66.48%` | `71.25%` | `26.24` (`25.88`) | `2916.8` (`2558.8`) | `123.7` / `65.8` | `1.25` |
| **`Arm_D_CADSlot`** | `54.9` | `5.06` | `0.668` | **`48.75%`** (`78/160`) [`41.2%, 56.9%`] | `52.73%` | `52.50%` | `26.36` (`26.05`) | `2173.9` (`1726.4`) | `94.1` / `62.4` | `0.89` |

## 2. Key Paired Falsification Comparisons (`1,000` Bootstrap Resamples)

- **`Arm D_CADSlot - Arm B_WordyClear` (`N = 160` Same-GPU `HumanEval+` Greedy `Pass@1`)**: **`-25.62%`** [`-33.75%, -17.50%`]
- **`Arm D_CADSlot - Arm C_DenseSpec` (1-Sentence Cliff Recovery, `N = 160`)**: **`-19.38%`** [`-26.89%, -11.25%`]
- **`Arm D_CADSlot - Arm C2_Prose50` (Structure vs. Rate-Matched Prose, `N = 160`)**: **`-17.50%`** [`-26.25%, -8.75%`] (`m=8`: **`-13.75%`**)
- **`Arm C2_Prose50 - Arm B_WordyClear` (`N = 160`)**: **`-8.12%`** | **`Arm C2_Prose50 - Arm C_DenseSpec`**: **`-1.88%`**
- **`Syntactic + Lexical` (`N = 80`) Recovery**: `D - C` = **`-8.75%`**, `C2 - C` = **`+8.75%`**, `D - C2` = **`-17.50%`**
- **`19` `B-Pass / C-Fail` Cliff Recovery**: `Arm D_CADSlot` recovered **`6/19` (`31.6%`)** vs. `Arm C2_Prose50` **`10/19` (`52.6%`)** (`Arm 0_OrigClear`: `13/19`)
- **Token-Rate Matching (`Arm C2` vs. `Arm D`)**: `3.69%` relative diff (`D/B = 30.6%`, `Util/100Tok` ratio `D/B = 2.14x`)
- **Same-GPU `batch_size=1` Latency (`Arm D - Arm B`)**: `TTFT_ms` = **`-1.39 ms`** [`-2.01, -0.90`] | `Total_Turn_ms` = **`-1016.5 ms`** [`-1429.8, -618.8`]

## 3. Same-GPU Latency Anchor on `N_sub = 40` Stratified Tasks

| Arm | `L_tok` | `TTFT_ms` | `Decode_ms` | `Total_Turn_ms` | `Gen_Tokens` | `Code_AST_Tokens` | `HumanEval+` `Pass@1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** | `48.4` | `26.33` | `2472.3` | **`2498.6`** | `96.8` | `70.1` | `77.50%` |
| **`Arm_A_WordyAmb`** | `166.2` | `18.48` | `1619.5` | **`1638.0`** | `123.1` | `67.0` | `55.00%` |
| **`Arm_B_WordyClear`** | `178.9` | `27.82` | `3214.0` | **`3241.8`** | `122.4` | `69.3` | `80.00%` |
| **`Arm_C_DenseSpec`** | `33.7` | `26.24` | `2471.0` | **`2497.2`** | `97.2` | `62.7` | `67.50%` |
| **`Arm_C2_Prose50`** | `50.6` | `26.22` | `2947.6` | **`2973.8`** | `115.3` | `68.8` | `62.50%` |
| **`Arm_D_CADSlot`** | `54.1` | `26.33` | `2151.4` | **`2177.7`** | `84.5` | `69.1` | `45.00%` |

