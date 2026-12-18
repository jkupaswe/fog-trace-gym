# Exp BITPACK-01 Engineering Post-Mortem: Prompt Information Density, Posterior Functional Entropy, `HumanEval+` Quality & Turn Latency

**Date:** 2026-12-16  
**Seed:** `20261216` (pre-locked across `Orchid-HEval` x `HumanEval+` stratification, `N_sub = 40` isolation split, rollouts, and 1,000-bootstrap 95% CIs)  
**Cross-Model Air-Gap:** `google/gemma-2-9b-it` (`bfloat16`, blinded Phase 1 Prompt Compiler) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (`bfloat16`, Phase 2 Coder & Information Scorer)  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_SAE_01_04_POSTMORTEM.md`](EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_01_POSTMORTEM.md`](EXP_CL_01_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](EXP_CL_02_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_02_POSTMORTEM.md`](EXP_BITPACK_02_POSTMORTEM.md) | [`EXP_SWARM_01_POSTMORTEM.md`](EXP_SWARM_01_POSTMORTEM.md) | [`EXP_PRIM_01_POSTMORTEM.md`](EXP_PRIM_01_POSTMORTEM.md) | [`EXP_SKYDIVE_01_POSTMORTEM.md`](EXP_SKYDIVE_01_POSTMORTEM.md)

---

## 1. Pre-Registered Verdict, Cross-Model Anti-Leakage Hygiene & Compute Ledger

- **Pre-Registered Verdict (Immutable):** **`NO_GO_COMPRESSION_LOSES_FIDELITY`** (`Kill Gate 1` parity floor failed, while every entropy-collapse, utility-per-token/bit, `TTFT_ms`, and `Total_Turn_ms` speedup gate passed).
  - **Efficiency & Latency Gates Passed:** Single-sentence engineering-primitive specs (**`Arm C_DenseSpec`**, `34.2` tok = **`19.1%` of `Arm B` [`5.24x` compression]**) strictly reduced posterior functional entropy $H_{\text{func}}$ below `Arm A_WordyAmb` (**`-0.1234` bits**, 95% paired CI **`[-0.2335, -0.0197] < 0`**), raised behavioral collapse efficiency `rho_collapse` **`5.95x`** (`0.0789` vs. `0.0133` bits/tok), boosted **`Utility_per_100_Tok` `4.89x`** (`1.993` vs. `0.408`, gate `>= 2.50x`) and **`Utility_per_100_Bits` `6.35x`** (`1.200` vs. `0.189`), cut **`TTFT_ms` by `-3.12 ms`** (`-16.4%`, paired CI `[-3.19, -3.03] < 0`), and cut **`Total_Turn_ms` by `-253.7 ms`** (`-15.6%`, `1,369.9` vs. `1,623.6 ms`, paired CI `[-347.2, -160.7] < 0`).
  - **Fidelity Floor Breached (`Kill Gate 1`):** Overall `HumanEval+` greedy `Pass@1` on `Arm C_DenseSpec` (**`68.12%`**, `109/160`) trailed verbose lossless prose **`Arm B_WordyClear`** (**`73.12%`**, `117/160`) by **`-5.00%`** (`[-11.27%, +1.25%]`, `11` wins vs. `19` losses = `-8/160`, breaching `>= -2.0%`; `m=8` `Pass@1_mean` `68.67%` vs. `70.78%` = `-2.11%`) and beat **`Arm A_WordyAmb`** (`63.12%`, `101/160`) by **`+5.00%`** (short of `>= +8.0%`). Meanwhile, concise multi-sentence technical specs (**`Arm 0_OrigClear`**, `46.9` tok) dominated all arms at **`79.38%` `HumanEval+`** (`127/160`), **`0.5568` bits `H_func`**, and **`1,289.9 ms` turn latency**.
- **Stage A Zero-Spend (`$0.00`) Anti-Leakage & Entropy Calibration Gates:**
  - Joined `SII-YDD/Orchid` (`Orchid-HEval`, `164` tasks x `4` ambiguity types) 1-to-1 with `evalplus/humanevalplus` (`80x` hidden adversarial test suite) and `openai/openai_humaneval` (`base`), verifying **`160 / 160` (`100.0%`)** canonical base & `80x` `HumanEval+` passes inside [`bitpack01_sandbox.py`](exp_bitpack_01/bitpack01_sandbox.py) (`RLIMIT_AS = 768 MB`, `40` tasks/class; `4` excluded: `HumanEval/15, 32, 130, 139`).
  - Python `ast` + `inspect.signature` audit across `5,042` AST nodes and `23` callables in [`bitpack01_entropy.py`](exp_bitpack_01/bitpack01_entropy.py) and [`bitpack01_prompt_compiler.py`](exp_bitpack_01/bitpack01_prompt_compiler.py) confirmed **`0`** ground-truth references and **`0 / 160`** `>>>`, `assert `, or example I/O literal leaks; blinded `16`-input probe synthesis averaged `12.96 / 16` valid `RET` executions and calibrated exactly at `H_func = 0.000` (`H_ast = 3.000`), `1.000`, and `3.000` bits.
- **Verda Compute & Post-Teardown Status (`0` Orphans):**
  - Single-boot `1RTXPRO6000.30V` (`96GB` Spot, `FIN-03`, `$1.6584/hr` incl. `100 GB` OS vol; `1A100.22V` Spot out of stock; Peak VRAM `27.20 GiB`): **`46.46 min`** (`2,787.66s` VM wall; `2,657.17s` GPU runner) = **`$1.2842` prorated compute** (**`$1.2767` settled delta**: `$15.73413 -> $14.45741 USD`; `$1.3820` transient teardown pre-hold at `$14.35213`). Verified **`0` active VMs, `0` volumes, `$0.0000/hr` burn**.

---

## 2. 4-Arm Overall (`N = 160`), 4-Stratum (`4 x 40`) & `N_sub = 40` Latency Scorecards

### 2.1 Overall Prompt Information Density, Posterior Functional Entropy & `HumanEval+` Quality (`N = 160`)

| Arm (`N = 160`) | `L_tok` (Med) | `I_bits` | `h_tok` (`b/tok`) | `zlib` Ratio | **`H_func` (`bits`)** [95% CI] | `func_cons` / `H_ast` | `rho_collapse` (`b/tok`) | **`HumanEval+` Greedy `Pass@1`** [95% CI] | `HE+` `m=8` Mean | `HE-base` `Pass@1` (`Base->Plus` Drop) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** | `46.9` (`37.0`) | `109.25` | `2.555` | `0.770` | **`0.5568`** [`0.445, 0.667`] | `0.827` / `1.582` | **`0.10135`** | **`79.38%`** (`127/160`) [`73.1%, 85.0%`] | **`76.41%`** | **`85.62%`** (`6.25%`, `11`) |
| **`Arm_A_WordyAmb`** | `166.3` (`166.0`) | `481.20` | `2.910` | `0.527` | `0.7668` [`0.647, 0.892`] | `0.775` / `1.995` | `0.01354` | `63.12%` (`101/160`) [`55.6%, 70.6%`] | `62.73%` | `69.38%` (`6.25%`, `10`) |
| **`Arm_B_WordyClear`** | `179.3` (`177.0`) | `387.08` | `2.179` | `0.517` | `0.6504` [`0.532, 0.781`] | `0.818` / `1.970` | `0.01325` | `73.12%` (`117/160`) [`66.2%, 79.4%`] | `70.78%` | `81.25%` (`8.12%`, `14`) |
| **`Arm_C_DenseSpec`** | **`34.2`** (`33.0`) | **`56.77`** | **`1.695`** | `0.758` | **`0.6434`** [`0.521, 0.767`] | `0.810` / `1.721` | **`0.07889`** | `68.12%` (`109/160`) [`60.6%, 75.0%`] | `68.67%` | `75.00%` (`6.88%`, `12`) |

### 2.2 Unpadded `batch_size = 1` CUDA-Event Turn-Completion Latency & Utility Efficiency (`N = 160`)

| Arm (`N = 160`) | **`TTFT_ms`** Mean (Med) | **`Decode_ms`** Mean (Med) | **`Total_Turn_ms`** Mean (Med) | `Gen_Tokens` (`Code_AST` / `Hedging`) | **`Utility_per_100_Tok`** | **`Utility_per_100_Bits`** | **`Pass_Rate_per_Turn_Sec`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** | `16.17 ms` (`15.92`) | `1,273.7 ms` (`1,158.4`) | **`1,289.9 ms`** (`1,175.2`) | **`97.2`** (`65.6` / **`31.7`**) | `1.693` | `0.727` | **`0.615 / s`** |
| **`Arm_A_WordyAmb`** | `18.58 ms` (`18.60`) | `1,592.5 ms` (`1,378.9`) | `1,611.1 ms` (`1,397.7`) | `121.0` (`63.8` / `57.3`) | `0.380` | `0.131` | `0.392 / s` |
| **`Arm_B_WordyClear`** | `19.01 ms` (`19.06`) | `1,604.6 ms` (`1,378.5`) | `1,623.6 ms` (`1,397.3`) | `121.9` (`67.2` / `54.8`) | `0.408` | `0.189` | `0.450 / s` |
| **`Arm_C_DenseSpec`** | **`15.89 ms`** (`15.72`) | **`1,354.0 ms`** (`1,210.0`) | **`1,369.9 ms`** (`1,226.1`) | **`103.4`** (`64.2` / **`39.1`**) | **`1.993`** (**`4.89x` `B`**) | **`1.200`** (**`6.35x` `B`**) | **`0.497 / s`** (`+10.4%` vs `B`) |

### 2.3 Stratified `Orchid` Ambiguity Breakdown (`4 x 40` Tasks)

| Ambiguity Stratum (`N = 40`) | `Arm 0` `HE+` / `H_func` | `Arm A` `HE+` / `H_func` | `Arm B` `HE+` / `H_func` | `Arm C` `HE+` / `H_func` | Paired `Arm C - Arm B` `HE+` | Paired `Arm C - Arm A` `HE+` | `Arm C` `Util/100Tok` (`vs B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Vagueness`** | `75.00%` / `0.505b` | `52.50%` / `0.831b` | `67.50%` / `0.591b` | **`75.00%`** / `0.685b` | **`+7.50%`** | **`+22.50%`** | **`2.18`** (`5.89x`) |
| **`Semantic`** | `87.50%` / `0.484b` | `72.50%` / `0.630b` | `75.00%` / `0.627b` | **`77.50%`** / **`0.521b`** | **`+2.50%`** | **`+5.00%`** | **`2.30`** (`5.61x`) |
| **`Lexical`** | `82.50%` / `0.633b` | `57.50%` / `0.799b` | **`75.00%`** / **`0.718b`** | `65.00%` / `0.751b` | `-10.00%` | `+7.50%` | `1.93` (`4.60x`) |
| **`Syntactic`** | `72.50%` / `0.606b` | `70.00%` / `0.806b` | **`75.00%`** / `0.665b` | `55.00%` / **`0.616b`** | `-20.00%` | `-15.00%` | `1.57` (`3.74x`) |

### 2.4 `N_sub = 40` Code-Only Latency Isolation (`"Output ONLY raw Python code, no prose"`)

| Arm (`N_sub = 40` Identical Tasks) | Standard Prompt `Total_Turn_ms` | Standard `Gen_Tokens` | **Code-Only `TTFT_ms`** | **Code-Only `Decode_ms`** | **Code-Only `Total_Turn_ms`** | **Code-Only `Gen` / `AST` Tok** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_A_WordyAmb`** | `1,638.0 ms` | `123.1` | `18.39 ms` | `978.2 ms` | `996.6 ms` | `74.8` / `69.0` |
| **`Arm_B_WordyClear`** | `1,620.0 ms` | `121.7` | `18.83 ms` | `916.3 ms` | `935.1 ms` | `70.1` / `65.0` |
| **`Arm_C_DenseSpec`** | **`1,318.7 ms`** (`-301.3 ms` vs `B`) | **`99.5`** | **`15.77 ms`** (`-3.06 ms` vs `B`) | **`807.8 ms`** | **`823.5 ms`** (`-111.6 ms` vs `B`, `-173.0 ms` vs `A`) | **`62.2`** / **`56.5`** |

---

## 3. Mechanistic Synthesis

### 3.1 The Inverted-U Shannon Rate-Distortion Curve (`179.3` -> `46.9` -> `34.2` Tokens)
1. **Extensive $S_0 T$ Narrative Self-Distraction (`179.3` Tokens, `Arm B = 73.12%`):** Expanding a crisp specification into `130–210` words of PM stakeholder prose degraded `HumanEval+` by **`-6.25%`** below `Arm 0_OrigClear` (`79.38%`), inflated `H_func` by `+0.094` bits, and slowed turn latency by `+333.8 ms` (`+25.9%`). On `HumanEval/17` (`parse_music`), `Arm B`'s conversational narrative omitted the whitespace delimiter and fabricated an unspaced illustration `"o|o|.|"`, causing `Qwen2.5-Coder-7B` to emit `music_string.split('o|o|.|')` (`HE+ = 0`, `2,715.2 ms`), whereas `Arm C` (`54` tok) passed `100%` (`8/8`) in `1,992.0 ms`.
2. **The Lossless 2–3 Clause Technical Knee (`46.9` Tokens, `Arm 0 = 79.38%`):** Stripping conversational fluff without squeezing independent clauses together simultaneously maximized `HumanEval+` (`79.38%`), minimized `H_func` (`0.5568` bits), and minimized turn latency (`1,289.9 ms`, `0.615` `Pass/s`).
3. **Crossing $R < H(\text{Spec})$ Under a Forced 1-Sentence Bottleneck (`34.2` Tokens, `Arm C = 68.12%`):** On single-concept predicates (`Vagueness`, `Semantic`), 1-sentence primitives beat `Arm B` by **`+7.50%`** and **`+2.50%`** (e.g., `HumanEval/118` `get_closest_vowel` collapsing `H_func` `1.299 -> 0.000` bits `[8/8]` and lifting `m=8` `Pass@1` from `25.0%` [`Arm A`] / `62.5%` [`Arm B`] to **`100.0%`** in `31` tokens). Conversely, on multi-clause `Lexical` (`-10.00%`) and `Syntactic` (`-20.00%`) contracts, forcing `Op + TieBreak + Boundary + Complexity` into one English sentence (`<= 45` words) triggered three lossy rate-distortion failure modes in [`compiled_prompts.json`](exp_bitpack_01/compiled_prompts.json):
   - **Primitive-Substitution Distortion (`HumanEval/12` `longest`):** Rewriting `"return the first one"` (arrival-index stability) into `"return the lexicographically first string of maximum length"` (`HE+ = 0`).
   - **Tie-Break Clause Elision (`HumanEval/74` `total_match`):** Merging two sentences dropped `"if same number of chars, return the first list"`, inverting `<=` into `<` (`otherwise return lst2`).
   - **Asymptotic Constraint Deletion (`HumanEval/63` `fibfib`):** Dropping `"efficiently"` to meet the 1-sentence budget yielded exponential $O(3^n)$ recursion (`HE-base = 1`, `HE+ = 0` timeout).

### 3.2 Conversational Register Mirroring (`63.0%`) vs. Prefill & AST Geometry (`37.0%`)
- On `N_sub = 40`, `Arm C` cut standard-mode turn latency by **`301.3 ms`** vs. `Arm B` (`1,318.7` vs. `1,620.0 ms`). Clamping prose output to zero across all arms (`Code-Only` mode) proved **`63.0%` (`189.7 ms`)** of the speedup comes from **suppressing register-mirroring assistant hedging** (`54.8 -> 39.1` non-AST tokens overall: chatty PM inputs induce chatty assistant wrappers), while **`37.0%` (`111.6 ms`, `823.5` vs. `935.1 ms`, incl. `-3.06 ms` `TTFT_ms`)** persists purely from shorter prefill/KV attention and more compact synthesized Python ASTs (`56.5` vs. `65.0` AST tokens).

---

## 4. Artifact Index (`experiments/exp_bitpack_01/`)

- **Isolated `768 MB` Fork-Server Sandbox, Blinded `16`-Probe Entropy & Validators:** [`bitpack01_sandbox.py`](exp_bitpack_01/bitpack01_sandbox.py), [`bitpack01_entropy.py`](exp_bitpack_01/bitpack01_entropy.py), [`bitpack01_prompt_compiler.py`](exp_bitpack_01/bitpack01_prompt_compiler.py), [`bitpack01_scoring.py`](exp_bitpack_01/bitpack01_scoring.py), [`test_exp_bitpack_01_cpu.py`](exp_bitpack_01/test_exp_bitpack_01_cpu.py)
- **Stage A Dataset Aligner, Stage B GPU Runner & Verda MCP Auto-Teardown:** [`stage_a_prepare_bitpack01.py`](exp_bitpack_01/stage_a_prepare_bitpack01.py), [`run_exp_bitpack_01_gpu.py`](exp_bitpack_01/run_exp_bitpack_01_gpu.py), [`orchestrate_verda_stage_b_bitpack01.py`](exp_bitpack_01/orchestrate_verda_stage_b_bitpack01.py), [`run_stage_b_bitpack01_with_trap.sh`](exp_bitpack_01/run_stage_b_bitpack01_with_trap.sh)
- **Immutable Pre-Registered Deliverables & Side-by-Side Traces:** [`manifest.json`](exp_bitpack_01/manifest.json), [`stage_a_audit.md`](exp_bitpack_01/stage_a_audit.md), [`compiled_prompts.json`](exp_bitpack_01/compiled_prompts.json), [`per_task_metrics.csv`](exp_bitpack_01/per_task_metrics.csv), [`decoded_bitpack_traces.json`](exp_bitpack_01/decoded_bitpack_traces.json), [`results.json`](exp_bitpack_01/results.json), [`report.md`](exp_bitpack_01/report.md), [`stage_b_billing.json`](exp_bitpack_01/stage_b_billing.json)
