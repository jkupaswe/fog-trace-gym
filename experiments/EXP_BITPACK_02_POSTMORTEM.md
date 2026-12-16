# Exp BITPACK-02 Engineering Post-Mortem: Orthogonal 5-Slot CAD Flange Specs vs. Rate-Matched Dense Prose (`Orchid-HEval` x `HumanEval+`)

**Date:** 2026-12-16  
**Seed:** `20261216` (1-to-1 lock on `Exp BITPACK-01` `N = 160` split, `N_sub = 40` anchor subset, `19` cliff tasks, and 1,000-bootstrap 95% CIs)  
**Cross-Model Air-Gap:** `google/gemma-2-9b-it` (`bfloat16`, blinded Phase 1 Prompt Compiler) -> `Qwen/Qwen2.5-Coder-7B-Instruct` (`bfloat16`, Phase 2 Coder & Information Scorer)  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_SAE_01_04_POSTMORTEM.md`](EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_01_POSTMORTEM.md`](EXP_CL_01_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](EXP_CL_02_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](EXP_BITPACK_01_POSTMORTEM.md)

---

## 1. Pre-Registered Verdict, Cross-Model Anti-Leakage Hygiene & Compute Ledger

- **Pre-Registered Verdict (Immutable):** **`NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS`** (neither `Arm D_CADSlot` nor rate-matched `Arm C2_Prose50` cleared `Gate 1` overall rate-recovery + verbose-prose parity, decisively falsifying LLM-compiled CAD autoformalization).
  - **5-Slot Autoformalization Collapse (`Arm D_CADSlot`):** Orthogonal 5-slot CAD flange specs (`OP`, `FORMAT_DOM`, `TIE_ORDER`, `EDGE`, `BOUND`; mean `54.9` tok = **`30.6%` of `Arm B`**) scored **`48.75%` (`78/160`)** greedy `HumanEval+` (`52.73%` `m=8`), trailing same-GPU **`Arm B_WordyClear`** (`74.38%`, `119/160`) by **`-25.62%`** (`[-33.75%, -17.50%]`), trailing 1-sentence **`Arm C_DenseSpec`** (`68.12%`, `109/160`) by **`-19.38%`** (`[-26.89%, -11.25%]`), and trailing token-rate-matched 2–3 sentence prose **`Arm C2_Prose50`** (`66.25%`, `106/160`, `52.8` tok = **`3.69%` relative token difference**) by **`-17.50%`** (`[-26.25%, -8.75%]`; `m=8`: **`-13.75%`** `[-21.09%, -6.79%]`, `13` `D`-wins vs. `41` `C2`-wins).
  - **Rate-Matched Prose Partial Cliff Recovery vs. Persistent Rewrite Tax (`Arm C2_Prose50`):** Relaxing `BITPACK-01`'s 1-sentence (`34.2`-tok) bottleneck to `2–3` technical prose sentences (`52.8` tok) **recovered `+8.75%` on `Syntactic + Lexical` (`60.00% -> 68.75%`, `48/80 -> 55/80`)**, recovered **`10 / 19` (`52.6%`)** of `BITPACK-01`'s `B-Pass / C-Fail` cliff tasks (`vs. 6/19 = 31.6%` on `Arm D`), and collapsed posterior functional entropy $H_{\text{func}}$ below `Arm A_WordyAmb` (**`-0.1212` bits**, 95% CI `[-0.2183, -0.0139] < 0`), yet still trailed direct human `Arm 0_OrigClear` (`79.38%`, `127/160`) by **`-13.13%`** (`[-19.38%, -6.88%]`) and same-GPU `Arm B` by **`-8.12%`**.
- **Stage A Zero-Spend (`$0.00`) Anti-Leakage & Cross-Run Reproducibility Verification:**
  - Locked 1-to-1 against `Exp BITPACK-01`'s `N = 160` `Orchid-HEval` x `evalplus/humanevalplus` (`80x`) tasks (`6/6` `exp_bitpack_01` SHA-256 locks verified identical pre- and post-run).
  - Python `ast` + `inspect.signature` audit across **`16,917` AST nodes and `32` callables** in [`bitpack02_prompt_compiler.py`](exp_bitpack_02/bitpack02_prompt_compiler.py), [`bitpack02_scoring.py`](exp_bitpack_02/bitpack02_scoring.py), and [`run_exp_bitpack_02_gpu.py`](exp_bitpack_02/run_exp_bitpack_02_gpu.py) confirmed **`0`** references to `canonical_solution`, `plus_input`, `base_input`, or ground-truth `test`, and **`0 / 160`** `>>>` / `assert` leaks; `Arm B_WordyClear` reproduced `BITPACK-01` within `+2` tasks (`74.38%` [`119/160`] on `1A100.22V` vs. `73.12%` [`117/160`] on `1RTXPRO6000.30V`, **`148 / 160 = 92.5%` exact task-level agreement**).
- **Verda Compute & Zero-Orphan Billing Ledger:**
  - Phase-2 completion on `1A100.22V` (`80GB` Spot, `FIN-01`, `$1.3064/hr` incl. `100 GB` OS vol): **`23.31 min`** (`1,398.41s` VM wall; `1,250.25s` GPU runner) = **`$0.5075` prorated GPU compute** (**`$0.4767` settled delta**: `$12.98556 -> $12.50889 USD`, `$12.36986` transient teardown hold), plus `$1.4718` net settled prior delta (`$14.45741 -> $12.98556`) across Verda spot-preemption (`1RTXPRO6000.30V` at `270s`) and `1H100.80S.30V` Phase-1 prompt compilation (`compiled_prompts_v2.json` checkpointed before wall-cap teardown), totaling **`$1.9485` net settled** (`0` active VMs, `0` volumes, `$0.0000/hr` burn).

---

## 2. 6-Arm Overall (`N = 160`), `Syntactic + Lexical` (`N = 80`), 4-Stratum & Same-GPU Latency Scorecards

### 2.1 Overall 6-Arm Information Density, Functional Entropy, `HumanEval+` & Same-GPU `1A100.22V` Latency (`N = 160`)

| Arm (`N = 160`) | `L_tok` (Med) | `I_bits` | **`h_tok`** (`b/tok`) | **`H_func`** (`bits`) [95% CI] | **`HumanEval+` Greedy `Pass@1`** [95% CI] | `HE+` `m=8` | `HE-base` (`Drop`) | `1A100` `TTFT_ms` (Med)* | `1A100` `Total_Turn_ms` (Med)* | `Gen` (`AST` / `Hedge`) | `Util / 100Tok` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** *(Human)* | `46.9` (`37.0`) | `109.2` | `2.55` | **`0.5568`** [`0.445, 0.667`] | **`79.38%`** (`127/160`) [`73.1%, 85.0%`] | **`76.41%`** | **`85.62%`** (`6.25%`) | `26.40` (`26.09`) | `2,463.3` (`2,270.1`) | `97.2` (`65.6` / **`31.7`**) | `1.69` |
| **`Arm_A_WordyAmb`** *(BP-01)* | `166.3` (`166.0`) | `481.3` | `2.91` | `0.7668` [`0.647, 0.892`] | `63.12%` (`101/160`) [`55.6%, 70.6%`] | `62.73%` | `69.38%` (`6.25%`) | `18.48`† | `1,638.0`† | `121.0` (`63.8` / `57.3`) | `0.38` |
| **`Arm_B_WordyClear`** *(Same-GPU)* | `179.3` (`177.0`) | `387.2` | `2.18` | `0.6505` [`0.532, 0.781`] | **`74.38%`** (`119/160`) [`67.5%, 80.6%`] | `70.78%` | `80.62%` (`6.25%`) | `27.76` (`27.10`) | `3,190.5` (`2,649.9`) | `137.4` (`67.5` / `70.0`) | `0.41` |
| **`Arm_C_DenseSpec`** *(1-Sent)* | **`34.2`** (`33.0`) | **`56.8`** | `1.69` | `0.6434` [`0.521, 0.767`] | `68.12%` (`109/160`) [`60.6%, 75.0%`] | `68.67%` | `75.00%` (`6.88%`) | `26.26` (`26.10`) | `2,471.9` (`2,031.6`) | `103.4` (`64.2` / `39.1`) | **`1.99`** |
| **`Arm_C2_Prose50`** *(2–3 Sent)* | `52.8` (`50.5`) | `79.1` | **`1.51`** | `0.6457` [`0.530, 0.774`] | `66.25%` (`106/160`) [`58.8%, 73.8%`] | `66.48%` | `71.25%` (`5.00%`) | **`26.24`** (`25.88`) | `2,916.8` (`2,558.8`) | `123.7` (`65.8` / `57.9`) | `1.25` |
| **`Arm_D_CADSlot`** *(5-Slot CAD)* | `54.9` (`54.0`) | `267.4` | **`5.06`** | `0.6683` [`0.541, 0.804`] | `48.75%` (`78/160`) [`41.2%, 56.9%`] | `52.73%` | `52.50%` (`3.75%`) | `26.36` (`26.05`) | **`2,173.9`** (`1,726.4`) | **`94.1`** (`62.4` / **`31.7`**) | `0.89` |

*\*Unpadded `batch_size = 1` CUDA-event latency measured across `43 x 5 = 215` cyclically interleaved clear-arm turns (`N_sub = 40` stratified anchor + `HumanEval/12, 63, 74`) on the same `1A100.22V` GPU (`Arm_0`, `Arm_B`, `Arm_C`, `Arm_C2`, `Arm_D`); †`Arm_A` latency shows its locked `BITPACK-01` `RTX PRO 6000` reference.*

### 2.2 `Syntactic + Lexical` Multi-Clause Cohort (`N = 80`), 4-Stratum Breakdown (`4 x 40`) & `19`-Task Cliff Recovery

| Arm | `Syn+Lex` (`80`) `L_tok` / `H_func` | **`Syn+Lex` (`80`) Greedy `HE+`** (`m=8`) | `Lexical` (`40`) | `Syntactic` (`40`) | `Semantic` (`40`) | `Vagueness` (`40`) | **`19` `B-Pass/C-Fail` Cliff Recovered** | `N_sub = 40` `1A100` `Total_Turn_ms` (`HE+`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm_0_OrigClear`** | `47.8` / `0.619b` | **`77.50%`** (`62/80`, `75.62%`) | **`82.50%`** (`33`) | `72.50%` (`29`) | **`87.50%`** (`35`) | **`75.00%`** (`30`) | `13 / 19` (`68.4%`) | `2,498.6 ms` (`77.50%`) |
| **`Arm_B_WordyClear`** | `176.9` / `0.692b` | `75.00%` (`60/80`, `71.09%`) | `72.50%` (`29`) | **`77.50%`** (`31`) | `75.00%` (`30`) | `72.50%` (`29`) | `19 / 19` *(ref)* | `3,241.8 ms` (**`80.00%`**) |
| **`Arm_C_DenseSpec`** | `34.3` / `0.684b` | `60.00%` (`48/80`, `65.31%`) | `65.00%` (`26`) | `55.00%` (`22`) | `77.50%` (`31`) | **`75.00%`** (`30`) | `0 / 19` *(ref)* | `2,497.2 ms` (`67.50%`) |
| **`Arm_C2_Prose50`** | `52.1` / **`0.600b`** | **`68.75%`** (`55/80`, `67.66%`) | `70.00%` (`28`) | `67.50%` (`27`) | `72.50%` (`29`) | `55.00%` (`22`) | **`10 / 19` (`52.6%`)** | `2,973.8 ms` (`62.50%`) |
| **`Arm_D_CADSlot`** | `55.1` / `0.654b` | `51.25%` (`41/80`, `52.81%`) | `62.50%` (`25`) | `40.00%` (`16`) | `47.50%` (`19`) | `45.00%` (`18`) | `6 / 19` (`31.6%`) | **`2,177.7 ms`** (`45.00%`) |

---

## 3. Two Mechanistic Laws & Multi-Agent Swarm Protocol Implications

1. **Premature Buggy Autoformalization (`Arm D_CADSlot = 48.75%`, `h_tok = 5.06 bits/tok`):** Prompting an open-loop LLM compiler (`Gemma-2-9B-it`) to populate `OP: <exact mathematical/algorithmic mapping>` induces **unverified pseudo-code synthesis inside the specification** (`3.35x` higher per-token coder surprise than rate-matched `Arm C2_Prose50`'s `1.51 bits/tok`; `267.4` vs. `79.1` total self-information bits). While explicit `TIE_ORDER:` and `BOUND:` slots rescued `HumanEval/12` (`longest`, restoring arrival-index `max(strings, key=len)` at `1,039.6 ms`, `m=8 = 1.000`) and `HumanEval/63` (`fibfib`, preserving `BOUND: efficiently` -> $O(n)$ iterative DP, `m=8 = 0.875`), `OP:` repeatedly hardcoded broken one-line formulas (`0` retries needed):
   - `HumanEval/74` (`total_match`): `OP: return lst1 if sum(len(s) for s in lst1) < sum(len(s) for s in lst2) else lst2` hardcoded strict `<` directly contradicting `TIE_ORDER: arrival-index stability`, forcing `Qwen2.5-Coder-7B` to fail equality ties (`HE+ = 0`, `m=8 = 0.000`), whereas `42`-tok `Arm C2_Prose50` preserved `"If the total character counts are equal, the function returns the first list"` (`HE+ = 1`, `m=8 = 1.000`).
   - `HumanEval/6` (`parse_nested_parens`): `OP:` autoformalized *"deepest level of nesting"* as *"count open parentheses minus closed parentheses"* (identically `0` on every balanced group; `Arm C2` passed).
   - `HumanEval/17` (`parse_music`): `OP:` wrote character indexing `{ 'o': 4, 'o|': 2, '.|': 1 }[music_string[i]]`, crashing on 2-character tokens `'o|'` and `'.|'` (`Arm C2` passed).
2. **Open-Loop Data-Processing Inequality (`79.38% -> 74.38% -> 68.12% -> 66.25% -> 48.75%`):** Every open-loop LLM rewrite of `orchid_clear_req` degraded accuracy below direct human `Arm 0_OrigClear` (`79.38%`). Although `Arm C2_Prose50` (`2–3` sentences, `52.1` tok) cured `BITPACK-01`'s 1-sentence multi-clause bottleneck on `Syntactic + Lexical` (`+8.75%` over `Arm C`), enforcing a `[28, 78]`-token rewrite on terse `5–20` token `Vagueness`/`Semantic` specs caused the compiler to hallucinate unstated constraints (`25` `Arm 0-Pass / C2-Fail` tasks: `HumanEval/0` `<` mutated to `<=`; `HumanEval/14` `all_prefixes` padded with `"from the empty string"`; `HumanEval/34` `unique` padded with contradictory `"sorted list... maintains the order of appearance"`). Without an external $R = 0$ verifier, $I(Y; \text{Compile}(X)) \le I(Y; X)$.
3. **Pure Structural Register Suppression (`-742.9 ms` / `-25.5%` at Identical Input Token Count):** Comparing `Arm D_CADSlot` (`54.9` tok, `TTFT = 26.36 ms`) against rate-matched `Arm C2_Prose50` (`52.8` tok, `TTFT = 26.24 ms`, `+0.12 ms`) cleanly separates **prompt structure** from **prompt length**: non-conversational slot framing cut assistant prose hedging from `57.9` to **`31.7` non-AST tokens** (`70.0` on `Arm B`), slashing `Total_Turn_ms` by **`-742.9 ms` (`[-1,123.9, -392.7]`) vs. `Arm C2`** and **`-1,016.5 ms` (`-31.9%`, `[-1,429.8, -618.8]`) vs. `Arm B`**.
4. **Protocol Rule for `Exp SWARM-01`:** Never allow an open-loop coordinator LLM to paraphrase or autoformalize task semantics (`OP:`). Forward **verbatim human specifications unaltered**, define inter-agent boundaries strictly via **$R = 0$ AST/type-checked Python signatures**, enforce **non-conversational output envelopes** (`Code-Only` / packet headers) to capture the `-25%` to `-32%` decode speedup, and gate wakeups via $\nu_t \neq 0$ execution/oracle innovation.

---

## 4. Artifact Index (`experiments/exp_bitpack_02/`)

- **Blinded CAD/Prose50 Compiler, Post-Hoc Sandbox Worker & 3-Branch Scorer:** [`bitpack02_prompt_compiler.py`](exp_bitpack_02/bitpack02_prompt_compiler.py), [`bitpack02_gt_worker.py`](exp_bitpack_02/bitpack02_gt_worker.py), [`bitpack02_scoring.py`](exp_bitpack_02/bitpack02_scoring.py), [`test_exp_bitpack_02_cpu.py`](exp_bitpack_02/test_exp_bitpack_02_cpu.py)
- **Stage A `BITPACK-01` SHA-256 Locker, Stage B GPU Runner & Verda MCP Auto-Teardown:** [`stage_a_prepare_bitpack02.py`](exp_bitpack_02/stage_a_prepare_bitpack02.py), [`run_exp_bitpack_02_gpu.py`](exp_bitpack_02/run_exp_bitpack_02_gpu.py), [`orchestrate_verda_stage_b_bitpack02.py`](exp_bitpack_02/orchestrate_verda_stage_b_bitpack02.py), [`run_stage_b_bitpack02_with_trap.sh`](exp_bitpack_02/run_stage_b_bitpack02_with_trap.sh)
- **Immutable Pre-Registered Deliverables & Cliff Traces:** [`manifest.json`](exp_bitpack_02/manifest.json), [`stage_a_audit.md`](exp_bitpack_02/stage_a_audit.md), [`compiled_prompts_v2.json`](exp_bitpack_02/compiled_prompts_v2.json), [`per_task_metrics_v2.csv`](exp_bitpack_02/per_task_metrics_v2.csv), [`decoded_cadslot_traces.json`](exp_bitpack_02/decoded_cadslot_traces.json), [`results.json`](exp_bitpack_02/results.json), [`report.md`](exp_bitpack_02/report.md), [`stage_b_billing.json`](exp_bitpack_02/stage_b_billing.json)
