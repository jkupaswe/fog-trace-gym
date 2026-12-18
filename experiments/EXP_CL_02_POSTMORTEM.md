# Exp CL-02 Engineering Post-Mortem: Closed-Loop Kalman-Gain Gated & Metropolis-Accepted Code Repair vs. Matched-Budget `MBR-Exec` Sampling (`MBPP+`)

**Date:** 2026-12-10  
**Seed:** `20261210` (pre-locked across verified task splits, rollouts, and 1,000-bootstrap 95% CIs)  
**Backbone & Benchmark:** `google/gemma-2-9b-it` (`bfloat16`, `attn_implementation="eager"`) on `evalplus/mbppplus` (`Cal_50` + `Eval_200`)  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_SAE_01_04_POSTMORTEM.md`](EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_01_POSTMORTEM.md`](EXP_CL_01_POSTMORTEM.md) | [`EXP_STREAM_01_POSTMORTEM.md`](EXP_STREAM_01_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](EXP_BITPACK_01_POSTMORTEM.md) | [`EXP_BITPACK_02_POSTMORTEM.md`](EXP_BITPACK_02_POSTMORTEM.md) | [`EXP_SWARM_01_POSTMORTEM.md`](EXP_SWARM_01_POSTMORTEM.md) | [`EXP_PRIM_01_POSTMORTEM.md`](EXP_PRIM_01_POSTMORTEM.md) | [`EXP_SKYDIVE_01_POSTMORTEM.md`](EXP_SKYDIVE_01_POSTMORTEM.md)

---

## 1. Pre-Registered Verdict, Anti-Leakage Hygiene & Compute Ledger

- **Pre-Registered Verdict (Immutable):** **`NO_GO_BITTER_LESSON_CODE_SAMPLING_WINS`** (`Kill Gate 1` and `Kill Gate 2` failed).
  - On `Eval_200` (`MBPP+` `35x` adversarial hidden test suite), calibrated Kalman-gated & Metropolis-accepted code control (**`Arm 3 = 64.00%` `MBPP+`** [`57.5%, 71.0%`], **`81.00%` `MBPP-base`**, `60,191` gen tokens including `13,078` blinded `y_spec` tokens) achieved the highest pass rate of all 7 arms—beating `Arm 0` (`58.50%`) by **`+5.50%`** [`+3.0%, +9.0%`], token-matched `Arm 1_MBR_Exec@K*=6` (`61.00%`, `80,623` gen tokens) by **`+3.00%`** [`0.0%, +6.5%`], and `Arm 1_PublicFirst@K*=6` (`61.50%`) by **`+2.50%`** [`-1.0%, +6.0%`]—but fell short of the pre-registered **`>= +4.00%`** (`+8/200` tasks) `Kill Gate 1` bar against `max(Arm 1_PublicFirst@6, Arm 1_MBR_Exec@6)`.
  - Against internal closed-loop baselines (`Kill Gate 2`), `Arm 3` beat `y_public`-only modal repair (**`Arm 2a_ens = 63.00%`**) by **`+1.00%`** [`0.0%, +2.5%`] (bar `>= +2.50%`) and naive infinite-gain all-sensor retry (**`Arm 2b = 62.50%`**) by **`+1.50%`** [`-1.0%, +4.5%`] while saving `10,482` generated tokens (bar `>= +3.00%`; both arms recorded `0.0%` thrashing).
- **Stage A Zero-Leakage & Canonical Sandbox Verification (`$0.00` CPU Gates):**
  - Python `ast` + `inspect.signature` audit across `6,149` AST nodes in `cl02_sensors.py` (`3,429`), `cl02_controller.py` (`2,111`), and `cl02_sandbox.py` (`609`) verified **`0`** references to `canonical_solution`, `plus_input`, `base_input`, or `cl02_ground_truth_eval.py`.
  - From `378` `evalplus/mbppplus` rows (SHA-256 `dc20030b...b12399b`), `358` unique-`entry_point` tasks passed `y_public`, `MBPP-base`, and `MBPP+` within `1.5s` (`n_prompt <= 247 <= 320` tokens). `250` sampled tasks (`Cal_50` + `Eval_200`) passed **`250 / 250` (`100.0%`)** canonical `MBPP+` checks inside the `RLIMIT_AS = 768 MB` fork-server sandbox (`13.62s`) with **`0` `task_id` overlaps** and **`0` `entry_point` function-name overlaps**.
- **Verda Compute & Post-Teardown Status (`< $1.00` Hard Cap, `0` Orphans):**
  - Single-boot `1A100.22V` (`80GB` Spot, `FIN-01`, `$1.3064/hr`, Peak VRAM `24.06 GiB`, `2,400s = $0.8709` remote `poweroff` failsafe): **`32.09 min`** (`1,925.15s` VM wall; `1,815.9s` GPU runner) = **`$0.6986` prorated compute** (`$0.6998` settled metered delta: `$17.42938 -> $16.72957 USD`; `$0.8709` transient spot pre-hold at teardown). Post-teardown verified **`0` active VMs, `0` block volumes, `$0.0000/hr` burn**.

---

## 2. `Cal_50` Calibration & Full 7-Arm `Eval_200` Scorecard

### 2.1 `Cal_50` Empirical Sensor Calibration (Fit Strictly on `Cal_50`, Frozen Before `Eval_200`)
Across `108` `y_public`-passing `t = 0` `Gemma-2-9B-it` candidates on `Cal_50` (`50 x 3 = 150` rollouts), empirical False-Alarm-to-True-Catch ratios reproduced the theoretical noise ordering without constraints, **and** revealed that both synthetic non-oracle sensors operated at $\text{FA} > \text{TC}$ ($R > 1.0$):
$$R_{\text{public}} = 0.0000 \;<\; R_{\text{fuzz}} = 1.074074 \; (\text{FA}=14, \text{TC}=13) \;<\; R_{\text{spec}} = 2.021277 \; (\text{FA}=47, \text{TC}=23), \quad \tau^* = 0.50$$
Across $\tau \in \{0.15, 0.25, 0.35, 0.50\}$ on `Cal_50`, all four gain thresholds scored `54.00%` `MBPP+`, and tie-breaking by lowest token cost (`16,822` vs. `18,435` at $\tau = 0.15$) locked $\tau^* = 0.50$.

### 2.2 Primary `Eval_200` Comparison (`MBPP+` `35x` Adversarial Hidden Suite & `MBPP-base`)

| Arm | `MBPP+` Pass [95% CI] | `MBPP-base` Pass [95% CI] | `Base->Plus` Drop | Gen Tokens (`y_spec` incl.) | `FAIL_0->PASS` | `PASS_0->FAIL` | Within-Loop `t0->final` Thrash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0` (1-Pass Python, `T=0.2`)** | **`58.50%`** [`52.5%, 65.5%`] | `75.00%` [`69.0%, 81.0%`] | `35/200` (`17.5%`) | `13,625` | `0/83` (`0.0%`) | `0/117` (`0.0%`) | — |
| **`Arm 1_PublicFirst@K*=6` (Exec Retry)** | **`61.50%`** [`55.5%, 68.5%`] | `79.50%` [`74.0%, 85.0%`] | `38/200` (`19.0%`) | `80,623` | `7/83` (`8.4%`) | `1/117` (`0.9%`) | — |
| **`Arm 1_MBR_Exec@K*=6` (Cluster Vote)** | **`61.00%`** [`55.0%, 68.0%`] | `79.50%` [`74.0%, 85.0%`] | `39/200` (`19.5%`) | `80,623` | `6/83` (`7.2%`) | `1/117` (`0.9%`) | — |
| **`Arm 2a_1pass` (1-Init `y_public` Only)** | **`61.00%`** [`55.0%, 68.0%`] | `77.00%` [`71.5%, 83.0%`] | `35/200` (`17.5%`) | `20,852` | `5/83` (`6.0%`) | **`0/117` (`0.0%`)** | **`0/117` (`0.0%`)** |
| **`Arm 2a_ens` (`m=3` Modal `y_public` Only)** | **`63.00%`** [`56.5%, 69.5%`] | `79.50%` [`74.0%, 85.0%`] | `36/200` (`18.0%`) | `46,860` | `9/83` (`10.8%`) | **`0/117` (`0.0%`)** | **`0/120` (`0.0%`)** |
| **`Arm 2b` (`m=3` Naive `K=1` + `y_spec`)** | **`62.50%`** [`56.5%, 69.5%`] | `77.50%` [`72.0%, 83.5%`] | `33/200` (`16.5%`) | `70,673` (`13,078`) | `8/83` (`9.6%`) | **`0/117` (`0.0%`)** | **`0/120` (`0.0%`)** |
| **`Arm 3` (Kalman + Metropolis + `y_spec`)** | **`64.00%`** [`57.5%, 71.0%`] | **`81.00%`** [`76.0%, 86.5%`] | `36/200` (`18.0%`) | `60,191` (`13,078`) | **`11/83` (`13.3%`)** | **`0/117` (`0.0%`)** | **`0/120` (`0.0%`)** |

### 2.3 Open-Loop Sampling Scaling Curve (`Arm 1`, `K = 1..6` on `Eval_200`)

| `K` | `1` (`13,485` tok) | `2` (`26,823` tok) | `3` (`40,195` tok) | `4` (`53,580` tok) | `5` (`67,101` tok) | **`6` (`K*`, `80,623` tok)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PublicFirst@K` `MBPP+`** | `59.00%` | `60.50%` | `60.50%` | `60.50%` (`77.0%` base) | `61.00%` | **`61.50%`** (`79.5%` base) |
| **`MBR-Exec@K` `MBPP+` (`MBPP-base`)** | `59.00%` (`73.5%`) | `60.00%` (`76.5%`) | `60.00%` (`76.5%`) | `60.00%` (`77.0%`) | `60.50%` (`78.0%`) | **`61.00%`** (`79.5%`) |

*(Even extending `Arm 1` past budget to `K = 7` [`94,207` tok, `62.00%` `MBR-Exec`] and `K = 8` [`107,810` tok, `61.50%`] remained `2.0%–2.5%` below `Arm 3`'s `64.00%`.)*

---

## 3. Mechanistic Synthesis

### 3.1 Both `Exp CL-01` Structural Failure Modes Were Eliminated (`27.2% -> 0.0%` & `13.5% -> 0.0%`)
1. **Zero Schema Tax via Native Python AST Synthesis:** Operating directly on Python functions instead of translating prose into an auxiliary 8-op JSON DSL reduced `PASS_0 -> FAIL` translation loss from `Exp CL-01`'s `31 / 114` (`27.2%`) to **`0 / 117` (`0.0%`)** across every closed-loop arm.
2. **Zero Within-Loop Thrashing via Precision-Weighted Metropolis Energy + Non-Stationary Reset:** Enforcing $E(C) = 10^4 \mathbb{I}[\text{public\_fail}] + \frac{\text{fuzz\_frac}}{R_{\text{fuzz}}} + \frac{\text{spec\_frac}}{R_{\text{spec}}}$ and strict improvement $E(C_{t+1}) < E(C_t) - 10^{-6}$ (`67` Metropolis rejections across `39` tasks) reduced within-loop `t0 -> final` regressions from `Exp CL-01`'s `14 / 104` (`13.5%`) to **`0 / 120` (`0.0%`)**.
   - **Verbatim Turn-2 Reset Rescue (`Mbpp/439` `multiple_to_single`):** All `T = 0.2` / `MBR-Exec` / `Arm 2a_ens` / `Arm 2b` rollouts got trapped in single-digit place-value math (`result = result * 10 + num`, failing `[11, 33, 50] == 113350`). `Arm 3` rejected Turn-1's stagnant `T = 0.2` proposal ($E_1 = 10000.165 \not< E_0$), triggered non-stationary covariance inflation ($P_1 \leftarrow 0.85 \implies T = 0.6$ reset), and accepted Turn-2's `int("".join(str(num) for num in nums))` ($E_2 = 0.596 \ll 10^4$), rescuing **`Mbpp/439`** and **`Mbpp/760` (`unique_Element`)** (`+2` tasks over `Arm 2a_ens`, `0` losses).

### 3.2 Why `Kill Gate 1` Held: The Self-Referential Sensor Ceiling ($R > 1$)
- **Same-Prior Hallucination in Blinded `y_spec`:** Once exact `y_public` ($R = 0$) passes (`81.00%` `MBPP-base`), the remaining `36 / 200` (`18.0%`) `Base -> Plus` failures are silent specification edge cases. Prompted with `(prompt, entry_point)` alone, `Gemma-2-9B-it` hand-simulates expected outputs using the **same fallible `9B` weights**—hallucinating false assertions twice as often as catching real bugs (`47 FA : 23 TC`, e.g., `Mbpp/11` `remove_Occ`: `assert remove_Occ("programming", "g") == "programing"` instead of `"programmin"`).
- **Optimal Kalman Damping Protects State, Rendering $R > 1$ Sensors Inactive:** Because $P_t \le 1.0$, single-sensor gains are upper-bounded by $K_{\max}(\text{spec}) = \frac{1}{1 + 2.0213} = 0.3310 < \tau^* (0.50)$ and $K_{\max}(\text{fuzz}) = \frac{1}{1 + 1.0741} = 0.4821 < 0.50$. On `Eval_200`, `Arm 3` damped **`77 / 77` (`100.0%`)** noisy-only `t = 0` alarms (`0 / 158` `y_public`-passing tasks revised) and excluded `spec` from `clearing_diagnostics` across all `42` `y_public`-failing tasks.
  - **Exact Task Separations vs. `Arm 2b`:** Naive `Arm 2b` ($K_t = 1$) repaired `3` `y_public`-passing edge cases (`Mbpp/284`, `Mbpp/391`, `Mbpp/433`), **but** noisy `y_spec` clutter simultaneously disrupted `4` `y_public` repairs that both `Arm 2a_ens` and `Arm 3` solved (`Mbpp/128` `long_words`, `Mbpp/240` `replace_list`, `Mbpp/475` `sort_counter`, `Mbpp/763` `find_min_diff`), dropping `Arm 2b` to `62.50%` `MBPP+` (`77.50%` `MBPP-base`, `-2.0%` below `Arm 2a_ens` and `-3.5%` below `Arm 3`).
- **Exploratory Deadweight-Sensor Token Audit (`EXPLORATORY_POST_HOC_NOTE`, Verdict Immutable):** Because `y_spec` was damped `100%` of the time ($K_{\max} = 0.331 < 0.50$) and `0` Turn-1 states changed `MBPP+` status among the `39` Turn-2 tasks (`3 / 42` Turn-1 `y_public` rescues—`Mbpp/106`, `Mbpp/128`, `Mbpp/763`—halted immediately after Turn 1), `y_spec`'s `13,078` generated tokens were pure deadweight overhead. Omitting `y_spec` generation leaves `Arm 3`'s active control policy at **`64.00%` `MBPP+` / `81.00%` `MBPP-base` for `47,113` generated tokens** (`60,191 - 13,078`). At the `>= 47,113`-token budget match **`K_eq = 4`** (`53,580` gen tokens), `Arm 1` scores **`60.50%` `MBPP+`** (`PublicFirst@4`) and **`60.00%` `MBPP+`** (`MBR-Exec@4`, `77.00%` `MBPP-base`)—an exploratory **`+3.50%` / `+4.00%` `MBPP+` (`+4.00%` `MBPP-base`)** edge at `6,467` fewer tokens, underscoring that closed-loop repair beats open-loop sampling on exact $R = 0$ errors while requiring external $R \ll 1$ oracles (typecheckers, property invariants, multi-test harnesses) to close the silent `Base -> Plus` gap.

---

## 4. Artifact Index (`experiments/exp_cl_02/`)

- **Isolated `768 MB` Fork-Server Sandbox & Air-Gapped Evaluator:** [`cl02_sandbox.py`](exp_cl_02/cl02_sandbox.py), [`cl02_ground_truth_eval.py`](exp_cl_02/cl02_ground_truth_eval.py)
- **Zero-Leakage Code Sensors, Kalman/Metropolis Controller & CPU Gate Tests:** [`cl02_sensors.py`](exp_cl_02/cl02_sensors.py), [`cl02_controller.py`](exp_cl_02/cl02_controller.py), [`cl02_scoring.py`](exp_cl_02/cl02_scoring.py), [`test_exp_cl_02_cpu.py`](exp_cl_02/test_exp_cl_02_cpu.py)
- **Dataset Builder, Stage B GPU Runner & Verda MCP Orchestrator:** [`stage_a_prepare_cl02.py`](exp_cl_02/stage_a_prepare_cl02.py), [`run_exp_cl_02_gpu.py`](exp_cl_02/run_exp_cl_02_gpu.py), [`orchestrate_verda_stage_b_cl02.py`](exp_cl_02/orchestrate_verda_stage_b_cl02.py), [`run_stage_b_cl02_with_trap.sh`](exp_cl_02/run_stage_b_cl02_with_trap.sh)
- **Immutable Pre-Registered Deliverables & Traces:** [`manifest.json`](exp_cl_02/manifest.json), [`stage_a_audit.md`](exp_cl_02/stage_a_audit.md), [`calibration_fit.json`](exp_cl_02/calibration_fit.json), [`per_task_metrics.csv`](exp_cl_02/per_task_metrics.csv), [`decoded_code_traces.json`](exp_cl_02/decoded_code_traces.json), [`results.json`](exp_cl_02/results.json), [`report.md`](exp_cl_02/report.md), [`stage_b_billing.json`](exp_cl_02/stage_b_billing.json)
