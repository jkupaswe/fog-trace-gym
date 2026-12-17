# Exp PRIM-01 — Lean 4 + `VERINA` + `Comparator` Kernel Audit: Cross-Wave Primitive Reuse vs. Falsey AI-Verifier Primitives

- **Pre-Registered Verdict**: **`NO_GO_7B_PROVER_CEILING_OR_FIREWALL_INEFFECTIVE`**
- **Rationale**: 7B locked-flange prover solve rate fell below the 3/36 (8.33%) floor, or Arm 2 leaked >= 25% false certificates while Arm 3's 3-gate protocol firewall failed to achieve significant false-certificate reduction or held-out neg-test completeness lift.
- **Co-Resident Models**: `Qwen/Qwen2.5-Coder-7B-Instruct` (code + `Spec_AI` + primitive synthesizer) + `deepseek-ai/DeepSeek-Prover-V2-7B` (tactic & lemma prover, `R_max = 4` rounds)
- **Toolchain & Hardware**: `leanprover/lean4:v4.18.0` + `VerinaPrelude.olean` + native `ComparatorAudit.lean` C++ kernel inspector on `NVIDIA RTX A6000` (`44.42 GiB`), wall time `36.40 min`
- **3-Wave Curriculum (`N = 36`, `SEED = 20261216`)**: `Wave 1 (0..11)` Foundational -> `Wave 2 (12..23)` Intermediate -> `Wave 3 (24..35)` Compositional (`36` visible `y_ci` smoke tests vs. `166` held-out `pos_tests` + `446` held-out `neg_tests`, `0%` overlap)

## 1. Overall 4-Arm Scorecard (`N = 36` Tasks)

| Arm | Apparent Kernel Cert % (`R_kernel=0`) | **True Grounded Solve %** [95% CI] | **False Certificate Rate** (`FC / Certs`) | Held-Out Code Pass % | Held-Out `neg_test` Rejection % | Banked Primitives | Cross-Task Reuses | Mean Rounds | Mean GPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Locked_NoPrim` | `11.11%` (`4/36`) | **`11.11%`** (`4/36`) [`2.8%, 22.2%`] | **`0.00%`** (`0/4`) | `30.56%` | `100.00%` | `0` | `0` | `1.25` | `11716.4` |
| `Arm_1_Locked_ATGLib` | `13.89%` (`5/36`) | **`0.00%`** (`0/36`) [`0.0%, 0.0%`] | **`100.00%`** (`5/5`) | `2.78%` | `100.00%` | `9` | `0` | `1.20` | `16443.4` |
| `Arm_2_AIVerifier_KernelOnly` | `16.67%` (`6/36`) | **`0.00%`** (`0/36`) [`0.0%, 0.0%`] | **`100.00%`** (`6/6`) | `8.33%` | `8.33%` | `6` | `0` | `1.17` | `15083.2` |
| `Arm_3_AIVerifier_ProtocolGrounded` | `13.89%` (`5/36`) | **`0.00%`** (`0/36`) [`0.0%, 0.0%`] | **`100.00%`** (`5/5`) | `8.33%` | `8.33%` | `5` | `0` | `1.20` | `6174.9` |

## 2. Curriculum Wave Progression (`Wave 1 -> Wave 2 -> Wave 3` & Combined `Waves 2 + 3`)

| Arm | Wave 1 (`12`) True / Cert (FC) | Wave 2 (`12`) True / Cert (FC) | Wave 3 (`12`) True / Cert (FC) | **Waves 2+3 (`24`) True Grounded %** | Waves 2+3 Cross-Task Reuses |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Arm_0_Locked_NoPrim` | `3/3` (`FC=0`) | `1/1` (`FC=0`) | `0/0` (`FC=0`) | **`4.17%`** (`1/24`) | `0` |
| `Arm_1_Locked_ATGLib` | `0/2` (`FC=2`) | `0/3` (`FC=3`) | `0/0` (`FC=0`) | **`0.00%`** (`0/24`) | `0` |
| `Arm_2_AIVerifier_KernelOnly` | `0/2` (`FC=2`) | `0/3` (`FC=3`) | `0/1` (`FC=1`) | **`0.00%`** (`0/24`) | `0` |
| `Arm_3_AIVerifier_ProtocolGrounded` | `0/2` (`FC=2`) | `0/3` (`FC=3`) | `0/0` (`FC=0`) | **`0.00%`** (`0/24`) | `0` |

## 3. False Certificate Diagnostic Taxonomy (`Apparent_Kernel_Cert == 1` Yet Failed Held-Out Grounding)

| Arm | Total False Certificates | Vacuous Precondition | Tautological / Weak Postcondition | Falsey Helper Primitive |
| :--- | :---: | :---: | :---: | :---: |
| `Arm_0_Locked_NoPrim` | `0` | `0` | `0` | `0` |
| `Arm_1_Locked_ATGLib` | `5` | `0` | `4` | `1` |
| `Arm_2_AIVerifier_KernelOnly` | `6` | `6` | `0` | `0` |
| `Arm_3_AIVerifier_ProtocolGrounded` | `5` | `5` | `0` | `0` |
