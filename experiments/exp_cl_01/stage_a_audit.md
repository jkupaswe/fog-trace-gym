# Exp CL-01 — Stage A Zero-Spend ($0.00) CPU Harness & Anti-Leakage Audit

- **Verda Resources Active**: `0 VMs`, `0 Volumes` (`$0.0000` GPU spend)
- **Model & Tokenizer**: `google/gemma-2-9b-it` (`local_files_only=True`, `SEED = 20261210`)
- **Dataset Bundle**: `exp_cl_01_dataset.pt` (`1249.7 KB`, SHA-256 `e804ea57fcb15255...`)

## 1. Passage-Disjoint Split Census (`0` Cross-Split Passage Overlap)

| Split | Items (`N`) | Unique Passages | `number` / `span` | Prose Prompt Tokens (min / med / max) | Ledger Prompt Tokens (min / med / max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Cal_40`** | `40` | `40` | `30` / `10` | `281` / `348.5` / `555` | `540` / `607.5` / `814` |
| **`Eval_Boundary_60`** | `60` | `50` | `50` / `10` | `287` / `380.5` / `779` | `546` / `639.5` / `1038` |
| **`Eval_Unbiased_140`** | `140` | `140` | `105` / `35` | `280` / `349.0` / `694` | `539` / `608.0` / `953` |
| **`N_eval_200_combined`** | `200` | `190` | `155` / `45` | `280` / `356.5` / `779` | `539` / `615.5` / `1038` |

## 2. Hard Stage A CPU Unit-Test Gates

- **Gate A1 (Anti-Leakage AST/Signature & Passage Disjointness)**: **PASS** — Checked `21` AST function defs in `cl01_verifiers.py`; sensor signatures locked to `(passage, question, raw_model_output)` with zero `gold`/`answer`/`label` args; cross-split passage overlaps = `0`.
- **Gate A2 (Cohort A Failure Recovery & Natural False Alarms)**: **PASS** — Pair 0 Lions–Jaguars (`field_goal` filtered out -> `y_exec` overrides `'7'` -> `'6'`); Pair 1 Harlem crime (`(4800-1700)/4800*100 = 64.5833`, `y_cover` catches `['1981', '32', '6500', '74.2']`, `argmin` overrides `'Robbery'` -> `'Rape'`); `'scored twice'` grounded=`True`, `'3rd quarter'` `y_cover` natural false alarm=`True`.
- **Gate A3 (Kalman Noise Hierarchy, Posterior Damping & Stagnation Inflation)**: **PASS** — Synthetic `Cal_40` fit `R_cover=2.272727 > R_ground=0.538462 > R_schema=0.01 > R_exec=0.0`, `tau*=0.35`; low-`P0` damped `K_0=0.031946`; high-`P0` active `K_0=0.546925 -> P_1=0.344499`; stagnation `cos_drift < 0.02` inflated `P_1 <- 0.85`.
- **Gate A4 (Matched-Budget Token Accounting & Verdict Engine)**: **PASS** — Enforces `gen_tokens(Arm 1 @ K*) >= max_closed_loop_gen_tokens` (`K*=12`, `110400 >= 106400`) and raises `AssertionError` on under-budget `Arm 1`.
