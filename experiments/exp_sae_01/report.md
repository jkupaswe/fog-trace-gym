# Exp SAE-01 — Pre-Registered Falsification Report

- **Primary Machine-Readable Verdict**: `NO_GO_TRIVIAL_GEOMETRY`
- **Triggered NO-GO Gates**: `['NO_GO_TRIVIAL_GEOMETRY', 'NO_GO_DARK_MATTER']`
- **RG_SURVIVAL_2B**: `False`
- **Frozen Dataset**: `N = 30` uncurated `RCAEval` RE2 traces (`SEED = 20261210`)
- **Bootstrap**: `1000` paired trace resamples (`95%` percentile CIs)

## 1. Paired 2-Point RG Scale Metrics (`2B` vs `9B`)

| Scale | Signal | Macro PR-AUC [95% CI] | Macro AUROC [95% CI] | UUID_FPR@80R [95% CI] | Any-Onset PR-AUC | Any-Onset AUROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `2B` | `B0` | 0.0894 [0.0668, 0.1128] | 0.6955 [0.6537, 0.7375] | 0.7886 [0.7065, 0.8668] | 0.4857 | 0.7254 |
| `2B` | `B1` | 0.0269 [0.0213, 0.0326] | 0.4714 [0.4318, 0.5188] | 0.9820 [0.9644, 0.9945] | 0.2167 | 0.4628 |
| `2B` | `S1` | 0.0250 [0.0198, 0.0303] | 0.3198 [0.2869, 0.3655] | 0.9649 [0.9511, 0.9779] | 0.2066 | 0.3002 |
| `2B` | `S1_l1_novel` | 0.0248 [0.0198, 0.0297] | 0.3297 [0.2947, 0.3783] | 0.9605 [0.9434, 0.9761] | 0.2007 | 0.3086 |
| `2B` | `S2` | 0.0307 [0.0246, 0.0370] | 0.4628 [0.4335, 0.5019] | 0.8939 [0.8672, 0.9124] | 0.2424 | 0.4355 |
| `2B` | `D_err` | 0.2554 [0.1971, 0.3168] | 0.8406 [0.8134, 0.8711] | 0.1156 [0.0651, 0.1770] | 0.7283 | 0.8705 |
| `9B` | `B0` | 0.0414 [0.0318, 0.0520] | 0.5718 [0.5371, 0.6083] | 0.8139 [0.7406, 0.8843] | 0.2732 | 0.5665 |
| `9B` | `B1` | 0.0276 [0.0206, 0.0353] | 0.4107 [0.3688, 0.4547] | 0.9986 [0.9957, 1.0000] | 0.2138 | 0.4230 |
| `9B` | `S1` | 0.0255 [0.0202, 0.0311] | 0.2860 [0.2523, 0.3301] | 0.9019 [0.8458, 0.9405] | 0.2101 | 0.2571 |
| `9B` | `S1_l1_novel` | 0.0254 [0.0202, 0.0308] | 0.2962 [0.2606, 0.3439] | 0.9025 [0.8476, 0.9405] | 0.2058 | 0.2643 |
| `9B` | `S2` | 0.0303 [0.0242, 0.0366] | 0.4596 [0.4332, 0.4961] | 0.8617 [0.8368, 0.8796] | 0.2418 | 0.4356 |
| `9B` | `D_err` | 0.1981 [0.1530, 0.2412] | 0.8213 [0.7958, 0.8463] | 0.2925 [0.2303, 0.3569] | 0.6802 | 0.8522 |

## 2. Paired Lift & Falsification Gate Deltas

| Scale | Comparison | Delta Mean [95% CI] | Gate Requirement |
| :--- | :--- | :--- | :--- |
| `2B` | `S1_minus_B0_pr_auc` | -0.0644 [-0.0837, -0.0454] | `>= +0.0500` |
| `2B` | `S1_minus_B1_pr_auc` | -0.0019 [-0.0045, +0.0003] | `>= +0.0500` |
| `2B` | `S1_minus_B0_auroc` | -0.3757 [-0.4294, -0.3239] | `>= +0.0500` |
| `2B` | `S1_minus_B1_auroc` | -0.1516 [-0.1766, -0.1296] | `>= +0.0500` |
| `2B` | `S1_minus_S2_pr_auc` | -0.0057 [-0.0072, -0.0043] | `Context vs Isolated 5-gram` |
| `2B` | `S1_minus_S2_auroc` | -0.1429 [-0.1631, -0.1248] | `Context vs Isolated 5-gram` |
| `2B` | `D_err_minus_S1_auroc` | +0.5208 [+0.4626, +0.5701] | `> 0 triggers DARK_MATTER if lift fails` |
| `2B` | `S1_minus_B1_uuid_fpr_at_80r` | -0.0171 [-0.0372, +0.0064] | `<= 0.0000 (> 0 triggers UUID_LEAK)` |
| `2B` | `S1_minus_B0_uuid_fpr_at_80r` | +0.1763 [+0.0938, +0.2617] | `< 0.0000` |
| `9B` | `S1_minus_B0_pr_auc` | -0.0158 [-0.0229, -0.0098] | `>= +0.0500` |
| `9B` | `S1_minus_B1_pr_auc` | -0.0021 [-0.0061, +0.0014] | `>= +0.0500` |
| `9B` | `S1_minus_B0_auroc` | -0.2858 [-0.3303, -0.2420] | `>= +0.0500` |
| `9B` | `S1_minus_B1_auroc` | -0.1247 [-0.1587, -0.0864] | `>= +0.0500` |
| `9B` | `S1_minus_S2_pr_auc` | -0.0048 [-0.0060, -0.0037] | `Context vs Isolated 5-gram` |
| `9B` | `S1_minus_S2_auroc` | -0.1736 [-0.1929, -0.1551] | `Context vs Isolated 5-gram` |
| `9B` | `D_err_minus_S1_auroc` | +0.5353 [+0.4748, +0.5817] | `> 0 triggers DARK_MATTER if lift fails` |
| `9B` | `S1_minus_B1_uuid_fpr_at_80r` | -0.0966 [-0.1531, -0.0586] | `<= 0.0000 (> 0 triggers UUID_LEAK)` |
| `9B` | `S1_minus_B0_uuid_fpr_at_80r` | +0.0880 [+0.0014, +0.1709] | `< 0.0000` |

## 3. Gate-by-Gate Boolean Evaluation

```json
{
  "GO_TO_STAGE_2": false,
  "RG_SURVIVAL_2B": false,
  "NO_GO_TRIVIAL_GEOMETRY": true,
  "NO_GO_TRIVIAL_GEOMETRY_9B": true,
  "NO_GO_UUID_LEAK": false,
  "NO_GO_DARK_MATTER": true,
  "LIFT_GATE_9B_PASS": false,
  "LIFT_GATE_2B_PASS": false
}
```

## 4. Per-System Breakdown (`RE2-OB`, `RE2-SS`, `RE2-TT`)

| Scale | System | `B0` PR / ROC / UUID_FPR | `B1` PR / ROC / UUID_FPR | `S1` PR / ROC / UUID_FPR | `S2` PR / ROC / UUID_FPR | `D_err` PR / ROC / UUID_FPR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `2B` | `RE2-OB` | 0.130 / 0.735 / 0.743 | 0.033 / 0.502 / 1.000 | 0.030 / 0.364 / 0.959 | 0.038 / 0.474 / 0.912 | **0.185 / 0.833 / 0.073** |
| `2B` | `RE2-SS` | 0.100 / 0.676 / 0.961 | 0.034 / 0.408 / 0.974 | 0.035 / 0.272 / 0.966 | 0.042 / 0.427 / 0.919 | **0.422 / 0.870 / 0.051** |
| `2B` | `RE2-TT` | 0.039 / 0.676 / 0.662 | 0.014 / 0.504 / 0.972 | 0.010 / 0.323 / 0.969 | 0.012 / 0.487 / 0.851 | **0.159 / 0.818 / 0.223** |
| `9B` | `RE2-OB` | 0.054 / 0.586 / 0.752 | 0.035 / 0.449 / 1.000 | 0.031 / 0.327 / 0.834 | 0.038 / 0.471 / 0.874 | **0.239 / 0.844 / 0.240** |
| `9B` | `RE2-SS` | 0.054 / 0.542 / 0.966 | 0.036 / 0.412 / 0.996 | 0.036 / 0.257 / 0.932 | 0.042 / 0.426 / 0.876 | **0.302 / 0.857 / 0.152** |
| `9B` | `RE2-TT` | 0.016 / 0.588 / 0.724 | 0.012 / 0.371 / 1.000 | 0.010 / 0.274 / 0.939 | 0.012 / 0.482 / 0.835 | **0.054 / 0.763 / 0.486** |

## 5. Verda Cloud GPU Execution & Post-Teardown Audit

- **Instance**: `1A100.22V` (`1x NVIDIA A100-SXM4-80GB` Spot in `FIN-01`, image `24.04.cuda12.9`)
- **Paired Evaluation Compute Wall Time**: `506.75s` (`8.45 min`: `2B` eval `102.78s` @ `17.29 GiB` peak VRAM; `9B` eval `310.41s` @ `41.27 GiB` peak VRAM)
- **Completed Paired VM Wall Uptime**: `19.55 min` (`1173.0s`), metered spend `$0.3705`
- **Total Cumulative Session Spend**: **`$0.8014 USD`** (balance `$20.00` -> `$19.19858`, within `<$1.00` target and `<$2.00` hard cap)
- **Post-Teardown Verification**: `active_vms = 0`, `active_volumes = 0`, `burn_rate = $0.0000/hr`
