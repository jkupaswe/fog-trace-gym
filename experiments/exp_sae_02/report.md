# Exp SAE-02 — `ParticleMedia/RAGTruth` (`Data2txt`) Counterfactual Falsification Report

- **Primary Machine-Readable Verdict (`mean` window agg)**: `NO_GO_SAE_FALSIFIED_ON_RAGTRUTH`
- **Secondary Onset-Peak Verdict (`max` window agg)**: `NO_GO_SAE_FALSIFIED_ON_RAGTRUTH`
- **Primary Cohort**: `N = 80` Same-Prompt, Exact-Offset `Data2txt` pairs (`160` sequences, `SEED = 20261210`)
- **Positional Null Verification**: `Odom_Linear == 0.5000` (`±0.0000` across `fail_seq` vs `pass_seq`)

## 1. Paired `2B` vs `9B` Results Across All Controls (`Data2txt`, `mean` Span Score, 1,000-Bootstrap 95% CIs)

| Scale | Signal | Pairwise Win Rate [95% CI] | Pooled AUROC [95% CI] | Pooled PR-AUC | `L<=1024` AUROC | Same-Gen AUROC | Prefix Placebo AUROC | Within-Resp `DiD_AUROC` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `2B` | `Odom_Linear` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | 0.5000 | nan | 0.5000 | +0.0000 |
| `2B` | `B_err_kw` | 0.4813 [0.4625, 0.5000] | 0.4813 [0.4625, 0.5000] | 0.5000 | 0.4766 | 0.4938 | 0.4938 | -0.0068 |
| `2B` | `B_lex_ground` | 0.5250 [0.4125, 0.6250] | 0.5794 [0.4774, 0.6767] | 0.5515 | 0.5903 | 0.5452 | 0.5195 | +0.0356 |
| `2B` | `B_lex_roll` | 0.4375 [0.3250, 0.5500] | 0.4446 [0.3581, 0.5324] | 0.4717 | 0.4551 | 0.4566 | 0.5044 | -0.0329 |
| `2B` | `B0` | 0.6000 [0.4875, 0.7125] | 0.5373 [0.4451, 0.6356] | 0.5285 | 0.5444 | 0.5600 | 0.3620 | +0.0513 |
| `2B` | `B1_roll` | 0.5625 [0.4622, 0.6750] | 0.5922 [0.5017, 0.6757] | 0.6232 | 0.5737 | 0.6580 | 0.4410 | +0.0976 |
| `2B` | `B1_ground` | 0.5375 [0.4250, 0.6500] | 0.5948 [0.4967, 0.6809] | 0.6313 | 0.5732 | 0.6478 | 0.4520 | +0.1070 |
| `2B` | `S1_roll` | 0.4750 [0.3750, 0.5875] | 0.5282 [0.4466, 0.6077] | 0.5192 | 0.5201 | 0.6276 | 0.5742 | +0.0148 |
| `2B` | `S1_ground` | 0.5250 [0.4125, 0.6250] | 0.4927 [0.4351, 0.5504] | 0.5064 | 0.4915 | 0.5529 | 0.5619 | -0.0031 |
| `2B` | `S1_roll_l1` | 0.5875 [0.4750, 0.7000] | 0.5598 [0.4776, 0.6453] | 0.5309 | 0.5688 | 0.6062 | 0.5123 | +0.0363 |
| `2B` | `S1_ground_l1` | 0.5500 [0.4375, 0.6500] | 0.5530 [0.4884, 0.6119] | 0.5444 | 0.5640 | 0.5836 | 0.5424 | +0.0447 |
| `2B` | `S2_roll` | 0.5000 [0.4000, 0.6125] | 0.5105 [0.4264, 0.6012] | 0.5483 | 0.5140 | 0.5674 | 0.5589 | -0.0203 |
| `2B` | `D_err` | 0.5500 [0.4375, 0.6500] | 0.5531 [0.4572, 0.6341] | 0.6245 | 0.5264 | 0.6186 | 0.3878 | +0.1020 |
| `9B` | `Odom_Linear` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | 0.5000 | nan | 0.5000 | +0.0000 |
| `9B` | `B_err_kw` | 0.4813 [0.4625, 0.5000] | 0.4813 [0.4625, 0.5000] | 0.5000 | 0.4766 | 0.4938 | 0.4938 | -0.0068 |
| `9B` | `B_lex_ground` | 0.5250 [0.4125, 0.6250] | 0.5794 [0.4774, 0.6767] | 0.5515 | 0.5903 | 0.5452 | 0.5195 | +0.0356 |
| `9B` | `B_lex_roll` | 0.4375 [0.3250, 0.5500] | 0.4446 [0.3581, 0.5324] | 0.4717 | 0.4551 | 0.4566 | 0.5044 | -0.0329 |
| `9B` | `B0` | 0.6500 [0.5500, 0.7625] | 0.5837 [0.4993, 0.6730] | 0.6033 | 0.5623 | 0.6544 | 0.4369 | +0.0764 |
| `9B` | `B1_roll` | 0.5500 [0.4375, 0.6625] | 0.5214 [0.4406, 0.6013] | 0.5276 | 0.5159 | 0.6147 | 0.4289 | +0.0531 |
| `9B` | `B1_ground` | 0.5375 [0.4250, 0.6375] | 0.5130 [0.4231, 0.6052] | 0.5204 | 0.5012 | 0.5780 | 0.4361 | +0.0483 |
| `9B` | `S1_roll` | 0.4938 [0.3875, 0.6062] | 0.5070 [0.4153, 0.5929] | 0.5125 | 0.4984 | 0.6195 | 0.5998 | +0.0071 |
| `9B` | `S1_ground` | 0.5000 [0.3875, 0.6000] | 0.4871 [0.4336, 0.5359] | 0.4818 | 0.4801 | 0.5415 | 0.5755 | -0.0302 |
| `9B` | `S1_roll_l1` | 0.5625 [0.4500, 0.6750] | 0.5402 [0.4537, 0.6272] | 0.5179 | 0.5520 | 0.6258 | 0.5381 | +0.0258 |
| `9B` | `S1_ground_l1` | 0.5125 [0.4000, 0.6125] | 0.5261 [0.4636, 0.5769] | 0.5219 | 0.5322 | 0.5589 | 0.5650 | +0.0193 |
| `9B` | `S2_roll` | 0.5625 [0.4500, 0.6628] | 0.5179 [0.4307, 0.6083] | 0.5480 | 0.5266 | 0.5578 | 0.5852 | -0.0014 |
| `9B` | `D_err` | 0.5250 [0.4250, 0.6250] | 0.5033 [0.4163, 0.5874] | 0.5333 | 0.4851 | 0.5961 | 0.3946 | +0.0613 |

## 2. Hallucination Subtype Breakdown (`Conflict` vs `Baseless Info`, `Evident` vs `Subtle` — Pooled AUROC, `mean` agg)

| Scale | Signal | `Conflict` (n=40) | `Baseless Info` (n=40) | `Evident` (n=47) | `Subtle` (n=33) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `2B` | `B_err_kw` | 0.4750 | 0.4875 | 0.4787 | 0.4848 |
| `2B` | `B_lex_ground` | 0.5281 | 0.6259 | 0.6469 | 0.4899 |
| `2B` | `B_lex_roll` | 0.3297 | 0.5506 | 0.4633 | 0.4118 |
| `2B` | `B0` | 0.4575 | 0.6038 | 0.5867 | 0.4637 |
| `2B` | `B1_roll` | 0.6088 | 0.5763 | 0.6288 | 0.5455 |
| `2B` | `B1_ground` | 0.6069 | 0.5737 | 0.6360 | 0.5409 |
| `2B` | `S1_roll` | 0.4922 | 0.5556 | 0.5991 | 0.4311 |
| `2B` | `S1_ground` | 0.4178 | 0.5675 | 0.5002 | 0.4885 |
| `2B` | `S1_roll_l1` | 0.5413 | 0.5631 | 0.6311 | 0.4619 |
| `2B` | `S1_ground_l1` | 0.5069 | 0.5906 | 0.5627 | 0.5436 |
| `2B` | `S2_roll` | 0.4106 | 0.5994 | 0.5226 | 0.4917 |
| `2B` | `D_err` | 0.5400 | 0.5731 | 0.6048 | 0.4702 |
| `9B` | `B_err_kw` | 0.4750 | 0.4875 | 0.4787 | 0.4848 |
| `9B` | `B_lex_ground` | 0.5281 | 0.6259 | 0.6469 | 0.4899 |
| `9B` | `B_lex_roll` | 0.3297 | 0.5506 | 0.4633 | 0.4118 |
| `9B` | `B0` | 0.5331 | 0.6225 | 0.6587 | 0.4720 |
| `9B` | `B1_roll` | 0.5481 | 0.4881 | 0.5238 | 0.5133 |
| `9B` | `B1_ground` | 0.5325 | 0.4969 | 0.5097 | 0.5133 |
| `9B` | `S1_roll` | 0.5153 | 0.5031 | 0.6206 | 0.3719 |
| `9B` | `S1_ground` | 0.4888 | 0.4891 | 0.4864 | 0.4803 |
| `9B` | `S1_roll_l1` | 0.5419 | 0.5387 | 0.6274 | 0.4279 |
| `9B` | `S1_ground_l1` | 0.5144 | 0.5300 | 0.5328 | 0.5142 |
| `9B` | `S2_roll` | 0.4166 | 0.6022 | 0.5559 | 0.4725 |
| `9B` | `D_err` | 0.5900 | 0.4219 | 0.5364 | 0.4582 |

## 3. Secondary Onset-Peak (`max` Across `M_i` Windows) Summary

| Scale | Signal | Pairwise Win Rate | Pooled AUROC | `L<=1024` AUROC | Same-Gen AUROC | Prefix Placebo AUROC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `2B` | `B_err_kw` | 0.4813 | 0.4813 | 0.4766 | 0.4938 | 0.4937 |
| `2B` | `B_lex_ground` | 0.6188 | 0.6202 | 0.6233 | 0.5908 | 0.4687 |
| `2B` | `B_lex_roll` | 0.5188 | 0.5132 | 0.5131 | 0.4805 | 0.5000 |
| `2B` | `B0` | 0.5125 | 0.4686 | 0.4648 | 0.5420 | 0.3615 |
| `2B` | `B1_roll` | 0.5750 | 0.5953 | 0.5854 | 0.6173 | 0.4446 |
| `2B` | `B1_ground` | 0.5375 | 0.5978 | 0.5771 | 0.6025 | 0.4520 |
| `2B` | `S1_roll` | 0.4750 | 0.5432 | 0.5116 | 0.6239 | 0.6348 |
| `2B` | `S1_ground` | 0.5062 | 0.4752 | 0.4779 | 0.5343 | 0.5548 |
| `2B` | `S1_roll_l1` | 0.5875 | 0.5492 | 0.5447 | 0.5981 | 0.6156 |
| `2B` | `S1_ground_l1` | 0.5750 | 0.5300 | 0.5554 | 0.5747 | 0.5172 |
| `2B` | `S2_roll` | 0.5563 | 0.5336 | 0.5428 | 0.5713 | 0.5039 |
| `2B` | `D_err` | 0.5625 | 0.5663 | 0.5249 | 0.5897 | 0.4176 |
| `9B` | `B_err_kw` | 0.4813 | 0.4813 | 0.4766 | 0.4938 | 0.4937 |
| `9B` | `B_lex_ground` | 0.6188 | 0.6202 | 0.6233 | 0.5908 | 0.4687 |
| `9B` | `B_lex_roll` | 0.5188 | 0.5132 | 0.5131 | 0.4805 | 0.5000 |
| `9B` | `B0` | 0.5750 | 0.5056 | 0.4719 | 0.6083 | 0.3863 |
| `9B` | `B1_roll` | 0.5375 | 0.5080 | 0.5010 | 0.5833 | 0.4921 |
| `9B` | `B1_ground` | 0.4875 | 0.5070 | 0.4849 | 0.5541 | 0.4985 |
| `9B` | `S1_roll` | 0.4750 | 0.4951 | 0.4777 | 0.6095 | 0.7215 |
| `9B` | `S1_ground` | 0.4437 | 0.4670 | 0.4539 | 0.5306 | 0.5608 |
| `9B` | `S1_roll_l1` | 0.5375 | 0.5044 | 0.5134 | 0.6117 | 0.6618 |
| `9B` | `S1_ground_l1` | 0.5125 | 0.5006 | 0.5010 | 0.5456 | 0.5374 |
| `9B` | `S2_roll` | 0.5312 | 0.5208 | 0.5198 | 0.5566 | 0.6280 |
| `9B` | `D_err` | 0.5750 | 0.5198 | 0.4917 | 0.5728 | 0.4709 |

## 4. Pre-Registered Verdict Gate Audit (`mean` & `max`)

```json
{
  "verdict_mean": {
    "agg_mode": "mean",
    "primary_verdict": "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH",
    "GO_SAE_GROUNDING_SENSOR": false,
    "GO_DARK_MATTER_HALLUCINATION_SENSOR": false,
    "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH": true,
    "per_scale": {
      "2B": {
        "non_sae_ceiling_auroc": 0.594844,
        "non_sae_ceiling_win_rate": 0.6,
        "best_B_lex_nov_auroc": 0.579375,
        "B0_auroc": 0.537344,
        "best_B1_auroc": 0.594844,
        "odom_linear_auroc": 0.5,
        "s1_candidates": {
          "S1_roll": {
            "pooled_auroc": 0.528203,
            "pairwise_win_rate": 0.475,
            "lift_over_all3_baselines_auroc": -0.066641,
            "lift_over_all3_baselines_win_rate": -0.125,
            "le_1024_auroc": 0.520142,
            "same_generator_auroc": 0.627578,
            "faithful_prefix_placebo_auroc": 0.574187,
            "passes_go_sae_grounding_sensor": false
          },
          "S1_ground": {
            "pooled_auroc": 0.492734,
            "pairwise_win_rate": 0.525,
            "lift_over_all3_baselines_auroc": -0.10211,
            "lift_over_all3_baselines_win_rate": -0.075,
            "le_1024_auroc": 0.491455,
            "same_generator_auroc": 0.552891,
            "faithful_prefix_placebo_auroc": 0.561929,
            "passes_go_sae_grounding_sensor": false
          }
        },
        "d_err_check": {
          "pooled_auroc": 0.553125,
          "pairwise_win_rate": 0.55,
          "lift_over_all3_non_sae_auroc": -0.041719,
          "lift_over_all3_non_sae_win_rate": -0.05,
          "lift_over_baselines_and_s1_auroc": -0.041719,
          "lift_over_baselines_and_s1_win_rate": -0.05,
          "le_1024_auroc": 0.526367,
          "same_generator_auroc": 0.618594,
          "faithful_prefix_placebo_auroc": 0.387758,
          "odom_null_ok": true,
          "passes_go_dark_matter_sensor": false
        },
        "GO_SAE_GROUNDING_SENSOR": false,
        "GO_DARK_MATTER_HALLUCINATION_SENSOR": false
      },
      "9B": {
        "non_sae_ceiling_auroc": 0.58375,
        "non_sae_ceiling_win_rate": 0.65,
        "best_B_lex_nov_auroc": 0.579375,
        "B0_auroc": 0.58375,
        "best_B1_auroc": 0.521406,
        "odom_linear_auroc": 0.5,
        "s1_candidates": {
          "S1_roll": {
            "pooled_auroc": 0.506953,
            "pairwise_win_rate": 0.49375,
            "lift_over_all3_baselines_auroc": -0.076797,
            "lift_over_all3_baselines_win_rate": -0.15625,
            "le_1024_auroc": 0.498413,
            "same_generator_auroc": 0.619453,
            "faithful_prefix_placebo_auroc": 0.599824,
            "passes_go_sae_grounding_sensor": false
          },
          "S1_ground": {
            "pooled_auroc": 0.487109,
            "pairwise_win_rate": 0.5,
            "lift_over_all3_baselines_auroc": -0.096641,
            "lift_over_all3_baselines_win_rate": -0.15,
            "le_1024_auroc": 0.480103,
            "same_generator_auroc": 0.541484,
            "faithful_prefix_placebo_auroc": 0.575549,
            "passes_go_sae_grounding_sensor": false
          }
        },
        "d_err_check": {
          "pooled_auroc": 0.503281,
          "pairwise_win_rate": 0.525,
          "lift_over_all3_non_sae_auroc": -0.080469,
          "lift_over_all3_non_sae_win_rate": -0.125,
          "lift_over_baselines_and_s1_auroc": -0.080469,
          "lift_over_baselines_and_s1_win_rate": -0.125,
          "le_1024_auroc": 0.485107,
          "same_generator_auroc": 0.596094,
          "faithful_prefix_placebo_auroc": 0.394648,
          "odom_null_ok": true,
          "passes_go_dark_matter_sensor": false
        },
        "GO_SAE_GROUNDING_SENSOR": false,
        "GO_DARK_MATTER_HALLUCINATION_SENSOR": false
      }
    }
  },
  "verdict_max": {
    "agg_mode": "max",
    "primary_verdict": "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH",
    "GO_SAE_GROUNDING_SENSOR": false,
    "GO_DARK_MATTER_HALLUCINATION_SENSOR": false,
    "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH": true,
    "per_scale": {
      "2B": {
        "non_sae_ceiling_auroc": 0.620156,
        "non_sae_ceiling_win_rate": 0.61875,
        "best_B_lex_nov_auroc": 0.620156,
        "B0_auroc": 0.468594,
        "best_B1_auroc": 0.597812,
        "odom_linear_auroc": 0.5,
        "s1_candidates": {
          "S1_roll": {
            "pooled_auroc": 0.543203,
            "pairwise_win_rate": 0.475,
            "lift_over_all3_baselines_auroc": -0.076953,
            "lift_over_all3_baselines_win_rate": -0.14375,
            "le_1024_auroc": 0.511597,
            "same_generator_auroc": 0.623906,
            "faithful_prefix_placebo_auroc": 0.634834,
            "passes_go_sae_grounding_sensor": false
          },
          "S1_ground": {
            "pooled_auroc": 0.475156,
            "pairwise_win_rate": 0.50625,
            "lift_over_all3_baselines_auroc": -0.145,
            "lift_over_all3_baselines_win_rate": -0.1125,
            "le_1024_auroc": 0.477905,
            "same_generator_auroc": 0.534297,
            "faithful_prefix_placebo_auroc": 0.554799,
            "passes_go_sae_grounding_sensor": false
          }
        },
        "d_err_check": {
          "pooled_auroc": 0.56625,
          "pairwise_win_rate": 0.5625,
          "lift_over_all3_non_sae_auroc": -0.053906,
          "lift_over_all3_non_sae_win_rate": -0.05625,
          "lift_over_baselines_and_s1_auroc": -0.053906,
          "lift_over_baselines_and_s1_win_rate": -0.05625,
          "le_1024_auroc": 0.524902,
          "same_generator_auroc": 0.589688,
          "faithful_prefix_placebo_auroc": 0.417561,
          "odom_null_ok": true,
          "passes_go_dark_matter_sensor": false
        },
        "GO_SAE_GROUNDING_SENSOR": false,
        "GO_DARK_MATTER_HALLUCINATION_SENSOR": false
      },
      "9B": {
        "non_sae_ceiling_auroc": 0.620156,
        "non_sae_ceiling_win_rate": 0.61875,
        "best_B_lex_nov_auroc": 0.620156,
        "B0_auroc": 0.505625,
        "best_B1_auroc": 0.507969,
        "odom_linear_auroc": 0.5,
        "s1_candidates": {
          "S1_roll": {
            "pooled_auroc": 0.495078,
            "pairwise_win_rate": 0.475,
            "lift_over_all3_baselines_auroc": -0.125078,
            "lift_over_all3_baselines_win_rate": -0.14375,
            "le_1024_auroc": 0.477661,
            "same_generator_auroc": 0.609531,
            "faithful_prefix_placebo_auroc": 0.721519,
            "passes_go_sae_grounding_sensor": false
          },
          "S1_ground": {
            "pooled_auroc": 0.467031,
            "pairwise_win_rate": 0.44375,
            "lift_over_all3_baselines_auroc": -0.153125,
            "lift_over_all3_baselines_win_rate": -0.175,
            "le_1024_auroc": 0.453857,
            "same_generator_auroc": 0.530625,
            "faithful_prefix_placebo_auroc": 0.560808,
            "passes_go_sae_grounding_sensor": false
          }
        },
        "d_err_check": {
          "pooled_auroc": 0.519844,
          "pairwise_win_rate": 0.575,
          "lift_over_all3_non_sae_auroc": -0.100312,
          "lift_over_all3_non_sae_win_rate": -0.04375,
          "lift_over_baselines_and_s1_auroc": -0.100312,
          "lift_over_baselines_and_s1_win_rate": -0.04375,
          "le_1024_auroc": 0.491699,
          "same_generator_auroc": 0.572812,
          "faithful_prefix_placebo_auroc": 0.470918,
          "odom_null_ok": true,
          "passes_go_dark_matter_sensor": false
        },
        "GO_SAE_GROUNDING_SENSOR": false,
        "GO_DARK_MATTER_HALLUCINATION_SENSOR": false
      }
    }
  }
}
```
