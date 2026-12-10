# Exp SAE-03 — `NJU-LINK/CodeTraceBench` (`verified`) Trajectory Diagnosis Falsification Report

- **Primary Machine-Readable Verdict (`mean` window agg)**: `NO_GO_SAE_GPS_FALSIFIED`
  - `GO_SAE_DERAILMENT_GPS`: `False` | `GO_SAE_STAGNATION_GPS`: `False` | `NO_GO_SAE_GPS_FALSIFIED`: `True`
- **Secondary Onset-Peak Verdict (`max` window agg)**: `NO_GO_SAE_GPS_FALSIFIED`
- **Cohorts (`SEED = 20261210`, `100%` sequences `<= 1,024` tokens)**:
  - **Cohort A (Active Derailment, `incorrect_step_ids`, pre-locked `+score`)**: `N_inc = 60` pairs (`30 SWE-bench + 30 TerminalBench`)
  - **Cohort B (Loop / Stagnation GPS, `unuseful_step_ids`, pre-locked `-score` novelty deficit)**: `N_unu = 60` pairs (`30 SWE-bench + 30 TerminalBench`)

## 1. Cohort A — Active Derailment (`incorrect_step_ids` vs `clean`, Pre-Locked `+score`, `mean` Agg)

| Scale | Signal | Dir | Pairwise Win Rate [95% CI] | Pooled AUROC [95% CI] | Pooled PR-AUC | `SWE-bench` AUROC | `TerminalBench` AUROC |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| `2B` | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | nan | nan |
| `2B` | `Odom_StepIdx` | `+score` | 0.4833 [0.3998, 0.5833] | 0.4974 [0.4878, 0.5064] | 0.5018 | nan | nan |
| `2B` | `B_err_kw` | `+score` | 0.5000 [0.4667, 0.5333] | 0.4996 [0.4667, 0.5326] | 0.4972 | 0.4822 | 0.5167 |
| `2B` | `B_lex_roll` | `+score` | 0.6083 [0.4915, 0.7252] | 0.5744 [0.4861, 0.6708] | 0.5398 | 0.6067 | 0.5033 |
| `2B` | `B_ngram_rep` | `+score` | 0.4750 [0.3667, 0.5833] | 0.4793 [0.3821, 0.5747] | 0.4820 | 0.5044 | 0.4639 |
| `2B` | `B0` | `+score` | 0.5333 [0.4167, 0.6667] | 0.4894 [0.3847, 0.6017] | 0.5265 | 0.5311 | 0.4489 |
| `2B` | `B1_roll` | `+score` | 0.5000 [0.3667, 0.6333] | 0.5206 [0.4267, 0.6178] | 0.5055 | 0.5100 | 0.5322 |
| `2B` | `S1_roll` | `+score` | 0.5000 [0.3833, 0.6333] | 0.5065 [0.4097, 0.6097] | 0.5304 | 0.4894 | 0.5133 |
| `2B` | `S1_roll_l1` | `+score` | 0.4667 [0.3500, 0.6000] | 0.4939 [0.3964, 0.5973] | 0.5230 | 0.4922 | 0.4856 |
| `2B` | `S2_roll` | `+score` | 0.5333 [0.4163, 0.6667] | 0.5214 [0.4247, 0.6295] | 0.5560 | 0.5356 | 0.5067 |
| `2B` | `D_err` | `+score` | 0.4333 [0.3000, 0.5500] | 0.4372 [0.3703, 0.4992] | 0.4640 | 0.4033 | 0.4411 |
| `9B` | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | nan | nan |
| `9B` | `Odom_StepIdx` | `+score` | 0.4833 [0.3998, 0.5833] | 0.4974 [0.4878, 0.5064] | 0.5018 | nan | nan |
| `9B` | `B_err_kw` | `+score` | 0.5000 [0.4667, 0.5333] | 0.4996 [0.4667, 0.5326] | 0.4972 | 0.4822 | 0.5167 |
| `9B` | `B_lex_roll` | `+score` | 0.6083 [0.4915, 0.7252] | 0.5744 [0.4861, 0.6708] | 0.5398 | 0.6067 | 0.5033 |
| `9B` | `B_ngram_rep` | `+score` | 0.4750 [0.3667, 0.5833] | 0.4793 [0.3821, 0.5747] | 0.4820 | 0.5044 | 0.4639 |
| `9B` | `B0` | `+score` | 0.5167 [0.4000, 0.6500] | 0.4967 [0.3889, 0.6117] | 0.5600 | 0.5533 | 0.4344 |
| `9B` | `B1_roll` | `+score` | 0.5000 [0.3667, 0.6333] | 0.5094 [0.4236, 0.6045] | 0.5434 | 0.5367 | 0.4933 |
| `9B` | `S1_roll` | `+score` | 0.4667 [0.3500, 0.5833] | 0.5064 [0.4033, 0.6095] | 0.5199 | 0.4711 | 0.5222 |
| `9B` | `S1_roll_l1` | `+score` | 0.4667 [0.3500, 0.5833] | 0.4928 [0.3916, 0.6011] | 0.5120 | 0.4900 | 0.4833 |
| `9B` | `S2_roll` | `+score` | 0.4833 [0.3667, 0.6004] | 0.4981 [0.4075, 0.5959] | 0.5373 | 0.4967 | 0.4922 |
| `9B` | `D_err` | `+score` | 0.5167 [0.3833, 0.6338] | 0.4931 [0.4153, 0.5700] | 0.5041 | 0.5367 | 0.4667 |

## 2. Cohort B — Loop / Stagnation GPS (`unuseful_step_ids` vs `clean`, Pre-Locked `-score` Novelty Deficit, `mean` Agg)

| Scale | Signal | Pre-Locked Dir | Directed Win Rate [95% CI] | Directed AUROC [95% CI] | Raw `AUROC(+score)` | `SWE-bench` Dir AUROC | `TerminalBench` Dir AUROC |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| `2B` | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | nan | nan |
| `2B` | `Odom_StepIdx` | `+score` | 0.5000 [0.4333, 0.5667] | 0.5004 [0.4947, 0.5071] | 0.5004 | nan | nan |
| `2B` | `B_err_kw` | `+score` | 0.4833 [0.4500, 0.5167] | 0.4829 [0.4500, 0.5162] | 0.4829 | 0.4833 | 0.4822 |
| `2B` | `B_lex_roll` | `-score` | 0.5417 [0.4167, 0.6667] | 0.5193 [0.4183, 0.6201] | 0.4807 | 0.5856 | 0.4511 |
| `2B` | `B_ngram_rep` | `+score` | 0.5083 [0.3917, 0.6250] | 0.4976 [0.3982, 0.5913] | 0.4976 | 0.5694 | 0.4367 |
| `2B` | `B0` | `-score` | 0.3667 [0.2500, 0.4833] | 0.3975 [0.2994, 0.4976] | 0.6025 | 0.4289 | 0.3756 |
| `2B` | `B1_roll` | `-score` | 0.5500 [0.4329, 0.6833] | 0.5517 [0.4533, 0.6523] | 0.4483 | 0.6367 | 0.4689 |
| `2B` | `S1_roll` | `-score` | 0.4500 [0.3333, 0.5833] | 0.4932 [0.3912, 0.5884] | 0.5068 | 0.5244 | 0.4700 |
| `2B` | `S1_roll_l1` | `-score` | 0.4667 [0.3333, 0.6000] | 0.4872 [0.3864, 0.5864] | 0.5128 | 0.5200 | 0.4578 |
| `2B` | `S2_roll` | `-score` | 0.5333 [0.4167, 0.6667] | 0.5533 [0.4547, 0.6506] | 0.4467 | 0.5789 | 0.5200 |
| `2B` | `D_err` | `-score` | 0.5667 [0.4333, 0.7000] | 0.5772 [0.4767, 0.6695] | 0.4228 | 0.5722 | 0.5778 |
| `9B` | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | nan | nan |
| `9B` | `Odom_StepIdx` | `+score` | 0.5000 [0.4333, 0.5667] | 0.5004 [0.4947, 0.5071] | 0.5004 | nan | nan |
| `9B` | `B_err_kw` | `+score` | 0.4833 [0.4500, 0.5167] | 0.4829 [0.4500, 0.5162] | 0.4829 | 0.4833 | 0.4822 |
| `9B` | `B_lex_roll` | `-score` | 0.5417 [0.4167, 0.6667] | 0.5193 [0.4183, 0.6201] | 0.4807 | 0.5856 | 0.4511 |
| `9B` | `B_ngram_rep` | `+score` | 0.5083 [0.3917, 0.6250] | 0.4976 [0.3982, 0.5913] | 0.4976 | 0.5694 | 0.4367 |
| `9B` | `B0` | `-score` | 0.3833 [0.2667, 0.5000] | 0.4050 [0.3086, 0.5028] | 0.5950 | 0.4244 | 0.4000 |
| `9B` | `B1_roll` | `-score` | 0.5333 [0.4000, 0.6500] | 0.5500 [0.4475, 0.6464] | 0.4500 | 0.6878 | 0.4367 |
| `9B` | `S1_roll` | `-score` | 0.4667 [0.3333, 0.6000] | 0.4944 [0.3947, 0.5897] | 0.5056 | 0.5267 | 0.4622 |
| `9B` | `S1_roll_l1` | `-score` | 0.4667 [0.3333, 0.6000] | 0.4958 [0.3914, 0.5961] | 0.5042 | 0.5289 | 0.4578 |
| `9B` | `S2_roll` | `-score` | 0.5333 [0.4167, 0.6500] | 0.5364 [0.4375, 0.6331] | 0.4636 | 0.5739 | 0.4894 |
| `9B` | `D_err` | `-score` | 0.5833 [0.4500, 0.7000] | 0.6097 [0.5069, 0.7075] | 0.3903 | 0.6633 | 0.5611 |

## 3. Pre-Registered Verdict Gate Audit (`mean` & `max`)

```json
{
  "verdict_mean": {
    "agg_mode": "mean",
    "primary_verdict": "NO_GO_SAE_GPS_FALSIFIED",
    "GO_SAE_DERAILMENT_GPS": false,
    "GO_SAE_STAGNATION_GPS": false,
    "NO_GO_SAE_GPS_FALSIFIED": true,
    "cohort_a_derailment": {
      "2B": {
        "baseline_ceiling_auroc": 0.574444,
        "baseline_ceiling_win_rate": 0.608333,
        "baselines": {
          "+B_lex_roll": {
            "pooled_auroc": 0.574444,
            "pairwise_win_rate": 0.608333
          },
          "+B_ngram_rep": {
            "pooled_auroc": 0.479306,
            "pairwise_win_rate": 0.475
          },
          "+B0": {
            "pooled_auroc": 0.489444,
            "pairwise_win_rate": 0.533333
          },
          "+B1_roll": {
            "pooled_auroc": 0.520556,
            "pairwise_win_rate": 0.5
          }
        },
        "sae_candidates": {
          "+S1_roll": {
            "pooled_auroc": 0.506528,
            "pairwise_win_rate": 0.5,
            "lift_over_all4_baselines_auroc": -0.067916,
            "lift_over_all4_baselines_win_rate": -0.108333,
            "passes": false
          },
          "+S1_roll_l1": {
            "pooled_auroc": 0.493889,
            "pairwise_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.080555,
            "lift_over_all4_baselines_win_rate": -0.141666,
            "passes": false
          },
          "+D_err": {
            "pooled_auroc": 0.437222,
            "pairwise_win_rate": 0.433333,
            "lift_over_all4_baselines_auroc": -0.137222,
            "lift_over_all4_baselines_win_rate": -0.175,
            "passes": false
          }
        },
        "GO_SAE_DERAILMENT_GPS": false
      },
      "9B": {
        "baseline_ceiling_auroc": 0.574444,
        "baseline_ceiling_win_rate": 0.608333,
        "baselines": {
          "+B_lex_roll": {
            "pooled_auroc": 0.574444,
            "pairwise_win_rate": 0.608333
          },
          "+B_ngram_rep": {
            "pooled_auroc": 0.479306,
            "pairwise_win_rate": 0.475
          },
          "+B0": {
            "pooled_auroc": 0.496667,
            "pairwise_win_rate": 0.516667
          },
          "+B1_roll": {
            "pooled_auroc": 0.509444,
            "pairwise_win_rate": 0.5
          }
        },
        "sae_candidates": {
          "+S1_roll": {
            "pooled_auroc": 0.506389,
            "pairwise_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.068055,
            "lift_over_all4_baselines_win_rate": -0.141666,
            "passes": false
          },
          "+S1_roll_l1": {
            "pooled_auroc": 0.492778,
            "pairwise_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.081666,
            "lift_over_all4_baselines_win_rate": -0.141666,
            "passes": false
          },
          "+D_err": {
            "pooled_auroc": 0.493056,
            "pairwise_win_rate": 0.516667,
            "lift_over_all4_baselines_auroc": -0.081388,
            "lift_over_all4_baselines_win_rate": -0.091666,
            "passes": false
          }
        },
        "GO_SAE_DERAILMENT_GPS": false
      }
    },
    "cohort_b_stagnation": {
      "2B": {
        "baseline_ceiling_auroc": 0.551667,
        "baseline_ceiling_win_rate": 0.55,
        "baselines": {
          "-B_lex_roll": {
            "directed_auroc": 0.519306,
            "raw_plus_auroc": 0.480694,
            "directed_win_rate": 0.541667
          },
          "+B_ngram_rep": {
            "directed_auroc": 0.497639,
            "raw_plus_auroc": 0.497639,
            "directed_win_rate": 0.508333
          },
          "-B0": {
            "directed_auroc": 0.3975,
            "raw_plus_auroc": 0.6025,
            "directed_win_rate": 0.366667
          },
          "-B1_roll": {
            "directed_auroc": 0.551667,
            "raw_plus_auroc": 0.448333,
            "directed_win_rate": 0.55
          }
        },
        "sae_candidates": {
          "-S1_roll": {
            "directed_auroc": 0.493194,
            "raw_plus_auroc": 0.506806,
            "directed_win_rate": 0.45,
            "lift_over_all4_baselines_auroc": -0.058473,
            "lift_over_all4_baselines_win_rate": -0.1,
            "passes": false
          },
          "-S1_roll_l1": {
            "directed_auroc": 0.487222,
            "raw_plus_auroc": 0.512778,
            "directed_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.064445,
            "lift_over_all4_baselines_win_rate": -0.083333,
            "passes": false
          }
        },
        "GO_SAE_STAGNATION_GPS": false
      },
      "9B": {
        "baseline_ceiling_auroc": 0.55,
        "baseline_ceiling_win_rate": 0.541667,
        "baselines": {
          "-B_lex_roll": {
            "directed_auroc": 0.519306,
            "raw_plus_auroc": 0.480694,
            "directed_win_rate": 0.541667
          },
          "+B_ngram_rep": {
            "directed_auroc": 0.497639,
            "raw_plus_auroc": 0.497639,
            "directed_win_rate": 0.508333
          },
          "-B0": {
            "directed_auroc": 0.405,
            "raw_plus_auroc": 0.595,
            "directed_win_rate": 0.383333
          },
          "-B1_roll": {
            "directed_auroc": 0.55,
            "raw_plus_auroc": 0.45,
            "directed_win_rate": 0.533333
          }
        },
        "sae_candidates": {
          "-S1_roll": {
            "directed_auroc": 0.494444,
            "raw_plus_auroc": 0.505556,
            "directed_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.055556,
            "lift_over_all4_baselines_win_rate": -0.075,
            "passes": false
          },
          "-S1_roll_l1": {
            "directed_auroc": 0.495833,
            "raw_plus_auroc": 0.504167,
            "directed_win_rate": 0.466667,
            "lift_over_all4_baselines_auroc": -0.054167,
            "lift_over_all4_baselines_win_rate": -0.075,
            "passes": false
          }
        },
        "GO_SAE_STAGNATION_GPS": false
      }
    }
  },
  "verdict_max": {
    "agg_mode": "max",
    "primary_verdict": "NO_GO_SAE_GPS_FALSIFIED",
    "GO_SAE_DERAILMENT_GPS": false,
    "GO_SAE_STAGNATION_GPS": false,
    "NO_GO_SAE_GPS_FALSIFIED": true,
    "cohort_a_derailment": {
      "2B": {
        "baseline_ceiling_auroc": 0.525139,
        "baseline_ceiling_win_rate": 0.566667,
        "baselines": {
          "+B_lex_roll": {
            "pooled_auroc": 0.525139,
            "pairwise_win_rate": 0.525
          },
          "+B_ngram_rep": {
            "pooled_auroc": 0.473056,
            "pairwise_win_rate": 0.483333
          },
          "+B0": {
            "pooled_auroc": 0.473889,
            "pairwise_win_rate": 0.566667
          },
          "+B1_roll": {
            "pooled_auroc": 0.498889,
            "pairwise_win_rate": 0.5
          }
        },
        "sae_candidates": {
          "+S1_roll": {
            "pooled_auroc": 0.476389,
            "pairwise_win_rate": 0.516667,
            "lift_over_all4_baselines_auroc": -0.04875,
            "lift_over_all4_baselines_win_rate": -0.05,
            "passes": false
          },
          "+S1_roll_l1": {
            "pooled_auroc": 0.473333,
            "pairwise_win_rate": 0.516667,
            "lift_over_all4_baselines_auroc": -0.051806,
            "lift_over_all4_baselines_win_rate": -0.05,
            "passes": false
          },
          "+D_err": {
            "pooled_auroc": 0.414444,
            "pairwise_win_rate": 0.45,
            "lift_over_all4_baselines_auroc": -0.110695,
            "lift_over_all4_baselines_win_rate": -0.116667,
            "passes": false
          }
        },
        "GO_SAE_DERAILMENT_GPS": false
      },
      "9B": {
        "baseline_ceiling_auroc": 0.525139,
        "baseline_ceiling_win_rate": 0.525,
        "baselines": {
          "+B_lex_roll": {
            "pooled_auroc": 0.525139,
            "pairwise_win_rate": 0.525
          },
          "+B_ngram_rep": {
            "pooled_auroc": 0.473056,
            "pairwise_win_rate": 0.483333
          },
          "+B0": {
            "pooled_auroc": 0.491944,
            "pairwise_win_rate": 0.483333
          },
          "+B1_roll": {
            "pooled_auroc": 0.493333,
            "pairwise_win_rate": 0.5
          }
        },
        "sae_candidates": {
          "+S1_roll": {
            "pooled_auroc": 0.477083,
            "pairwise_win_rate": 0.458333,
            "lift_over_all4_baselines_auroc": -0.048056,
            "lift_over_all4_baselines_win_rate": -0.066667,
            "passes": false
          },
          "+S1_roll_l1": {
            "pooled_auroc": 0.472778,
            "pairwise_win_rate": 0.483333,
            "lift_over_all4_baselines_auroc": -0.052361,
            "lift_over_all4_baselines_win_rate": -0.041667,
            "passes": false
          },
          "+D_err": {
            "pooled_auroc": 0.548333,
            "pairwise_win_rate": 0.6,
            "lift_over_all4_baselines_auroc": 0.023194,
            "lift_over_all4_baselines_win_rate": 0.075,
            "passes": false
          }
        },
        "GO_SAE_DERAILMENT_GPS": false
      }
    },
    "cohort_b_stagnation": {
      "2B": {
        "baseline_ceiling_auroc": 0.500139,
        "baseline_ceiling_win_rate": 0.516667,
        "baselines": {
          "-B_lex_roll": {
            "directed_auroc": 0.500139,
            "raw_plus_auroc": 0.499861,
            "directed_win_rate": 0.5
          },
          "+B_ngram_rep": {
            "directed_auroc": 0.490139,
            "raw_plus_auroc": 0.490139,
            "directed_win_rate": 0.516667
          },
          "-B0": {
            "directed_auroc": 0.466667,
            "raw_plus_auroc": 0.533333,
            "directed_win_rate": 0.416667
          },
          "-B1_roll": {
            "directed_auroc": 0.493333,
            "raw_plus_auroc": 0.506667,
            "directed_win_rate": 0.483333
          }
        },
        "sae_candidates": {
          "-S1_roll": {
            "directed_auroc": 0.497639,
            "raw_plus_auroc": 0.502361,
            "directed_win_rate": 0.483333,
            "lift_over_all4_baselines_auroc": -0.0025,
            "lift_over_all4_baselines_win_rate": -0.033334,
            "passes": false
          },
          "-S1_roll_l1": {
            "directed_auroc": 0.488889,
            "raw_plus_auroc": 0.511111,
            "directed_win_rate": 0.433333,
            "lift_over_all4_baselines_auroc": -0.01125,
            "lift_over_all4_baselines_win_rate": -0.083334,
            "passes": false
          }
        },
        "GO_SAE_STAGNATION_GPS": false
      },
      "9B": {
        "baseline_ceiling_auroc": 0.533889,
        "baseline_ceiling_win_rate": 0.516667,
        "baselines": {
          "-B_lex_roll": {
            "directed_auroc": 0.500139,
            "raw_plus_auroc": 0.499861,
            "directed_win_rate": 0.5
          },
          "+B_ngram_rep": {
            "directed_auroc": 0.490139,
            "raw_plus_auroc": 0.490139,
            "directed_win_rate": 0.516667
          },
          "-B0": {
            "directed_auroc": 0.457778,
            "raw_plus_auroc": 0.542222,
            "directed_win_rate": 0.383333
          },
          "-B1_roll": {
            "directed_auroc": 0.533889,
            "raw_plus_auroc": 0.466111,
            "directed_win_rate": 0.45
          }
        },
        "sae_candidates": {
          "-S1_roll": {
            "directed_auroc": 0.495833,
            "raw_plus_auroc": 0.504167,
            "directed_win_rate": 0.458333,
            "lift_over_all4_baselines_auroc": -0.038056,
            "lift_over_all4_baselines_win_rate": -0.058334,
            "passes": false
          },
          "-S1_roll_l1": {
            "directed_auroc": 0.483333,
            "raw_plus_auroc": 0.516667,
            "directed_win_rate": 0.45,
            "lift_over_all4_baselines_auroc": -0.050556,
            "lift_over_all4_baselines_win_rate": -0.066667,
            "passes": false
          }
        },
        "GO_SAE_STAGNATION_GPS": false
      }
    }
  }
}
```
