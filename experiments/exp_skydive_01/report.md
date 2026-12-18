# Exp SKYDIVE-01 — Live-Observability & KV-Cache Falsification Report

- **Pre-Registered Verdict**: **`NO_GO_CLI_CODER_SUFFICES_OBSERVABILITY_OVERHEAD`**
- **Timestamp (UTC)**: `2026-12-18T02:29:04.067020+00:00`
- **Hardware**: `NVIDIA A100-SXM4-80GB` (`79.25 GiB`, co-resident allocated `29.631 GiB`)
- **Models**: Coder `Qwen/Qwen2.5-Coder-7B-Instruct` + VLM `Qwen/Qwen2.5-VL-7B-Instruct` (`bfloat16`, `sdpa`, `T = 0.0`, `max_repair_rounds = 3`)
- **Benchmark**: `N = 32` (`8` Stratum A Backend Controls + `24` Stratum B World-Coupled Live Bugs across `B1` UI Hit-Test, `B2` Multi-Pane/CORS, `B3` Temporal PTY Stalls; `160` total live episodes)
- **Wall Runtime**: `2825.37 s` (`47.09 min`)

## 1. Overall & Stratum Solve-Rate Scorecard (`HeldOut_Pass@1 %` [95% Bootstrap CI])

| Arm | Overall (`N=32`) | Stratum A (`8` Controls) | Stratum B (`24` World) | `B1` UI (`8`) | `B2` Multi-Pane (`8`) | `B3` Stall (`8`) |
|---|---:|---:|---:|---:|---:|---:|
| `Arm_0_CLI_Coder_OOB` | **68.75%** (`22/32`) `[53.1, 84.4]` | 100.00% (`8/8`) | **58.33%** (`14/24`) `[37.5, 75.0]` | 37.50% (`3/8`) | 62.50% (`5/8`) | 75.00% (`6/8`) |
| `Arm_1_Static_Camera_VLM` | **71.88%** (`23/32`) `[56.2, 87.5]` | 100.00% (`8/8`) | **62.50%** (`15/24`) `[41.7, 83.3]` | 62.50% (`5/8`) | 50.00% (`4/8`) | 75.00% (`6/8`) |
| `Arm_2_Continuous_Stream_VLM` | **75.00%** (`24/32`) `[59.4, 87.5]` | 100.00% (`8/8`) | **66.67%** (`16/24`) `[45.8, 83.3]` | 75.00% (`6/8`) | 62.50% (`5/8`) | 62.50% (`5/8`) |
| `Arm_3_InnovGated_VLM_SQLite` | **62.50%** (`20/32`) `[43.8, 78.1]` | 100.00% (`8/8`) | **50.00%** (`12/24`) `[29.2, 66.7]` | 37.50% (`3/8`) | 50.00% (`4/8`) | 62.50% (`5/8`) |
| `Arm_4_ZeroVLM_Delta_SQLite` | **68.75%** (`22/32`) `[53.1, 84.4]` | 100.00% (`8/8`) | **58.33%** (`14/24`) `[37.5, 75.0]` | 62.50% (`5/8`) | 62.50% (`5/8`) | 50.00% (`4/8`) |

## 2. KV-Cache Footprint, Token Tax & Critical-Path Latency (`N = 32` Mean/Episode)

| Arm | Cum. KV Prefill Tok (`VLM Vis` + `VLM Txt` + `Coder`) | KV Cut vs `Arm 2` | Mean Peak KV (`MiB`) | Cum. KV (`MiB-Turns`) | `KV_Efficiency_Yield` (`/10k tok`) | Mean `T_crit_ms` | `B3` Hang Interrupt (`ms`) | Stratum A UI False Alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Arm_0_CLI_Coder_OOB` | **1370.2** (`0.0` + `0.0` + `1370.2`) | `+74.78%` | `77.71` | `87.66` | **5.0177** | `10275.8` | `6027.0` (`1.00x`) | `0.0%` |
| `Arm_1_Static_Camera_VLM` | **2126.7** (`570.0` + `115.3` + `1441.4`) | `+60.86%` | `82.50` | `135.34` | **3.3796** | `13755.0` | `6025.1` (`1.00x`) | `0.0%` |
| `Arm_2_Continuous_Stream_VLM` | **5433.2** (`3000.0` + `265.8` + `2167.3`) | `+0.00%` | `128.60` | `335.81` | **1.3804** | `22198.0` | `1540.7` (`3.91x`) | `0.0%` |
| `Arm_3_InnovGated_VLM_SQLite` | **2165.1** (`255.0` + `75.1` + `1834.9`) | `+60.15%` | `82.09` | `138.75` | **2.8868** | `13080.1` | `1571.6` (`3.83x`) | `0.0%` |
| `Arm_4_ZeroVLM_Delta_SQLite` | **2297.5** (`0.0` + `0.0` + `2297.5`) | `+57.71%` | `91.65` | `145.77` | **2.9923** | `12364.5` | `1320.8` (`4.56x`) | `0.0%` |

## 3. Paired 1,000-Bootstrap Contrasts (`HeldOut_Pass@1` Delta % [95% CI])

| Contrast | Overall (`N=32`) | Stratum A (`N=8`) | Stratum B (`N=24`) |
|---|---:|---:|---:|
| `Arm_4_vs_Arm_0` | `+0.00%` `[-15.62, +15.62]` | `+0.00%` `[+0.00, +0.00]` | **+0.00%** `[-20.83, +20.83]` |
| `Arm_3_vs_Arm_0` | `-6.25%` `[-15.62, +0.00]` | `+0.00%` `[+0.00, +0.00]` | **-8.33%** `[-20.83, +0.00]` |
| `Arm_2_vs_Arm_0` | `+6.25%` `[-6.25, +18.75]` | `+0.00%` `[+0.00, +0.00]` | **+8.33%** `[-8.33, +25.00]` |
| `Arm_1_vs_Arm_0` | `+3.12%` `[-6.25, +15.62]` | `+0.00%` `[+0.00, +0.00]` | **+4.17%** `[-8.33, +20.83]` |
| `Arm_4_vs_Arm_2` | `-6.25%` `[-18.75, +6.25]` | `+0.00%` `[+0.00, +0.00]` | **-8.33%** `[-25.00, +8.33]` |
| `Arm_4_vs_Arm_3` | `+6.25%` `[-6.25, +18.75]` | `+0.00%` `[+0.00, +0.00]` | **+8.33%** `[-8.33, +25.00]` |
| `Arm_3_vs_Arm_4` | `-6.25%` `[-18.75, +3.12]` | `+0.00%` `[+0.00, +0.00]` | **-8.33%** `[-25.00, +8.33]` |

## 4. Verdict Gate Evaluation

```json
{
  "verdict": "NO_GO_CLI_CODER_SUFFICES_OBSERVABILITY_OVERHEAD",
  "gates": {
    "arm4_beats_arm0_stratum_b_ge_20p83_ci_pos": false,
    "arm3_beats_arm0_stratum_b_ge_20p83_ci_pos": false,
    "arm2_beats_arm0_stratum_b_ge_20p83_ci_pos": false,
    "arm4_stratum_a_parity_ge_neg12p5": true,
    "arm4_matches_arm2_stratum_b_ge_neg4p17": false,
    "arm4_matches_arm3_stratum_b_ge_neg4p17": true,
    "arm4_kv_prefill_reduction_vs_arm2_ge_50pct": true,
    "arm4_zero_stratum_a_false_alarms": true,
    "arm3_kv_prefill_reduction_vs_arm2_ge_35pct": true,
    "arm3_beats_arm4_stratum_b_ge_8p33": false,
    "any_live_stream_wins_b_and_2x_hang_cut": false
  }
}
```

## 5. Selected Verbatim Trace Index (`decoded_skydive_traces.json`)

- **`trace_1_stratum_a_kv_silence`**: `A_01` (*1-Indexed Pagination Off-By-One Slice*, `A_Backend`)
- **`trace_2_stratum_b1_css_click_occlusion`**: `B1_03` (*CSS Translate Pushing Fixed Checkout Bar Off 1280x720 Viewport*, `B1_UI_HitTest`)
- **`trace_3_stratum_b2_multipane_daemon_cors`**: `B2_04` (*Async Worker KeyError in Pane B After 202 Accepted Enqueue*, `B2_MultiPane_CORS`)
- **`trace_4_stratum_b3_temporal_pty_stall_interrupt`**: `B3_04` (*Infinite Retry Loop on Misspelled Config Key max_retires*, `B3_Temporal_Stall`)
