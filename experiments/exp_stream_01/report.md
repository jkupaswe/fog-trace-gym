# Exp STREAM-01 — 2D `mRoPE` Spatial KV Register & Innovation-Gated Wakeup (`Qwen2.5-VL-7B-Instruct`)

- **Primary Pre-Registered Verdict**: **`GO_INNOVATION_GATE_ONLY_KILL_INPLACE_KV`**
- **VLM & Canvas**: `Qwen/Qwen2.5-VL-7B-Instruct` (`bfloat16`, greedy `T=0.0`, `1008x560` -> `36x20=720` merged `28x28` visual KV slots)
- **Workload**: `160` 6-frame `10 FPS` micro-streams = `960` desktop frames (`80` Cohort G `ScreenSpot-v2` + `80` Cohort M `Multimodal-Mind2Web`)

## 1. Combined + Per-Cohort Grounding Accuracy & Systems Efficiency Table

| Arm | Combined Click Acc (`N=160`) | Cohort G Acc / Med L2 (`N=80`) | Cohort M Hit / Op-F1 (`N=80`) | False Wakeup (`nu=0`) | Missed (`nu=1`) | Prefill Tok / Step | Peak KV Tok | GPU Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 (Dense Stream Append, O(T))** | **`18.12%`** [`11.9%, 23.1%`] | `22.5%` / `65.8px` | `13.8%` / `1.2%` | `100.0%` | `0.0%` | `4859.8` | `5,263` | `3706.3 ms` |
| **Arm 1 (1D Collapsed Dirty-Patch Pack)** | **`11.25%`** [`6.9%, 16.2%`] | `10.0%` / `87.3px` | `12.5%` / `11.5%` | `100.0%` | `0.0%` | `1088.0` | `917` | `2788.6 ms` |
| **Arm 2 (PixelDiff + O(1) Full Overwrite)** | **`57.50%`** [`50.0%, 65.0%`] | `67.5%` / `20.5px` | `47.5%` / `11.8%` | `100.0%` | `0.0%` | `4973.8` | `931` | `3287.6 ms` |
| **Arm 3 (PixelDiff + 2D mRoPE KV Scatter)** | **`57.50%`** [`50.0%, 65.0%`] | `67.5%` / `20.4px` | `47.5%` / `10.5%` | `100.0%` | `0.0%` | `1364.5` | `931` | `3310.8 ms` |
| **Arm 4 (Innovation nu_t + 2D mRoPE KV Scatter)** | **`57.50%`** [`50.0%, 65.6%`] | `70.0%` / `20.1px` | `45.0%` / `8.6%` | `0.0%` | `2.5%` | `413.1` | `922` | `560.8 ms` |
| **Arm 4_fullframe (Innovation nu_t + Full Overwrite)** | **`56.25%`** [`48.8%, 63.7%`] | `67.5%` / `20.5px` | `45.0%` / `10.5%` | `0.0%` | `2.5%` | `807.2` | `922` | `550.8 ms` |

## 2. Localized UI Update Isolation (`|D|/N_vis <= 0.45`, `Arm 4` vs `Arm 4_fullframe`)

- **Qualifying Localized Steps**: `103/160`
- **`Arm 4` vs `Arm 4_fullframe` Localized Prefill Tokens**: `180.19` vs `781.44` (**`4.34x`** reduction; gate `>= 1.40x`)
- **`Arm 4` vs `Arm 4_fullframe` Localized End-to-End GPU Latency**: `483.97 ms` vs `487.35 ms` (**`1.01x`** speedup; gate `>= 1.25x`)

## 3. Pre-Registered Stage C Falsification Gate Evaluation

- **Kill Gate 1 (2D KV Drift Grounding Drop `<= 2.5%`)**: **`PASS`** — `Arm 4` (`57.50%`) vs `max(Arm 0=18.12%, Arm 2=57.50%)` drop = **`+0.00%`**.
- **2D `mRoPE` Preservation (`Arm 4 - Arm 1 >= +15.0%`)**: **`PASS`** — `Arm 4` minus `Arm 1` (`11.25%`) = **`+46.25%`**.
- **Macro $S_0 T$ Token & Wakeup Gate (`>=5.0x` vs `Arm 0`, `>=2.0x` vs `Arm 2`, `<=10%` FW)**: **`PASS`** — `11.77x` vs `Arm 0`, `12.04x` vs `Arm 2`, false wakeup = `0.00%`.
- **Kill Gate 2 (Occam's Razor In-Place KV vs `Arm 4_fullframe`: `>=1.40x` tok & `>=1.25x` latency)**: **`FAIL`**.
