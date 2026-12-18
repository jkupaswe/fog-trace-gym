# Exp STREAM-01 Engineering Post-Mortem: In-Place 2D `mRoPE` Spatial KV Register & Innovation-Gated Wakeup vs. Dense Frame Streaming (`Qwen2.5-VL-7B`)

**Date:** 2026-12-14  
**Seed:** `20261214` (pre-locked across dataset sampling, deterministic 6-frame stream compilation, and 1,000-bootstrap 95% CIs)  
**Backbone & Workload:** `Qwen/Qwen2.5-VL-7B-Instruct` (`bfloat16`, greedy `T=0.0`, `1008x560` -> `36x20=720` merged `28x28` visual KV slots) on `160` 6-frame `10 FPS` micro-streams (`960` desktop/web frames: `80` `OS-Copilot/ScreenSpot-v2` + `80` `osunlp/Multimodal-Mind2Web`)  
**Series Index:** [`CAMPAIGN_SYNTHESIS.md`](CAMPAIGN_SYNTHESIS.md) | [`EXP_SAE_01_04_POSTMORTEM.md`](EXP_SAE_01_04_POSTMORTEM.md) | [`EXP_CL_01_POSTMORTEM.md`](EXP_CL_01_POSTMORTEM.md) | [`EXP_CL_02_POSTMORTEM.md`](EXP_CL_02_POSTMORTEM.md) | [`EXP_BITPACK_01_POSTMORTEM.md`](EXP_BITPACK_01_POSTMORTEM.md) | [`EXP_BITPACK_02_POSTMORTEM.md`](EXP_BITPACK_02_POSTMORTEM.md) | [`EXP_SWARM_01_POSTMORTEM.md`](EXP_SWARM_01_POSTMORTEM.md) | [`EXP_PRIM_01_POSTMORTEM.md`](EXP_PRIM_01_POSTMORTEM.md) | [`EXP_SKYDIVE_01_POSTMORTEM.md`](EXP_SKYDIVE_01_POSTMORTEM.md)

---

## 1. Pre-Registered Verdict, Anti-Leakage Parity & Compute Ledger

- **Pre-Registered Verdict (Immutable):** **`GO_INNOVATION_GATE_ONLY_KILL_INPLACE_KV`** (`Kill Gate 1`, `2D mRoPE Preservation`, and `Macro S_0*T Efficiency` **PASSED**; `Kill Gate 2` Occam's-Razor hardware latency test on partial KV scatter **FAILED**).
  - **Accuracy & Clutter Suppression Wins:** `Arm 4` (`Gate_Innovation` $\nu_t$ + 2D `mRoPE` KV scatter, **`57.50%` combined**, **`70.00%` `ScreenSpot-v2`**) matched full-frame pixel-diff overwrite `Arm 2` (`57.50%`, **`0.00%` drop `<= 2.5%` Gate 1**), crushed `O(T)` dense video-stream append `Arm 0` (`18.12%`) by **`+39.38%`**, and crushed 1D coordinate-collapsed dirty-patch packing `Arm 1` (`11.25%`) by **`+46.25%`** (`>= +15.0%` gate) while suppressing **`100.0%` (`800/800`)** of $\nu_t = 0$ clutter wakeups (`11.77x` fewer prefill tokens than `Arm 0`; `12.04x` fewer than `Arm 2`).
  - **Occam's-Razor Hardware Kill on Partial Python KV Scatter (`Kill Gate 2`):** On the `103 / 160` localized UI transitions (`|D|/N_vis <= 0.45`), `Arm 4` cut LLM prefill tokens **`4.34x`** vs. `Arm 4_fullframe` (`180.19` vs. `781.44` tok, passing `>= 1.40x`), **but** end-to-end A100 wall-clock speedup was **`1.007x`** (`483.97 ms` vs. `487.35 ms`, failing `>= 1.25x`; `560.78 ms` vs. `550.81 ms` across all `160` streams). **`Arm 4_fullframe` (`Gate_Innovation` + `O(1)` 1-frame snapshot overwrite) captures `100%` of the `5.97x–6.73x` end-to-end speedup with zero custom layer hooks.**
- **Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage & 3D `mRoPE` Equivalence Gates:**
  - Python `ast` + `inspect.signature` audit across `4,583` AST nodes and `13` callables in [`stream01_kv_register.py`](exp_stream_01/stream01_kv_register.py) verified **`0`** references to `target_bbox`, `pos_candidates`, `gold_operation`, `gold_bbox`, `gold_op`, or `gold_value`.
  - Full-register in-place KV overwrite matched native Hugging Face `Qwen2_5_VLForConditionalGeneration` 3D `mRoPE` logits to **`max_abs_diff = 2.4e-7` (`< 1e-5`)** on CPU (`0.0000000` GPU patchifier parity), ran `0` LLM layers at `|D| = 0`, and held KV cache length strictly `O(1)` (`115` tok) across `6` sequential partial updates with automatic 4-step staleness refresh. Local cache used `354.37 MB` (`< 1.5 GB` cap).
- **Verda Compute & Zero-Orphan Teardown (`<= $1.00` Settled, `0` Orphans):**
  - Completed `1A100.22V` (`80GB` Spot, `FIN-01`, `$1.3064/hr`, Peak VRAM `15.854 GiB`): **`43.75 min`** (`2,624.78s` VM wall; `2,469.74s` GPU runner) = **`$0.9525` prorated compute** (`$1.0280` cumulative prorated incl. `$0.0755` `3.47-min` `transformers 5.x` Triton Hub-kernel boot abort fixed via `USE_HUB_KERNELS=OFF`). Settled Verda balance moved from `$16.72957` -> **`$15.73413 USD`** (**`$0.9954` net settled spend**). Post-teardown verified **`0` active VMs, `0` volumes, `$0.0000/hr` burn**.

---

## 2. 6-Arm Accuracy, Clutter-Suppression & Latency Scorecard

### 2.1 Combined (`N = 160`) & Per-Cohort Grounding Accuracy and Systems Telemetry (`960` Streamed Frames)

| Arm | Combined Click Acc [95% CI] | Cohort G `ScreenSpot-v2` Acc / Med L2 (`N=80`) | Cohort M `Mind2Web` Hit / Op-F1 (`N=80`) | False Wakeup ($\nu_t=0$) | Missed ($\nu_t=1$) | Prefill Tok / Step (Total) | Peak KV Tok | GPU Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0` (Dense Video Append, `O(T)`)** | **`18.12%`** [`11.9%, 23.1%`] | `22.50%` / `65.8px` | `13.75%` / `1.25%` | `100.0%` (`800/800`) | `0.00%` | `4,859.8` (`777,570`) | `5,263` | `3,706.3 ms` |
| **`Arm 1` (1D Collapsed Dirty-Patch Pack)** | **`11.25%`** [`6.9%, 16.2%`] | `10.00%` / `87.3px` | `12.50%` / `11.46%` | `100.0%` (`800/800`) | `0.00%` | `1,088.0` (`174,079`) | `917` | `2,788.6 ms` |
| **`Arm 2` (`Gate_PixelDiff` + `O(1)` Overwrite)** | **`57.50%`** [`50.0%, 65.0%`] | `67.50%` / `20.5px` | `47.50%` / `11.76%` | `100.0%` (`800/800`) | `0.00%` | `4,973.8` (`795,810`) | `931` | `3,287.6 ms` |
| **`Arm 3` (`Gate_PixelDiff` + 2D KV Scatter)** | **`57.50%`** [`50.0%, 65.0%`] | `67.50%` / `20.4px` | `47.50%` / `10.51%` | `100.0%` (`800/800`) | `0.00%` | `1,364.5` (`218,313`) | `931` | `3,310.8 ms` |
| **`Arm 4` (`Gate_Innovation` + 2D KV Scatter)** | **`57.50%`** [`50.0%, 65.6%`] | **`70.00%`** / **`20.1px`** | `45.00%` / `8.63%` | **`0.00%`** (`0/800`) | `2.50%` (`4/160`) | **`413.1`** (`66,089`) | **`922`** | **`560.8 ms`** |
| **`Arm 4_fullframe` (`Gate_Innovation` + Overwrite)** | **`56.25%`** [`48.8%, 63.7%`] | `67.50%` / `20.5px` | `45.00%` / `10.51%` | **`0.00%`** (`0/800`) | `2.50%` (`4/160`) | `807.2` (`129,157`) | **`922`** | **`550.8 ms`** |

### 2.2 Amdahl's-Law Latency Decomposition on Localized UI Updates (`N = 103` Steps with `|D|/N_vis <= 0.45`)

| Arm (`N = 103` Localized Steps: `80` G + `23` M) | Click Acc [95% CI] | Prefill Tok / Step | ViT Encode (`ms`) | LLM Prefill (`ms`) | LLM Decode (`ms`) | `ViT + Decode` Floor | Total Latency (`ms/step`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm 0` (`O(T)` Dense Stream Append)** | `24.27%` [`16.5%, 33.0%`] | `4,777.22` | `653.77` | `623.75` | `1,992.74` | `80.80%` | `3,275.25 ms` |
| **`Arm 2` (`Gate_PixelDiff` + Full Overwrite)** | `64.08%` [`54.4%, 73.8%`] | `4,891.22` | `657.78` | `355.08` | `1,947.51` | `87.42%` | `2,980.03 ms` |
| **`Arm 4` (`Gate_Innovation` + 2D KV Scatter)** | **`64.08%`** [`54.4%, 73.8%`] | **`180.19`** (`4.34x` < `4_ff`) | `104.99` | **`54.44`** | `308.51` | **`85.44%`** | **`483.97 ms`** (`1.007x` vs `4_ff`) |
| **`Arm 4_fullframe` (`Gate_Innovation` + Overwrite)** | `62.14%` [`52.4%, 71.8%`] | `781.44` | `105.79` | `56.74` | `307.85` | `84.88%` | `487.35 ms` |

---

## 3. Mechanistic & Systems Findings

### 3.1 `$0` External $S_0 T \to \nu_t$ Innovation Transduction Eliminates `100%` of Clutter Wakeups
- Raw pixel-diff gating (`Gate_PixelDiff` in `Arm 2` / `Arm 3`) woke the `7B` VLM on **`800 / 800` (`100.0%`)** non-causal desktop frames (`F_1..F_2` ego-motion cursor transit, `F_3..F_4` `32x32` loading spinners & peripheral ticker banners, `F_6` `2x16` blinking text carets), burning `2,788–3,311 ms/step`.
- Subtracting the commanded ego-cursor bounding box and gating on interactive DOM/AX structural hash shifts or large masked structural area (`Gate_Innovation` in [`stream01_kv_register.py`](exp_stream_01/stream01_kv_register.py)) suppressed **`800 / 800` (`0.00%` false wakeups)** while waking on `156 / 160` (`97.50%`, `4` subtle static-HTML Mind2Web misses) genuine UI state transitions—cutting prefill tokens **`11.77x–12.04x`** (`27.59x` on `ScreenSpot-v2`: `4,811.3 -> 174.4`) and delivering a **`5.97x–6.73x` end-to-end GPU speedup** (`3,287.6 / 3,706.3 ms -> 550.8 ms/step`).

### 3.2 `O(T)` Stale-KV Cross-Attention Dilution vs. Locked 2D `mRoPE` Spatial Memory
- **Why Dense Video Streaming Fails on Interactive GUIs (`Arm 0 = 18.12%`):** Appending `F_1..F_4` ahead of `F_5` leaves `3,600` stale pre-transition visual KV slots competing `5 : 1` against `720` live `F_5` slots (`Peak KV = 5,263`). On `M_017_jetblue_s1` ([`decoded_stream_traces.json`](exp_stream_01/decoded_stream_traces.json)), `Arm 0` spent `4,600.4 ms` (`5,040` prefill tok) only to repeat the stale history action `SELECT(238,281,"SALT LAKE CITY")` (`Op-F1 = 0.0`), whereas `Arm 4` / `Arm 4_fullframe` slept `F_1..F_4` & `F_6` and emitted `TYPE(390,275,"Paris")` (`Op-F1 = 1.0`) in `519.1 ms` (`237` tok).
- **Why 2D `mRoPE` Slots Cannot Be Collapsed (`Arm 1 = 11.25%` vs. `Arm 4 = 57.50%`):** Packing only dirty patches at 1D contiguous IDs strips both stationary spatial anchors and `(h_D, w_D)` screen offsets (`10.00%` on `ScreenSpot-v2`). Conversely, scattering dirty embeddings `E_D` in place at locked `(t_reg, h_D, w_D)` coordinates (`Arm 4`) caused **`0.00%` mid-layer KV-drift loss** (`70.00%` on `ScreenSpot-v2`, `+2.50%` above `Arm 2`/`Arm 4_fullframe`).

### 3.3 Amdahl's-Law Analysis of In-Place KV Scatter & the `4K` Triton Crossover Regime
- At `1008x560` (`N_vis = 720`), `Arm 4`'s `4.34x` prefill reduction (`180.19` vs. `781.44` tok) saved only `2.30 ms` of prefill time (`54.44 ms` vs. `56.74 ms`): (1) `Qwen2.5-VL`'s ViT contains `4` full global-attention layers requiring full-frame ViT execution (`105.0 ms`) plus `308.5 ms` of autoregressive decoding (**`85.44%` Amdahl floor**), and (2) one fused `781`-token cuBLAS/Flash-SDPA kernel saturates A100 tensor cores as fast as 28 sequential Python index-select/scatter layer hooks.
- **Architectural Prescription:** Use **`Arm 4_fullframe`** (`$0` `Gate_Innovation` + standard `O(1)` 1-frame overwrite + `<24`-tok action tape) immediately in `vLLM`/`SGLang`. Reserve partial 2D KV scatter strictly for **`4K` multi-monitor canvases (`N_vis >= 3,600–5,000`)** paired with purely windowed ViT tile skipping and a single fused C++/Triton paged-KV scatter kernel.

---

## 4. Artifact Index (`experiments/exp_stream_01/`)

- **6-Frame `10 FPS` Clutter Compiler, 2D `mRoPE` KV Register & Scoring:** [`stream01_compiler.py`](exp_stream_01/stream01_compiler.py), [`stream01_kv_register.py`](exp_stream_01/stream01_kv_register.py), [`stream01_scoring.py`](exp_stream_01/stream01_scoring.py), [`test_exp_stream_01_cpu.py`](exp_stream_01/test_exp_stream_01_cpu.py)
- **Stage A Dataset Builder, Stage B GPU Runner & Verda MCP Auto-Teardown:** [`stage_a_prepare_stream01.py`](exp_stream_01/stage_a_prepare_stream01.py), [`run_exp_stream_01_gpu.py`](exp_stream_01/run_exp_stream_01_gpu.py), [`orchestrate_verda_stage_b_stream01.py`](exp_stream_01/orchestrate_verda_stage_b_stream01.py), [`run_stage_b_stream01_with_trap.sh`](exp_stream_01/run_stage_b_stream01_with_trap.sh)
- **Immutable Pre-Registered Deliverables & Decoded Traces:** [`manifest.json`](exp_stream_01/manifest.json), [`stage_a_audit.md`](exp_stream_01/stage_a_audit.md), [`per_step_metrics.csv`](exp_stream_01/per_step_metrics.csv), [`decoded_stream_traces.json`](exp_stream_01/decoded_stream_traces.json), [`results.json`](exp_stream_01/results.json), [`report.md`](exp_stream_01/report.md), [`stage_b_billing.json`](exp_stream_01/stage_b_billing.json)
