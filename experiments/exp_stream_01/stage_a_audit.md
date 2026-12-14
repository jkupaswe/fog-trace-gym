# Exp STREAM-01 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage, `mRoPE` KV-Scatter & Clutter Audit

- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)
- **Target VLM**: `Qwen/Qwen2.5-VL-7B-Instruct` (HTTP 206 range verified: `{'config.json': 206, 'preprocessor_config.json': 206, 'model.safetensors.index.json': 206}`)
- **Standardized Canvas & Register Grid**: `1008x560` -> `36x20=720` merged `28x28` `mRoPE` visual KV slots (`160` 6-frame streams = `960` desktop frames)
- **Local Disk Hygiene**: `354.37 MB` (`< 1,536 MB` cap); frozen bundle `exp_stream_01_bundle.pt` (`127,872,571` bytes, SHA-256 `eae1aea1e489f5d3295827ed8b19422a0d6e9790329bd9ff2ca63948690fbb3f`)

## 1. Frozen Public Evaluation Cohorts (`SEED = 20261214`)

- **Cohort G (`OS-Copilot/ScreenSpot-v2`, `N_G = 80`)**: `40` `icon` + `40` `text` (`40` desktop, `40` web); `F_5` `1`-halo dirty fraction min/med/max = `[0.0556, 0.1361, 0.2639]` (`80/80` localized `<= 45%`).
- **Cohort M (`osunlp/Multimodal-Mind2Web`, `N_M = 80`)**: `34` multi-step tasks (`>= 25`), ops = `{'CLICK': 67, 'TYPE': 12, 'SELECT': 1}`, native DOM interactive hash shifts = `73/80`; `F_5` `1`-halo dirty fraction min/med/max = `[0.0167, 0.8958, 1.0]` (`23/80` localized `<= 45%`).

## 2. Pre-Registered Stage A CPU Gate Scorecard

| Gate | Verification Scope | Key Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + `inspect.signature` Zero-Leakage Audit | Audited `4583` AST nodes & `13` callables in `stream01_kv_register.py`; `0` references to `['target_bbox', 'pos_candidates', 'gold_operation', 'gold_bbox', 'gold_op', 'gold_value']` | **PASS** |
| **Gate A2** | `100%`-Dirty HF Logit Equivalence & `O(1)` `mRoPE` KV Scatter | 3-layer `Qwen2_5_VL` (`N_vis=100`): full-scatter vs HF `model(...)` max logit diff = **`2.4e-07`** (`< 1e-5`); `|D|=0` runs `0` layers; `6x` `|D|=12/100` updates keep `KV len = [115, 115, 115, 115, 115, 115]` (`O(1)`) & 2D `(t,h,w)` = `[(15, 15, 22), (15, 15, 23)]` | **PASS** |
| **Gate A3** | `Arm 1` 1D Coordinate-Collapse vs `Arm 3/4` 2D Preservation | `Arm 1` packs `12` tokens at 1D `[(15, 15, 15), (26, 26, 26)]` (stripping `(h, w)`); `Arm 3/4` preserves `[(15, 22, 21), (15, 24, 24)]` | **PASS** |
| **Gate A4** | `$S_0 T$` Clutter vs. Causal Innovation Wakeup Gate | 5-stream test: `Gate_PixelDiff` wakes `30/30` (`100%` false wakeups), `Gate_Innovation` wakes `5/30` (`0.0%` false wakeups, `0.0%` missed); full `160`-stream pre-audit: false wakeups = `0.00%`, missed = `2.50%` | **PASS** |
