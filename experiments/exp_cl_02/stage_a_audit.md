# Exp CL-02 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage & Canonical Sandbox Audit

- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)
- **Benchmark Source**: `evalplus/mbppplus` (`test` parquet SHA-256 `dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b`)
- **Frozen Dataset Bundle**: `exp_cl_02_dataset.pt` (`3,652,457` bytes, SHA-256 `56b6c1791b106d8df02129900fae8449817823b35cb06a4018424f76349ac353`)

## 1. Canonical Ground-Truth Verification & Disjoint Split Summary (`SEED = 20261210`)

- **Parquet Rows Audited**: `378` -> **`358`** unique-`entry_point` tasks passing `y_public`, `MBPP-base`, and `MBPP+` (`35x` adversarial suite) within `1.5s` (`RLIMIT_AS = 768 MB`, `n_prompt <= 320` tokens; rejections: `{'missing_entry_point': 0, 'invalid_public_assert_ast': 0, 'prompt_over_320_tokens': 0, 'canonical_failed_public_or_plus_1_5s': 15, 'duplicate_entry_point_name': 5}`).
- **`Cal_50` (`N = 50`)**: `50` unique entry points, prompt tokens min/med/max = `[97, 111.0, 204]`, fuzz probes min/med/max = `[2, 7.0, 10]`.
- **`Eval_200` (`N = 200`)**: `200` unique entry points, prompt tokens min/med/max = `[93, 116.0, 247]`, fuzz probes min/med/max = `[2, 7.0, 10]`.
- **Cross-Split Disjointness**: `task_id` overlap = **`0`**, `entry_point` overlap = **`0`**.

## 2. Pre-Registered Stage A CPU Gate Scorecard

| Gate | Verification Scope | Key Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + `inspect.signature` Anti-Leakage & Split Disjointness | Audited `{'cl02_sensors.py': 3429, 'cl02_controller.py': 2111, 'cl02_sandbox.py': 609}` AST nodes across `cl02_sensors.py`, `cl02_controller.py`, `cl02_sandbox.py`; `0` references to `canonical_solution`/`plus_input`/`base_input`/`cl02_ground_truth_eval`; `0` `task_id` or `entry_point` overlaps | **PASS** |
| **Gate A2** | `250/250` Canonical `MBPP+` Pass & Sensor Discrimination | `y_public`=`250/250 (100.0%)`, `MBPP-base`=`250/250 (100.0%)`, `MBPP+`=`250/250 (100.0%)` in `13.62s`; caught empty-list `ZeroDivisionError`, in-place mutation, & off-by-one bugs; verified natural false alarms, `1.5s` timeout, & `768 MB` memory cap | **PASS** |
| **Gate A3** | Kalman Gain + Metropolis Energy & Non-Stationary Inflation | Verified `0 = R_public < R_fuzz (0.263158) < R_spec (2.555556)`, strict `E(C_{t+1}) < E(C_t) - 1e-6` (`y_public`-fail `10^4` never overwrites `y_public`-pass), and static `y_spec`-only inflation blocked (`False`) | **PASS** |
| **Gate A4** | Eager `Gemma2ForCausalLM` CPU Dry Run & `y_spec` Budget Lock | Verified `Gemma2ForCausalLM(_attn_implementation='eager')` batched generation + NLL extraction, markdown/self-test stripping, explicit `y_spec` token charging in `Arm 3`, and `Arm 1@K*` budget lock (`72,500 >= 69,500`) | **PASS** |
