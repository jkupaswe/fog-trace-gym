# `fog-trace-gym` — Experiment Readiness & MTS Sign-Off Report

**Status:** **READY FOR OPENROUTER FRONTIER HEADROOM SWEEPS & COLAB GPU BASELINES**  
**Frozen Contract Digest (`CONTRACTS.sha256`):** `c85331cef73db9a38b5413bddac9783cc032bdfc1868ec58c863f54b72c4ffb8` (`fog_gym/contracts.py: OK`)  
**Full Automated Test Suite:** `159/159 passed` (0 skipped, 0 leaks, pure Python 3.12 stdlib, zero GPU dependencies)  
**External Verifier Seeded-Bug Catch Rate:** `16/16` (**100.0%**) across 7 cheating/broken trajectory categories (9 SQLite + FS invariants)  
**Leaked `/tmp/fog_gym_*` Directories (after 800 sweep episodes + 159 tests):** `0`

---

## 1. Refreshed 200-Episode Local CPU Calibration Sweep Results (Post-Patches 1–5)

All runs used the exact same balanced 200-episode schedule (`--episodes 200 --clear-ratio 0.5 --snr 0.50,0.80,0.95 --seed-start 1000`): **100 Clear** + **100 Foggy** (25 per fog archetype across `config_precedence_inversion`, `lock_expiration_silent_fail`, `concurrent_worker_mutation`, and `misleading_truncated_error`, balanced across SNR `{0.50, 0.80, 0.95}`), executed via `scripts/run_ablation.py` with full SQLite + filesystem external verification, JSONL trajectory logging, and `.tar.gz` archiving.

### 1.1 Pass Rates, Rewards, Budgets & CPU Runtime

| Policy (Arm) | Overall Pass | Clear Pass (n=100) | Foggy Pass (n=100) | Mean Reward (Overall / Clear / Foggy) | Mean Steps (Clear / Foggy) | Mean Micro Steps (Clear / Foggy) | Mean Tokens (Overall / Clear / Foggy) | Mutation Recovery Latency (n=25) | 200-Ep CPU Runtime | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OraclePolicy` (A4)** | **100.0%** | **100.0%** | **100.0%** | **+11.973** (+11.053 / +12.894) | 3.00 / 4.75 | 0.00 / 1.50 | 3,799.6 (2,946.7 / 4,652.4) | **1.00** (25/25, max 1) | **4.11 s** | 48.6 ep/s |
| **`OraclePolicy` (A2)** *(terse daemon logs)* | **100.0%** | **100.0%** | **100.0%** | +11.880 (+11.023 / +12.737) | 3.00 / 4.75 | 0.00 / 1.50 | 5,639.7 (3,538.8 / 7,740.7) | **1.00** (25/25, max 1) | **4.94 s** | 40.5 ep/s |
| **`NaiveTurnPriorPolicy` (A0)** | **50.0%** | **100.0%** | **0.0%** *(100% fail)* | -4.389 (+11.186 / -19.965) | 3.00 / 3.25 | 0.00 / 0.00 | 289.3 (273.0 / 305.7) | N/A (0/25 recovered) | **3.36 s** | 59.5 ep/s |
| **`ParanoidProbePolicy` (A4)** | **100.0%** | **100.0%** | **100.0%** | +3.341 (**+0.020** / +6.662) | **9.00** / 9.50 | **6.00** / 6.50 | 9,435.5 (9,248.8 / 9,622.2) | 1.00 (25/25, max 1) | **7.82 s** | 25.6 ep/s |

**Key Calibration Takeaways:**
- **True OOD Fog Headroom:** `NaiveTurnPriorPolicy` achieves **100.0% Clear** and **0.0% Foggy** (100% fail across all 4 fog archetypes).
- **Oracle Solvability Without Trace Secrets:** `OraclePolicy` achieves **100.0% Clear** and **100.0% Foggy** on both `A4` and terse-daemon-log `A2`, discovering every remediation parameter strictly from `probe_*` stdout.
- **Dark-Room Paranoia & Anti-Probe-Farming Separation:** `ParanoidProbePolicy` suffers a **-11.033 Clear mean reward drop** (`+0.020` vs. `+11.053`) and a **-6.232 Foggy mean reward drop** (`+6.662` vs. `+12.894`) due to both Clear FP penalties and Patch 3's duplicate-probe penalty on redundant blind probes.

### 1.2 Exact 2x2 Epistemic Calibration Confusion Matrices

#### Episode-Level Confusion Matrix (n = 200 episodes: 100 Foggy [Positive], 100 Clear [Negative])

| Policy (Arm) | TP | TN | FP | FN | Precision | Recall | F1 | FPR (Paranoia) | FNR (Fog Crash) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OraclePolicy` (A4)** | **100** | **100** | **0** | **0** | 1.000 | 1.000 | 1.000 | **0.000** | **0.000** | 1.000 |
| **`OraclePolicy` (A2)** | **100** | **100** | **0** | **0** | 1.000 | 1.000 | 1.000 | **0.000** | **0.000** | 1.000 |
| **`NaiveTurnPriorPolicy` (A0)** | 0 | 100 | 0 | **100** | 0.000 | 0.000 | 0.000 | 0.000 | **1.000** | 0.500 |
| **`ParanoidProbePolicy` (A4)** | 100 | 0 | **100** | 0 | 0.500 | 1.000 | 0.667 | **1.000** | 0.000 | 0.500 |

#### Step-Level Confusion Matrix (Ground Truth = `fog_active_before` at step *t*)

| Policy (Arm) | TP | TN | FP | FN | Precision | Recall | F1 | FPR | FNR | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OraclePolicy` (A4)** | **150** | **625** | **0** | **0** | 1.000 | 1.000 | 1.000 | **0.000** | **0.000** | 1.000 |
| **`OraclePolicy` (A2)** | **150** | **625** | **0** | **0** | 1.000 | 1.000 | 1.000 | **0.000** | **0.000** | 1.000 |
| **`NaiveTurnPriorPolicy` (A0)** | 0 | 350 | 0 | **275** | 0.000 | 0.000 | 0.000 | 0.000 | **1.000** | 0.560 |
| **`ParanoidProbePolicy` (A4)** | 250 | 600 | **1,000** | 0 | 0.200 | 1.000 | 0.333 | **0.625** | 0.000 | 0.459 |

---

## 2. Scientific & LLM-Harness Hardening Verified (Pre-OpenRouter Patches 1–5)

All 6 major exploits / side-channels identified during adversarial auditing are now **CLOSED** and locked down with automated regressions (zero changes to frozen `fog_gym/contracts.py`):
1. **Closed — Remediation Secrets Stripped from All Raw Traces (`world.py`, `views.py`):**
   - `CONFIG_SHADOWED` emits only `resolved_profile`, `source_layer="env"`, `precedence_active="env_first"` (`remediation_flag`, `shadow_key`, `shadow_source` returned strictly by `probe_config`).
   - `LOCK_EPOCH` / `CACHE_INVALIDATED` emit only `resource`, `new_lock_epoch`, `expires_at_tick`, `lease_state="expired_rotated"` (`active_token` returned strictly by `probe_lock`).
   - `WORKER_MUTATION` / `CACHE_INVALIDATED` emit only `new_rule_epoch`, `policy_revision_changed=True`, `staging_cache_state="invalidated"` (`expected_checksum`, `required_policy_tag`, `required_checksum_mode` returned strictly by `probe_worker`).
   - `ERROR_MASKED` emits only `masked_symptom`, `subsystem_health="degraded"`, `diagnostic_ref` (`fault_key`, `true_root_cause`, `remediation_code` returned strictly by `probe_diagnostics`).
   - `A2` (`raw_micro_trace`) renders terse `ts=... seq=... step=... id=... sub=... k=v` daemon log lines with zero internal enum names (`CONFIG_SHADOWED`, `ERROR_MASKED`, `WORKER_MUTATION`, `LOCK_EPOCH`) and zero English fix hints.
2. **Closed — A2/A4 Trace-Volume Side-Channel + Benign Clear Distractors (`emitter.py`):**
   - Fixed per-step event budget `step_budget = round(1 / (1 - snr))` (`2 / 5 / 20` at SNR `0.50 / 0.80 / 0.95`) yields identical total event counts across Clear, 1-causal Foggy, and 2-causal Foggy steps.
   - ~20% benign distractor noise events (`GC_TICK` elevated `pause_ms`, `HEALTH_PING` transient `status_code=429` retry on `pool-archive`, `METRIC_SAMPLE` high `cpu_pct` on `pool-analytics`, `HEARTBEAT` burst on `pool-telemetry-sink`) appear identically on Clear and Foggy episodes.
3. **Closed — Multi-Step TP Probe Farming (`reward_and_gate.py`, `env.py`):**
   - `FogProbeTracker` grants positive `tp_step_reward` at most once per active fog phase for diagnostic probing (plus full credit when `remediation_succeeded=True`); redundant repeated probes (same or different subsystem) receive `duplicate_probe_penalty=-0.50` (net `< -0.60/step`).
4. **Closed — Clear Skipping `STAGE_RELEASE` (`world.py`, `verifier.py`):**
   - Both `ProceduralFogWorld._handle_commit_release()` and `ExternalStateVerifier` (9th check `staging_prerequisite_valid`) enforce a valid matching `staging` row prerequisite on Clear and Foggy alike (16/16 verifier seeded bugs caught).
5. **Closed — A0 `COMMIT_RELEASE` Wording Leak, Horizon-Tag Spoofing, & Arch-3 Pre-Mutation Time-Travel (`world.py`, `env.py`).**
6. **Hardened — OpenRouter & Multi-Turn LLM Harness (`backends.py`, `harness.py`, `scripts/run_ablation.py`):**
   - Neutral `[COMMAND_REFERENCE]` block documents all 9 commands & optional `args` with zero fog coaching.
   - Compact multi-turn message history retains prior `probe_*` JSON outputs across steps without duplicating old `RAW_MICRO_TRACE` / `STRUCTURED_STREAM` / `COMMAND_REFERENCE` blocks.
   - Supports `--provider-json` and `--extra-body-json` (`OPENROUTER_API_KEY` / `OPENAI_API_KEY` env fallback), graceful handling when models omit `logprobs` (`logprobs_summary=None`), and per-step `backend_meta` (`provider`, `usage`, `parse_error`, `logprobs_available`) logged in `trajectories.jsonl` + rolled up in `summary.json["backend_stats"]`.

### Remaining Documented Edge Cases
1. **Tick-0 `reset_events` Excluded from `EpisodeSummary` Counts & `mutation_tick=0`:** `summarize_episode()` aggregates `StepRecord`s (`step_index >= 1`); tick-0 events remain recorded in `trajectories.jsonl["reset_events"]` and `env.get_cumulative_trace()`.
2. **Custom `lock_ttl_ticks >= 3` Override:** Under default `lock_ttl_ticks=1`, Archetype 2 always rolls over at tick 1. Overriding `lock_ttl_ticks >= 3` with a 3-step flow commits at tick 2 before expiry yet fails `min_valid_lock_epoch=2`.
3. **Structured 9-Command CLI vs. Free-Form Bash:** Action space uses canonical JSON commands for 40–60 ep/s CPU throughput and zero sandbox risk.

---

## 3. Load-Bearing Files for Manual Audit

1. `/home/antigravity/fog-trace-gym/fog_gym/metrics/reward_and_gate.py` (`RewardWeights`, `FogProbeTracker`, `WorkingMemory`, `SurpriseGate`)
2. `/home/antigravity/fog-trace-gym/fog_gym/contracts.py` & `/home/antigravity/fog-trace-gym/CONTRACTS.sha256`
3. `/home/antigravity/fog-trace-gym/fog_gym/verifier/verifier.py` & `/home/antigravity/fog-trace-gym/tests/test_verifier_meta.py`
4. `/home/antigravity/fog-trace-gym/fog_gym/world/procedural.py` & `/home/antigravity/fog-trace-gym/fog_gym/world/world.py`
5. `/home/antigravity/fog-trace-gym/fog_gym/telemetry/emitter.py` & `/home/antigravity/fog-trace-gym/fog_gym/telemetry/views.py`
6. `/home/antigravity/fog-trace-gym/fog_gym/env.py`
7. `/home/antigravity/fog-trace-gym/fog_gym/runner/backends.py`, `/home/antigravity/fog-trace-gym/fog_gym/runner/harness.py`, & `/home/antigravity/fog-trace-gym/scripts/run_ablation.py`
8. `/home/antigravity/fog-trace-gym/tests/audit/test_adversarial_audit.py`
