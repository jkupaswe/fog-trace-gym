# MemFog — Antigravity Engineering & Experiment Harness

This document defines the mandatory invariants (**`R1`–`R8`**), locked seed partition registry, and **6-Step Task Lifecycle** governing all code changes, CPU verifications, GPU runs, and backlog updates in `fog-trace-gym`.

The repository mirror of Tab 2 (`Ambitious Swings Backlog`) lives at [`docs/backlog.csv`](backlog.csv) and is managed via [`scripts/backlog_sync.py`](../scripts/backlog_sync.py).

---

## 1. Hard Invariants (`R1`–`R8`)

| Rule | Name | Mandatory Enforcement |
| :--- | :--- | :--- |
| **`R1`** | **Immutable Core** | **Never modify** any file under `fog_gym/` or `CONTRACTS.sha256`. Before every commit and every GPU launch, verify `sha256sum -c CONTRACTS.sha256` prints `fog_gym/contracts.py: OK` and `git diff --stat fog_gym/` is empty. All new code lives exclusively in `a4_memory/`, `scripts/`, `eval_adapters/`, `docs/`, and `tests/`. |
| **`R2`** | **Strict Seed Disjointness** | Hard-assert `0` overlap between all training/calibration splits and all locked evaluation/reserved splits (see Section 2). Never tune thresholds, priors, scalers, LoRA weights, or RLVR valves on eval seeds. |
| **`R3`** | **Zero Length Shortcuts** | Strictly exclude `log_num_tokens`, `num_tokens`, and `peak_to_med_power` from all intra-line spectral, sliding-window STFT, and synaptic-valve feature vectors. |
| **`R4`** | **Frozen Sensory Prior** | Whenever PEFT LoRA weights are loaded on the shared LLM, execute every sensory NLL forward pass inside `with model.disable_adapter():` so policy updates never shift the frozen sensory surprise distribution. |
| **`R5`** | **Label-Free RLVR Guarantee** | RLVR valve training (`Path B` / `O2+`) must **never** read `is_causal`, `is_distractor`, `regime`, or `archetype` in loss, advantage, checkpoint selection, or sparsity gating. Must remain bit-identical under ground-truth label corruption. |
| **`R6`** | **Pre-GPU CPU Gate** | Always pass `sha256sum -c CONTRACTS.sha256 && pytest -v` and `verify_incremental_kv_parity(..., require_kv_hits=True, max_abs_diff_tolerance=0.05)` locally before launching long GPU runs. |
| **`R7`** | **Atomic Provider Lock & Zero Zombie Billing** | Arbitrate Modal vs. Colab exclusively via POSIX atomic `O_CREAT \| O_EXCL` on `scratch/stage2b2_provider.lock` ([`a4_memory/provider_lock.py`](../a4_memory/provider_lock.py)). After every GPU run, verify `modal app list` shows `0` active tasks, `colab --auth=adc sessions` shows `0` active sessions, and `colab --auth=adc usage` shows `0.00/hr`. |
| **`R8`** | **Secret Hygiene** | Never commit `.modal.toml`, `GITHUB_TOKEN`, API keys, `.env*`, `runs/`, or `scratch/` (enforced in [`.gitignore`](../.gitignore) and [`tests/test_modal_stage2b2.py`](../tests/test_modal_stage2b2.py)). |

---

## 2. Locked Seed Partition Registry (`R2`)

### Training & Calibration Splits (Disjoint from All Eval Splits)
| Split | Environment | Seed Range | Count | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| Unsupervised Prior Cal | `FogRepoEnv` | `960..979` | 20 | Unsupervised positional prior (`mu_pos`, `mad_pos`) & KV parity (`seed=960`) |
| Disjoint SFT Train | `FogRepoEnv` | `1000..1159` | 160 | Oracle SFT & spectral gate fitting (Path A `A2-LoRA` & Stage 2B-1 `A4-LoRA`) |
| Live RLVR Train | `FogRepoEnv` | `1000..1031` | 32 | Strictly label-free GRPO synaptic valve training (`SNR 0.50..0.98`) |
| `lhopital_gym` RLVR Train | `LHopitalStreamEnv` | `1000..1199` | 200 | Label-free GRPO training on synthetic coupled-drift vs. distractor streams |
| Disjoint SFT Val | `FogRepoEnv` | `1200..1219` | 20 | Validation loss & greedy JSON-validity checkpoint selection |

### Locked Evaluation & Reserved Splits (NEVER Used in Training/Calibration)
| Split | Environment | Seed Range | Count | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `lhopital_gym` Unseen Eval | `LHopitalStreamEnv` | `0..299` | 300 | Canonical unseen pass/recall/FPR benchmark (200 distractors + 100 coupled drift) |
| Stage 2A Reserved Cal | `FogRepoEnv` | `2980..2999` | 20 | Reserved Stage 2A calibration block (excluded from Stage 2B+ training) |
| Canonical Unseen Eval | `FogRepoEnv` | `3000..3039` | 40 | Primary unseen head-to-head split (`SNR 0.50 / 0.80 / 0.95`, 20 Clear / 20 Foggy) |
| OOD High-Noise Eval | `FogRepoEnv` | `4000..4023` | 24 | Unseen high-noise stress split (`SNR=0.98`, 12 Clear / 12 Foggy, never seen in SFT) |
| Scale-Up Unseen Eval | `FogRepoEnv` | `5000..5199` | 200 | Statistical CI & 4-fold LOAO unseen evaluation (`O2.F2.2`) — LOCKED SCALE-UP EVAL, zero overlap with SFT/RLVR |

---

## 3. 6-Step Task Lifecycle

Follow these 6 steps in order for every backlog item:

### Step 1 — Claim Next Task
1. Inspect the backlog queue:
   ```bash
   python3 scripts/backlog_sync.py --validate
   python3 scripts/backlog_sync.py --next
   ```
2. Claim the requested or highest-priority `Queued` task:
   ```bash
   python3 scripts/backlog_sync.py --claim <TASK_ID>
   ```
   This flips `<TASK_ID>` to `Status = In Progress` and bumps any `Queued`/`Planned` ancestors (`PBI -> Feature -> Objective`) to `In Progress`.

### Step 2 — Pre-Flight Verification (Local CPU Gate)
1. Implement changes exclusively in `a4_memory/`, `scripts/`, `eval_adapters/`, `docs/`, or `tests/` (respecting `R1`–`R5`, `R8`).
2. Verify immutable contracts and run the full CPU test suite + KV parity/convergence checks (`R6`):
   ```bash
   sha256sum -c CONTRACTS.sha256
   git diff --stat fog_gym/
   pytest -v
   ```
3. Commit verified local changes before any remote GPU launch so every run maps to an auditable git SHA.

### Step 3 — Execute & Checkpoint (Modal Primary / Colab Standby)
1. Enforce `R7` atomic provider arbitration (`scratch/stage2b2_provider.lock`) so only one provider ever runs GPU compute.
2. Execute on Modal via [`scripts/modal_stage2b2.py`](../scripts/modal_stage2b2.py):
   - Persistent v2 volumes: `memfog-hf-cache` (`/cache/huggingface`) and `memfog-runs` (`/vol/runs`).
   - Ordered GPU fallback `["A100-80GB", "RTX-PRO-6000", "H100"]` with **no region pinning** (zero region surcharge).
   - Per-stage `done.marker` + `runs_vol.commit()` checkpoints so preemption loses zero completed stages.
   - Immediately download completed outputs locally via `modal volume get --force memfog-runs <subdir> runs/`.

### Step 4 — Emit Empirical Ledger Row
After every evaluation run, print a structured row matching the Google Sheet **`Empirical Ledger`** schema (Tab 1) verbatim so formulas and dashboards auto-update:

```text
Run_ID | Pass_All | Pass_Clear | Pass_Foggy | Mean_Reward | Clear_FPR | CWM_Pass | Policy_Tokens | Sensor_Prefill | Retention_Pct | KV_Hits | Cost_or_Infra | Key_Takeaway_&_Mental_Model
```

- `Pass_All`, `Pass_Clear`, `Pass_Foggy`, `Clear_FPR`, `CWM_Pass`, `Retention_Pct`: exact numeric percentages from `summary.json` (`CWM_Pass` = `concurrent_worker_mutation` pass rate).
- `Policy_Tokens`, `Sensor_Prefill`, `KV_Hits`: exact integers from `stage2a_metrics.token_accounting` and `stage2a_metrics.trace_filtering`.
- `Key_Takeaway_&_Mental_Model`: concise plain-English causal takeaway explaining *why* the mechanism succeeded or failed.

### Step 5 — Close Task & Record Proof
1. Confirm every requirement in the task's `Verifiable_Acceptance_Gate` passed on disk.
2. Close the task and auto-roll up parent `PBI -> Feature -> Objective` rows when all children are `Done`:
   ```bash
   python3 scripts/backlog_sync.py --complete <TASK_ID> --artifact "<COMMIT_SHA>; <LOCAL_ARTIFACT_PATH>"
   python3 scripts/backlog_sync.py --validate
   ```
3. Commit updated [`docs/backlog.csv`](backlog.csv) alongside code/test changes.

### Step 6 — Update Spend & Confirm Teardown
1. Emit a structured compute/spend row for **`External Evals & Compute Ops`** (provider, app/session ID, GPU model, wall-clock duration, CU / dollar estimate, artifact path).
2. Confirm **zero** zombie billing across both providers (`R7`):
   ```bash
   modal app list
   colab --auth=adc sessions
   colab --auth=adc usage
   ```
   Verify `0` active Modal tasks, `No active sessions found on server`, and `Usage rate: 0.00/hr`.

---

## 4. Quick Command Reference

```bash
# Validate backlog hierarchy & print Objective rollup table
python3 scripts/backlog_sync.py --validate

# Show top Queued / In Progress tasks with Mental Models & Acceptance Gates
python3 scripts/backlog_sync.py --next

# Claim a task (sets Status=In Progress and bumps parent chain)
python3 scripts/backlog_sync.py --claim T1.3.2a

# Complete a task with commit/artifact proof & auto-rollup parents
python3 scripts/backlog_sync.py --complete T1.3.2a --artifact "<sha>; runs/..."

# Fast 5-second Modal GPU health probe (does not claim lockfile)
modal run scripts/modal_stage2b2.py --probe-only

# Full Stage 2B-2 run on Modal (claims lockfile, commits per stage, downloads locally)
modal run scripts/modal_stage2b2.py --run-stage2b2
```
