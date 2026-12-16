# Exp SWARM-01 — Stage A Zero-Spend ($0.00) CPU Preflight & Anti-Leakage Audit

- **Timestamp (UTC)**: `2026-12-16T21:50:45.004463+00:00`
- **Stage A Cloud Spend**: `$0.0000` (`0` active Verda VMs, `0` block volumes)
- **Frozen Cohort (`SEED = 20261216`)**: `N = 40` coupled `FudanSELab/ClassEval` classes (`20` Stratum M `3-4` methods + `20` Stratum L `5-8` methods; `184` target methods total)
- **Strict Test Partition (`0%` Overlap)**: `184` visible `y_ci` smoke tests (`1` per method, `0` integration tests) vs. `824` held-out `y_eval_hidden` tests (`778` unit + `46` class-level `Main` integration tests)
- **Coder Instrument**: `Qwen/Qwen2.5-Coder-7B-Instruct` (`bfloat16`, `T = 0.0` greedy, `batch_size = 1` CUDA-event timed turns)

## Mandatory Pre-Provisioning Gate Summary

| Gate | Check Description | Key Verification Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + Signature Zero-Leakage & `0%` Test Overlap | `10173` AST nodes & `20` callables scanned (`0` leaks); `0` `(test_class, test_name)` overlap; `0` integration classes in `y_ci` | **PASS** |
| **Gate A2** | `768 MB` `RLIMIT_AS` Fork-Server Sandbox & Mutants | `40/40` canonical `y_ci` pass, `40/40` canonical `y_eval_hidden` pass; syntax, logic & infinite-loop (`0.6s` kill) mutants rejected | **PASS** |
| **Gate A3** | Live `sqlite3` WAL Metropolis & `Arm 4` Zero-Prose Audit | `PRAGMA journal_mode=WAL`; `ci_energy: 1.0 -> 3.0` and `1.0 -> 1.0` rejected (`rowcount == 0`); `184/184` `Arm 4` prompts verified `0` docstrings/comments | **PASS** |
| **Gate A4** | `$0` AST Class Grafter, `T_crit` DAG Math & 5-Arm Dry-Run | `5+`-worker Stratum L grafter + `_private_helper` + `@staticmethod` preservation + localized syntax fault isolation; `T_crit = 430ms` vs `Total_Compute = 730ms`; all `5` arms pass end-to-end | **PASS** |
| **Gate A5** | 4-Branch Stage C Automatic Verdict Engine | All `4` pre-registered machine-readable verdicts verified on synthetic fixtures | **PASS** |
