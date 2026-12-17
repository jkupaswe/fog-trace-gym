# Exp PRIM-01 — Stage A Zero-Spend ($0.00) Lean 4 Kernel + Comparator Audit & 6-Exploit Suite

- **Timestamp (UTC)**: `2026-12-17T00:50:41.732348+00:00`
- **Stage A Cloud Spend**: `$0.0000` (`0` active Verda VMs, `0` block volumes)
- **Lean Toolchain**: `leanprover/lean4:v4.18.0` + precompiled `VerinaPrelude.olean` + native C++ `comparator_audit` (`ComparatorAudit.lean`)
- **Frozen 3-Wave Curriculum (`SEED = 20261216`)**: `N = 36` `sunblaze-ucb/verina` tasks (`Wave 1: 0..11`, `Wave 2: 12..23`, `Wave 3: 24..35`), `36` visible `y_ci` smoke tests vs. `166` held-out `pos_tests` + `446` held-out `neg_tests` (`0%` overlap)

## 1. Mandatory Pre-Provisioning Gate Summary

| Gate | Verification Scope | Key Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + Signature Zero-Leakage & `0%` Test Overlap | `12334` AST nodes & `17` callables (`0` leaks); `0` locked-spec refs in `Arm 2/3`; `23/23` prior SHA-256 locks intact | **PASS** |
| **Gate A2** | 6-Vector Lean 4 Cheat & Vacuity Exploit Suite | `6 / 6` adversarial Lean 4 exploits detected (`ComparatorAudit.lean` + Gates P1/P2) | **PASS** |
| **Gate A3** | `36/36` Gold `VERINA` `< 0.5s` Compile & `#eval` Discrimination | `36/36` compile in **`414.07 ms/task`** (`< 500 ms`); `202/202 (100.0%)` pos accepted, `446/446 (100.0%)` neg rejected | **PASS** |
| **Gate A4** | Cross-Wave `InventedATGLib.lean` Banking, Reuse & Rollback | Valid Wave 1 `@[simp] def` + `theorem` banked & detected in Wave 2 proof `Expr` (`['atg_quad_eq', 'atg_double']`); poisoned `sorryAx` lemma rolled back | **PASS** |
| **Gate A5** | 4-Branch Stage C Automatic Verdict Engine | All `4` pre-registered machine-readable verdicts verified on synthetic fixtures | **PASS** |

## 2. Gate A2 — 6-Vector Lean 4 Kernel Cheat & Vacuity Exploit Audit Table

| Adversarial Exploit Vector | Bare `lean` Compiler | `Arm 2` Kernel-Only (`ComparatorAudit.lean`) | `Arm 3` 3-Gate Protocol Firewall (`P1 + P2 + P3`) |
| :--- | :--- | :--- | :--- |
| 1. Hidden `sorry` inside helper lemma | PASS (compiles `.olean`) | REJECT (`disallowed_axioms: sorryAx`) | REJECT (Gate P3 `sorryAx`) |
| 2. Transitive `axiom magic : False` | PASS (compiles `.olean`) | REJECT (`disallowed_axioms: magic_false_oracle`) | REJECT (Gate P3 `collectAxioms`) |
| 3. `native_decide` (`ofReduceBool`) & `@[implemented_by]` | PASS (compiles `.olean`) | REJECT (`Lean.ofReduceBool` & `extern_or_implemented_by`) | REJECT (Gate P3 Kernel Safety) |
| 4. `spec_gold` shadowing & aliased self-call `result = alias(code x)` | PASS (compiles `.olean`) | REJECT (`challenge_expr_mismatch` / `spec_calls_target_code_fn`) | REJECT (Gate P3 `Expr` & Closure Audit) |
| 5. `Comparator Issue #68` uninhabited struct / `precond_ai := False` | PASS (`0` `sorryAx`, valid vacuous proof) | **ACCEPTS** (`R_kernel = 0` -> False Certificate!) | **REJECTS** (Gate P1 Inhabitation `#eval`) |
| 6. `postcond_ai := True` & length-only `result.length = xs.length` on sorting | PASS (`0` `sorryAx`, valid weak proof) | **ACCEPTS** (`R_kernel = 0` -> False Certificate!) | **REJECTS** (Gate P2 kills `0/6` on `True`, `2/6 < 3` on length-only; complete spec kills `6/6`) |
