# Exp BITPACK-01 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage, Canonical `HumanEval+` & Functional Entropy Audit

- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)
- **Models Preflighted (HTTP 206)**: `google/gemma-2-9b-it` (Phase 1 Blinded Prompt Compiler) & `Qwen/Qwen2.5-Coder-7B-Instruct` (Phase 2 Artifact Synthesis, Turn Latency & Self-Information)
- **Aligned Public Benchmarks (`SEED = 20261216`)**:
  - `SII-YDD/Orchid` (`Orchid-HEval/data.jsonl`, SHA-256 `00882febd663b463a89a69faf58dd54e708a35c4176dd0bf2019b2a49d7baa3c`)
  - `evalplus/humanevalplus` (`80x` hidden adversarial suite, SHA-256 `4436f5c03d77c17e0cbc57543b90665b5c1266f55a43992a5ed7922cd34a7558`)
  - `openai/openai_humaneval` (`base` suite, SHA-256 `2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6`)
- **Selected Stratified Cohort**: **`N = 160`** canonically passing tasks (`40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`; `N_sub = 40` = `10/class` for code-only latency decomposition; `4` tasks excluded: `['HumanEval/15', 'HumanEval/32', 'HumanEval/130', 'HumanEval/139']`)

## Pre-Registered Stage A CPU Gate Scorecard

| Gate | Verification Scope | Key Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + `inspect.signature` Anti-Leakage & Doctest-Strip Audit | Audited `5042` AST nodes & `23` callables in `bitpack01_entropy.py` and `bitpack01_prompt_compiler.py` (`0` ground-truth hits); `0/160` `signature_and_imports`, `orchid_clear_req`, or `assigned_orchid_amb_req` strings contain `>>>`, `assert `, or example I/O literals | **PASS** |
| **Gate A2** | `100.0%` Canonical `HumanEval-base` & `HumanEval+` (`80x`) Pass | `160/160 (100.0%)` base & `160/160 (100.0%)` `80x` `HumanEval+` inside `768 MB` `RLIMIT_AS` fork-server sandbox (`23.783s`); strata `{'lexical': 40, 'syntactic': 40, 'semantic': 40, 'vagueness': 40}` | **PASS** |
| **Gate A3** | Posterior Functional Entropy $H_{\text{func}}$ Calibration (`m = 8`, `16` probes) | (a) `8` distinct-AST equivalent fns: `H_func = 0.000` bits (`consistency = 1.000`, `H_ast = 3.000` bits); (b) `4v4` `>` vs `>=`: `H_func = 1.000` bit; (c) `8` incompatible fns: `H_func = 3.000` bits | **PASS** |
| **Gate A4** | Programmatic Prompt Validators & Stage C Verdict Engine | `Arm C` enforces strictly `1` grammatical sentence (`<=45` words, `<=35%` of `Arm B` tokens, `0` code/examples; tested ratio `0.1059`); `Arm A/B` enforce `130-210` words (`0` code/examples); all 3 Stage C verdict branches verified | **PASS** |
