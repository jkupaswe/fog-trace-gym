# Exp BITPACK-02 — Stage A Zero-Spend (`$0.00`) Pre-Provisioning Audit

- **Cloud Spend Verification**: `verda --agent vm list -o json == []`, `volume list == []`, `$0.0000/hr` active burn
- **Benchmark Lock**: `N = 160` tasks (`40 x 4` across `lexical`, `syntactic`, `semantic`, `vagueness`, `SEED = 20261216`) locked 1-to-1 by SHA-256 against `experiments/exp_bitpack_01/` (`6/6` files verified immutable)

## Mandatory Pre-Provisioning Gate Summary

| Gate | Check | Result | Key Metrics |
| :--- | :--- | :---: | :--- |
| **Gate A1** | AST + Signature Zero-Leakage & `BITPACK-01` SHA-256 Lock | **PASS** | `16917` AST nodes & `32` callables across `3` modules (`0` leaks; `0/160` source doctests/asserts) |
| **Gate A2** | `validate_cad_slot_spec()` & `validate_prose50_spec()` (`28..78` tok) | **PASS** | `6` negative CAD + `4` negative Prose50 fixtures rejected; `4` structural repairs verified |
| **Gate A3** | `19` `B-Pass / C-Fail` Cliff & `80` `Syn+Lex` Cohort + Sandbox Smoke | **PASS** | `19` cliff tasks (`{'lexical': 6, 'vagueness': 2, 'syntactic': 9, 'semantic': 2}`), `HumanEval/12`, `63`, `74` isolated; `768 MB` sandbox differentiates arrival vs. lexicographic tie-break |
| **Gate A4** | Stage C 3-Branch Pre-Registered Verdict Engine | **PASS** | Verified `NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS, GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD, GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE` |

## Featured `BITPACK-01` 1-Sentence Bottleneck Cliff Diagnostics (`B-Pass / C-Fail`)

### `HumanEval/12` (`longest`, `lexical` — `Arm 0 = 1`, `Arm B = 1`, `Arm C = 0`)
- **Unmodified `orchid_clear_req`**: `Out of list of strings, return the longest one. Return the first one in case of multiple strings of the same length. Return None in case the input list is empty.`
- **Distorted 1-Sentence `Arm C_DenseSpec`**: `Given a list of strings, return the lexicographically first string of maximum length, or None if the list is empty.`

### `HumanEval/74` (`total_match`, `syntactic` — `Arm 0 = 1`, `Arm B = 1`, `Arm C = 0`)
- **Unmodified `orchid_clear_req`**: `Write a function that accepts two lists of strings and returns the list that has total number of chars in the all strings of the list less than the other list.  if the two lists have the same number of chars, return the first list.`
- **Distorted 1-Sentence `Arm C_DenseSpec`**: `Given two lists of strings, `lst1` and `lst2`, return `lst1` if the sum of string lengths in `lst1` is less than the sum of string lengths in `lst2`, otherwise return `lst2`.`

### `HumanEval/63` (`fibfib`, `vagueness` — `Arm 0 = 1`, `Arm B = 1`, `Arm C = 0`)
- **Unmodified `orchid_clear_req`**: `The FibFib number sequence is a sequence similar to the Fibbonacci sequnece that's defined as follows: Sequence term F(0) equals 0 Sequence term F(1) equals 0 Sequence term F(2) equals 1 Sequence term F(n) equals F(n-1) + F(n-2) + F(n-3). Please write a function to efficiently compute the n-th element of the fibfib number sequence.`
- **Distorted 1-Sentence `Arm C_DenseSpec`**: `Given a non-negative integer `n`, the function `fibfib(n)` returns 0 if `n` is 0 or 1, 1 if `n` is 2, and `fibfib(n-1) + fibfib(n-2) + fibfib(n-3)` otherwise.`

