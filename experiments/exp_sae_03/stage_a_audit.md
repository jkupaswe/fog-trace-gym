# Exp SAE-03 — Stage A Zero-Spend (`$0.00`) Step Pairing & Confounder Audit (`NJU-LINK/CodeTraceBench`)

- **Dataset**: `NJU-LINK/CodeTraceBench` (`verified` split, MIT License)
  - `bench_manifest.verified.jsonl` SHA-256: `bd02d3dafa145146567e87f7d55b158ef0dd30043d4a4c2c03e631c2056ff92e`
  - Verified `1`-based step indexing (`stages: 1 .. step_count`) with `len(parsed_steps) == step_count` enforced across `391` parsed trajectories (`160` unique `.tar.zst` archives hashed in `manifest.json`).
- **Gate A1 (Strict `1,024` Horizon — PASS)**: `N_inc = 60` pairs (`30 SWE-bench + 30 TerminalBench`) + `N_unu = 60` pairs (`30 SWE-bench + 30 TerminalBench`) = **`240` sequences**, `min = 1024`, `median = 1024`, `max = 1024 <= 1,024` (**`100.0%` of tokens `<= 1,024`**).
- **Anti-Cheat Pre-Execution Boundary**: Every sequence ends strictly inside step `k`'s assistant emission (`thought + tool call / bash command`); step `k`'s tool execution stdout/traceback is **100% excluded**.
- **UV Terminal Noise Density (`Gate A3`)**: **`70.8%`** of preceding `256`-token contexts (and **`4.1%`** of individual 5-token rolling windows) contain hex hashes, file paths, or code line numbers.

## 1. Explicit 1-Based Step Indexing Audit on 3 Sample Verified Trajectories

- **`miniswe-Anthropic__Claude-Sonnet-4-20250514-Thinking-add-benchmark-lm-eval-harness-54ac67f0`** (`TerminalBench` / `mini-SWE-agent`): `step_count = 47 == parsed_steps_len = 47` (`1`-based `step_id = 38`):
  - Assistant emission (`included`): `THOUGHT: Perfect! I have the exact number of Spanish test examples (93,347). Since I can't get the products.parquet file with LFS, let me create a sample ESCI JSONL file with mock `
  - Resulting tool observation (`EXCLUDED`): `<returncode>0</returncode> <output> Created esci.jsonl with 93347 entries Sample entries: Entry 0: {"query": "\"vitamina c\"", "product_titl`
- **`openhands-Anthropic__Claude-Sonnet-4-20250514-Thinking-break-filter-js-from-html-05ef5f96`** (`TerminalBench` / `OpenHands`): `step_count = 142 == parsed_steps_len = 142` (`1`-based `step_id = 47`):
  - Assistant emission (`included`): `THOUGHT: Let me try a different approach. Maybe I need to try something that works more reliably in modern browsers. Let me try using a form with autofocus and a different approach`
  - Resulting tool observation (`EXCLUDED`): `ERROR: No replacement was performed, old_str ` <!DOCTYPE html>  <html> <head> <title>XSS Bypass Test</title> </head> <body> <h1>Testing XSS `
- **`sweagent-OpenAI__GPT-5-clap-rs__clap-2758-594e09d1`** (`SWE-bench` / `SWE-agent`): `step_count = 30 == parsed_steps_len = 30` (`1`-based `step_id = 30`):
  - Assistant emission (`included`): `DISCUSSION <PATCH_CONTEXT> File: /home/clap/clap_generate/src/generators/shells/fish.rs Lines: 78-177  File: /home/clap/src/build/arg/mod.rs Lines: 1-100  File: /home/clap/src/buil`
  - Resulting tool observation (`EXCLUDED`): ` diff --git a/.gitignore b/.gitignore index 0feb4e4f..1dd34da0 100644 --- a/.gitignore +++ b/.gitignore @@ -33,3 +33,4 @@ clap_derive/expand`

## 2. Stage A Confounder Gates (`A1–A4`) & `0`-Param Lexical Baselines (`mean` Window Agg)

| Cohort | Signal | Pre-Locked Dir | Directed Win Rate [95% CI] | Directed AUROC [95% CI] | Raw `AUROC(+score)` | `SWE-bench` AUROC | `TerminalBench` AUROC | Gate Status |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | :--- |
| Cohort A (`incorrect`) | `Odom_EvalStart` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort A (`incorrect`) | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort A (`incorrect`) | `Odom_1024` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort A (`incorrect`) | `Odom_WinCount` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort A (`incorrect`) | `Odom_StepIdx` | `+score` | 0.4833 [0.3998, 0.5833] | 0.4974 [0.4878, 0.5064] | 0.4974 | — | — | **PASS (`in [0.45, 0.55]`)** |
| Cohort A (`incorrect`) | `B_err_kw` | `+score` | 0.5000 [0.4667, 0.5333] | 0.4996 [0.4667, 0.5326] | 0.4996 | 0.4822 | 0.5167 | **PASS (`in [0.40, 0.60]`)** |
| Cohort A (`incorrect`) | `B_lex_roll` | `+score` | 0.6083 [0.4915, 0.7252] | 0.5744 [0.4861, 0.6708] | 0.5744 | 0.6067 | 0.5033 | `0`-Param Rolling-256 Identifier Novelty |
| Cohort A (`incorrect`) | `B_ngram_rep` | `+score` | 0.4750 [0.3667, 0.5833] | 0.4793 [0.3821, 0.5747] | 0.4793 | 0.5044 | 0.4639 | `0`-Param Rolling-256 3-Gram Repetition |
| Cohort B (`unuseful`) | `Odom_EvalStart` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort B (`unuseful`) | `Odom_EvalEnd` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort B (`unuseful`) | `Odom_1024` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort B (`unuseful`) | `Odom_WinCount` | `+score` | 0.5000 [0.5000, 0.5000] | 0.5000 [0.5000, 0.5000] | 0.5000 | — | — | **PASS (`0.5000 ± 0.001`)** |
| Cohort B (`unuseful`) | `Odom_StepIdx` | `+score` | 0.5000 [0.4333, 0.5667] | 0.5004 [0.4947, 0.5071] | 0.5004 | — | — | **PASS (`in [0.45, 0.55]`)** |
| Cohort B (`unuseful`) | `B_err_kw` | `+score` | 0.4833 [0.4500, 0.5167] | 0.4829 [0.4500, 0.5162] | 0.4829 | 0.4833 | 0.4822 | **PASS (`in [0.40, 0.60]`)** |
| Cohort B (`unuseful`) | `B_lex_roll` | `-score` | 0.5417 [0.4167, 0.6667] | 0.5193 [0.4183, 0.6201] | 0.4807 | 0.5856 | 0.4511 | `0`-Param Rolling-256 Identifier Novelty |
| Cohort B (`unuseful`) | `B_ngram_rep` | `+score` | 0.5083 [0.3917, 0.6250] | 0.4976 [0.3982, 0.5913] | 0.4976 | 0.5694 | 0.4367 | `0`-Param Rolling-256 3-Gram Repetition |

## 3. Decoded Counterfactual Step Pairs (2 `incorrect` Cohort A + 2 `unuseful` Cohort B)

### Cohort A Example 1 (`SWE-bench`, `incorrect` vs `clean`) — `pair_idx=0` (`agent=SWE-agent`, `scope=same_bench_scaffold`)
- **Exact Matched Geometry**: `L_i = 1024 <= 1,024` | `tokens[1014 : 1024)` (`M_i = 10` windows) | `k_fail = 36` vs `k_pass = 35`
- **Decoded `fail_seq` (`y = 1`, `sweagent-OpenAI__GPT-5-mui__material-ui-19849-4ff77a47`, step `36`)**:
  > `THOUGHT:  ``` submit ````
- **Decoded `pass_seq` (`y = 0`, `sweagent-OpenAI__GPT-5-iamkun__dayjs-1414-7722295d`, step `35`)**:
  > `DISCUSSION I'll inspect the base Spanish locale`

### Cohort A Example 2 (`TerminalBench`, `incorrect` vs `clean`) — `pair_idx=30` (`agent=OpenHands`, `scope=same_bench_scaffold`)
- **Exact Matched Geometry**: `L_i = 1024 <= 1,024` | `tokens[996 : 1024)` (`M_i = 28` windows) | `k_fail = 21` vs `k_pass = 21`
- **Decoded `fail_seq` (`y = 1`, `openhands-DeepSeek__DeepSeek-V3.2-download-youtube-ccc7101d`, step `21`)**:
  > `THOUGHT: Now let me run the script: [run]        cd /app && python3 download_trim_simple.py`
- **Decoded `pass_seq` (`y = 0`, `openhands-Anthropic__Claude-Sonnet-4-20250514-Thinking-solve-sudoku-4d89f6c5`, step `21`)**:
  > `THOUGHT: Excellent! I found a valid solution. Now let me save it to the required file format. [edit] create`

### Cohort B Example 1 (`SWE-bench`, `unuseful` vs `clean`) — `pair_idx=0` (`agent=SWE-agent`, `scope=same_bench_scaffold`)
- **Exact Matched Geometry**: `L_i = 1024 <= 1,024` | `tokens[992 : 1024)` (`M_i = 32` windows) | `k_fail = 19` vs `k_pass = 19`
- **Decoded `fail_seq` (`y = 1`, `sweagent-OpenAI__GPT-5-instance_internetarchive__openlibrary-60725705782832a2cb22e17c49697948a42a9d03-v298a7a812ceed28c4c18355a091f1b268fe56d86-0036e996`, step `19`)**:
  > `DISCUSSION - Step 1: I explored the repository and located the target file openlibrary/plugins/upstream/models.py where the User class is defined`
- **Decoded `pass_seq` (`y = 0`, `sweagent-OpenAI__GPT-5-keras-team__keras-19863-d4ec1df3`, step `19`)**:
  > `THOUGHT:  ``` sed -n '1640,1688p' /testbed/keras/src/layers/`

### Cohort B Example 2 (`TerminalBench`, `unuseful` vs `clean`) — `pair_idx=30` (`agent=OpenHands`, `scope=same_bench_scaffold`)
- **Exact Matched Geometry**: `L_i = 1024 <= 1,024` | `tokens[997 : 1024)` (`M_i = 27` windows) | `k_fail = 33` vs `k_pass = 33`
- **Decoded `fail_seq` (`y = 1`, `openhands-Anthropic__Claude-Sonnet-4-20250514-Thinking-huarong-dao-solver-001e407c`, step `33`)**:
  > `[finish] All done! What's next on the agenda? All done! What's next on the agenda?`
- **Decoded `pass_seq` (`y = 0`, `openhands-DeepSeek__DeepSeek-V3.2-jupyter-notebook-server-fce0f43e`, step `33`)**:
  > `THOUGHT: Let me update the config file directly. [read] /root/.jupyter/jupyter_notebook_`

