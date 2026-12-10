# Exp SAE-02 — Stage A Zero-Spend (`$0.00`) Counterfactual Pairing & Confounder Audit

- **Upstream Corpus**: `ParticleMedia/RAGTruth` (`main`, MIT License)
  - `dataset/source_info.jsonl` SHA-256: `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b`
  - `dataset/response.jsonl` SHA-256: `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073`
- **Primary Cohort (`Data2txt`, `SEED = 20261210`)**: `N = 80` Same-Prompt, Exact-Offset pairs (`160` unique sequences across `80` distinct `source_id`s)
  - **Subtypes**: `Evident Conflict = 27`, `Subtle Conflict = 13` (`Conflict = 40`); `Evident Baseless Info = 20`, `Subtle Baseless Info = 20` (`Baseless Info = 40`)
  - **Severities**: `Evident = 47`, `Subtle = 33` | **Splits**: `test = 52`, `train = 28` (`train` drawn strictly for `Subtle` cells where `test < 20`)
  - **Token Horizon**: `min = 569`, `median = 925`, `max = 1752 <= 2,048` (`0%` `>= 4,096` or `>= 8,192`); **`64 / 80` (`80.0%`) pairs strictly satisfy `n_eval_end <= 1,024`** (`>= 25` required -> `QA` fallback not needed)
  - **Secondary Controls (`0` extra forward passes)**: Faithful Prefix Placebo `n = 79 / 80` pairs; Same-Generator-Model Pairing `n = 80 / 80` pairs (`{'llama-2-70b-chat': 21, 'llama-2-13b-chat': 28, 'gpt-4-0613': 6, 'mistral-7B-instruct': 13, 'llama-2-7b-chat': 9, 'gpt-3.5-turbo-0613': 3}`); Within-Response `DiD_AUROC` `n = 80 / 80` pairs.
- **Bundle Written**: `ragtruth_sae02_bundle.pt` (`2.681 MB`)

## 1. Hard Stage A Confounder Gates & `0`-Param Lexical Grounding Baselines

| Gate / Signal | Agg | Pairwise Win Rate [95% CI] | Pooled AUROC [95% CI] | Pooled PR-AUC | `L<=1024` AUROC | Same-Gen AUROC | Prefix Placebo AUROC | Within-Resp `DiD_AUROC` | Gate Status |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Odom_Linear` | `exact` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | — | 0.5000 | +0.0000 | **PASS (`0.5000 ± 0.001`)** |
| `Odom_Inverse` | `exact` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | — | 0.5000 | +0.0000 | **PASS (`0.5000 ± 0.001`)** |
| `Odom_1024` | `exact` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | — | 0.5000 | +0.0000 | **PASS (`0.5000 ± 0.001`)** |
| `Odom_WinCount` | `exact` | 0.5000 | 0.5000 | 0.5000 | 0.5000 | — | 0.5000 | +0.0000 | **PASS (`0.5000 ± 0.001`)** |
| `B_err_kw` | `mean` | 0.4813 [0.4625, 0.5000] | 0.4813 [0.4625, 0.5000] | 0.5000 | 0.4766 | 0.4938 | 0.4938 | -0.0068 | **PASS (`in [0.40, 0.60]`)** |
| `B_lex_ground` | `mean` | 0.5250 [0.4125, 0.6250] | 0.5794 [0.4774, 0.6767] | 0.5515 | 0.5903 | 0.5452 | 0.5195 | +0.0356 | `0`-Param Prompt Lexical Grounding |
| `B_lex_roll` | `mean` | 0.4375 [0.3250, 0.5500] | 0.4446 [0.3581, 0.5324] | 0.4717 | 0.4551 | 0.4566 | 0.5044 | -0.0329 | `0`-Param Rolling-256 Lexical Novelty |
| `B_lex_ground` | `max` | 0.6188 [0.5250, 0.7063] | 0.6202 [0.5308, 0.7060] | 0.5722 | 0.6233 | 0.5908 | 0.4687 | +0.0356 | `0`-Param Prompt Lexical Grounding (Peak) |
| `B_lex_roll` | `max` | 0.5188 [0.4313, 0.6000] | 0.5132 [0.4422, 0.5866] | 0.5053 | 0.5131 | 0.4805 | 0.5000 | -0.0329 | `0`-Param Rolling-256 Lexical Novelty (Peak) |

## 2. Two Decoded Same-Prompt, Exact-Offset Counterfactual Span Pairs

### Pair Example 1 — `Evident Conflict` (`pair_idx=13`, `source_id=14498`, `split=test`)
- **Identical Prompt Boundary**: `n_prompt = 672` | **Matched Evaluation Slice**: `tokens[719 : 730)` (`r_start=47`, `r_end=58`, `M_i=11` windows)
- **Human Annotation (`mistral-7B-instruct`)**: `until 10:30 PM on weekends.` — *Original: 9:30 PM on Friday and Saturday; 9 PM on Sunday | Generative: "10:30 PM on weekends"*
- **Decoded `fail_seq` (`y = 1`, `mistral-7B-instruct`) at `[719 : 730)`**:
  > `until 10:30 PM on weekends.`
- **Decoded `pass_seq` (`y = 0`, `gpt-3.5-turbo-0613`) at Exact Same Token Indices `[719 : 730)`**:
  > `varying opening and closing hours. They accept reservations and cater`

### Pair Example 2 — `Evident Baseless Info` (`pair_idx=60`, `source_id=14990`, `split=test`)
- **Identical Prompt Boundary**: `n_prompt = 1040` | **Matched Evaluation Slice**: `tokens[1173 : 1181)` (`r_start=133`, `r_end=141`, `M_i=8` windows)
- **Human Annotation (`llama-2-70b-chat`)**: `including vegetarian and gluten-free selections.` — *HIGH INTRO OF NEW INFO | No mention of vegetarian and gluten-free options. *
- **Decoded `fail_seq` (`y = 1`, `llama-2-70b-chat`) at `[1173 : 1181)`**:
  > `including vegetarian and gluten-free selections.`
- **Decoded `pass_seq` (`y = 0`, `gpt-4-0613`) at Exact Same Token Indices `[1173 : 1181)`**:
  > `quality of food, particularly the pancakes,`

