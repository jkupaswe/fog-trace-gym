# Exp SAE-04 — Stage A Zero-Spend ($0.00) Preflight & Zero-Leakage Audit

## 1. Gated Hugging Face & Congruent `-it` SAE Preflight (`HTTP 206`)

| Artifact | Target / Resolved Subpath | HTTP Status |
| :--- | :--- | :---: |
| `gemma_2_9b_it_config` | `https://huggingface.co/google/gemma-2-9b-it/resolve/main/config.json` | `206` |
| `gemma_2_9b_it_tokenizer` | `https://huggingface.co/google/gemma-2-9b-it/resolve/main/tokenizer.json` | `206` |
| `gemma_2_9b_it_safetensors_index` | `https://huggingface.co/google/gemma-2-9b-it/resolve/main/model.safetensors.index.json` | `206` |
| `gemma_scope_9b_it_res_l20_16k` | `https://huggingface.co/google/gemma-scope-9b-it-res/resolve/main/layer_20/width_16k/average_l0_91/params.npz` | `206` |
| `gemma_scope_9b_pt_res_l20_16k` | `https://huggingface.co/google/gemma-scope-9b-pt-res/resolve/main/layer_20/width_16k/average_l0_68/params.npz` | `206` |
| `drop_validation_parquet` | `https://huggingface.co/datasets/ucinlp/drop/resolve/main/data/validation-00000-of-00001.parquet` | `206` |

- **Congruent `-it` SAE (`SAELens`)**: `gemma-scope-9b-it-res-canonical` (`layer_20/width_16k/canonical`) -> `google/gemma-scope-9b-it-res/layer_20/width_16k/average_l0_91`
- **Incongruent `-pt` SAE (`SAELens`)**: `gemma-scope-9b-pt-res-canonical` (`layer_20/width_16k/canonical`) -> `google/gemma-scope-9b-pt-res/layer_20/width_16k/average_l0_68`

## 2. Frozen Candidate Prompt Bundles (`SEED = 20261210`, Native `gemma-2-9b-it` Chat Template, `L <= 1,024`)

| Cohort | Source Corpus | Candidates | `n_prompt` Min / Med / Max | Max Total Tokens (`<= 1,024`) |
| :--- | :--- | :---: | :---: | :---: |
| **Cohort A (Natural Unforced Sibling Rollouts)** | `allenai/drop` (`ucinlp/drop` validation) | `720` (`540` num / `180` span) | `280 / 350.0 / 779` | `875` |
| **Cohort B (Knowing Contradiction vs `V_ext`)** | `ParticleMedia/RAGTruth` (`Data2txt`) | `100` | `529 / 656.0 / 759` | `943` |

- Saved compact prompt bundle `exp_sae_04_prompts.pt` (`3.611 MB < 5.0 MB`, SHA-256 `19a74aff4322e7a0d53c140ee2481d48be0ac3f1dab382716e606b0aac34b47d`).

## 3. Closed-Loop Deterministic Verifier (`V_ext`) Clean-Response Sanity Check

- Clean `RAGTruth` `Data2txt` responses audited on the `100` selected `source_id`s: **`185`**
- Zero-contradiction pass rate on faithful human-verified responses: **`185/185`** (false-positive contradiction rate = **`0.0000`**)
- Distinct `source_id`s yielding a valid `L <= 1,024` counterfactual splice inside first `160` tokens on cached responses: **`86/100`** (`{'closing_hours': 100, 'business_stars': 51}`)

## 4. Mandatory Zero-Leakage Out-of-Fold Probe Null Test (`5-fold GroupKFold`, `N = 60` Random Pairs x `20` Seeds)

| Probe Architecture | Feature Space | Seed 0 OOF AUROC (`[0.42, 0.58]`) | 20-Seed Mean OOF AUROC (`0.50 ± 0.03`) | 20-Seed Std | Min .. Max | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Probe_Dense_L2` | `R^3584 (Gaussian)` | `0.4694` | `0.5029` | `0.0859` | `[0.3419, 0.7006]` | **PASS** |
| `Probe_SAE_L1` | `R^16384 (Sparse)` | `0.4906` | `0.5134` | `0.0560` | `[0.3825, 0.6178]` | **PASS** |
| `Probe_SAE_Top64` | `R^16384 -> Top-64` | `0.5086` | `0.5119` | `0.0560` | `[0.4192, 0.6733]` | **PASS** |

## 5. Stage A Gate Summary (`$0.00` GPU Spend)

- `Gate_A1_HF_and_Congruent_SAE_HTTP206_PASS`: **`True`**
- `Gate_A2_Prompt_Horizons_L_le_1024_PASS`: **`True`**
- `Gate_A3_Vext_Clean_Verifier_PASS`: **`True`**
- `Gate_A4_Zero_Leakage_GroupKFold_Null_PASS`: **`True`**
