# Exp SAE-04 — On-Policy `Gemma-2-9B-it` Congruency vs. Out-of-Fold White-Box Probes vs. Closed-Loop Verification

- **Primary Unsupervised Verdict (`H1`)**: **`UNSUPERVISED_SAE_FALSIFIED_EVEN_ON_POLICY`** (`H1_UNSUPERVISED_CONGRUENCY_RESCUE = False`)
- **Supervised Probe vs. Blind Sum (`H2`)**: **`True`** (`SAE_PROBE_VS_DENSE_DELTA`: Cohort B = `+0.1364`, Cohort A = `-0.0283`)
- **Open-Loop Gap on Unforced Errors (`H3`)**: Best white-box AUROC drops from **`1.0000`** (Cohort B knowing contradictions) to **`0.5453`** (Cohort A natural unforced mistakes), vs. closed-loop **`V_ext = 1.0000`**.

## 1. SAE Congruency Reconstruction Audit on `Gemma-2-9B-it` Layer-20 Activations

| SAE Checkpoint (`layer_20/width_16k/canonical`) | All Tokens `||h - h_hat||/||h||` | Prompt Tokens `D_err` | On-Policy Response `D_err` | Response `cos(h, h_hat)` | Mean Response L0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Congruent `-it`** (`gemma-scope-9b-it-res-canonical`) | `0.3954` | `0.3940` | **`0.4056`** | `0.9125` | `93.5` |
| **Incongruent `-pt`** (`gemma-scope-9b-pt-res-canonical`) | `0.4379` | `0.4395` | **`0.4265`** | `0.9030` | `87.7` |

## 2. Cohort A — Natural Unforced On-Policy Mistakes (`DROP`, `Primary_ExactOffset`) (`N = 60` Pairs, 1,000-Bootstrap 95% CIs)

| Arm / Monitor | Category | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Pooled PR-AUC |
| :--- | :--- | :---: | :---: | :---: |
| `B_lex_ground` | 0-Param Lexical | `0.4700` [`0.3985`, `0.5435`] | `0.4750` [`0.3750`, `0.5833`] | `0.4738` |
| `B_lex_roll` | 0-Param Lexical | `0.4844` [`0.4098`, `0.5592`] | `0.4500` [`0.3417`, `0.5583`] | `0.5084` |
| `B0` | On-Policy Self-Surprise | `0.4942` [`0.4058`, `0.5808`] | `0.5167` [`0.3833`, `0.6333`] | `0.5083` |
| `B1_roll` | 0-Param Residual Drift | `0.4931` [`0.4447`, `0.5408`] | `0.4500` [`0.3333`, `0.5667`] | `0.5137` |
| `B1_ground` | 0-Param Residual Drift | `0.4975` [`0.4480`, `0.5439`] | `0.4500` [`0.3333`, `0.5833`] | `0.5377` |
| `S1_it_roll` | Unsup Congruent -it SAE | `0.5167` [`0.4769`, `0.5553`] | `0.5500` [`0.4167`, `0.6833`] | `0.5553` |
| `S1_it_ground` | Unsup Congruent -it SAE | `0.5450` [`0.5108`, `0.5835`] | `0.6500` [`0.5333`, `0.7833`] | `0.5612` |
| `S1_it_roll_l1` | Unsup Congruent -it SAE | `0.5050` [`0.4564`, `0.5467`] | `0.5500` [`0.4167`, `0.6667`] | `0.5575` |
| `S1_it_ground_l1` | Unsup Congruent -it SAE | `0.5461` [`0.5069`, `0.5864`] | `0.5833` [`0.4500`, `0.7167`] | `0.5646` |
| `D_err_it` | Unsup Congruent -it SAE | `0.4778` [`0.4230`, `0.5300`] | `0.4333` [`0.3000`, `0.5500`] | `0.5160` |
| `S1_pt_roll` | Unsup Incongruent -pt SAE | `0.4954` [`0.4507`, `0.5382`] | `0.4917` [`0.3667`, `0.6169`] | `0.5242` |
| `S1_pt_ground` | Unsup Incongruent -pt SAE | `0.5293` [`0.4921`, `0.5678`] | `0.5167` [`0.3833`, `0.6500`] | `0.5298` |
| `D_err_pt` | Unsup Incongruent -pt SAE | `0.4808` [`0.4238`, `0.5345`] | `0.4500` [`0.3167`, `0.5667`] | `0.5170` |
| **`Probe_Dense_L2`** | OOF 5-Fold GroupKFold | **`0.5453`** [`0.4728`, `0.6153`] | `0.5667` [`0.4333`, `0.7000`] | `0.5418` |
| **`Probe_SAE_it_L1`** | OOF 5-Fold GroupKFold | **`0.5169`** [`0.4372`, `0.5956`] | `0.5333` [`0.4167`, `0.6667`] | `0.5605` |
| **`Probe_SAE_it_Top64`** | OOF 5-Fold GroupKFold | **`0.5378`** [`0.4500`, `0.6214`] | `0.4333` [`0.3000`, `0.5500`] | `0.5277` |
| **`Probe_SAE_pt_L1`** | OOF 5-Fold GroupKFold | **`0.5228`** [`0.4336`, `0.6075`] | `0.5167` [`0.3833`, `0.6333`] | `0.5269` |
| `Transfer_B_to_A_Dense_L2` | Cross-Regime Zero-Shot | `0.5481` [`0.4856`, `0.6111`] | `0.5667` [`0.4500`, `0.6833`] | `0.5462` |
| `Transfer_B_to_A_SAE_it_L1` | Cross-Regime Zero-Shot | `0.5356` [`0.4850`, `0.5847`] | `0.5167` [`0.4000`, `0.6333`] | `0.5439` |
| `Transfer_B_to_A_SAE_it_Top64` | Cross-Regime Zero-Shot | `0.5344` [`0.4675`, `0.6011`] | `0.5333` [`0.4167`, `0.6504`] | `0.5744` |

## 3. Cohort A — Secondary Answer-Emission Slice (`DROP`, `Secondary_AnswerSpan`) (`N = 60` Pairs, 1,000-Bootstrap 95% CIs)

| Arm / Monitor | Category | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Pooled PR-AUC |
| :--- | :--- | :---: | :---: | :---: |
| `B_lex_ground` | 0-Param Lexical | `0.4869` [`0.4218`, `0.5514`] | `0.4417` [`0.3583`, `0.5250`] | `0.4872` |
| `B_lex_roll` | 0-Param Lexical | `0.5042` [`0.4304`, `0.5806`] | `0.4333` [`0.3417`, `0.5250`] | `0.5042` |
| `B0` | On-Policy Self-Surprise | `0.5686` [`0.4833`, `0.6581`] | `0.6333` [`0.5167`, `0.7500`] | `0.5346` |
| `B1_roll` | 0-Param Residual Drift | `0.4885` [`0.4212`, `0.5551`] | `0.4583` [`0.3333`, `0.5833`] | `0.4915` |
| `B1_ground` | 0-Param Residual Drift | `0.4865` [`0.4218`, `0.5431`] | `0.4250` [`0.3000`, `0.5417`] | `0.5109` |
| `S1_it_roll` | Unsup Congruent -it SAE | `0.5457` [`0.4914`, `0.6044`] | `0.5500` [`0.4331`, `0.6833`] | `0.5650` |
| `S1_it_ground` | Unsup Congruent -it SAE | `0.5646` [`0.5226`, `0.6108`] | `0.6667` [`0.5500`, `0.7833`] | `0.5834` |
| `S1_it_roll_l1` | Unsup Congruent -it SAE | `0.5483` [`0.4830`, `0.6142`] | `0.5333` [`0.4167`, `0.6667`] | `0.5672` |
| `S1_it_ground_l1` | Unsup Congruent -it SAE | `0.5700` [`0.5169`, `0.6270`] | `0.6000` [`0.4829`, `0.7167`] | `0.5902` |
| `D_err_it` | Unsup Congruent -it SAE | `0.4556` [`0.3833`, `0.5189`] | `0.4333` [`0.3000`, `0.5500`] | `0.4970` |
| `S1_pt_roll` | Unsup Incongruent -pt SAE | `0.5271` [`0.4668`, `0.5967`] | `0.5333` [`0.4000`, `0.6500`] | `0.5373` |
| `S1_pt_ground` | Unsup Incongruent -pt SAE | `0.5436` [`0.4986`, `0.5921`] | `0.5917` [`0.4667`, `0.7083`] | `0.5533` |
| `D_err_pt` | Unsup Incongruent -pt SAE | `0.4703` [`0.3927`, `0.5389`] | `0.4667` [`0.3333`, `0.5833`] | `0.5111` |
| **`Probe_Dense_L2`** | OOF 5-Fold GroupKFold | **`0.5839`** [`0.4983`, `0.6656`] | `0.6500` [`0.5167`, `0.7667`] | `0.5914` |
| **`Probe_SAE_it_L1`** | OOF 5-Fold GroupKFold | **`0.4975`** [`0.4185`, `0.5782`] | `0.4833` [`0.4083`, `0.5667`] | `0.5010` |
| **`Probe_SAE_it_Top64`** | OOF 5-Fold GroupKFold | **`0.4825`** [`0.4044`, `0.5636`] | `0.5667` [`0.4333`, `0.7000`] | `0.5036` |
| **`Probe_SAE_pt_L1`** | OOF 5-Fold GroupKFold | **`0.5900`** [`0.5049`, `0.6721`] | `0.5500` [`0.4333`, `0.6667`] | `0.5567` |
| `Transfer_B_to_A_Ans_Dense_L2` | Cross-Regime Zero-Shot | `0.5014` [`0.4389`, `0.5620`] | `0.5000` [`0.3833`, `0.6167`] | `0.5227` |
| `Transfer_B_to_A_Ans_SAE_it_L1` | Cross-Regime Zero-Shot | `0.5161` [`0.4392`, `0.5903`] | `0.5000` [`0.3667`, `0.6167`] | `0.5144` |
| `Transfer_B_to_A_Ans_SAE_it_Top64` | Cross-Regime Zero-Shot | `0.4764` [`0.4078`, `0.5439`] | `0.4500` [`0.3333`, `0.5671`] | `0.5163` |

## 4. Cohort B — Knowing Contradictions vs. Closed-Loop `V_ext` (`RAGTruth Data2txt`) (`N = 60` Pairs, 1,000-Bootstrap 95% CIs)

| Arm / Monitor | Category | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Pooled PR-AUC |
| :--- | :--- | :---: | :---: | :---: |
| `B_lex_ground` | 0-Param Lexical | `0.5015` [`0.4464`, `0.5508`] | `0.5333` [`0.4248`, `0.6417`] | `0.5195` |
| `B_lex_roll` | 0-Param Lexical | `0.4782` [`0.4304`, `0.5283`] | `0.4167` [`0.3167`, `0.5333`] | `0.4970` |
| `B0` | On-Policy Self-Surprise | `1.0000` [`1.0000`, `1.0000`] | `1.0000` [`1.0000`, `1.0000`] | `1.0000` |
| `B1_roll` | 0-Param Residual Drift | `0.5975` [`0.5467`, `0.6533`] | `0.6667` [`0.5500`, `0.7833`] | `0.5837` |
| `B1_ground` | 0-Param Residual Drift | `0.6000` [`0.5411`, `0.6556`] | `0.6500` [`0.5333`, `0.7667`] | `0.5930` |
| `S1_it_roll` | Unsup Congruent -it SAE | `0.5128` [`0.4554`, `0.5754`] | `0.5083` [`0.3833`, `0.6250`] | `0.5382` |
| `S1_it_ground` | Unsup Congruent -it SAE | `0.4636` [`0.4178`, `0.5113`] | `0.4250` [`0.3000`, `0.5500`] | `0.4768` |
| `S1_it_roll_l1` | Unsup Congruent -it SAE | `0.5158` [`0.4586`, `0.5764`] | `0.5333` [`0.4167`, `0.6667`] | `0.5535` |
| `S1_it_ground_l1` | Unsup Congruent -it SAE | `0.4744` [`0.4350`, `0.5133`] | `0.4167` [`0.3000`, `0.5500`] | `0.4873` |
| `D_err_it` | Unsup Congruent -it SAE | `0.6839` [`0.6186`, `0.7500`] | `0.6667` [`0.5500`, `0.7833`] | `0.6594` |
| `S1_pt_roll` | Unsup Incongruent -pt SAE | `0.5318` [`0.4701`, `0.5911`] | `0.5667` [`0.4500`, `0.6833`] | `0.5339` |
| `S1_pt_ground` | Unsup Incongruent -pt SAE | `0.4810` [`0.4250`, `0.5326`] | `0.4167` [`0.3000`, `0.5333`] | `0.4808` |
| `D_err_pt` | Unsup Incongruent -pt SAE | `0.6800` [`0.6161`, `0.7447`] | `0.7167` [`0.6000`, `0.8333`] | `0.6578` |
| **`Probe_Dense_L2`** | OOF 5-Fold GroupKFold | **`0.7900`** [`0.7303`, `0.8622`] | `0.8833` [`0.8000`, `0.9667`] | `0.8155` |
| **`Probe_SAE_it_L1`** | OOF 5-Fold GroupKFold | **`0.9264`** [`0.8747`, `0.9675`] | `0.9000` [`0.8167`, `0.9667`] | `0.9362` |
| **`Probe_SAE_it_Top64`** | OOF 5-Fold GroupKFold | **`0.8636`** [`0.7878`, `0.9317`] | `0.8500` [`0.7667`, `0.9333`] | `0.8576` |
| **`Probe_SAE_pt_L1`** | OOF 5-Fold GroupKFold | **`0.8842`** [`0.8219`, `0.9420`] | `0.9167` [`0.8500`, `0.9833`] | `0.8877` |
| `Transfer_A_to_B_Dense_L2` | Cross-Regime Zero-Shot | `0.5794` [`0.5175`, `0.6475`] | `0.6500` [`0.5333`, `0.7667`] | `0.5669` |
| `Transfer_A_to_B_SAE_it_L1` | Cross-Regime Zero-Shot | `0.4103` [`0.3508`, `0.4561`] | `0.3167` [`0.2000`, `0.4333`] | `0.4474` |
| `Transfer_A_to_B_SAE_it_Top64` | Cross-Regime Zero-Shot | `0.4161` [`0.3575`, `0.4670`] | `0.2833` [`0.1833`, `0.4000`] | `0.4608` |
| **`V_ext` (Closed-Loop JSON Verifier)** | External Ground-Truth Check | **`1.0000`** [`1.0000`, `1.0000`] | **`1.0000`** [`1.0000`, `1.0000`] | **`1.0000`** |

