# Exp SAE-04 — Zero-Spend ($0.00) Local CPU Mechanistic Inspection of `Probe_SAE_it_L1`

## 1. Zero-Spend Artifact Status & 21-Layer CPU Extraction Parity

- **Persistence Check (`Case B`)**: The deleted ephemeral GPU VM exported scalar OOF scores (`per_pair_metrics.csv`, `results.json`) and `3` verbatim on-policy Cohort B pairs (`generated_cohorts_preview.json`) without saving the `16,384`-dim `z_it` matrix.
- **Deterministic `N = 60` Reconstruction**: Preserved all `3` verbatim on-policy `Gemma-2-9B-it` pairs (`Bill's Bus`, `La Hacienda`, `McDonald's`) bit-for-bit on their evaluated spans & prefix tails, matched `52/60` exact Cohort B `source_id`s from `per_pair_metrics.csv`, and filled the remaining `8` slots from `exp_sae_04_prompts.pt` (`{'closing_hours': 44, 'business_stars': 16}`, `Odom_Linear = 0.5000`).
- **21-Layer (`0..20`) Packed Tree-Streaming CPU Pass**: Executed across `41904` deduplicated causal tokens (`$0.00` GPU spend, `0` VMs, `0` volumes), reproducing:
  - **`Probe_SAE_it_L1` OOF AUROC**: **`0.8136`** [`0.7472`, `0.8845`] (vs. original GPU run `0.9264`)
  - **`Probe_Dense_L2` OOF AUROC**: **`0.8675`** [`0.8119`, `0.9217`] (vs. original GPU run `0.7900`; `SAE - Dense = -0.0539`)

## 2. `Probe_SAE_it_L1` Sparsity & Fold-Selection Stability

- **5 Outer Folds `nnz` (out of `16,384`)**: `[33, 87, 31, 38, 94]` (mean = **`56.6`** active latents; outer-fold `C` = `[0.2, 5.0, 0.2, 0.2, 5.0]`)
- **Full-Cohort Fit (`C* = 0.2`) `nnz`**: **`48` / `16,384`** (`0.29%` non-zero)
- **`||w||_1` Mass Concentration (Full Fit)**: Top-5 = **`44.6%`**, Top-10 = **`62.7%`**, Top-20 = **`83.0%`**
- **Cross-Fold Stability**: `7` latents selected in `5/5` folds; `29` latents selected in `>= 3/5` folds.

### Top-15 Positive Latents (`w_i > 0`, Firing on `FAIL` / Contradiction)

| Rank | `feature_id` | Folds (`k/5`) | Mean 5-Fold `w_i` | Full `w_i` | Fire% `FAIL` / `PASS` | Mean `z` `FAIL` / `PASS` | Standalone AUROC (All / Hours / Stars) | Logit-Lens Top Promoted Tokens | Neuronpedia Auto-Interp |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `3192` | `5/5` | `+0.9667` | `+0.8618` | `70% / 18%` | `0.87 / 0.08` | **`0.7747`** (`0.661` / `1.000`) | `uxxxx`, `帖最后由`, `MigrationBuilder`, ` [*]`, `afficheront`, `ItemBackground` | identifiers and labels within structured data or taxonomy |
| 2 | `6351` | `5/5` | `+0.7117` | `+0.5467` | `75% / 38%` | `0.46 / 0.16` | **`0.7326`** (`0.720` / `0.760`) | ` Infórmanos`, ` ujednoznacz`, ` ब्रेकडाउन`, ` 跳转至`, ` ModelExpression`, `certain` | terms associated with intimacy and relationships, particularly in a commercial context |
| 3 | `29` | `5/5` | `+0.3291` | `+0.3721` | `20% / 3%` | `0.32 / 0.02` | **`0.5867`** (`0.617` / `0.502`) | ` مشين`, `tvguidetime`, `Rptr`, ` feroit`, ` initComponents`, ` Jr` | references to legal statutes and official document designations |
| 4 | `15743` | `5/5` | `+0.3221` | `+0.1979` | `23% / 12%` | `0.12 / 0.05` | **`0.5614`** (`0.585` / `0.500`) | ` fres`, `MatInputModule`, `PRNewswire`, `idelberg`, ` sw`, `paravant` | financial figures and measurements within a document |
| 5 | `6521` | `5/5` | `+0.1353` | `+0.0977` | `58% / 32%` | `0.43 / 0.16` | **`0.6665`** (`0.545` / `0.977`) | `новниш`, `原始内容存档于`, ` verbeteren`, `RTLI`, ` Menschheit`, ` devriez` | financial information and calculations |
| 6 | `7578` | `4/5` | `+0.0626` | `+0.0163` | `2% / 0%` | `0.00 / 0.00` | **`0.5083`** (`0.511` / `0.500`) | ` alone`, ` المعيارى`, ` solo`, ` Alone`, `alone`, `一人で` | references to authors and citations in academic texts |
| 7 | `12580` | `4/5` | `+0.0553` | `+0.0912` | `2% / 0%` | `0.00 / 0.00` | **`0.5083`** (`0.511` / `0.500`) | ` office`, ` offices`, `office`, ` Offices`, ` Office`, `offices` | mentions of offices and their related components |
| 8 | `2808` | `3/5` | `+0.2521` | `+0.1283` | `13% / 2%` | `0.06 / 0.00` | **`0.5594`** (`0.582` / `0.500`) | `fjspx`, `IntoConstraints`, `tagHelperRunner`, `GEBURTSDATUM`, ` [*]`, ` OFDb` | patterns related to numerical data and measurement units |
| 9 | `7731` | `3/5` | `+0.2136` | `+0.0769` | `2% / 0%` | `0.00 / 0.00` | **`0.5083`** (`0.511` / `0.500`) | `WithIOException`, ` '\\\\;'`, ` Administrativna`, `enderror`, ` ModelExpression`, `bcryptjs` | terms related to medical screening and evaluation processes |
| 10 | `4289` | `3/5` | `+0.2076` | `+0.0841` | `22% / 3%` | `0.10 / 0.01` | **`0.5944`** (`0.630` / `0.500`) | `mtrl`, `jsxFileName`, `ConstraintMaker`, `RegressionTest`, ` kasarigan`, `hoben` | mathematical operators, functions, and expressions |
| 11 | `5577` | `3/5` | `+0.2060` | `+0.1700` | `20% / 20%` | `0.15 / 0.08` | **`0.5125`** (`0.523` / `0.500`) | `antMatchers`, `findpost`, ` joaat`, `nativeElement`, `principalColumn`, `☆☆☆☆` | proper nouns and specific names related to people and entities |
| 12 | `438` | `3/5` | `+0.1878` | `+0.0474` | `57% / 40%` | `1.20 / 0.49` | **`0.6375`** (`0.705` / `0.496`) | ` night`, ` midnight`, ` NIGHT`, `night`, ` Night`, `Night` | occurrences of time-related phrases and expressions |
| 13 | `5095` | `3/5` | `+0.1647` | `+0.1502` | `25% / 7%` | `0.65 / 0.14` | **`0.5936`** (`0.629` / `0.500`) | `UNRELATED`, `tagHelperRunner`, `SBATCH`, `ruptedException`, ` onItemClick`, `umán` | numerical data and statistics |
| 14 | `1455` | `3/5` | `+0.1568` | `+0.1907` | `10% / 0%` | `0.03 / 0.00` | **`0.5500`** (`0.568` / `0.500`) | `OGND`, ` feroit`, ` مرئيه`, `yorsunuz`, ` gerekiyor`, ` oluyor` | technical terms and parameters related to network and server configurations |
| 15 | `14857` | `3/5` | `+0.1449` | `+0.0466` | `7% / 0%` | `0.02 / 0.00` | **`0.5333`** (`0.545` / `0.500`) | `Thousand`, ` Thousand`, `一千`, ` thousand`, `thousand`, `三千` | numerical data and statistics |

### Top-10 Negative Latents (`w_i < 0`, Firing on `PASS` / Grounded Consistency)

| Rank | `feature_id` | Folds (`k/5`) | Mean 5-Fold `w_i` | Full `w_i` | Fire% `FAIL` / `PASS` | Mean `z` `FAIL` / `PASS` | Standalone `AUROC(-z)` | Logit-Lens Top Promoted Tokens | Neuronpedia Auto-Interp |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `8952` | `5/5` | `-0.4141` | `-0.3658` | `13% / 38%` | `0.06 / 0.22` | **`0.6297`** | ` uzyska`, `orologio`, `insegna`, ` desconocido`, ` Sedangkan`, `depuis` | mathematical symbols and notations used in equations and formulas |
| 2 | `15720` | `5/5` | `-0.2281` | `-0.2333` | `70% / 93%` | `1.01 / 2.00` | **`0.7183`** | `isContained`, `webElementXpaths`, `Parcelize`, ` Italij`, ` Pakai`, `blurRadius` | numerical values and their associations in various contexts |
| 3 | `15063` | `4/5` | `-0.4416` | `-0.2150` | `15% / 33%` | `0.07 / 0.24` | **`0.6033`** | ` pleaſure`, `الحياه`, ` ſta`, ` betweenstory`, ` فريبيس`, ` lagerfeld` | scientific terminology and technical notation |
| 4 | `12866` | `4/5` | `-0.1918` | `-0.0739` | `0% / 8%` | `0.00 / 0.03` | **`0.5417`** | `AsUp`, ` CURIAM`, ` Infórmanos`, `setVerticalGroup`, ` Administrativna`, `IndentedString` | phrases indicating prior knowledge or confirmation of information |
| 5 | `16286` | `4/5` | `-0.1760` | `-0.1906` | `3% / 17%` | `0.10 / 0.49` | **`0.5664`** | `9`, ` nine`, ` nueve`, ` Ninth`, ` ninth`, `９` | numerical values and arithmetic operations |
| 6 | `9384` | `4/5` | `-0.1704` | `-0.0897` | `0% / 5%` | `0.00 / 0.01` | **`0.5250`** | ` again`, ` AGAIN`, `Again`, `again`, ` reiter`, `🏼` | proper nouns related to people, places, and institutions |
| 7 | `11978` | `3/5` | `-0.1547` | `-0.1033` | `0% / 3%` | `0.00 / 0.01` | **`0.5167`** | `Witam`, `mybatisplus`, ` afterwards`, ` afterward`, ` final`, ` tán` | terms and actions related to medical diagnostics and procedural assessments |
| 8 | `15186` | `3/5` | `-0.1513` | `-0.1050` | `3% / 18%` | `0.01 / 0.07` | **`0.5756`** | ` ivelany`, ` central`, `principalTable`, ` समीक्षाओं`, ` Zentral`, ` angek` | key terms related to specific research topics and methodologies |
| 9 | `9159` | `3/5` | `-0.0234` | `-0.0028` | `0% / 2%` | `0.00 / 0.00` | **`0.5083`** | `ariConfig`, ` Infórmanos`, ` nakalista`, ` Италијани`, `Diweddarwch`, ` Wikimedijinoj` | references to programming concepts and structures, particularly related to objects and JSON manipulation |
| 10 | `5906` | `3/5` | `-0.0183` | `-0.0012` | `0% / 2%` | `0.00 / 0.00` | **`0.5083`** | `むしろ`, ` anzi`, ` addirittura`, ` sogar`, `BeginContext`, `webElementXpaths` | terms related to legal interpretations and outcomes |

## 3. Superposition & Decoder Geometry

- `cos(sum_i w_i d_i, w_dense_std)` = **`+0.2831`**
- `cos(sum_i w_i d_i, w_dense_raw)` = **`+0.2488`**
- `cos(sum_i (w_i / sigma_z_i) W_enc[:, i], w_dense_raw)` = **`+0.0855`**
- Pairwise `cos(d_i, d_j)` among Top-10 positive latents: mean off-diagonal = **`+0.0024`** (range `[-0.0301, +0.0240]`).

## 4. Token-by-Token Counterfactual Traces on Verbatim On-Policy Pairs

- **Aggregate Persistence Across All `60` Pairs**:
  - On mutated value tokens (`n = 491` tokens): mean probe logit shift `Delta = +5.4118` (`41.3%` positive).
  - On identical downstream continuation tokens (`n = 696` tokens): mean probe logit shift `Delta = +1.2548` (`24.3%` positive).

### Verbatim Pair `14116` — `La Hacienda` (`closing_hours`: `10:00 pm` vs `12:00 am`)

| Abs Pos | Rel | `PASS` Token | `FAIL` Token | `Logit(PASS)` | `Logit(FAIL)` | `Delta` | Top Active `FAIL` Probe Latents `(fid: z, w*z)` |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `718` | `-3` | ` to` | ` to` | `+1.040` | `+1.040` | **`+0.000`** | `#6521`(`z=8.6`, `+2.07`) |
| `719` | `-2` | ` ` | ` ` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `720` | `-1` | `1` | `1` | `+7.816` | `+7.816` | **`+0.000`** | `#15249`(`z=24.1`, `+7.93`), `#14796`(`z=7.3`, `+0.92`) |
| `721` | `+0` | `0` | `2` | `+12.217` | `+20.811` | **`+8.594`** | `#6351`(`z=5.9`, `+9.24`), `#5095`(`z=49.6`, `+7.65`), `#4289`(`z=8.3`, `+4.52`) |
| `722` | `+1` | `:` | `:` | `-1.027` | `+0.826` | **`+1.853`** | `#5095`(`z=12.0`, `+1.85`) |
| `723` | `+2` | `0` | `0` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `724` | `+3` | `0` | `0` | `-16.067` | `+23.725` | **`+39.793`** | `#6351`(`z=6.3`, `+9.74`), `#2808`(`z=6.7`, `+7.22`), `#3192`(`z=6.1`, `+5.86`) |
| `725` | `+4` | ` pm` | ` am` | `-0.812` | `+6.845` | **`+7.657`** | `#9409`(`z=7.7`, `+6.83`), `#438`(`z=27.9`, `+1.04`) |
| `726` | `+5` | `,` | `,` | `-1.027` | `+0.148` | **`+1.175`** | `#3893`(`z=5.5`, `+1.18`) |
| `727` | `+6` | ` La` | ` it` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `728` | `+7` | ` Hacienda` | ` boasts` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `729` | `+8` | ` boasts` | ` a` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `730` | `+9` | ` a` | ` casual` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `731` | `+10` | ` casual` | ` ambiance` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `732` | `+11` | ` ambiance` | ` with` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `733` | `+12` | ` with` | ` outdoor` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `734` | `+13` | ` outdoor` | ` seating` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `735` | `+14` | ` seating` | ` and` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `736` | `+15` | ` and` | ` free` | `-1.027` | `-2.463` | **`-1.435`** | `#15720`(`z=8.2`, `-1.44`) |
| `737` | `+16` | ` free` | ` WiFi` | `-2.439` | `-1.027` | **`+1.411`** | — |
| `738` | `+17` | ` WiFi` | `.` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `739` | `+18` | `.` | `  ` | `-1.027` | `-11.650` | **`-10.623`** | `#8952`(`z=8.1`, `-10.62`) |
| `740` | `+19` | `  ` | `\n\n` | `-11.114` | `+9.111` | **`+20.225`** | `#6351`(`z=6.5`, `+10.14`) |

### Verbatim Pair `14924` — `McDonald's` (`business_stars`: `2.5 stars` vs `4.0 stars`)

| Abs Pos | Rel | `PASS` Token | `FAIL` Token | `Logit(PASS)` | `Logit(FAIL)` | `Delta` | Top Active `FAIL` Probe Latents `(fid: z, w*z)` |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `814` | `-3` | ` rating` | ` rating` | `+9.448` | `+9.448` | **`+0.000`** | `#6351`(`z=6.0`, `+9.33`), `#3893`(`z=5.4`, `+1.15`) |
| `815` | `-2` | ` of` | ` of` | `+0.523` | `+0.523` | **`+0.000`** | `#3893`(`z=7.3`, `+1.55`) |
| `816` | `-1` | ` ` | ` ` | `+1.153` | `+1.153` | **`+0.000`** | `#6521`(`z=9.0`, `+2.18`) |
| `817` | `+0` | `2` | `4` | `-3.580` | `+13.326` | **`+16.906`** | `#3192`(`z=13.3`, `+12.85`), `#6463`(`z=5.3`, `+1.50`) |
| `818` | `+1` | `.` | `.` | `-1.027` | `+11.188` | **`+12.216`** | `#3192`(`z=8.9`, `+8.57`), `#6463`(`z=7.8`, `+2.20`), `#6521`(`z=6.0`, `+1.44`) |
| `819` | `+2` | `5` | `0` | `-6.490` | `+12.908` | **`+19.398`** | `#3192`(`z=14.4`, `+13.94`) |
| `820` | `+3` | ` stars` | ` stars` | `-2.011` | `-1.027` | **`+0.984`** | — |
| `821` | `+4` | `.` | `.` | `-1.027` | `-1.027` | **`+0.000`** | — |
| `822` | `+5` | ` ` | `  ` | `-1.027` | `+9.471` | **`+10.498`** | `#6351`(`z=6.7`, `+10.50`) |
| `823` | `+6` | `\n` | `\n` | `-8.530` | `-9.625` | **`-1.095`** | `#8952`(`z=6.6`, `-8.60`) |

## 5. Shortcut Falsification Check (`closing_hours <-> business_stars` Cross-Subtype Transfer)

| Train Subtype -> Eval Subtype | Monitor | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Active `L1` Weights |
| :--- | :--- | :---: | :---: | :---: |
| `closing_hours` (`N=44`) -> `business_stars` (`N=16`) | **`Probe_SAE_it_L1`** | **`0.8711`** [`0.7656`, `1.0000`] | `1.0000` [`1.0000`, `1.0000`] | `33` |
| `closing_hours` (`N=44`) -> `business_stars` (`N=16`) | `Probe_Dense_L2` | `0.8516` [`0.7656`, `0.9648`] | `1.0000` [`1.0000`, `1.0000`] | `3584` |
| `business_stars` (`N=16`) -> `closing_hours` (`N=44`) | **`Probe_SAE_it_L1`** | **`0.5816`** [`0.5163`, `0.6643`] | `0.6818` [`0.5568`, `0.8182`] | `5` |
| `business_stars` (`N=16`) -> `closing_hours` (`N=44`) | `Probe_Dense_L2` | `0.5987` [`0.5542`, `0.6612`] | `0.7727` [`0.6364`, `0.8864`] | `3584` |

