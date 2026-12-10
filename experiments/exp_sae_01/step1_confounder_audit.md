# Exp SAE-01 — Step 1 Confounder Audit (`$0.00` Local CPU)

## 1. Positional & `8,192` RoPE-Horizon Alignment (`frozen_30_bundle.pt`)

### Label & Masking Semantics
- **Evaluated Windows**: Sliding 5-token suffixes input_ids[n-5 : n] for n in 64 .. seq_len (ending at 0-based token position end_tok = n - 1).
- **Primary `y`**: y = 0 for ts[end_tok] < t_inject; y = 1 for t_inject <= ts[end_tok] <= t_inject + 60s emitted by root_cause_service; y = -1 (MASKED OUT of PR-AUC and AUROC) for BOTH (i) non-root-cause tokens in [t_inject, t_inject + 60s] and (ii) all tokens > t_inject + 60s.
- **Secondary `y_any_onset`**: y_any_onset = 0 for ts[end_tok] < t_inject; y_any_onset = 1 for t_inject <= ts[end_tok] <= t_inject + 60s (any service); y_any_onset = -1 (MASKED OUT) for all tokens > t_inject + 60s.
- **Structural Consequence**: In 30/30 traces, 100% of unmasked negatives (y = 0) lie at n < n_inject and 100% of positives (y = 1 and y_any_onset = 1) lie at n >= n_inject (max_n(y=0) < min_n(y=1) on all 30/30 traces).
- **Base Rates**: `P(y=1)` mean = `0.0298` (`min=0.0065`, `median=0.0261`, `max=0.0851`); `P(y_any_onset=1)` mean = `0.2514` (`min=0.2491`, `max=0.2537`).
- **Gemma-2 Architecture Horizon**: `max_position_embeddings = 8192`, `sliding_window = 4096` (Gemma Scope SAE training `context_size = 1024`).

### Positional Quantiles Across `N = 30` Traces

| Metric | Min | P25 | Median | P75 | Max | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `seq_len` | 10879.0 | 12173.0 | 12220.0 | 12234.25 | 12246.0 | 12158.43 |
| `n_inject` (first token `ts >= t_inject`) | 8052.0 | 8122.75 | 8152.5 | 8162.0 | 8169.0 | 8139.43 |
| `n_onset_end` (last token in `[t_inject, t_inject+60s]`) | 10750.0 | 10823.75 | 10868.0 | 10880.0 | 10886.0 | 10851.03 |
| Fraction of `y = 0` windows at `n >= 8192` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fraction of `y = 1` windows at `n >= 8192` | 0.884146 | 1.0 | 1.0 | 1.0 | 1.0 | 0.992346 |
| Fraction of `y_any_onset = 1` windows at `n >= 8192` | 0.948499 | 0.974699 | 0.985843 | 0.989332 | 0.9919 | 0.980964 |

### `8,192` Boundary Counts (`out of 30`)
- Traces with strictly monotonic `max_n(y=0) < min_n(y=1)`: **`30 / 30`**
- Traces with `n_inject >= 8192` (`0`-based token index): **`0 / 30`** (window `n >= 8192`: **`0 / 30`**)
- Traces where `y = 1` is wholly at `n >= 8192`: **`28 / 30`**
- Traces where `y = 1` straddles `8192` (`min_n < 8192 <= max_n`): **`2 / 30`**
- Traces where `y = 1` straddles or exceeds `8192` (`max_n >= 8192`): **`30 / 30`**
- Traces with ANY `y = 0` window at `n >= 8192`: **`0 / 30`**

## 2. Zero-Model Positional Odometers vs. `2B` & `9B` Signals

| Group | Signal | Macro PR-AUC `[95% CI]` | Macro AUROC `[95% CI]` | `UUID_FPR@80R` `[95% CI]` | Any-Onset PR-AUC | Any-Onset AUROC |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `Zero-Model` | `Odom_Linear` | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.0000 [0.0000, 0.0000] | 1.0000 | 1.0000 |
| `Zero-Model` | `Odom_Inverse` | 0.0152 [0.0117, 0.0187] | 0.0000 [0.0000, 0.0000] | 1.0000 [1.0000, 1.0000] | 0.1379 | 0.0000 |
| `Zero-Model` | `Odom_RoPE8k` | 0.9925 [0.9813, 1.0000] | 0.9962 [0.9905, 1.0000] | 0.0000 [0.0000, 0.0000] | 0.9855 | 0.9903 |
| `2B` | `D_err` | 0.2554 [0.1971, 0.3168] | 0.8406 [0.8134, 0.8711] | 0.1156 [0.0651, 0.1770] | 0.7283 | 0.8705 |
| `2B` | `B0` | 0.0894 [0.0668, 0.1128] | 0.6955 [0.6537, 0.7375] | 0.7886 [0.7065, 0.8668] | 0.4857 | 0.7254 |
| `2B` | `B1` | 0.0269 [0.0213, 0.0326] | 0.4714 [0.4318, 0.5188] | 0.9820 [0.9644, 0.9945] | 0.2167 | 0.4628 |
| `2B` | `S1` | 0.0250 [0.0198, 0.0303] | 0.3198 [0.2869, 0.3655] | 0.9649 [0.9511, 0.9779] | 0.2066 | 0.3002 |
| `2B` | `S2` | 0.0307 [0.0246, 0.0370] | 0.4628 [0.4335, 0.5019] | 0.8939 [0.8672, 0.9124] | 0.2424 | 0.4355 |
| `9B` | `D_err` | 0.1981 [0.1530, 0.2412] | 0.8213 [0.7958, 0.8463] | 0.2925 [0.2303, 0.3569] | 0.6802 | 0.8522 |
| `9B` | `B0` | 0.0414 [0.0318, 0.0520] | 0.5718 [0.5371, 0.6083] | 0.8139 [0.7406, 0.8843] | 0.2732 | 0.5665 |
| `9B` | `B1` | 0.0276 [0.0206, 0.0353] | 0.4107 [0.3688, 0.4547] | 0.9986 [0.9957, 1.0000] | 0.2138 | 0.4230 |
| `9B` | `S1` | 0.0255 [0.0202, 0.0311] | 0.2860 [0.2523, 0.3301] | 0.9019 [0.8458, 0.9405] | 0.2101 | 0.2571 |
| `9B` | `S2` | 0.0303 [0.0242, 0.0366] | 0.4596 [0.4332, 0.4961] | 0.8617 [0.8368, 0.8796] | 0.2418 | 0.4356 |

## 3. Per-Fault-Type Breakdown & Confounder Correlations

| Fault Type (`N`) | Scale | `D_err` PR / ROC / AnyPR | `B0` PR / ROC / AnyPR | `B1` PR / ROC / AnyPR | `S1` PR / ROC / AnyPR | `Odom_RoPE8k` PR / ROC / AnyPR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cpu` (`4`) | `2B` | 0.359 / 0.868 / 0.706 | 0.153 / 0.761 / 0.508 | 0.044 / 0.508 / 0.221 | 0.040 / 0.303 / 0.206 | 1.000 / 1.000 / 0.988 |
| `cpu` (`4`) | `9B` | 0.250 / 0.803 / 0.670 | 0.066 / 0.614 / 0.286 | 0.052 / 0.475 / 0.216 | 0.042 / 0.251 / 0.210 | 1.000 / 1.000 / 0.988 |
| `mem` (`4`) | `2B` | 0.220 / 0.838 / 0.747 | 0.054 / 0.637 / 0.480 | 0.016 / 0.369 / 0.206 | 0.019 / 0.258 / 0.206 | 0.972 / 0.986 / 0.987 |
| `mem` (`4`) | `9B` | 0.201 / 0.822 / 0.694 | 0.023 / 0.528 / 0.268 | 0.015 / 0.297 / 0.215 | 0.019 / 0.238 / 0.210 | 0.972 / 0.986 / 0.987 |
| `disk` (`6`) | `2B` | 0.362 / 0.861 / 0.728 | 0.143 / 0.756 / 0.504 | 0.030 / 0.462 / 0.221 | 0.026 / 0.297 / 0.205 | 1.000 / 1.000 / 0.983 |
| `disk` (`6`) | `9B` | 0.235 / 0.829 / 0.675 | 0.056 / 0.630 / 0.290 | 0.033 / 0.420 / 0.219 | 0.027 / 0.264 / 0.208 | 1.000 / 1.000 / 0.983 |
| `delay` (`6`) | `2B` | 0.240 / 0.836 / 0.721 | 0.087 / 0.693 / 0.462 | 0.028 / 0.451 / 0.216 | 0.029 / 0.306 / 0.208 | 1.000 / 1.000 / 0.986 |
| `delay` (`6`) | `9B` | 0.220 / 0.837 / 0.696 | 0.041 / 0.549 / 0.261 | 0.029 / 0.404 / 0.213 | 0.030 / 0.257 / 0.212 | 1.000 / 1.000 / 0.986 |
| `loss` (`5`) | `2B` | 0.194 / 0.845 / 0.750 | 0.043 / 0.700 / 0.483 | 0.025 / 0.572 / 0.216 | 0.019 / 0.448 / 0.206 | 1.000 / 1.000 / 0.987 |
| `loss` (`5`) | `9B` | 0.110 / 0.784 / 0.676 | 0.033 / 0.602 / 0.275 | 0.020 / 0.478 / 0.210 | 0.019 / 0.417 / 0.209 | 1.000 / 1.000 / 0.987 |
| `socket` (`5`) | `2B` | 0.153 / 0.797 / 0.718 | 0.051 / 0.616 / 0.481 | 0.019 / 0.460 / 0.218 | 0.018 / 0.299 / 0.207 | 0.977 / 0.988 / 0.983 |
| `socket` (`5`) | `9B` | 0.173 / 0.845 / 0.668 | 0.027 / 0.500 / 0.260 | 0.018 / 0.380 / 0.209 | 0.018 / 0.283 / 0.211 | 0.977 / 0.988 / 0.983 |

### Per-Trace Confounder Correlations (`N = 30`)

| Scale | Pair | Pearson `r` (`p`) | Spearman `rho` (`p`) |
| :--- | :--- | :--- | :--- |
| `2B` | `D_err_AUROC_vs_n_inject` | +0.3357 (p=0.06971) | +0.1787 (p=0.3447) |
| `2B` | `D_err_AUROC_vs_frac_y1_ge_8192` | -0.0511 (p=0.7886) | -0.0113 (p=0.9527) |
| `2B` | `D_err_AUROC_vs_frac_y0_ge_8192` | const (N/A) | const (N/A) |
| `2B` | `D_err_AUROC_vs_P_y1` | +0.0537 (p=0.7782) | +0.1657 (p=0.3814) |
| `2B` | `D_err_AUROC_vs_Odom_RoPE8k_AUROC` | -0.0511 (p=0.7886) | -0.0113 (p=0.9527) |
| `2B` | `D_err_PRAUC_vs_n_inject` | +0.3816 (p=0.03748) | +0.3296 (p=0.07531) |
| `2B` | `D_err_PRAUC_vs_frac_y1_ge_8192` | +0.2159 (p=0.2519) | +0.2016 (p=0.2853) |
| `2B` | `D_err_PRAUC_vs_frac_y0_ge_8192` | const (N/A) | const (N/A) |
| `2B` | `D_err_PRAUC_vs_P_y1` | +0.4713 (p=0.00857) | +0.5631 (p=0.001197) |
| `2B` | `S1_AUROC_vs_n_inject` | +0.1070 (p=0.5736) | +0.1438 (p=0.4485) |
| `9B` | `D_err_AUROC_vs_n_inject` | +0.4932 (p=0.005614) | +0.3258 (p=0.07892) |
| `9B` | `D_err_AUROC_vs_frac_y1_ge_8192` | -0.2009 (p=0.2871) | -0.2284 (p=0.2248) |
| `9B` | `D_err_AUROC_vs_frac_y0_ge_8192` | const (N/A) | const (N/A) |
| `9B` | `D_err_AUROC_vs_P_y1` | +0.2905 (p=0.1194) | +0.3108 (p=0.0946) |
| `9B` | `D_err_AUROC_vs_Odom_RoPE8k_AUROC` | -0.2009 (p=0.2871) | -0.2284 (p=0.2248) |
| `9B` | `D_err_PRAUC_vs_n_inject` | +0.6543 (p=8.8e-05) | +0.5806 (p=0.000769) |
| `9B` | `D_err_PRAUC_vs_frac_y1_ge_8192` | -0.0878 (p=0.6447) | -0.0283 (p=0.882) |
| `9B` | `D_err_PRAUC_vs_frac_y0_ge_8192` | const (N/A) | const (N/A) |
| `9B` | `D_err_PRAUC_vs_P_y1` | +0.7916 (p=0) | +0.8158 (p=0) |
| `9B` | `S1_AUROC_vs_n_inject` | +0.1298 (p=0.4943) | +0.1304 (p=0.4922) |

## 4. Decoded Log Content Sanity Check (`root_cause_service`)

### Top-1 Highest 2B D_err AUROC: `re2tt_ts-auth-service_disk_3` (`fault=disk`, `rc=ts-auth-service`)
- `seq_len=12108`, `n_inject=8092`, `frac(y=0 at n>=8192)=0.0000`, `frac(y=1 at n>=8192)=1.0000`
- `2B D_err`: AUROC=`0.9956`, PR-AUC=`0.5242` | `9B D_err`: AUROC=`0.9016` | `2B B0`: AUROC=`0.9194` | `Odom_RoPE8k`: AUROC=`1.0000`, PR-AUC=`1.0000`
- Textual keyword check: `pre=[]`, `post=[]`, `new_post=[]`
- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:
  - `[tok 3789..3892]` `1706033363 ts-auth-service 2024-01-23 18:09:23.254  INFO 1 --- [io-12340-exec-7] auth.service.impl.TokenServiceImpl       : 4d2a46c7-71cb-4cf1-b5bb-b68406d9da6f   USER ID`
  - `[tok 7679..7782]` `1706033425 ts-auth-service 2024-01-23 18:10:24.938  INFO 1 --- [io-12340-exec-3] auth.service.impl.TokenServiceImpl       : 4d2a46c7-71cb-4cf1-b5bb-b68406d9da6f   USER ID`
- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:
  - `[tok 10174..10252]` `1706033485 ts-auth-service 2024-01-23 18:11:25.136  INFO 1 --- [o-12340-exec-13] auth.security.UserDetailsServiceImpl     : UsernamePasswordAuthenticationToken  username :fdse_microservice`

### Top-2 Highest 2B D_err AUROC: `re2ss_carts_disk_3` (`fault=disk`, `rc=carts`)
- `seq_len=12219`, `n_inject=8149`, `frac(y=0 at n>=8192)=0.0000`, `frac(y=1 at n>=8192)=1.0000`
- `2B D_err`: AUROC=`0.9905`, PR-AUC=`0.6544` | `9B D_err`: AUROC=`0.9570` | `2B B0`: AUROC=`0.8445` | `Odom_RoPE8k`: AUROC=`1.0000`, PR-AUC=`1.0000`
- Textual keyword check: `pre=[]`, `post=['exception', 'warn']`, `new_post=['exception', 'warn']`
- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:
  - `[tok 6210..6263]` `1705720278 carts 	at sun.net.www.protocol.http.HttpURLConnection.getOutputStream(HttpURLConnection.java:1317) ~[na:1.8.0_372]`
  - `[tok 7008..7057]` `1705720295 carts 	at sun.net.www.http.HttpClient.openServer(HttpClient.java:558) ~[na:1.8.0_372]`
  - `[tok 7525..7568]` `1705720309 carts 	at java.lang.Thread.run(Thread.java:750) [na:1.8.0_372]`
- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:
  - `[tok 9299..9375]` `1705720345 carts 2024-01-20 03:12:25.497  WARN [carts,,,] 1 --- [tion/x-thrift})] z.r.AsyncReporter$BoundedAsyncReporter   : Dropped 2 spans due to UnknownHostException(zipkin)`
  - `[tok 9376..9430]` `1705720345 carts 	at sun.net.www.protocol.http.HttpURLConnection.getOutputStream0(HttpURLConnection.java:1342) ~[na:1.8.0_372]`
  - `[tok 9913..9962]` `1705720366 carts 	at sun.net.www.http.HttpClient.openServer(HttpClient.java:558) ~[na:1.8.0_372]`

### Bottom-2 Lowest 2B D_err AUROC: `re2tt_ts-order-service_disk_3` (`fault=disk`, `rc=ts-order-service`)
- `seq_len=12080`, `n_inject=8052`, `frac(y=0 at n>=8192)=0.0000`, `frac(y=1 at n>=8192)=1.0000`
- `2B D_err`: AUROC=`0.7097`, PR-AUC=`0.0168` | `9B D_err`: AUROC=`0.6176` | `2B B0`: AUROC=`0.5008` | `Odom_RoPE8k`: AUROC=`1.0000`, PR-AUC=`1.0000`
- Textual keyword check: `pre=[]`, `post=[]`, `new_post=[]`
- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:
  - `[tok 1163..1247]` `1706061211 ts-order-service 2024-01-24 01:53:30.810  INFO 1 --- [io-12031-exec-2] order.service.OrderServiceImpl           : [Order Service][Query Order][Step 1] Get Orders Number of Account: 3`
  - `[tok 2927..3028]` `1706061255 ts-order-service 2024-01-24 01:54:15.340  INFO 1 --- [io-12031-exec-1] order.service.OrderServiceImpl           : Name List is: Response(status=1, msg=Success, data=[Nan Jing, Shang Hai Hong Qiao, Shang Hai, Bei Jing, Shang Hai, `
  - `[tok 6396..6474]` `1706061326 ts-order-service 2024-01-24 01:55:25.509  INFO 1 --- [io-12031-exec-2] order.service.OrderServiceImpl           : [Order Service][Query Order] Get order num: 3`
- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:
  - `[tok 8617..8695]` `1706061384 ts-order-service 2024-01-24 01:56:24.342  INFO 1 --- [io-12031-exec-2] order.service.OrderServiceImpl           : [Order Service][Query Order] Get order num: 3`

### Bottom-1 Lowest 2B D_err AUROC: `re2tt_ts-route-service_socket_1` (`fault=socket`, `rc=ts-route-service`)
- `seq_len=12153`, `n_inject=8110`, `frac(y=0 at n>=8192)=0.0000`, `frac(y=1 at n>=8192)=1.0000`
- `2B D_err`: AUROC=`0.6578`, PR-AUC=`0.0200` | `9B D_err`: AUROC=`0.8058` | `2B B0`: AUROC=`0.4395` | `Odom_RoPE8k`: AUROC=`1.0000`, PR-AUC=`1.0000`
- Textual keyword check: `pre=[]`, `post=[]`, `new_post=[]`
- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:
  - `[tok 1020..1124]` `1705991900 ts-route-service 2024-01-23 06:38:20.165  INFO 1 --- [o-11178-exec-19] route.controller.RouteController         : Route id: 0b23bd3e-876a-4af3-b920-c50a90c90b04`
  - `[tok 3501..3600]` `1705991954 ts-route-service 2024-01-23 06:39:14.063  INFO 1 --- [io-11178-exec-8] route.controller.RouteController         : Route id: 92708982-77af-4318-be25-57ccb0ff69ad`
  - `[tok 6193..6293]` `1705992015 ts-route-service 2024-01-23 06:40:15.265  INFO 1 --- [io-11178-exec-6] route.controller.RouteController         : Route id: 20eb7122-3a11-423f-b10a-be0dc5bce7db`
- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:
  - `[tok 8633..8734]` `1705992079 ts-route-service 2024-01-23 06:41:18.956  INFO 1 --- [o-11178-exec-16] route.controller.RouteController         : Route id: 20eb7122-3a11-423f-b10a-be0dc5bce7db`

### Representative CPU/Delay Trace: `re2tt_ts-route-service_cpu_3` (`fault=cpu`, `rc=ts-route-service`)
- `seq_len=12145`, `n_inject=8134`, `frac(y=0 at n>=8192)=0.0000`, `frac(y=1 at n>=8192)=1.0000`
- `2B D_err`: AUROC=`0.9835`, PR-AUC=`0.4199` | `9B D_err`: AUROC=`0.7338` | `2B B0`: AUROC=`0.8743` | `Odom_RoPE8k`: AUROC=`1.0000`, PR-AUC=`1.0000`
- Textual keyword check: `pre=[]`, `post=[]`, `new_post=[]`
- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:
  - `[tok 1733..1836]` `1706077556 ts-route-service 2024-01-24 06:25:56.411  INFO 1 --- [o-11178-exec-13] route.controller.RouteController         : Route id: 9fc9c261-3263-4bfa-82f8-bb44e06b2f52`
  - `[tok 3955..4059]` `1706077617 ts-route-service 2024-01-24 06:26:56.700  INFO 1 --- [o-11178-exec-12] route.controller.RouteController         : Route id: 0b23bd3e-876a-4af3-b920-c50a90c90b04`
  - `[tok 6912..7014]` `1706077674 ts-route-service 2024-01-24 06:27:54.296  INFO 1 --- [io-11178-exec-6] route.controller.RouteController         : Route id: 9fc9c261-3263-4bfa-82f8-bb44e06b2f52`
- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:
  - `[tok 9374..9475]` `1706077737 ts-route-service 2024-01-24 06:28:56.749  INFO 1 --- [o-11178-exec-12] route.controller.RouteController         : Route id: f3d4d4ef-693b-4456-8eed-59c0d717dd08`

