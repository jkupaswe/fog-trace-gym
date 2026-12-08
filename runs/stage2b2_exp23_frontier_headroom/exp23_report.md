# Greenfield Experiment 2.3 — Frontier Headroom & Multi-Incident Stale-Context Shift

- **Resolved Model:** `openai/gpt-6.1-terra` (`ctx=1,050,000`, `in=$1.00/1M`, `out=$5.00/1M`, `cache_read=$0.050/1M`)
- **Blind Subset (`R2`):** `18` stratified cases (`[0, 3, 6]`/suite, `Logs+Traces-Only`, ZERO OS metrics)
- **Calibration `tau_shift`:** `0.0740` (calibrated strictly on `2` cal chains; median stationary=`0.0517`, min cross-incident=`0.0166`)

## Table 1: Part A — Static Single-Incident Frontier Headroom (`18` Blind Cases, `Logs+Traces-Only`)

| Arm | AC@1 | AC@3 | AC@5 | Avg@5 | Lift@5 | RE2 Avg@5 | RE3 Avg@5 | OB / SS / TT Avg@5 | Cortex Tok/Case | 0.6B Ear Tok/Case | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Ref: Qwen3-4B Raw ($0 local) | 11.1% | 33.3% | 50.0% | 34.4% | +16.2pp | 35.6% | 33.3% | 86.7% / 16.7% / 0.0% | 58,793 | 0 | $0.00 |
| Ref: Qwen3-4B grep ($0 local) | 22.2% | 44.4% | 77.8% | 51.1% | +32.9pp | 53.3% | 48.9% | 46.7% / 60.0% / 46.7% | 16,598 | 0 | $0.00 |
| Ref: Qwen3-4B C2 ($0 local) | 33.3% | 55.6% | 61.1% | 48.9% | +30.7pp | 51.1% | 46.7% | 60.0% / 10.0% / 76.7% | 16,975 | 50,008 | $0.00 |
| Arm F0: Frontier 48k Raw Dump | 94.4% | 94.4% | 94.4% | 94.4% | +76.2pp | 88.9% | 100.0% | 100.0% / 100.0% / 83.3% | 74,484 | 0 | $1.6850 |
| Arm F1: Frontier + Raw Toolkit | 61.1% | 77.8% | 83.3% | 75.6% | +57.4pp | 66.7% | 84.4% | 96.7% / 76.7% / 53.3% | 46,881 | 0 | $0.5851 |
| Arm F2: Frontier + grep Toolkit | 61.1% | 88.9% | 94.4% | 83.3% | +65.1pp | 80.0% | 86.7% | 96.7% / 76.7% / 76.7% | 16,980 | 0 | $0.1894 |
| Arm F3: Frontier + MemFog C2-Uncapped | 77.8% | 88.9% | 94.4% | 87.8% | +69.6pp | 86.7% | 88.9% | 96.7% / 83.3% / 83.3% | 21,542 | 72,962 | $0.2413 |

## Table 2: Part B — Multi-Incident Continuous On-Call Drift & Stale-Anchor Scoreboard (`6` Chains / `12` Post-Shift Transitions)

| Policy | W1 AC@1 / Avg@5 | Post-Shift AC@1 | Post-Shift AC@3 | Post-Shift Avg@5 | Stale_Anchor@1 | Stale_Anchor@3 | Shift Trigger Rate | Mean Sess Cortex Tok | Mean Sess 0.6B Ear Tok | USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Policy S1: Append-Only Raw | 66.7% / 86.7% | 66.7% | 91.7% | 90.0% | 0.0% | 8.3% | 0.0% | 173,098 | 0 | $0.2911 |
| Policy S2: Append-Only grep | 50.0% / 86.7% | 66.7% | 91.7% | 86.7% | 0.0% | 33.3% | 0.0% | 85,759 | 0 | $0.1374 |
| Policy S3: MemFog C2 + Shift Eviction | 50.0% / 83.3% | 41.7% | 75.0% | 71.7% | 16.7% | 33.3% | 83.3% | 56,572 | 151,458 | $0.1796 |

## Table 3: Case-by-Case Static Forensics (`18` Blind Cases)

| Case ID | Dataset | Fault | Root Cause | Qwen4B C2 Rk | F0 Rk | F1 Rk | F2 grep Rk | F3 C2-Uncapped Rk |
|---|---|---|---|---:|---:|---:|---:|---:|
| `exp22-re2-ob-051481dd` | RE2-OB | loss | `recommendationservice` | #1 | #1 | #1 | #1 | #1 |
| `exp22-re2-ob-7290cebf` | RE2-OB | mem | `productcatalogservice` | #5 | #1 | #2 | #2 | #2 |
| `exp22-re2-ob-c14c508e` | RE2-OB | cpu | `currencyservice` | #2 | #1 | #1 | #1 | #1 |
| `exp22-re2-ss-03a24525` | RE2-SS | delay | `user` | miss | #1 | #1 | #1 | #1 |
| `exp22-re2-ss-58421845` | RE2-SS | delay | `user` | miss | #1 | #1 | #1 | #1 |
| `exp22-re2-ss-9d44f7f3` | RE2-SS | mem | `catalogue` | miss | #1 | miss | miss | #1 |
| `exp22-re2-tt-151ad100` | RE2-TT | socket | `ts-train-service` | #3 | #1 | #4 | #3 | #3 |
| `exp22-re2-tt-88ea9128` | RE2-TT | mem | `ts-route-service` | #1 | #1 | #2 | #1 | #1 |
| `exp22-re2-tt-ac0ae18c` | RE2-TT | cpu | `ts-order-service` | #1 | miss | miss | #2 | #4 |
| `exp22-re3-ob-22a2d3d0` | RE3-OB | f3 | `adservice` | #3 | #1 | #1 | #1 | #1 |
| `exp22-re3-ob-4aa10ccd` | RE3-OB | f2 | `emailservice` | miss | #1 | #1 | #1 | #1 |
| `exp22-re3-ob-a9d4e958` | RE3-OB | f4 | `adservice` | #1 | #1 | #1 | #1 | #1 |
| `exp22-re3-ss-07ddedb8` | RE3-SS | f1 | `front-end` | miss | #1 | #3 | #2 | #1 |
| `exp22-re3-ss-1677ece3` | RE3-SS | f2 | `front-end` | miss | #1 | #1 | #2 | #1 |
| `exp22-re3-ss-8b5c7d8f` | RE3-SS | f3 | `carts` | #3 | #1 | #1 | #1 | miss |
| `exp22-re3-tt-024bf070` | RE3-TT | f1 | `ts-auth-service` | #1 | #1 | #1 | #1 | #1 |
| `exp22-re3-tt-2e318dec` | RE3-TT | f2 | `ts-route-service` | #1 | #1 | #1 | #1 | #1 |
| `exp22-re3-tt-88395443` | RE3-TT | f4 | `ts-route-service` | miss | #1 | miss | #5 | #1 |

## Table 4: Honest Go/No-Go Verdict & OpenRouter Billing Ledger

- **Verdict:** `NO_GO_FALSIFIED_ON_FRONTIER`
- **Assessment:** On a current flagship frontier cortex, neither static 0.6B anti-UUID triage nor unsupervised subspace-shift eviction cleared the pre-registered win bars over raw/grep.
- **Live Spend:** `$3.2440` (cap `$3.50`, tripped=`False`, live_calls=`450`, disk_cache_hits=`48`, prompt_cache_hit_rate=`48.8%`)
- **Total Tokens:** `prompt=4,735,616` (`cached=2,309,871`), `completion=34,925`, `reasoning=10,120`

