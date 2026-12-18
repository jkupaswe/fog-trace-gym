# Exp SKYDIVE-01 — Stage A Zero-Spend (`$0.00`) Pre-Provisioning Audit

- **Timestamp (UTC)**: `2026-12-18T01:31:47.599888+00:00`
- **Seed**: `20261217`
- **Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` volumes, `$0.0000/hr` burn; settled balance `$10.46299 USD`)
- **All 5 Mandatory Pre-Provisioning Gates**: **`PASS (5 / 5)`**

## 1. Benchmark & Air-Gap Verification (`Gate A1` & `Gate A2`)

| Gate | Check | Result | Verdict |
|---|---|---|---:|
| **Gate A1** | Python AST + callable zero-leakage scan (`skydive01_delta_sensor.py`, `skydive01_protocols.py`, `skydive01_scoring.py`) | `10402` AST nodes, `30` callables, **`0` leaks** (`24` prior SHA-256 locks) | **PASS** |
| **Gate A2a** | Initial broken workspaces evaluated on held-out Playwright + HTTP integration oracle (`evaluate_y_eval_hidden`) | **`0 / 32` (`0.0%`)** | **PASS** |
| **Gate A2b** | Canonical gold-patched workspaces evaluated on held-out `evaluate_y_eval_hidden` | **`32 / 32` (`100.0%`)** | **PASS** |

## 2. Live `$0` `ZeroVLMStateDeltaSensor` & `sqlite3` WAL Coverage (`Gate A3` & `Gate A4`)

| Stratum (`N`) | Live World Defect Class | `ZeroVLMStateDeltaSensor` Result | Verdict |
|---|---|---|---:|
| **`A_Backend` (`8`)** | Pure Python algorithmic/HTTP handler bugs (`0` UI anomalies) | **`0 / 8` (`0.0%`)** UI/DevTools false alarms (`pytest -q` failure captured `8/8`) | **PASS** |
| **`B1_UI_HitTest` (`8`)** | Transparent `z-index: 9999` backdrop, `0px` clip, `translateX` offscreen, sticky header overlap, `#fff`-on-`#fff` zero contrast, JS hydration `TypeError`, `404` script asset, modal close class mismatch | **`8 / 8` (`100.0%`)** structural DOM/DevTools deltas isolated (while CLI `check_cli.py` reported `200 OK`) | **PASS** |
| **`B2_MultiPane_CORS` (`8`)** | Port mismatch, CORS preflight block, `/api/v1` proxy strip, `Pane B` `KeyError` after `202`, `415` Content-Type, missing SQLite schema in `Pane B`, stale `worker.pid` `503`, `/events/stream_poll` `404` | **`8 / 8` (`100.0%`)** cross-pane stderr / DevTools / port deltas isolated | **PASS** |
| **`B3_Temporal_Stall` (`8`)** | Un-newlined `[y/N]: ` prompt, `Enter environment` prompt, non-reentrant `Lock` `/submit` deadlock, `max_retires` infinite retry, `Popen` `PIPE` deadlock, SQLite write lock, stray `input()`, dead port wait | **`8 / 8` (`100.0%`)** early `SIGINT` stall interrupts at mean **`1288.05 ms`** vs. `Arm 0` **`6042.5 ms`** (**`4.691x`** faster) | **PASS** |
| **Gate A4** | `DynamicCache` & tuple `bfloat16` KV byte meter + `10`-poll `2 Hz` `sqlite3` WAL `\Delta S_t` deduplication | `29360128` exact bytes (`28.0000 MiB`); `10`-poll inserts `[2, 0, 0, 0, 0, 0, 0, 0, 0, 0]` (`0` duplicates) | **PASS** |
| **Gate A5** | 4-branch pre-registered verdict engine + mock 5-arm episode execution | All `4 / 4` verdict branches + `5 / 5` protocol arms deterministic | **PASS** |
