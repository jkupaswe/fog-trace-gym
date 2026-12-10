# Exp SAE-01b — Stage A Un-Strided Lexical-Onset Audit (`$0.00` GPU Spend)

- **Machine-Readable Verdict**: `NO_GO_RCAEVAL_SILENT_LOGS`
- **Hard Stage A Kill Gate (`< 12` qualifying cases)**: **TRIGGERED** (`7 / 269` clean qualifying cases `< 12`; **`1 / 269`** with actual error/warn/fault text inside the first `450` post-inject tokens)
- **Stage B Verda Provisioning**: **ABORTED AT `$0.00` GPU SPEND** (`0` active VMs, `0` volumes, `$0.0000/hr` burn rate)
- **Exhaustive Coverage**: Scanned **`269 / 269` (`100%`)** `has_logs == True` cases across `RE2-OB` (`90`), `RE2-SS` (`90`), and `RE2-TT` (`89`).

## 1. Why `RCAEval` `RE2` Fails the Un-Strided Photons-in-the-Room Gate

1. **`84.8%` (`228 / 269`) of `RE2` cases have completely silent `root_cause_service` logs throughout `[t_inject, t_inject + 60s]`**:
   - `32 / 269` cases (`productcatalogservice` in `RE2-OB`, `ts-train-service` in `RE2-TT`, etc.) have zero `root_cause_service` lines exported in `logs.parquet`.
   - Another `196 / 269` cases emit 100% routine pre-fault steady-state `INFO` templates across `[t_inject, t_inject + 60s]` because `RE2`'s chaos injections (`stress-ng` CPU/memory/disk contention, `tc netem` packet delay/loss, socket exhaustion) degrade latency/OS metrics without logging exceptions inside the victim service.
   - In **`7 / 228`** of those silent-RC cases, **upstream caller/bystander containers** emit genuine novel error skeletons (e.g., HTTP `500`, `SocketTimeoutException`, upstream RPC `DeadlineExceeded`) while `root_cause_service` itself logs nothing unusual.
2. **Synthetic Load-Generator Username & JWT Entropy Trap (`27` false-positive cases caught and neutralized)**:
   - Under naive `<TS>/<IP>/<HEX>/<NUM>` masking alone, `27` steady-state `INFO` cases (`17` `re2ss_orders_*`, `8` `re2ss_user_*`, `2` `re2tt_ts-auth-service_*`) trigger false `[a-zA-Z_]{3,}` novelty solely because Sock Shop's Locust generator synthesizes random alphabetic strings (`username=BqalaVFgs`, `PaymentRequest` customer names `'vukaieece'`) and TrainTicket logs fresh HMAC-SHA256 base64url JWT signatures (`eyJhbGci...`) on every healthy request.
   - Normalizing `<JWT>` and load-generator `<USER>` fields alongside `<TS>/<IP>/<HEX>/<NUM>` eliminates all `27` synthetic-ID false positives.
3. **Timeout Grace-Period Lag Pushes Genuine RC Error Logs Past `1,000–49,000` Tokens**:
   - Across all `269` cases, `21` cases eventually emit genuine error/crash text (`ERROR`, `WARN`, `Killed`, `exit=terminated`, `DEADLINE_EXCEEDED`) on `root_cause_service` within `[t_inject, t_inject + 60s]`.
   - However, during the `10s–30s` RPC/TCP timeout grace period after `t_inject`, un-strided microservices emit `1,000–49,000` tokens of normal `INFO` traffic before the timeout/crash line fires — leaving only **`7 / 269` qualifying cases (`< 12` Hard Kill Gate)** (and only `1 / 269` error-bearing within `450` tokens).

## 2. Dataset-Level Audit Table by System (`N = 269` Un-Strided `RE2` Cases)

| System | Scanned | RC Zero Logs | `>=1,400` Pre Toks | Clean RC Novel (`[0,+60s]`) | Clean Novel + `>=1,400` Pre | **Qualifies Stage B (`<450` tok)** | **Error-Bearing Qualifies** | Raw `<USER>`/`<JWT>` FPs | Silent-RC w/ Bystander Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RE2-OB` | 90 | 19 | 69 | 6 (5 err) | 4 | **2** | **1** | 0 | 5 |
| `RE2-SS` | 90 | 0 | 90 | 21 (12 err) | 21 | **5** | **0** | 25 | 0 |
| `RE2-TT` | 89 | 13 | 71 | 14 (4 err) | 10 | **0** | **0** | 2 | 2 |
| **TOTAL** | **269** | **32** | **230** | **41 (21 err)** | **35** | **7 (< 12)** | **1** | **27** | **7** |

## 3. Dataset-Level Audit Table by Fault Type (`N = 269`)

| Fault Type | Scanned | `>=1,400` Pre Toks | Clean RC Novel (`[0,+60s]`) | Clean Novel + `>=1,400` Pre | **Qualifies Stage B (`<450` tok)** | **Error-Bearing Qualifies** | Raw `<USER>`/`<JWT>` FPs | Silent-RC w/ Bystander Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu` | 44 | 38 | 2 (1 err) | 2 | **0** | **0** | 4 | 1 |
| `mem` | 45 | 39 | 4 (1 err) | 3 | **0** | **0** | 5 | 5 |
| `disk` | 45 | 39 | 5 (2 err) | 5 | **2** | **0** | 2 | 0 |
| `delay` | 45 | 37 | 11 (0 err) | 9 | **2** | **0** | 4 | 0 |
| `loss` | 45 | 38 | 19 (17 err) | 16 | **3** | **1** | 6 | 1 |
| `socket` | 45 | 39 | 0 (0 err) | 0 | **0** | **0** | 6 | 0 |

## 4. All 7 Qualifying Cases vs. Delayed Genuine-Error Cases

### 4.1 The Only `7 / 269` Qualifying Clean-Skeleton Cases (`< 12` Kill Gate)

| Case | System | Fault | Pre Toks | 1st Novel Tok Offset | 1st Error Tok Offset | 1st Novel Message |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `re2ob_emailservice_loss_1` | `RE2-OB` | `loss` | 6540 | `+420` | `None` | `starting the email service in dummy mode.` |
| `re2ob_emailservice_loss_3` | `RE2-OB` | `loss` | 6780 | `+100` | `+190` | `starting the email service in dummy mode.` |
| `re2ss_carts_delay_1` | `RE2-SS` | `delay` | 15768 | `+0` | `None` | `{"t":{"$date":"2024-01-19T11:10:28.607+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":` |
| `re2ss_carts_delay_2` | `RE2-SS` | `delay` | 16052 | `+0` | `None` | `{"t":{"$date":"2024-01-20T04:32:12.226+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":` |
| `re2ss_carts_disk_2` | `RE2-SS` | `disk` | 15756 | `+0` | `None` | `{"t":{"$date":"2024-01-19T16:55:26.223+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":` |
| `re2ss_carts_loss_2` | `RE2-SS` | `loss` | 16012 | `+0` | `None` | `{"t":{"$date":"2024-01-20T05:31:14.996+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":` |
| `re2ss_orders_disk_2` | `RE2-SS` | `disk` | 60871 | `+231` | `+615` | `2024-01-21T07:51:22.165+0000 I -        [conn3] end connection 127.0.0.6:59793 (6 connections now open)` |

### 4.2 Genuine Error-Bearing RC Cases (Delayed Beyond `450` Post-Inject Tokens or `0` Pre-Fault Logs)

| Case | System | Fault | Pre Toks | 1st Error Tok Offset | First Error Message |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `re2ob_checkoutservice_loss_1` | `RE2-OB` | `loss` | 13122 | `+1016` | `2024/01/16 03:38:29 traces export: context deadline exceeded: rpc error: code = Unavailable desc = upstream re` |
| `re2ob_productcatalogservice_loss_1` | `RE2-OB` | `loss` | 0 | `+0` | `2024/01/15 18:20:47 traces export: context deadline exceeded: rpc error: code = DeadlineExceeded desc = contex` |
| `re2ob_productcatalogservice_loss_2` | `RE2-OB` | `loss` | 0 | `+0` | `2024/01/17 19:18:47 traces export: context deadline exceeded: rpc error: code = DeadlineExceeded desc = contex` |
| `re2ob_recommendationservice_loss_1` | `RE2-OB` | `loss` | 19148 | `+10976` | `Transient error StatusCode.DEADLINE_EXCEEDED encountered while exporting traces to jaeger-collector.telemetry:` |
| `re2ss_catalogue_loss_1` | `RE2-SS` | `loss` | 28254 | `+5193` | `ts=2024-01-18T18:25:37Z caller=main.go:158 exit=terminated` |
| `re2ss_catalogue_loss_3` | `RE2-SS` | `loss` | 28152 | `+12216` | `ts=2024-01-20T01:36:59Z caller=main.go:158 exit=terminated` |
| `re2ss_orders_disk_1` | `RE2-SS` | `disk` | 61026 | `+1042` | `Killed` |
| `re2ss_orders_disk_2` | `RE2-SS` | `disk` | 60871 | `+615` | `2024-01-21T07:51:22.165+0000 I -        [conn3] end connection 127.0.0.6:59793 (6 connections now open)` |
| `re2ss_orders_loss_1` | `RE2-SS` | `loss` | 60853 | `+14163` | `2024-01-18 19:44:10.142 ERROR [orders,,,] 7 --- [p-nio-80-exec-3] o.a.c.c.C.[.[.[/].[dispatcherServlet]    : S` |
| `re2ss_orders_loss_2` | `RE2-SS` | `loss` | 60851 | `+4686` | `2024-01-20 10:36:31.968 ERROR [orders,,,] 7 --- [p-nio-80-exec-7] o.a.c.c.C.[.[.[/].[dispatcherServlet]    : S` |
| `re2ss_orders_loss_3` | `RE2-SS` | `loss` | 60842 | `+3227` | `2024-01-20 11:02:59.293 ERROR [orders,,,] 7 --- [p-nio-80-exec-7] o.a.c.c.C.[.[.[/].[dispatcherServlet]    : S` |
| `re2ss_payment_loss_1` | `RE2-SS` | `loss` | 16181 | `+1156` | `ts=2024-01-18T21:02:50Z caller=main.go:92 exit=terminated` |
| `re2ss_payment_loss_2` | `RE2-SS` | `loss` | 16246 | `+3614` | `ts=2024-01-20T17:08:14Z caller=main.go:92 exit=terminated` |
| `re2ss_user_loss_1` | `RE2-SS` | `loss` | 29074 | `+20610` | `ts=2024-01-18T22:21:29.519762785Z caller=main.go:166 exit=terminated` |
| `re2ss_user_loss_2` | `RE2-SS` | `loss` | 28629 | `+34290` | `ts=2024-01-21T00:04:23.281582677Z caller=main.go:166 exit=terminated` |
| `re2ss_user_loss_3` | `RE2-SS` | `loss` | 28796 | `+25886` | `ts=2024-01-21T00:30:23.012227708Z caller=server.go:110 err="read tcp 10.104.1.86:57474->10.108.14.33:27017: i/` |
| `re2tt_ts-route-service_cpu_1` | `RE2-TT` | `cpu` | 32282 | `+88286` | `2024-01-22 15:42:54.479  WARN 1 --- [o-11178-exec-11] org.mongodb.driver.connection            : Got socket ex` |
| `re2tt_ts-route-service_mem_1` | `RE2-TT` | `mem` | 32254 | `+9441` | `2024-01-25 10:46:18.129  WARN 1 --- [io-11178-exec-7] org.mongodb.driver.connection            : Got socket ex` |
| `re2tt_ts-train-service_loss_1` | `RE2-TT` | `loss` | 0 | `+0` | `2024-02-20 17:03:57.267  WARN 1 --- [io-14567-exec-9] org.mongodb.driver.connection            : Got socket ex` |
| `re2tt_ts-travel-service_loss_3` | `RE2-TT` | `loss` | 38259 | `+49798` | `2024-02-20 19:09:18.314 ERROR 1 --- [io-12346-exec-3] o.a.c.c.C.[.[.[/].[dispatcherServlet]    : Servlet.servi` |

## 5. Decoded Un-Strided Log Examples (6 Representative Cases)

### Example 1 — Completely Silent RC Logs (`cpu` fault, 0 novel skeletons): `re2ob_checkoutservice_cpu_3` (`RE2-OB`, `fault=cpu`, `rc=checkoutservice`)
- Pre-fault `[-300s, 0)` RC lines: `378` (`tail350_tokens=13030`) | Onset `[0, +60s]` RC lines: `75` | Clean novel: `False` (`1st_offset=None`, `1st_err_offset=None`) | Qualifies Stage B: `False`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `checkoutservice [PlaceOrder] user_id="9aa00767-22fc-44cf-9aac-284695d6cfcc" user_currency="EUR`
  - `checkoutservice payment went through (transaction_id: a22978c2-1ba7-44ac-a934-398794d1bc6a)`
  - `checkoutservice order confirmation email sent to "someone@example.com`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `checkoutservice [PlaceOrder] user_id="d89dff6b-eaef-4c17-91ad-92de609fdde5" user_currency="EUR`
  - `checkoutservice payment went through (transaction_id: 2751339e-1f57-44ad-af53-114cfea8aec4)`
  - `checkoutservice order confirmation email sent to "someone@example.com`

### Example 2 — Silent RC Logs While Upstream Bystander Container Emits Novel Fault/Error Skeleton: `re2ob_currencyservice_mem_2` (`RE2-OB`, `fault=mem`, `rc=currencyservice`)
- Pre-fault `[-300s, 0)` RC lines: `11801` (`tail350_tokens=2897`) | Onset `[0, +60s]` RC lines: `2140` | Clean novel: `False` (`1st_offset=None`, `1st_err_offset=None`) | Qualifies Stage B: `False`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `currencyservice conversion request successful`
  - `currencyservice Getting supported currencies...`
  - `currencyservice conversion request successful`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `currencyservice Getting supported currencies...`
  - `currencyservice conversion request successful`
  - `currencyservice Getting supported currencies...`
- **Bystander Novel Error (`frontend` at `T+42.0s`, `new_words=['ads', 'failed', 'retrieve']`)**:
  - `frontend failed to retrieve ads`

### Example 3 — Synthetic Load-Generator Random Username Artifact (`orders` / `user`, masked by `<USER>`): `re2ss_orders_cpu_1` (`RE2-SS`, `fault=cpu`, `rc=orders`)
- Pre-fault `[-300s, 0)` RC lines: `620` (`tail350_tokens=60756`) | Onset `[0, +60s]` RC lines: `110` | Clean novel: `False` (`1st_offset=None`, `1st_err_offset=None`) | Qualifies Stage B: `False`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `orders 2024-01-18 19:17:04.302  INFO [orders,177293853da2e9520ce612c27cf14f59,9c0a1f57878fdcce,false] 7 --- [p-nio-80-exec-8] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authoris`
  - `orders 2024-01-18 19:17:07.573  INFO [orders,94556fa7279fb62f52df398bca689025,e574ed6f8011da26,false] 7 --- [-nio-80-exec-10] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Add`
  - `orders 2024-01-18 19:17:07.578  INFO [orders,94556fa7279fb62f52df398bca689025,e574ed6f8011da26,false] 7 --- [-nio-80-exec-10] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authoris`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `orders 2024-01-18 19:17:10.708  INFO [orders,0650a35c9a49cd5689185a7c57ce9f46,11afb08ca65f4ab8,false] 7 --- [p-nio-80-exec-6] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Add`
  - `orders 2024-01-18 19:17:10.712  INFO [orders,0650a35c9a49cd5689185a7c57ce9f46,11afb08ca65f4ab8,false] 7 --- [p-nio-80-exec-6] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authoris`
  - `orders 2024-01-18 19:17:10.804  INFO [orders,d04a1bc3215389f346b1ec9fb6ff3bee,87b98321fedb3376,false] 7 --- [-nio-80-exec-11] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Add`
- **Raw Unmasked Synthetic-Payload Hit (`new_words=['vukaieece']`, eliminated by `<USER>`/`<JWT>`)**:
  - `orders 2024-01-18 19:17:10.708  INFO [orders,0650a35c9a49cd5689185a7c57ce9f46,11afb08ca65f4ab8,false] 7 --- [p-nio-80-exec-6] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Address{id=null, number='123',`

### Example 4 — Synthetic HMAC-SHA256 JWT Signature Artifact (`ts-auth-service`, masked by `<JWT>`): `re2tt_ts-auth-service_socket_1` (`RE2-TT`, `fault=socket`, `rc=ts-auth-service`)
- Pre-fault `[-300s, 0)` RC lines: `1632` (`tail350_tokens=39298`) | Onset `[0, +60s]` RC lines: `284` | Clean novel: `False` (`1st_offset=None`, `1st_err_offset=None`) | Qualifies Stage B: `False`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `ts-auth-service 2024-01-23 03:45:06.926  INFO 1 --- [io-12340-exec-7] auth.security.UserDetailsServiceImpl     : UsernamePasswordAuthenticationToken  username :fdse_microservice`
  - `ts-auth-service 2024-01-23 03:45:07.083  INFO 1 --- [io-12340-exec-7] auth.service.impl.TokenServiceImpl       : eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmZHNlX21pY3Jvc2VydmljZSIsInJvbGVzIjpbIlJPTEVfVVNFUiJdLCJpZCI6IjRkMmE0NmM3LT`
  - `ts-auth-service 2024-01-23 03:45:07.083  INFO 1 --- [io-12340-exec-7] auth.service.impl.TokenServiceImpl       : 4d2a46c7-71cb-4cf1-b5bb-b68406d9da6f   USER ID`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `ts-auth-service 2024-01-23 03:45:08.009  INFO 1 --- [io-12340-exec-3] auth.service.impl.TokenServiceImpl       : LOGIN USER :fdse_microservice __ 111111 __ null`
  - `ts-auth-service 2024-01-23 03:45:08.009  INFO 1 --- [io-12340-exec-3] auth.security.UserDetailsServiceImpl     : UsernamePasswordAuthenticationToken  username :fdse_microservice`
  - `ts-auth-service 2024-01-23 03:45:08.167  INFO 1 --- [io-12340-exec-3] auth.service.impl.TokenServiceImpl       : eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmZHNlX21pY3Jvc2VydmljZSIsInJvbGVzIjpbIlJPTEVfVVNFUiJdLCJpZCI6IjRkMmE0NmM3LT`
- **Raw Unmasked Synthetic-Payload Hit (`new_words=['zpbbbdtysfd_e']`, eliminated by `<USER>`/`<JWT>`)**:
  - `ts-auth-service 2024-01-23 03:45:08.167  INFO 1 --- [io-12340-exec-3] auth.service.impl.TokenServiceImpl       : eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmZHNlX21pY3Jvc2VydmljZSIsInJvbGVzIjpbIlJPTEVfVVNFUiJdLCJpZCI6IjRkMmE0NmM3LTcxY2ItNGNmMS1iNWJiLWI2ODQwNmQ5ZGE2Zi`

### Example 5 — Genuine RC Error Onset (`loss` / `disk`), Delayed >3,200 Tokens Past `t_inject`: `re2ss_orders_loss_3` (`RE2-SS`, `fault=loss`, `rc=orders`)
- Pre-fault `[-300s, 0)` RC lines: `610` (`tail350_tokens=60842`) | Onset `[0, +60s]` RC lines: `704` | Clean novel: `True` (`1st_offset=3227`, `1st_err_offset=3227`) | Qualifies Stage B: `False`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `orders 2024-01-20 11:02:48.861  INFO [orders,7f52ec9580bb50e24f266af3db2e354c,84c468d823f5d905,false] 7 --- [p-nio-80-exec-9] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authoris`
  - `orders 2024-01-20 11:02:50.407  INFO [orders,da53679324d312d3b8bc3a532c327d2c,b42868fcc48c7692,true] 7 --- [-nio-80-exec-10] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Addr`
  - `orders 2024-01-20 11:02:50.412  INFO [orders,da53679324d312d3b8bc3a532c327d2c,b42868fcc48c7692,true] 7 --- [-nio-80-exec-10] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authorise`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `orders 2024-01-20 11:02:52.211  INFO [orders,79dd121a3f6589a801f77af36faf07bf,9f8f139c8c25820b,false] 7 --- [p-nio-80-exec-5] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Add`
  - `orders 2024-01-20 11:02:52.217  INFO [orders,79dd121a3f6589a801f77af36faf07bf,9f8f139c8c25820b,false] 7 --- [p-nio-80-exec-5] w.w.s.o.controllers.OrdersController     : Received payment response: PaymentResponse{authoris`
  - `orders 2024-01-20 11:02:52.971  INFO [orders,9ee4e632cf976bc6c245b1f7a3fa4416,551144a96f6b4ea0,false] 7 --- [p-nio-80-exec-4] w.w.s.o.controllers.OrdersController     : Sending payment request: PaymentRequest{address=Add`
- **First Clean Novel RC Line (`T+7.0s`, `offset=3227 toks`, `new_words=['cause', 'context', 'create', 'dispatcherservlet', 'due', 'error', 'exception', 'failed', 'for', 'from']`)**:
  - `orders 2024-01-20 11:02:59.293 ERROR [orders,,,] 7 --- [p-nio-80-exec-7] o.a.c.c.C.[.[.[/].[dispatcherServlet]    : Servlet.service() for servlet [dispatcherServlet] in context with path [] threw exception [Request processing failed; nested except`
- **Bystander Novel Error (`front-end` at `T+7.0s`, `new_words=['create', 'due', 'error', 'exception', 'illegalstateexception', 'internal', 'java', 'lang', 'message', 'timestamp']`)**:
  - `front-end Order response: {"statusCode":500,"body":{"timestamp":1705748579305,"status":500,"error":"Internal Server Error","exception":"java.lang.IllegalStateException","message":"Unable to create order due to unspecified IO error.","path":`

### Example 6 — Qualifying Clean-Skeleton Case (`carts-db` Routine MongoDB `INFO` Connection Log, Not Fault Text): `re2ss_carts_delay_1` (`RE2-SS`, `fault=delay`, `rc=carts`)
- Pre-fault `[-300s, 0)` RC lines: `235` (`tail350_tokens=15768`) | Onset `[0, +60s]` RC lines: `34` | Clean novel: `True` (`1st_offset=0`, `1st_err_offset=None`) | Qualifies Stage B: `True`
- **Un-strided Pre-Fault RC Lines (`ts < t_inject`)**:
  - `carts 	at zipkin.reporter.AsyncReporter$Builder.lambda$build$0(AsyncReporter.java:153) [zipkin-reporter-0.6.9.jar!/:na]`
  - `carts 	at zipkin.reporter.AsyncReporter$Builder$$Lambda$1.run(Unknown Source) [zipkin-reporter-0.6.9.jar!/:na]`
  - `carts 	at java.lang.Thread.run(Thread.java:750) [na:1.8.0_372]`
- **Un-strided Post-Inject RC Lines (`t_inject <= ts <= t_inject + 60s`)**:
  - `carts-db {"t":{"$date":"2024-01-19T11:10:28.607+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":"Connection accepted","attr":{"remote":"127.0.0.6:44089","uuid":"8c1a99d9-36c3-4316-be97-10a57a08b6a4`
  - `carts-db {"t":{"$date":"2024-01-19T11:10:28.889+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":"Connection accepted","attr":{"remote":"127.0.0.6:55849","uuid":"0420d8c3-f49b-4842-a204-9db5ccd62451`
  - `carts-db {"t":{"$date":"2024-01-19T11:10:29.112+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":"Connection accepted","attr":{"remote":"127.0.0.6:58731","uuid":"88ef2492-9577-4261-af28-f5eed0d5f49e`
- **First Clean Novel RC Line (`T+5.0s`, `offset=0 toks`, `new_words=['accepted', 'connection', 'connectioncount', 'connectionid', 'listener', 'network', 'remote', 'uuid']`)**:
  - `carts-db {"t":{"$date":"2024-01-19T11:10:28.607+00:00"},"s":"I",  "c":"NETWORK",  "id":22943,   "ctx":"listener","msg":"Connection accepted","attr":{"remote":"127.0.0.6:44089","uuid":"8c1a99d9-36c3-4316-be97-10a57a08b6a4","connectionId":19,"connecti`

