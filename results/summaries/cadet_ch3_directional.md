# Ch3 platform check in CADET: Classes A, B and C (directional)

Directional only. No raw Ch3 logs exist, so every comparison is against the stored Ch3 reference values, not against re-run Ch3 data. Ch3 results stay frozen; this is a parity check on another platform, not a new experiment. A and B numbers: network effects are "delay mode" (constant RTT injected in CADET, each direction RTT/2), no live wifi or 5G links, no probes. CARLA 0.9.15, async world. Verdict rules were fixed before the full grids and not tuned.

## Claim table (holds / weaker / reversed; mean +- sd; n = 5 per cell unless stated)

| claim | verdict | numbers |
|---|---|---|
| A1 cloud first detection > 50 m | holds | 60.1 +- 6.0 m (n=5); confirmed (3 frames) 53.7 m |
| A2 edge about 38 m, about 1.5 s after cloud | weaker | edge 53.5 +- 7.2 m; cloud minus edge 6.6 m = 0.66 s at 10 m/s. Direction holds, magnitude does not |
| A3 edge speed error about 2x cloud | reversed (not distinguishable) | edge 0.20 +- 0.20 m/s, cloud 0.26 +- 0.10 m/s, ratio 0.77; sds overlap |
| A4 device detects only within about 20 m, speed unreliable | weaker on distance, holds on speed | Orin YOLO11n PyTorch 36.2 +- 0.7 m, "Orin, not like-for-like" (Ch3 was a Pi 5 NCNN, about 150 ms). Speed: 1 to 2 position estimates per run, never the 3+ needed, so unusable (Ch3: unreliable) |
| A5 ordering cloud > edge > device | weaker | first detection 60.1 > 53.5 > 36.2 m holds; speed error does not order (cloud 0.26, edge 0.20, device none) |
| B1 cloud detects first, stops farther, more at higher speed | weaker | cloud minus device stop, mean over vehicles: 20 mph +15.3, 40 mph +12.1, 60 mph +5.2 m (Ch3 stored 40 mph car: +22.0). Positive in 8 of 9 cells (truck at 60 mph -0.7 +- 0.5: both unsafe); detection 7 to 16 m earlier (Ch3 about 20 m); the advantage shrinks with speed instead of growing |
| B2 device stops near or inside the unsafe zone at 40 and 60 mph | weaker | stop distance from the obstacle centre: 40 mph 49.5 +- 15.8 m (n=15 over vehicles), 0 of 15 within 10 m; 60 mph 9.0 +- 26.2 m (n=15), 6 of 15 within 10 m or past the obstacle. The unsafe zone is not defined in the repo; 10 m is the threshold used here |
| B3 under a 60 ms tail the cloud advantage shrinks toward the device | holds | cloud minus device stop, tail vs baseline: 20 mph +10.4 vs +15.3, 40 mph +8.9 vs +12.1, 60 mph +2.5 vs +5.2 m; first detection unchanged within noise (cell table in `b_paired.md`); truck 60 mph tail +0.4 m |
| C1/C5: dd lowest following-distance error and lowest or near-lowest jerk | reversed | cc is best (2.59 m, jerk 5.8). dd is 3.56 m on followed runs (12.74 m with the runaway), jerk 11.7, about twice cc and cd. |
| C2: dc oscillates, jerk comparable to dd | holds | dc jerk 11.70 +/- 8.79 against dd 11.67 +/- 2.23; r0 oscillated and r4 left the lane. |
| C3: cc has occasional error valleys, is inconsistent, has the highest jerk | reversed | cc is the most consistent cell (sd 0.01 m) and has jerk 5.8, close to cd (5.3) and half of dd and dc. |
| C4: cd perception delay hurts distance error; jerk slightly better than cc | holds (weak) | cd error 3.04 vs cc 2.59 m (hurts); cd jerk 5.32 vs 5.81 (slightly better). The error difference is about 0.45 m with n = 5. |
| C6: MPC on device ~9x cloud MPC | outside +/-20% | 6.28 ms on the Orin vs 2.94 ms on the A6000 = 2.1x (n = 3 device, n = 10 cloud). |
| C6: SORT ~2x DeepSORT speed | outside +/-20% | Both in the cloud: SORT 0.43 ms vs DeepSORT 2.92 ms = 6.8x. |
| C6: YOLOv8s ~60% lower latency than YOLOv8x on the device | holds | 25.3 ms vs 64.7 ms on the Orin = 61% lower. |

Class C verdict words are kept as written in its section ("holds (weak)" is a weak hold; "outside +/-20%" means the ratio missed the stated Ch3 value by more than 20%). The C6 rows are inference-time ratios, not control outcomes.

Per-cell paired differences (same seed): `results/cadet_ch3/b_paired.md`; all cell means: `cells.csv`.

Verdict rules were fixed before the full grid and not tuned. Likely causes where a claim is weaker: (A2, A4) the CADET app sends one frame at a time and the edge and cloud paths differ only by the injected 22 ms and by TensorRT, so the cloud-edge gap is small; the Orin runs YOLO11n much faster than a Pi 5. (A3) the speed fit uses about 10 positions at 2.8 m spacing (about 0.28 s per frame), so its error is noise-dominated at n=5. (B1) braking uses CADET's B app as is; the stop distance is dominated by braking physics at 60 mph, which compresses the detection advantage.

Likely cause of the reversal for C1/C3/C5: in this port the device tier's YOLOv8s loses the leader in some runs (dd r4 63% perceived), and the two runs that did not follow are both device-perception or device-control runs. With cloud perception (YOLOv8x), every run followed. No tuning was done to force a match.

## Class A and B

### Configs used

- Scenes and apps as on carla-0.9.15 (Class B commits `fd060bd`, `1478e02` cherry-picked; surveillance app `e047b4e`), raw depth bytes for A, JPEG q90 for B. No payload-aware delay, no 5G traces, no re-encoding changes.
- A: static roadside RGB+depth camera, target at 10 m/s from 140 m, run ends at 10 m; speed from a 10-position fit. cloud = YOLO11x .pt on the A6000 with constant 22 ms RTT; edge = YOLO11l TensorRT FP16 engine (`yolo11l_fp16_a6000.engine`, 480x640) on the A6000, no added delay; device = YOLO11n .pt on the Orin reached over the lab wire, no added delay.
- B: camera 10 fps, static obstacle about 300 m ahead (CARLA car), vehicles audi.tt, carlamotors.carlacola, kawasaki.ninja at 20/40/60 mph. device = YOLO11m .pt on the Orin; cloud = YOLO11x .pt on the A6000 at 22 ms RTT; tail = same at 60 ms RTT. Rate-aware trigger (k=2, 0.5 s window), control local at about 50 Hz (logged: 50.6 +- 0.4 Hz device, 50.8 +- 0.4 cloud, 51.5 +- 0.4 tail), brake-to-stop about 27 m as in stored Ch3.
- Seeds 1..5 per cell. Quality Epic, as the Class B smoke runs (Low did not produce camera frames in B).
- Grid run: A 3 tiers x 5; B baseline 18 cells x 5 = 90; tail 9 cells x 5 = 45; obstacle size at 40 mph (car, person, bike(motorcycle) x device, cloud) 6 cells x 5 = 30. 165 runs (A 15), 0 missing.

### Wall time

Solo run: about 55 s (CARLA start about 16 to 20 s, active 13 to 19 s, teardown about 10 s, no model-load wait). Full grid 180 runs took about 4.5 h wall with the A6000 and Orin locks shared with other jobs (about 1.5 min per run on average); one restart for a scenario container killed (code 137) in two runs, repeated.

### Per-tier inference times (server-side, mean per request, from `server_metrics`)

| tier | model | infer ms (mean +- sd over runs) |
|---|---|---|
| A cloud | YOLO11x pt, A6000 | 29.8 (app handle 19.2) |
| A edge | YOLO11l TRT FP16, A6000 | 22.7 (app handle 12.0) |
| A device | YOLO11n pt, Orin | 55.2 (app handle 38.3) |
| B device | YOLO11m pt, Orin | 61.6 +- 41.3 (n=60; one cluster of slow runs under shared Orin load) |
| B cloud | YOLO11x pt, A6000 | 34.6 +- 0.7 (n=60); tail 34.8 +- 0.5 (n=45) |

`infer_ms` includes JPEG or depth decode and the reply; the "handle" figure is the app's own timing. Both include CARLA sharing the A6000.

### Skipped frames (camera frames not sent because one is in flight)

A: about 67 to 68 per run of about 135 camera ticks (one frame at a time, 0.28 s per round). B: cloud 2.0, device 4.1 (sd 21.8, a few runs on a loaded Orin), 60 ms tail 47.7 +- 17.0 per run; an estimate from capture times, not a counter.

## Class C (leader-follower)

### Configuration

- Device tier: YOLOv8s + SORT + PID on the Orin (PyTorch). Cloud tier: YOLOv8x + DeepSORT + MPC on the A6000.
- Combos: dd, dc, cd, cc (first letter = where perception runs, second = where control runs).
- Image 920x512, RGB + depth, linear prediction + Frenet planner. The leader follows the predetermined CLASPR route and speed profile.
- Target gap: fixed 15 m (headway 0, standstill term 15 m), the Ch3 specification. Gap error is scored against 15 m. Start gap 15 m.
- Network: CADET delay mode, constant 22 ms RTT on cloud stages (the Ch3 wifi p50). The device is reached over a real LAN link with no added delay. No payload-aware delay, no 5G traces, no TensorRT.
- n = 5 per main cell. A run "did not follow" if it collided, left the lane (> 2.5 m from the lane centre) or reached a gap above 100 m. Runs that did not follow are counted in `all`, and listed separately.
- Transport: JPEG (q90) RGB + 16-bit PNG depth. This is a stated setup difference from Ch3's zlib raw frames: zlib cost the client about 140 ms a frame (loop 3.8 Hz); JPEG about 27 ms (loop 5.1-5.9 Hz). At the 15 m geometry JPEG did not change detection (dd: 89% perceived with JPEG, 100% with zlib; RMS error 3.27 vs 3.26 m).
- Loop rate 4.9-5.6 Hz in the main cells against Ch3's 10 Hz camera. Setup difference.
- Jerk is computed from ego speed resampled to 10 Hz and is not comparable to Ch3's reported value. Use it only for the ordering across cells.
- DeepSORT code and parameters are identical to CLASPR's. The only substitute is `scipy.optimize.linear_sum_assignment` for lapsolver (no Python 3.8 wheel).
- Locks: the A6000 job at priority 4, Orin lock held per run. Lock order was changed mid-grid from A6000-outer to Orin-outer to match the A and B grid after a lock deadlock; no result changes.

### Results (mean +/- sd over runs; gap error = RMS against 15 m, metres)

| cell | n | followed | RMS gap error, all runs | RMS gap error, followed runs | jerk, followed runs | loop Hz | perceived share |
|---|---|---|---|---|---|---|---|
| dd | 5 | 4 | 12.74 +/- 20.52 | 3.56 +/- 0.50 | 11.67 +/- 2.23 | 5.44 | 0.87 |
| dc | 5 | 4 | 4.25 +/- 2.38 | 4.17 +/- 2.74 | 11.70 +/- 8.79 | 4.94 | 0.98 |
| cd | 5 | 5 | 3.04 +/- 0.07 | 3.04 +/- 0.07 | 5.32 +/- 0.98 | 5.62 | 0.99 |
| cc | 5 | 5 | 2.59 +/- 0.01 | 2.59 +/- 0.01 | 5.81 +/- 0.57 | 5.51 | 0.99 |

Did not follow (counted): dd r4 (runaway, max gap 129 m, perceived 63%), dc r4 (left the lane). dc r0 followed but oscillated (RMS 8.3 m, jerk 24.9).

Side cells (labelled, not Ch3 config):

| side cell | n | followed | RMS gap error (followed) | jerk (followed) |
|---|---|---|---|---|
| cc, SORT in cloud ("tracker substitution, not Ch3 config") | 5 | 5 | 2.63 +/- 0.09 | 5.59 +/- 0.24 |
| cd, SORT in cloud (same label) | 5 | 5 | 3.02 +/- 0.02 | 5.44 +/- 0.38 |
| dd, YOLOv8x on the device ("substitution, not Ch3 config") | 3 | 3 | 3.27 +/- 0.27 | 9.10 +/- 2.42 |
| dc, YOLOv8x on the device (same label) | 3 | 3 | 2.70 +/- 0.02 | 5.47 +/- 0.33 |
| dd, MPC on the device ("side cell: MPC on device, not in the Ch3 combo set") | 3 | 3 | 3.09 +/- 0.51 | 10.79 +/- 1.53 |
| headway 15 m + 1.5 s*v, start gap 30 m: cc / cd | 3 / 3 | 3 / 3 | 13.9 / 14.3 (vs 15 m) | 21.7 / 22.8 |
| headway: dc / dd | 3 / 3 | 0 / 0 | did not follow | did not follow |

The headway cells use the CLASPR headway law and a 30 m start gap. The leader is small in frame at those gaps: YOLOv8s on the device perceived 21-24% of frames and did not follow. This was the cause of the earlier dd/dc failures, not the transport.

### Per-tier inference times (medians, ms)

| stage | device (Orin) | cloud (A6000) |
|---|---|---|
| detector | YOLOv8s 25.3 (n = 10 runs); YOLOv8x 64.7 (n = 6) | YOLOv8x 18.7 (n = 10) |
| tracker | SORT 0.97 | DeepSORT 2.92; SORT 0.43 |
| controller | PID 0.39; MPC 6.28 (n = 3) | MPC 2.94 |

Round-trip time (p50) per combo: dd 105, dc 132, cd 109, cc 112 ms. Cloud hop (device to cloud and back, including cloud work): about 82-84 ms in cd and cc. Where the ~95 ms went: client zlib compression of the raw frame (140 ms), fixed by JPEG (27 ms). Frames are dropped while one is in flight (latest-only); no redundant queueing.

### Wall time

48 grid runs plus the extra smoke and pre-checks. Per-run wall median 110 s (1.75 h of run time recorded in the progress log), with lock waits up to about 50 minutes per run while the A6000 was held at higher priority.

## Deviations and caveats

- Device tier is the Orin reached over the lab wire (a CADET `external` server node), not an on-board device; no emulated delay on it.
- A5000 (Ch3) vs A6000 here; Orin vs Pi 5 for A device.
- CARLA shares the A6000 with the cloud and edge servers.
- Obstacle-size cells use the repo's "bike" (motorcycle) for bicycle.
- Class C: setup differences from Ch3 are the transport (JPEG against zlib raw frames), the loop rate (4.9-5.6 Hz against a 10 Hz camera), and the jerk computation (10 Hz resampled speed; use only for ordering across cells). Detector, tracker and controller run in PyTorch, no TensorRT; the tier hardware differs from Ch3.
- Class C `did not follow` runs are counted in the `all` columns and listed separately; n = 5 per main cell is small, so the 0.45 m cd versus cc difference and the dd/dc spread are not statistically established.
- No raw Ch3 logs exist: all verdicts are against stored reference values.

### Verified and inferred

- Verified: every Class C number comes from the committed run tables under `results/cadet_ch3/` (`class_c_runs.csv`, `class_c_groups.csv`, sha256 in `class_c_manifest.sha256`); Class A and B numbers from `cells.csv`, `runs_A.csv.gz`, `runs_B.csv.gz` and `b_paired.md`.
- Inferred: the explanation for the C1/C3/C5 reversal and for the SORT/DeepSORT ratio (DeepSORT includes a GPU feature extractor), and the likely causes given for the weaker A and B claims.
