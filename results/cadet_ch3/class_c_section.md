## Class C (leader-follower) in CADET: directional parity check

Status: draft. This is a platform parity check, not a new experiment. Ch3 results stay frozen.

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

### Claims (verdicts against the stored Ch3 reference)

| claim | verdict | evidence |
|---|---|---|
| C1/C5: dd lowest following-distance error and lowest or near-lowest jerk | reversed | cc is best (2.59 m, jerk 5.8). dd is 3.56 m on followed runs (12.74 m with the runaway), jerk 11.7, about twice cc and cd. |
| C2: dc oscillates, jerk comparable to dd | holds | dc jerk 11.70 +/- 8.79 against dd 11.67 +/- 2.23; r0 oscillated and r4 left the lane. |
| C3: cc has occasional error valleys, is inconsistent, has the highest jerk | reversed | cc is the most consistent cell (sd 0.01 m) and has jerk 5.8, close to cd (5.3) and half of dd and dc. |
| C4: cd perception delay hurts distance error; jerk slightly better than cc | holds (weak) | cd error 3.04 vs cc 2.59 m (hurts); cd jerk 5.32 vs 5.81 (slightly better). The error difference is about 0.45 m with n = 5. |
| C6: MPC on device ~9x cloud MPC | outside +/-20% | 6.28 ms on the Orin vs 2.94 ms on the A6000 = 2.1x (n = 3 device, n = 10 cloud). |
| C6: SORT ~2x DeepSORT speed | outside +/-20% | Both in the cloud: SORT 0.43 ms vs DeepSORT 2.92 ms = 6.8x. |
| C6: YOLOv8s ~60% lower latency than YOLOv8x on the device | holds | 25.3 ms vs 64.7 ms on the Orin = 61% lower. |

Likely cause of the reversal for C1/C3/C5: in this port the device tier's YOLOv8s loses the leader in some runs (dd r4 63% perceived), and the two runs that did not follow are both device-perception or device-control runs. With cloud perception (YOLOv8x), every run followed. No tuning was done to force a match.

### Per-tier inference times (medians, ms)

| stage | device (Orin) | cloud (A6000) |
|---|---|---|
| detector | YOLOv8s 25.3 (n = 10 runs); YOLOv8x 64.7 (n = 6) | YOLOv8x 18.7 (n = 10) |
| tracker | SORT 0.97 | DeepSORT 2.92; SORT 0.43 |
| controller | PID 0.39; MPC 6.28 (n = 3) | MPC 2.94 |

Round-trip time (p50) per combo: dd 105, dc 132, cd 109, cc 112 ms. Cloud hop (device to cloud and back, including cloud work): about 82-84 ms in cd and cc. Where the ~95 ms went: client zlib compression of the raw frame (140 ms), fixed by JPEG (27 ms). Frames are dropped while one is in flight (latest-only); no redundant queueing.

### Wall time

48 grid runs plus the extra smoke and pre-checks. Per-run wall median 110 s (1.75 h of run time recorded in the progress log), with lock waits up to about 50 minutes per run while the A6000 was held at higher priority.

### Verified and inferred

- Verified: every number above comes from the run files under the Class C run files (sha256 in `class_c_manifest.sha256`).
- Inferred: the explanation for the C1/C3/C5 reversal and for the SORT/DeepSORT ratio (DeepSORT includes a GPU feature extractor).
