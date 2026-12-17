# Ch3 platform check in CADET: Class A and B (directional)

Draft for merging with the C part. All network numbers are "delay mode": constant RTT injected in CADET (each direction RTT/2), no live wifi or 5G links, no probes. CARLA 0.9.15, async world, port 2100. Ch3 results stay frozen; this is a parity check on another platform, not a new experiment.

## Claim table (n = 5 reps per cell unless stated; mean +- sd)

| claim | verdict | numbers |
|---|---|---|
| A1 cloud first detection > 50 m | holds | 60.1 +- 6.0 m (n=5); confirmed (3 frames) 53.7 m |
| A2 edge about 38 m, about 1.5 s after cloud | weaker | edge 53.5 +- 7.2 m; cloud minus edge 6.6 m = 0.66 s at 10 m/s. Direction holds, magnitude does not |
| A3 edge speed error about 2x cloud | reversed (not distinguishable) | edge 0.20 +- 0.20 m/s, cloud 0.26 +- 0.10 m/s, ratio 0.77; sds overlap |
| A4 device detects only within about 20 m, speed unreliable | weaker on distance, holds on speed | Orin YOLO11n PyTorch 36.2 +- 0.7 m, "Orin, not like-for-like" (Ch3 was a Pi 5 NCNN, about 150 ms). Speed: 1 to 2 position estimates per run, never the 3+ needed, so unusable (Ch3: unreliable) |
| A5 ordering cloud > edge > device | weaker | first detection 60.1 > 53.5 > 36.2 m holds; speed error does not order (cloud 0.26, edge 0.20, device none) |
| B1 cloud detects first, stops farther, more at higher speed | weaker | cloud minus device stop, mean over vehicles: 20 mph +15.3, 40 mph +12.1, 60 mph +5.2 m (Ch3 stored 40 mph car: +22.0). Positive in 8 of 9 cells (truck at 60 mph -0.7 +- 0.5: both unsafe); detection 7 to 16 m earlier (Ch3 about 20 m); the advantage shrinks with speed instead of growing |
| B2 device stops near or inside the unsafe zone at 40 and 60 mph | weaker | stop distance from the obstacle centre: 40 mph 49.5 +- 15.8 m (n=15 over vehicles), 0 of 15 within 10 m; 60 mph 9.0 +- 26.2 m (n=15), 6 of 15 within 10 m or past the obstacle. The unsafe zone is not defined in the repo; 10 m is my threshold |
| B3 under a 60 ms tail the cloud advantage shrinks toward the device | holds | cloud minus device stop, tail vs baseline: 20 mph +10.4 vs +15.3, 40 mph +8.9 vs +12.1, 60 mph +2.5 vs +5.2 m; first detection unchanged within noise (cell table in `b_paired.md`); truck 60 mph tail +0.4 m |

Per-cell paired differences (same seed): `results/cadet_ch3/b_paired.md`; all cell means: `cells.csv`.

Verdict rules were fixed before the full grid and not tuned. Likely causes where a claim is weaker: (A2, A4) the CADET app sends one frame at a time and the edge and cloud paths differ only by the injected 22 ms and by TensorRT, so the cloud-edge gap is small; the Orin runs YOLO11n much faster than a Pi 5. (A3) the speed fit uses about 10 positions at 2.8 m spacing (about 0.28 s per frame), so its error is noise-dominated at n=5. (B1) braking uses CADET's B app as is; the stop distance is dominated by braking physics at 60 mph, which compresses the detection advantage.

## Configs used

- Scenes and apps as on carla-0.9.15 (W6 Class B commits `fd060bd`, `1478e02` cherry-picked; surveillance app `e047b4e`), raw depth bytes for A, JPEG q90 for B. No payload-aware delay, no 5G traces, no re-encoding changes.
- A: static roadside RGB+depth camera, target at 10 m/s from 140 m, run ends at 10 m; speed from a 10-position fit. cloud = YOLO11x .pt on the A6000 with constant 22 ms RTT; edge = YOLO11l TensorRT FP16 engine (`yolo11l_fp16_a6000.engine`, 480x640) on the A6000, no added delay; device = YOLO11n .pt on orin3 reached over the lab wire, no added delay.
- B: camera 10 fps, static obstacle about 300 m ahead (CARLA car), vehicles audi.tt, carlamotors.carlacola, kawasaki.ninja at 20/40/60 mph. device = YOLO11m .pt on orin3; cloud = YOLO11x .pt on the A6000 at 22 ms RTT; tail = same at 60 ms RTT. Rate-aware trigger (k=2, 0.5 s window), control local at about 50 Hz (logged: 50.6 +- 0.4 Hz device, 50.8 +- 0.4 cloud, 51.5 +- 0.4 tail), brake-to-stop about 27 m as in stored Ch3.
- Seeds 1..5 per cell. Quality Epic, as the W6 smoke runs (Low did not produce camera frames in B).
- Grid run: A 3 tiers x 5; B baseline 18 cells x 5 = 90; tail 9 cells x 5 = 45; obstacle size at 40 mph (car, person, bike(motorcycle) x device, cloud) 6 cells x 5 = 30. 165 runs (A 15), 0 missing.

## Wall time

Solo run: about 55 s (CARLA start about 16 to 20 s, active 13 to 19 s, teardown about 10 s, no model-load wait). Full grid 180 runs took about 4.5 h wall with the A6000 and orin3 locks shared with other jobs (about 1.5 min per run on average); one restart for a scenario container killed (code 137) in two runs, repeated.

## Per-tier inference times (server-side, mean per request, from `server_metrics`)

| tier | model | infer ms (mean +- sd over runs) |
|---|---|---|
| A cloud | YOLO11x pt, A6000 | 29.8 (app handle 19.2) |
| A edge | YOLO11l TRT FP16, A6000 | 22.7 (app handle 12.0) |
| A device | YOLO11n pt, Orin | 55.2 (app handle 38.3) |
| B device | YOLO11m pt, Orin | 61.6 +- 41.3 (n=60; one cluster of slow runs under shared Orin load) |
| B cloud | YOLO11x pt, A6000 | 34.6 +- 0.7 (n=60); tail 34.8 +- 0.5 (n=45) |

`infer_ms` includes JPEG or depth decode and the reply; the "handle" figure is the app's own timing. Both include CARLA sharing the A6000.

## Skipped frames (camera frames not sent because one is in flight)

A: about 67 to 68 per run of about 135 camera ticks (one frame at a time, 0.28 s per round). B: cloud 2.0, device 4.1 (sd 21.8, a few runs on a loaded Orin), 60 ms tail 47.7 +- 17.0 per run; an estimate from capture times, not a counter.

## Deviations and caveats

- Device tier is the Orin reached over the lab wire (a CADET `external` server node), not an on-board device; no emulated delay on it.
- A5000 (Ch3) vs A6000 here; Orin vs Pi 5 for A device.
- CARLA shares the A6000 with the cloud and edge servers.
- Obstacle-size cells use the repo's "bike" (motorcycle) for bicycle.
