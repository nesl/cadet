# Class C notes: old-run corrections

## Injected delay on the device tier in old Class C runs

The old Class C runner applied the traced network delay to the device-to-Orin
detector link. Rule: when `network` was not `none` and perception ran on the Orin,
every frame was delayed by a trace sample before the send and again after the
reply (the Orin detector class in `runners/sc/pipeline.py`, built in
`runners/sc/servers.py` and given the trace). A device tier on a real
link of about 0.8 ms therefore also carried the wifi or 5g delay. Cloud
perception got the same trace on its own hop, so the delay did not depend on the
placement.

Affected old runs: 58 run directories with `orin_host` set and `network` in
`wifi` or `5g` (30 wifi, 28 5g). Each has `orin_up` rows in `delays.csv`, which
confirms the delay was applied. They are the `v3_*_dd_*`, `v3_*_dc_*` runs and the
`st_*_orin`, `st_*_edge`, `sh_*` Orin and edge-rung runs with a network. The
list is `old_runs_device_delay.csv` in the SSD archive folder. The old results
are unchanged.

## Shared rule, all three classes

| placement | injected delay |
|---|---|
| device | none (the real Orin link only) |
| edge | replay of a measured wired-LAN ping trace |
| cloud | `wifi`, `5g` or `public_cloud` trace, plus payload-size delay |

The rule is set by the overlay files in `configs/placement/`, which the Class A,
B and C configs extend. The edge trace is 1000 RTT samples (56 B ping, 5 per
second, p50 0.65 ms, p99 0.74 ms, max 0.84 ms) between the simulator host and
the Orin, recorded while other CPU work was running on the simulator host
(load average about 4). Placement follows the Ch3 meaning: the first letter is
where perception runs, the second where control runs (d device, c cloud), set
independently, and the cloud network applies to whichever is remote. Edge is an
extra placement for perception only.

## Payload-aware delay

A trace sample is the round trip time of a 20480 B probe. A frame uplink adds
`(payload bytes - 20480) / bandwidth`; replies and control messages are small
and keep the trace sample alone (`reference_bytes` and `bandwidth_mbps` in the
link config). Bandwidth comes from `scripts/fit_probe_bandwidth.py`, run on the
probe logs of three sizes (20480, 40960, 512000 B):

| profile | bandwidth Mbit/s | fit error at 40960 B | source |
|---|---|---|---|
| wifi | 11.478 | +4% | wifi probe log |
| 5g and public_cloud | 0.526 | +40% (fit 432 ms, median 308 ms) | raw 5G probe log |

The 5g trace is a quantile mapping of the raw 5G log at 20480 B only, so it
shares the raw log's bandwidth. The 5G delay is not linear in size, so the fit is
loose for payloads between 40 kB and 500 kB. A probe at
image-like sizes on the real 5G link would settle the loose region.

## Payload rule and per-class payload

Depth is sent only where the remote side uses it. Class A and the Class C DNN
pipeline send the RGB frame as a JPEG and depth as a 16-bit lossless PNG (1.5 cm
steps over 1000 m), on every tier. Class B and the VLM, VLA and WAM pipelines send
RGB only. JPEG quality is the `jpeg_quality` app parameter (default 90, until the
accuracy screen picks one). Each frame's payload is logged as `payload_bytes`.

Median payload per frame, estimated from earlier data (not yet measured in the
new apps; the first run of each app replaces these):

| class | content | estimate | basis |
|---|---|---|---|
| A | 800x600 JPEG q90 + depth PNG | 234 kB | 200-frame set JPEG median 68 kB; depth PNG 166 kB, scaled by pixel count from the old Class C depth share |
| B | 800x600 JPEG q90, RGB only | 68 kB (q75: 39 kB) | 200-frame set, q75 39, q85 53, q90 68, q95 104 kB |
| C | 960x512 JPEG q90 + depth PNG | 258 kB | old Class C log: JPEG 88.5 kB, depth PNG about 170 kB |

Extra uplink delay beyond the trace sample (payload minus 20480 B, over the
fitted bandwidth):

| class | wifi | 5g and public_cloud |
|---|---|---|
| A | +0.15 s | +3.2 s |
| B (q90) | +0.03 s | +0.7 s |
| C | +0.17 s | +3.6 s |

Depth is about two thirds of the A and C payload. Earlier logs held raw or zlib frames (A 1.85 MB, B 600 kB), which the JPEG
encoding replaces.

## Headway for the closed-loop C app

Target gap `d0 + h * v` with d0 = 5 m and h = 1.0 s (user decision), set in
`examples/leader_follower/varying.yaml`.

## Varying-leader Class C config

`varying.yaml`: 80 s profile, three hard brakes (to 2, 3 and 3 m/s at 5 to 6
m/s^2), no standstill, and the 90 degree curve at 5 m/s. The sweep covers
placement (dd, dc, cd, cc), the remote profile (edge, wifi, 5g, public_cloud) and
the model (yolov8s, yolov8x): 32 runs per controller, of which the dd rows
repeat. Real cells: dd once plus 3 placements by 4 profiles = 13 per model and
controller, 78 cells with 2 models and 3 controllers. Controllers: PID (default),
MPC (`controller_type=mpc`) and the delay-sensitive variant (`gap_kg=2.0`,
`gap_ff=false`). Metrics on sim time are in `examples/leader_follower/metrics.py`
(gap-error RMS, minimum TTC, gap closing in each brake, jerk, control effort,
sim/wall, valid at 0.95 or above).

Inner speed loop, on a vehicle model (`tests/unit/test_follow_loops.py`): steps
0 to 10, 10 to 4 and 4 to 10 m/s give no oscillation (overshoot under 10%, at
most 2 crossings, within 10% in under 5 s). The loop leaves a steady offset of
about 0.5 m/s at 10 m/s in the model, because the integral gain is small against
drag; the outer gap integral absorbs it. The model is not CARLA, so the one short
CARLA step run is still to do.

## SUSPECT runs (kept on disk, not edited)

Simulator time ran slower than wall time, so the wall-clock delays are
compressed in simulator time. All three are below the 0.95 sim/wall limit and are
not to be cited, averaged or recomputed from.

| run | sim/wall | wall s | sim s |
|---|---|---|---|
| `sh_yolo11m_trt_orin_none_r0` | 0.37 | 113.9 | 42.0 |
| `st_yolov8x_cloud_none_r1` | 0.56 | 75.3 | 42.0 |
| `st_yolov8x_cloud_wifi_r0` | 0.78 | 53.2 | 42.0 |
