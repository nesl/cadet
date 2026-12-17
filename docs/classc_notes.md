# Class C notes

## Shared rule, all three classes

| placement | injected delay |
|---|---|
| device | none (the real device link only) |
| edge | replay of a measured wired-LAN ping trace |
| cloud | `wifi`, `5g` or `public_cloud` trace, plus payload-size delay |

The rule is set by the overlay files in `configs/placement/`, which the Class A,
B and C configs extend. Placement follows the Ch3 meaning: the first letter is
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
