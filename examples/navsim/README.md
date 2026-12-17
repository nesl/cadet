# NAVSIM planning

A planner served over a NAVSIM split, one call per observation, with the
latency of every call recorded. The score comes from the devkit, not from CADET.

CADET stays on its own Python; the devkit stays in its own environment. The two
meet in files:

1. `export_observations.py SPLIT OUT_DIR` (devkit env) writes
   `planning_manifest.json`, one sample per planner call.
2. `cadet run examples/navsim/constant_velocity.yaml --app-module examples.navsim.app`
   with `source.path` set to that folder replays it at the log rate (2 Hz,
   `source.fps`) through the client and server roles and writes
   `samples_<node>.csv` (token, stage, trajectory, latency).
3. `score_trajectories.py SPLIT SAMPLES_CSV OUT_DIR [overrides]` (devkit env)
   builds the devkit's submission file from the CSV and calls the devkit's own
   scorer. Latency is printed beside the score and does not change it.

Delay rule: none yet. A late answer is still scored. A rule that lets delay
change the score (stale observation, deadline miss) is a decision for later.
