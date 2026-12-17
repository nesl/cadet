"""Score the runs of the Ch3 Class C comparison and write one CSV row per run.

What this is for:
    Reads each run directory's frames.csv, trace.csv and summary.json and writes
    the per-run metrics the Ch3 claims are scored on: following-distance error
    against the controller's own setpoint (desired gap = 15 m + 1.5 s * speed) and
    against the constant 15 m, jerk, loop rate, the share of frames
    with a perceived gap, the per-tier stage times and whether the ego followed.

How it fits into CADET:
    ``python -m examples.leader_follower.score_runs <runs_dir> <out.csv>``. The
    runs directory holds one directory per cell (``<cell>/<run id>/``); a cell
    named ``sort_*`` is the tracker-substitution side cell. Standard library only.
"""
import csv
import glob
import json
import math
import os
import statistics
import sys

LANE_X = 396.0
OFF_LANE_M = 2.5      # ego further than this from the lane centre line has left the lane
RUNAWAY_GAP_M = 100.0
DESIRED_D0, DESIRED_H = 15.0, 1.5
STAGES = ("infer_ms", "tracker_ms", "planner_ms", "perception_ms", "control_ms")


def _num(text):
    return float(text) if text not in ("", None) else None


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _jerk(trace):
    """Mean and 95th percentile |jerk| (m/s^3) of the ego, from its speed resampled to 10 Hz."""
    times = [float(r["sim_time"]) for r in trace]
    speeds = [float(r["ego_speed"]) for r in trace]
    grid, v, i = [], [], 0
    t = times[0]
    while t <= times[-1]:
        while i + 1 < len(times) and times[i + 1] < t:
            i += 1
        grid.append(t)
        v.append(speeds[i])
        t += 0.1
    acc = [(b - a) / 0.1 for a, b in zip(v, v[1:])]
    jerk = [abs(b - a) / 0.1 for a, b in zip(acc, acc[1:])]
    jerk.sort()
    return sum(jerk) / len(jerk), jerk[int(0.95 * (len(jerk) - 1))]


def score(cell_dir):
    run_dir = glob.glob(os.path.join(cell_dir, "*", "frames.csv"))[0].rsplit("/", 1)[0]
    frames = list(csv.DictReader(open(os.path.join(run_dir, "frames.csv"))))
    trace = list(csv.DictReader(open(os.path.join(run_dir, "trace.csv"))))
    summary = json.load(open(os.path.join(run_dir, "summary.json")))
    moving = [r for r in trace if float(r["leader_speed"]) > 0.5]
    err = [float(r["gap_m"]) - (DESIRED_D0 + DESIRED_H * float(r["ego_speed"])) for r in moving]
    gaps = [float(r["gap_m"]) for r in trace]
    off_lane = max(abs(float(r["ego_x"]) - LANE_X) for r in trace) > OFF_LANE_M
    perc_err = [abs(float(r["gap_error_m"])) for r in frames if r["gap_error_m"] != ""]
    jerk_mean, jerk_p95 = _jerk(moving)
    name = os.path.basename(cell_dir.rstrip("/"))
    row = {
        "cell": name, "run_id": os.path.basename(run_dir),
        "group": "side_sort_cloud" if name.startswith("sort_") else "main",
        "combo": name.split("_")[-2], "rep": name.split("_r")[-1],
        "valid_follow": int(not summary["collision"] and not off_lane and max(gaps) < RUNAWAY_GAP_M),
        "off_lane": int(off_lane), "collision": int(summary["collision"]),
        "min_gap_m": min(gaps), "max_gap_m": max(gaps), "final_gap_m": gaps[-1],
        "gap_err_rms_m": math.sqrt(sum(e * e for e in err) / len(err)),
        "gap_err_abs_mean_m": sum(abs(e) for e in err) / len(err),
        "gap_err_15m_abs_mean_m": sum(abs(float(r["gap_m"]) - DESIRED_D0) for r in moving) / len(moving),
        "perc_err_abs_mean_m": sum(perc_err) / len(perc_err) if perc_err else "",
        "jerk_abs_mean": jerk_mean, "jerk_abs_p95": jerk_p95,
        "loop_hz": summary["loop_hz"], "frames_answered": summary["frames_answered"],
        "frames_skipped": summary["frames_skipped"],
        "perceived_frac": sum(1 for r in frames if r["perceived_gap_m"] != "") / len(frames),
        "rtt_ms_p50": _median([_num(r["rtt_ms"]) for r in frames]),
        "cloud_ms_p50": _median([_num(r["cloud_ms"]) for r in frames]),
    }
    for stage in STAGES:
        tier_key = "control_tier" if stage == "control_ms" else "perception_tier"
        for tier in ("device", "cloud"):
            row["{}_{}".format(stage, tier)] = _median([_num(r[stage]) for r in frames if r[tier_key] == tier])
    return row


def main(runs_dir, out_csv):
    rows = [score(d) for d in sorted(glob.glob(os.path.join(runs_dir, "*_r[0-9]*"))) if glob.glob(os.path.join(d, "*", "frames.csv"))]
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
