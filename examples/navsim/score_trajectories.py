"""Score the trajectories of a CADET NAVSIM run with the devkit's own scorer.

Runs in the NAVSIM environment. It turns a run's ``samples_*.csv`` into the
devkit's submission file and calls the devkit's ``run_pdm_score_from_submission``
on it, so the score is computed by the benchmark and not re-implemented. The
per-call latency of the run is printed beside the score and does not change it.

Usage: score_trajectories.py SPLIT SAMPLES_CSV OUT_DIR [devkit overrides...]
(the overrides are the data-path settings the devkit scripts take, for example
``navsim_log_path=...``; the metric cache is ``$NAVSIM_EXP_ROOT/metric_cache``
unless ``metric_cache_path=...`` is given)
"""

import csv
import json
import os
import pickle
import statistics
import subprocess
import sys

import numpy as np

from navsim.common.dataclasses import Trajectory

SCRIPT = "navsim/planning/script/run_pdm_score_from_submission.py"


def main(split: str, samples_csv: str, out_dir: str, overrides) -> None:
    stages = {"one": {}, "two": {}}
    latencies = []
    with open(samples_csv) as handle:
        for row in csv.DictReader(handle):
            stages[row["stage"]][row["token"]] = Trajectory(
                np.array(json.loads(row["poses"]), dtype=np.float32)
            )
            latencies.append(float(row["e2e_latency_ms"]))
    os.makedirs(out_dir, exist_ok=True)
    submission = os.path.join(out_dir, "submission.pkl")
    with open(submission, "wb") as handle:
        pickle.dump(
            {"first_stage_predictions": [stages["one"]], "second_stage_predictions": [stages["two"]]},
            handle,
        )
    script = os.path.join(os.environ["NAVSIM_DEVKIT_ROOT"], SCRIPT)
    subprocess.run(
        [sys.executable, script, "train_test_split=" + split, "submission_file_path=" + submission,
         "output_dir=" + out_dir, *overrides],
        check=True,
    )
    latencies.sort()
    print(
        "calls={} latency_ms median={:.2f} p95={:.2f} max={:.2f}".format(
            len(latencies),
            statistics.median(latencies),
            latencies[int(0.95 * (len(latencies) - 1))],
            latencies[-1],
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
