"""Chapter 3 platform check: Class A (surveillance) and Class B (braking) cells, 5 seeded reps each.

Each run is one ``scripts/ch3_run.sh`` call under the A6000 lock (and the Orin lock for the Orin tier). Per-run
rows go to ``<out>/<class>/runs.csv``, the run's small files to ``<out>/<class>/runs/``, and a sha256 manifest is
written at the end. Re-running skips finished runs.

    python3 scripts/ch3_ab.py --out /path/out --claspr /path/to/lock/scripts [--only A|B|baseline|tail]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPS = 5
ATTEMPTS = 3
CLOUD_RTT_MS = 22.0
TAIL_RTT_MS = 60.0
OBSTACLE_Y = -122.393723  # the static obstacle (open_loop_braking_scenario.py), along the ego's road
OBSTACLE_SIZES = ("car", "person", "bike")


def delay(rtt_ms):
    """The link override for a constant RTT: each direction of a ``both`` link takes half."""
    return ["links.0.network.distribution={{kind: constant, value_ms: {}}}".format(rtt_ms / 2)]


def tier_sets(model, artifact, rtt_ms):
    sets = ["models.model=" + model, "models.registry.{}.per_device.gpu={}".format(model, artifact)]
    return sets + (delay(rtt_ms) if rtt_ms else ["links.0.network.mode=none"])


A_TIERS = {  # tier: (sets, on the Orin)
    "cloud": (tier_sets("yolo11x", "yolo11x.pt", CLOUD_RTT_MS), False),
    "edge": (tier_sets("yolo11l", "engines/yolo11l_fp16_a6000.engine", 0), False),
    "device": (tier_sets("yolo11n", "yolo11n.pt", 0), True),
}
B_VEHICLES = ("audi.tt", "carlamotors.carlacola", "kawasaki.ninja")
B_SPEEDS = ("20mph", "40mph", "60mph")


def cells():
    """(phase, class, cell id, config, app module, sets, on_orin), in priority order."""
    out = []
    for tier, (sets, orin) in A_TIERS.items():
        out.append(("baseline", "A", "A_" + tier, "examples/surveillance/surveillance.yaml",
                    "examples.surveillance.app", sets, orin))
    cloud = tier_sets("yolo11x", "yolo11x.pt", CLOUD_RTT_MS)
    for veh in B_VEHICLES:
        for speed in B_SPEEDS:
            base = ["source.scenario.ego_vehicle=" + veh, "source.scenario.ego_speed=" + speed]
            out.append(("baseline", "B", "B_{}_{}_device".format(veh, speed), "examples/braking/classb/classb_braking.yaml",
                        "examples.braking.classb.app", base + tier_sets("yolo11m", "yolo11m.pt", 0), True))
            out.append(("baseline", "B", "B_{}_{}_cloud".format(veh, speed), "examples/braking/classb/classb_braking.yaml",
                        "examples.braking.classb.app", base + cloud, False))
            out.append(("tail", "B", "B_{}_{}_cloud60".format(veh, speed), "examples/braking/classb/classb_braking.yaml",
                        "examples.braking.classb.app", base + tier_sets("yolo11x", "yolo11x.pt", TAIL_RTT_MS), False))
    for obj in OBSTACLE_SIZES:
        for tier, model, art, rtt, orin in (("device", "yolo11m", "yolo11m.pt", 0, True),
                                            ("cloud", "yolo11x", "yolo11x.pt", CLOUD_RTT_MS, False)):
            out.append(("size", "B", "B_size_{}_{}".format(obj, tier), "examples/braking/classb/classb_braking.yaml",
                        "examples.braking.classb.app",
                        ["source.scenario.ego_vehicle=audi.tt", "source.scenario.ego_speed=40mph",
                         "source.scenario.target_object=" + obj] + tier_sets(model, art, rtt), orin))
    return out


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def server_ms(run):
    """Server-side inference time and queue wait per request, in ms."""
    rows = read_csv(os.path.join(run, "server_metrics_server.csv"))
    return mean([float(r["inference_s"]) * 1000 for r in rows]), len(rows)


def score_a(run, rep, fps=10.0):
    summary = json.load(open(os.path.join(run, "summary.json")))
    frames = read_csv(os.path.join(run, "frames.csv"))
    ticks = (float(frames[-1]["capture_sim"]) - float(frames[0]["capture_sim"])) * fps + 1
    infer, _ = server_ms(run)
    return {"first_detection_m": summary["first_detection_m"], "confirmed_detection_m": summary["confirmed_detection_m"],
            "speed_error_mps": summary["speed_error_mean_mps"], "speed_estimates": summary["speed_estimates"],
            "frames_sent": summary["frames_sent"], "skipped_frames_est": round(ticks - summary["frames_sent"]),
            "infer_ms": infer, "server_ms": mean([float(f["server_ms"]) for f in frames if f["server_ms"]])}


def score_b(run, rep):
    log = open(os.path.join(run, "logs", "client_client.log")).read()
    server = open(os.path.join(run, "logs", "server_server.log")).read()
    metres = lambda what: float(m.group(1)) if (m := re.search(what + r" ([\d.-]+) m from", log)) else None
    brake, stop = metres("brake received"), metres("stopped")
    rows = read_csv(next(glob.iglob(os.path.join(run, "*_latency_location_log.csv"))))
    loc = lambda text: float(text.strip("()").split(",")[1])
    first = re.search(r"first detection (\d+)", server)
    detect = None
    if first:
        detect = loc(rows[int(first.group(1))]["frame_capture_loc"]) - OBSTACLE_Y
    times = [float(r["frame_capture_time"]) for r in rows]
    infer, _ = server_ms(run)
    return {"detect_m": detect, "brake_m": brake, "stop_m": stop,
            "loop_hz": float(re.search(r"control loop ([\d.]+) Hz", log).group(1)), "frames_sent": len(rows),
            "skipped_frames_est": round((times[-1] - times[0]) * 10 + 1 - len(rows)),
            "rtt_p50_ms": float(re.search(r"round trip p50 ([\d.]+) ms", log).group(1)), "infer_ms": infer}


def run_one(args, cls, cell, config, module, sets, orin, rep):
    cmd = [os.path.join(args.claspr, "runners/gpulock.sh"), os.path.join(ROOT, "scripts/ch3_run.sh"),
           config, module, "--set", "experiment.seed={}".format(rep), "--set", "source.carla.quality=Epic",
           "--set", "experiment.max_startup_s=600"]
    for item in sets:
        cmd += ["--set", item]
    if orin:
        cmd = [os.path.join(args.claspr, "runners/orinlock.sh")] + cmd
    env = dict(os.environ, CLASPR_PRIO="3")
    if not orin:
        env.pop("ORIN_SSH", None)
    for _ in range(ATTEMPTS):   # a run whose scenario container is killed is repeated
        done = subprocess.run(cmd, env=env, cwd=args.claspr, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        run_id = re.findall(r"\[orch\] run (\S+) ok", done.stdout)
        if run_id:
            break
        with open(os.path.join(args.out, "logs", "failed_runs.log"), "a") as fh:
            fh.write("== {} rep {}\n{}\n".format(cell, rep, done.stdout[-1500:]))
    if not run_id:
        return None
    run = glob.glob("outputs/*/*/{}".format(run_id[-1]))[0]
    row = (score_a if cls == "A" else score_b)(run, rep)
    keep = os.path.join(args.out, cls, "runs", "{}_rep{}".format(cell, rep))
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(run, keep, ignore=shutil.ignore_patterns("client_frames", "*.jpg", "*.png"))
    shutil.rmtree(run)
    shutil.rmtree(os.path.dirname(run) + "/server_detections", ignore_errors=True)
    return dict(row, cell=cell, rep=rep, run_id=run_id[-1])


def manifest(out):
    lines = []
    for path in sorted(glob.glob(os.path.join(out, "*", "**", "*"), recursive=True)):
        if os.path.isfile(path) and not path.endswith("manifest.sha256"):
            lines.append("{}  {}".format(hashlib.sha256(open(path, "rb").read()).hexdigest(), os.path.relpath(path, out)))
    with open(os.path.join(out, "manifest.sha256"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--claspr", required=True, help="directory holding runners/gpulock.sh and orinlock.sh")
    parser.add_argument("--phases", default="baseline,tail,size")
    args = parser.parse_args()
    os.chdir(ROOT)
    args.out = os.path.abspath(args.out)
    wanted = args.phases.split(",")
    for phase in wanted:
        for rep in range(1, REPS + 1):
            for ph, cls, cell, config, module, sets, orin in cells():
                if ph != phase:
                    continue
                table = os.path.join(args.out, cls, "runs.csv")
                os.makedirs(os.path.dirname(table), exist_ok=True)
                existing = read_csv(table) if os.path.exists(table) else []
                if any(r["cell"] == cell and r["rep"] == str(rep) for r in existing):
                    continue
                row = run_one(args, cls, cell, config, module, sets, orin, rep)
                print(cell, rep, row, flush=True)
                if row is None:
                    continue
                new = not os.path.exists(table)
                with open(table, "a", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                    writer.writerow(row)
    manifest(args.out)


if __name__ == "__main__":
    main()
