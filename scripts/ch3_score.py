"""Score the Chapter 3 directional claims from the per-run tables written by ch3_ab.py.

    python3 scripts/ch3_score.py <ch3 out dir> <results dir>

Writes cells.csv (mean and sd per cell) and claims.md (the claim table), and gzips the per-run tables.
"""
import csv
import gzip
import os
import shutil
import statistics as st
import sys
from collections import defaultdict

MIN_SPEED_ESTIMATES = 3
SPEED_MPS = {"20mph": 8.94, "40mph": 17.88, "60mph": 26.82}


def load(path):
    with open(path) as fh:
        return [{k: (float(v) if v not in ("", "None") and k not in ("cell", "run_id") else None) if k not in ("cell", "run_id") else v
                 for k, v in r.items()} for r in csv.DictReader(fh)]


def stats(values):
    values = [v for v in values if v is not None]
    return (st.mean(values), st.stdev(values) if len(values) > 1 else 0.0, len(values)) if values else (None, None, 0)


def fmt(triple, digits=1):
    mean, sd, n = triple
    return "n/a (n=0)" if mean is None else "{:.{d}f} +- {:.{d}f} (n={})".format(mean, sd, n, d=digits)


def by_cell(rows, fields):
    cells = defaultdict(list)
    for row in rows:
        cells[row["cell"]].append(row)
    return {cell: {f: stats([r[f] for r in rs]) for f in fields} for cell, rs in cells.items()}


def verdict(holds, weaker=False):
    return "holds" if holds else ("weaker" if weaker else "reversed")


def main(out, dest):
    os.makedirs(dest, exist_ok=True)
    a_rows, b_rows = load(os.path.join(out, "A", "runs.csv")), load(os.path.join(out, "B", "runs.csv"))
    for row in a_rows:
        if row["speed_estimates"] < MIN_SPEED_ESTIMATES:   # too few positions for a speed fit to be an estimate
            row["speed_error_mps"] = None
    fields_a = ["first_detection_m", "confirmed_detection_m", "speed_error_mps", "infer_ms", "skipped_frames_est"]
    fields_b = ["detect_m", "brake_m", "stop_m", "loop_hz", "infer_ms", "skipped_frames_est"]
    cells_a, cells_b = by_cell(a_rows, fields_a), by_cell(b_rows, fields_b)
    with open(os.path.join(dest, "cells.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["cell", "metric", "mean", "sd", "n"])
        for cells in (cells_a, cells_b):
            for cell, metrics in sorted(cells.items()):
                for metric, (mean, sd, n) in metrics.items():
                    writer.writerow([cell, metric, mean, sd, n])
    for cls, rows in (("A", a_rows), ("B", b_rows)):
        with open(os.path.join(out, cls, "runs.csv"), "rb") as src, gzip.open(os.path.join(dest, "runs_{}.csv.gz".format(cls)), "wb") as dst:
            shutil.copyfileobj(src, dst)
    lines = ["| claim | verdict | numbers (mean +- sd, n) |", "|---|---|---|"]
    cloud, edge, dev = (cells_a.get("A_" + t) for t in ("cloud", "edge", "device"))
    if cloud and edge and dev:
        f = lambda c, m: fmt(c[m])
        lines.append("| A1 cloud first detection > 50 m | {} | {} m |".format(verdict(cloud["first_detection_m"][0] > 50), f(cloud, "first_detection_m")))
        lines.append("| A2 edge first detection ~38 m, ~1.5 s after cloud | {} | edge {} m; cloud minus edge {:.1f} m = {:.2f} s at 10 m/s |".format(
            verdict(abs(edge["first_detection_m"][0] - 38) < 5 and (cloud["first_detection_m"][0] - edge["first_detection_m"][0]) / 10 > 1.0, edge["first_detection_m"][0] < cloud["first_detection_m"][0]),
            f(edge, "first_detection_m"), cloud["first_detection_m"][0] - edge["first_detection_m"][0],
            (cloud["first_detection_m"][0] - edge["first_detection_m"][0]) / 10))
        ratio = edge["speed_error_mps"][0] / cloud["speed_error_mps"][0]
        lines.append("| A3 edge speed error ~2x cloud | {} | edge {} m/s, cloud {} m/s, ratio {:.2f} |".format(
            verdict(1.5 <= ratio <= 3, ratio > 1), f(edge, "speed_error_mps"), f(cloud, "speed_error_mps"), ratio))
        lines.append("| A4 device (Orin, not like-for-like) detects within ~20 m | {} | {} m |".format(
            verdict(dev["first_detection_m"][0] <= 25, dev["first_detection_m"][0] <= 40), f(dev, "first_detection_m")))
        order_d = cloud["first_detection_m"][0] > edge["first_detection_m"][0] > dev["first_detection_m"][0]
        dev_speed = dev["speed_error_mps"][0] if dev["speed_error_mps"][0] is not None else float("inf")  # no usable estimate
        order_s = cloud["speed_error_mps"][0] < edge["speed_error_mps"][0] < dev_speed
        lines.append("| A5 ordering cloud > edge > device | {} | detection: {:.1f} / {:.1f} / {:.1f} m; speed error: {:.2f} / {:.2f} / {} m/s (device runs with a usable estimate: {}) |".format(
            verdict(order_d and order_s, order_d or order_s), cloud["first_detection_m"][0], edge["first_detection_m"][0], dev["first_detection_m"][0],
            cloud["speed_error_mps"][0], edge["speed_error_mps"][0], fmt(dev["speed_error_mps"], 2), dev["speed_error_mps"][2]))
    # B1: paired cloud - device (same seed) per vehicle and speed
    by = defaultdict(dict)
    for r in b_rows:
        by[r["cell"]][int(r["rep"])] = r
    rows_b1, adv = [], defaultdict(list)
    for veh in ("audi.tt", "carlamotors.carlacola", "kawasaki.ninja"):
        for spd in SPEED_MPS:
            dev_c, cl_c, tail_c = (by.get("B_{}_{}_{}".format(veh, spd, t), {}) for t in ("device", "cloud", "cloud60"))
            pair = lambda x, y, m: stats([x[k][m] - y[k][m] for k in x if k in y and x[k][m] is not None and y[k][m] is not None])
            d = {m: pair(cl_c, dev_c, m) for m in ("detect_m", "brake_m", "stop_m")}
            t = {m: pair(tail_c, dev_c, m) for m in ("detect_m", "stop_m")}
            adv[spd].append((d["stop_m"][0], t["stop_m"][0]))
            rows_b1.append("| {} {} | {} | {} | {} | {} | {} |".format(veh, spd, fmt(d["detect_m"]), fmt(d["brake_m"]), fmt(d["stop_m"]), fmt(t["detect_m"]), fmt(t["stop_m"])))
    with open(os.path.join(dest, "b_paired.md"), "w") as fh:
        fh.write("| cell | cloud-device detect (m) | brake (m) | stop (m) | 60 ms tail: detect (m) | tail stop (m) |\n|---|---|---|---|---|---|\n" + "\n".join(rows_b1) + "\n")
    mean_adv = {s: st.mean([a for a, _ in v if a is not None]) for s, v in adv.items() if any(a is not None for a, _ in v)}
    mean_tail = {s: st.mean([t for _, t in v if t is not None]) for s, v in adv.items() if any(t is not None for _, t in v)}
    if len(mean_adv) == 3:
        grows = mean_adv["20mph"] < mean_adv["40mph"] < mean_adv["60mph"]
        lines.append("| B1 cloud detects first, stops farther, more at higher speed | {} | cloud-device stop by speed (mean of vehicles): {} |".format(
            verdict(all(v > 0 for v in mean_adv.values()) and grows, all(v > 0 for v in mean_adv.values())),
            ", ".join("{} {:+.1f} m".format(s, v) for s, v in mean_adv.items())))
    for spd in ("40mph", "60mph"):
        dev_stops = [r["stop_m"] for c, rs in by.items() if c.endswith("_{}_device".format(spd)) for r in rs.values() if r["stop_m"] is not None]
        if dev_stops:
            lines.append("| B2 device stop at {} (negative = past the obstacle) | see detail | {} m over vehicles; {} of {} runs stop within 10 m or beyond the obstacle |".format(
                spd, fmt(stats(dev_stops)), sum(1 for v in dev_stops if v < 10), len(dev_stops)))
    if len(mean_tail) == 3:
        shrink = all(mean_tail[s] < mean_adv[s] for s in mean_tail)
        lines.append("| B3 under the 60 ms tail the cloud advantage shrinks | {} | cloud-device stop, tail vs baseline: {} |".format(
            verdict(shrink, any(mean_tail[s] < mean_adv[s] for s in mean_tail)),
            ", ".join("{} {:+.1f} vs {:+.1f} m".format(s, mean_tail[s], mean_adv[s]) for s in mean_tail)))
    with open(os.path.join(dest, "claims.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
