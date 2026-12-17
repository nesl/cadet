"""Fit an effective bandwidth from a delay-probe log (columns size_bytes, rtt_ms).

The log holds the round trip time of probes of several sizes. The median at the
smallest size is the reference point of the delay trace; the line through that
point with the least-squares slope over the larger sizes gives the extra delay per
byte. Prints the reference size, the bandwidth in Mbit/s and the fit at each size.

usage: python scripts/fit_probe_bandwidth.py rtt_log.csv
"""
import csv
import statistics
import sys
from collections import defaultdict


def fit(path):
    by_size = defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            by_size[int(row["size_bytes"])].append(float(row["rtt_ms"]))
    medians = {size: statistics.median(v) for size, v in by_size.items()}
    ref = min(medians)
    extra = [(s - ref, m - medians[ref]) for s, m in medians.items() if s != ref]
    ms_per_byte = sum(d * t for d, t in extra) / sum(d * d for d, _ in extra)
    return ref, 8.0 / ms_per_byte / 1000.0, medians, ms_per_byte


if __name__ == "__main__":
    ref, mbps, medians, slope = fit(sys.argv[1])
    print("reference_bytes: %d  bandwidth_mbps: %.3f" % (ref, mbps))
    for size, median in sorted(medians.items()):
        print("%8d B  median %8.1f ms  fit %8.1f ms" % (size, median, medians[ref] + slope * (size - ref)))
