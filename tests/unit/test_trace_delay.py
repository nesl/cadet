"""A trace link: scaled to one way, started from the seed, and logged as applied."""
import csv
import random

from cadet.config import build_config
from cadet.core.network import DelayLog, build_network_model
from cadet.roles.server import PeerModels


class _Net:
    mode = "delay"
    loss = 0.0
    bandwidth_mbps = None

    def __init__(self, **dist):
        self.distribution = type("Trace", (), dict(dict(kind="trace", scale=1.0, random_start=False), **dist))


def _trace(tmp_path, values):
    path = tmp_path / "trace.txt"
    path.write_text("\n".join(str(v) for v in values))
    return str(path)


def test_scale_halves_a_round_trip_trace_and_it_cycles(tmp_path):
    model = build_network_model(_Net(path=_trace(tmp_path, [20, 40]), scale=0.5), rng=random.Random(1))
    assert [round(model.sample_delay_s() * 1000) for _ in range(3)] == [10, 20, 10]


def test_random_start_is_set_by_the_seed(tmp_path):
    path = _trace(tmp_path, list(range(1, 101)))

    def first(seed):
        net = _Net(path=path, random_start=True)
        return build_network_model(net, rng=random.Random(seed)).sample_delay_s()

    assert first(3) == first(3)
    assert len({first(seed) for seed in range(8)}) > 1


def test_delay_log_records_each_applied_delay_with_its_trace_line(tmp_path):
    log = DelayLog(str(tmp_path / "out" / "delays.csv"))
    model = build_network_model(_Net(path=_trace(tmp_path, [20, 40])), rng=random.Random(1),
                                log=log, direction="forward")
    model.sample_delay_s()
    model.sample_delay_s()
    rows = list(csv.DictReader(open(tmp_path / "out" / "delays.csv")))
    assert [(r["msg_id"], r["direction"], r["delay_ms"], r["trace_idx"]) for r in rows] == [
        ("0", "forward", "20.000", "0"), ("1", "forward", "40.000", "1")]


def test_a_link_that_applies_no_delay_leaves_no_log(tmp_path):
    DelayLog(str(tmp_path / "delays.csv"))
    assert not (tmp_path / "delays.csv").exists()


def test_both_directions_of_a_link_log_under_their_own_label(tmp_path):
    path = _trace(tmp_path, [20, 40])
    data = {
        "experiment": {"name": "t", "app": "reference", "repetitions": 1, "seed": 7},
        "source": {"kind": "synthetic", "count": 2},
        "app": {"plugin": "reference", "params": {"model_kind": "stub"}},
        "nodes": [{"name": "c", "host": "127.0.0.1", "role": "client"},
                  {"name": "s", "host": "127.0.0.1", "port": 15211, "role": "server"}],
        "links": [{"name": "l", "from": "c", "to": "s", "direction": "both",
                   "network": {"mode": "delay",
                               "distribution": {"kind": "trace", "path": path, "scale": 0.5}}}],
        "routes": [], "channels": [],
    }
    log = DelayLog(str(tmp_path / "delays.csv"))
    recv, send = PeerModels(build_config(data), "s", seed=7, delay_log=log)(0, "127.0.0.1")
    recv.sample_delay_s()
    send.sample_delay_s()
    rows = list(csv.DictReader(open(tmp_path / "delays.csv")))
    assert [(r["direction"], r["delay_ms"]) for r in rows] == [("forward", "10.000"), ("reverse", "10.000")]
