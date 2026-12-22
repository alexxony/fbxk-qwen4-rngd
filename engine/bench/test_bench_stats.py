# Run: python -m pytest serving/qwen4_port/bench/test_bench_stats.py  (CPU, stdlib + pytest)
"""Unit tests of bench_stats.py on synthetic serve_bench / smi_sampler records with hand-computed expectations."""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_stats as bs  # noqa: E402

MS = 1_000_000
S_NS = 1_000_000_000
OFF = 10**18  # time_ns - perf_counter_ns of the synthetic process


def req(rid, t_arr, toks, warmup=False, fail=None, plen=100, out_len=None, prefill_ms=50):
    return {"kind": "request", "cell_id": "c0", "req_id": rid, "client": 0, "k": 0, "warmup": warmup, "input": "A0", "prompt_len": plen,
            "input_ids_sha256": "x", "accuracy_set": True, "t_arr_ns": t_arr, "t_start_ns": t_arr, "t_tok_ns": toks, "n_tokens": len(toks),
            "out_len": out_len or len(toks), "tokens": [], "tokens_sha256": "s", "ttft_parts_ns": {"wait": 0, "reset_U22": MS, "prefill": prefill_ms * MS, "first_pick": 0},
            "prefill_phases": {}, "nonfinite_prefill": 0, "steps": {"wall_ns": [0] * max(0, len(toks) - 1), "active_rows": [1] * max(0, len(toks) - 1),
                                                                     "nonfinite": [0] * max(0, len(toks) - 1)}, "failure": fail}


def write_proc(d, requests, samples, *, pid=4242, cell_end=True, ensure=True, n_req=2, idle=(0, 4), post=(5, 6), schedule=None, cell=None):
    os.makedirs(d)
    hdr = {"kind": "header", "dry": False, "schedule": schedule or {"policy": "B1_serial_fifo", "k": None}, "nan_check": "on",
           "sampler": {"on": True, "devices": ["npu4", "npu5"]},
           "cells": [{"cell_id": "c0", "entry": "A", "C": 1, "n_req": n_req, "n_req_rule": "max(20,4C)", "per_client": n_req, "warmup": 1, "soak_minutes": 0,
                      "out_len": 4, "inputs_distinct_in_flight": True, "lever_config": "on14", **(cell or {})}],
           "env": {"pid": pid, "cache": {"ensure": ensure}, "code": {"engine_py_sha256": "e" * 64}, "levers": {"config": "on14"}, "job": {"id": "j1"}}}
    recs = [hdr]
    for name, t in (("idle_start", idle[0]), ("idle_end", idle[1]), ("post_load_start", post[0]), ("post_load_end", post[1])):
        recs.append({"kind": "mark", "name": name, "t_ns": OFF + t * S_NS, "perf_ns": t * S_NS})
    recs.append({"kind": "residents", "bytes": {"kv": 1}, "total": 4 * (1 << 30)})
    recs.append({"kind": "cell_start", "cell_id": "c0", "t_ns": OFF + 9 * S_NS, "perf_ns": 9 * S_NS, "load1": 0.5, "compile_state": {"cache_files": 7, "new_failure_entries": 0}})
    recs += requests
    if cell_end:
        recs.append({"kind": "cell_end", "cell_id": "c0", "t_ns": OFF + 40 * S_NS, "perf_ns": 40 * S_NS, "load1": 0.6, "mem": {"vmhwm_kb": 1024},
                     "compile_state": {"cache_files": 7, "new_failure_entries": 0}})
        recs.append({"kind": "end", "run_status": "OK"})
    with open(os.path.join(d, "bench.jsonl"), "w") as f:
        f.write("\n".join(json.dumps(r) for r in recs) + "\n")
    with open(os.path.join(d, "sampler.jsonl"), "w") as f:
        f.write(json.dumps({"kind": "header", "pid": 1}) + "\n")
        for s in samples:
            f.write(json.dumps(s) + "\n")


def sample(t_s, p4, p5, used=0, ps=()):
    return {"kind": "sample", "t_mid_ns": OFF + int(t_s * S_NS), "dev": {"npu4": {"power_w": p4, "mem_used_b": used, "temp_c": 40},
                                                                         "npu5": {"power_w": p5, "mem_used_b": used, "temp_c": 40}},
            "ps": list(ps), "watch": {"vmrss_kb": 2048}}


def std_requests():
    # warm-up at 9 s (must not open the window); measured: arrivals 10 s and 20 s, 4 tokens each.
    return [req("w0", 9 * S_NS, [9 * S_NS + k * 10 * MS for k in range(1, 5)], warmup=True),
            req(0, 10 * S_NS, [10 * S_NS + 100 * MS, 10 * S_NS + 110 * MS, 10 * S_NS + 130 * MS, 10 * S_NS + 160 * MS]),
            req(1, 20 * S_NS, [20 * S_NS + 200 * MS, 20 * S_NS + 210 * MS, 20 * S_NS + 220 * MS, 30 * S_NS])]


def test_quantile_linear_and_pooling_rule():
    assert bs.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert bs.quantile([10, 20, 30, 40, 50], 0.95) == pytest.approx(48.0)  # h = 4 * 0.95 = 3.8 -> 40 + 0.8 * 10
    small = bs.pooled_tail(list(range(99)), 0.95)
    assert small["label"] == "P95(참고, n=99)" and small["max"] == 98 and small["value"] == pytest.approx(93.1)
    big = bs.pooled_tail(list(range(100)), 0.99)
    assert big["label"] == "P99" and "max" not in big and big["value"] == pytest.approx(98.01)


def test_tpot_definition_and_itl():
    r = req(0, 0, [100 * MS, 110 * MS, 130 * MS, 160 * MS])
    m = bs.req_metrics(r)
    assert m["ttft"] == 100 and m["e2e"] == 160
    assert m["tpot"] == pytest.approx(20.0)  # (160 - 100) / 3
    assert m["tpot_x1"] == pytest.approx(25.0)  # (160 - 110) / 2
    assert m["itl"] == [10, 20, 30] and m["itl_x1"] == [20, 30]
    one = bs.req_metrics(req(1, 0, [5 * MS]))
    assert one["tpot"] is None and one["tpot_x1"] is None


def test_trapezoid_integration():
    pts = [(0, 100.0), (2 * S_NS, 200.0), (4 * S_NS, 200.0)]
    assert bs.integrate(pts, 0, 4 * S_NS) == pytest.approx(300 + 400)
    assert bs.integrate(pts, S_NS, 3 * S_NS) == pytest.approx(175 + 200)  # ends interpolated: 150 W at 1 s, 200 W at 3 s
    assert bs.integrate(pts, -1, 4 * S_NS) is None  # window not covered


def test_window_excludes_warmup_and_energy(tmp_path):
    d = str(tmp_path / "p1")
    write_proc(d, std_requests(), [sample(t, 40, 40) for t in range(0, 41)])
    s = bs.summarize([d])
    (c,) = s["cells"].values()
    pr = c["processes"][0]
    assert pr["window_s"] == pytest.approx(20.0)  # 10 s (first measured arrival) .. 30 s (last token); warm-up at 9 s excluded
    assert pr["output_tok_s"] == pytest.approx(8 / 20)
    assert c["throughput"]["input_tok_s"]["median"] == pytest.approx(200 / 20)
    assert pr["J"] == pytest.approx(80 * 20)  # 2 x 40 W over 20 s
    assert c["energy"]["J_per_output_token"]["median"] == pytest.approx(1600 / 8)
    assert c["energy"]["reference"] is True  # W < 30 s
    assert c["latency"]["ttft"]["p50"]["median"] == pytest.approx(150.0)  # TTFT 100 and 200 ms
    assert c["latency"]["tpot"]["p95"]["label"].startswith("P95(참고")
    assert c["validity"]["status"] == "valid"
    assert s["processes"][0]["idle_power"]["mean_w"] == pytest.approx(80.0)
    assert s["processes"][0]["hbm_observability"]["status"] == "unmeasured"  # used 0 before and after load


def test_foreign_pid_invalidates(tmp_path):
    own = {"pid": 4242, "devices": ["npu4", "npu5"], "cmd": "python serve_bench.py"}
    other = {"pid": 999, "devices": ["npu5"], "cmd": "furiosa-llm serve"}
    out_of_window = [sample(t, 40, 40, ps=[own]) for t in range(0, 41)]
    out_of_window[35] = sample(35, 40, 40, ps=[own, other])  # 35 s: after the window end (30 s) -> still valid
    d1 = str(tmp_path / "ok")
    write_proc(d1, std_requests(), out_of_window)
    (c1,) = bs.summarize([d1])["cells"].values()
    assert c1["validity"]["status"] == "valid"
    inside = list(out_of_window)
    inside[15] = sample(15, 40, 40, ps=[own, other])
    d2 = str(tmp_path / "bad")
    write_proc(d2, std_requests(), inside)
    (c2,) = bs.summarize([d2])["cells"].values()
    assert c2["status"] == "invalid" and c2["validity"]["valid_processes"] == 0
    assert "foreign" in c2["validity"]["invalid_processes"][0]["reasons"][0]


def test_hbm_observable_and_failures(tmp_path):
    smp = [sample(t, 40, 40, used=(0 if t < 5 else 10 * (1 << 30))) for t in range(0, 41)]
    reqs = std_requests() + [req(2, 31 * S_NS, [], fail={"type": "oom", "text": "failed to allocate"}, out_len=4)]
    d = str(tmp_path / "p")
    write_proc(d, reqs, smp, n_req=3)
    s = bs.summarize([d])
    hb = s["processes"][0]["hbm_observability"]
    assert hb["status"] == "observable" and hb["delta_gib"] == pytest.approx(20.0) and hb["delta_over_logical"] == pytest.approx(5.0)
    (c,) = s["cells"].values()
    assert c["memory"]["hbm"]["peak_gib"]["median"] == pytest.approx(20.0)
    f = c["failures"]
    assert f["attempted"] == 3 and f["failed"] == 1 and f["by_type"] == {"oom": 1} and f["upper95_rule_of_three"] is None
    assert s["max_no_fail_C"][next(iter(s["max_no_fail_C"]))]["max_no_fail_C"] == 0


def test_died_process_not_attempted(tmp_path):
    d = str(tmp_path / "died")
    write_proc(d, std_requests()[:2], [sample(t, 40, 40) for t in range(0, 41)], cell_end=False, n_req=2)
    s = bs.summarize([d])
    (c,) = s["cells"].values()
    assert c["failures"]["not_attempted"] == 1 and c["failures"]["stable"] is False
    assert s["processes"][0]["run_status"].startswith("no end line")


def test_ols_slope_ci():
    xs = [0, 1, 2, 3, 4]
    flat = bs.ols_slope(xs, [5, 6, 5, 6, 5])
    assert flat["no_increase"] is True
    up = bs.ols_slope(xs, [0, 2.1, 3.9, 6.0, 8.1])
    assert up["slope"] == pytest.approx(2.01) and up["no_increase"] is False  # sum((x - 2) * y) / sum((x - 2)^2) = 20.1 / 10
    assert bs.t_quantile(0.975, 3) == pytest.approx(3.1824, abs=1e-3)


def test_s2_open_loop_fields(tmp_path):
    """batchA S2 records (DEC-092 5): migration, interleaved_decode, per-row pick, ITL max, open-loop key, variable length (a stop-token request counts)."""
    r0 = req(0, 10 * S_NS, [10 * S_NS + 100 * MS, 10 * S_NS + 110 * MS, 10 * S_NS + 130 * MS, 10 * S_NS + 160 * MS], out_len=4)
    r1 = req(1, 20 * S_NS, [20 * S_NS + 200 * MS, 20 * S_NS + 210 * MS], out_len=4)  # stopped after 2 of 4 tokens
    for r, mig, inter, picks, why in ((r0, 3, 2, [1, 2, 3], "length"), (r1, 5, 4, [5], "stop")):
        r["ttft_parts_ns"] |= {"migration": mig * MS, "interleaved_decode": inter, "row_wait": None}
        r["steps"]["pick_ns"] = [p * MS for p in picks]
        r["finish_reason"] = why
    sched = {"policy": "S2_k2_eager", "k": 2, "engine": "batchA", "slots": "A4"}
    ol = {"lambda": 0.5, "file": "/x/poi.jsonl", "sha256": "ab" * 32, "n": 2, "max_tokens": {"min": 4, "max": 4, "variable": False}}
    d = str(tmp_path / "s2")
    write_proc(d, [r0, r1], [], schedule=sched, cell={"entry": "requests:poi", "C": None, "n_req_rule": "requests file", "warmup": 0, "out_len": None,
                                                     "open_loop": ol})
    s = bs.summarize([d])
    ((key, c),) = s["cells"].items()
    assert "|open_loop lam=0.5 file=abababababab" in key and "S2_k2_eager/slotsA4" in key
    lat = c["latency"]
    assert lat["ttft_parts_p50_ms"]["migration"] == pytest.approx(4.0)
    assert lat["migration_ms"]["max"] == pytest.approx(5.0) and lat["migration_ms"]["n"] == 2
    assert lat["interleaved_decode"] == {"mean": 3, "p50": 3, "max": 4, "n": 2, "unit": "batched steps between admission start and token 1 (measured)"}
    assert lat["pick_ms"]["p50"] == pytest.approx(2.5) and lat["pick_ms"]["max"] == pytest.approx(5.0)
    assert lat["itl_max_ms"] == pytest.approx(30.0)  # gaps 10, 20, 30 and 10 ms
    assert c["processes"][0]["requests_measured"] == 2  # the stop-token request is complete
    assert c["processes"][0]["window_s"] == pytest.approx(10.21)
    assert c["throughput"]["output_tok_s"]["median"] == pytest.approx(6 / 10.21)
    assert c["throughput"]["variable_length"]["output_tokens_per_request"] == {"mean": 3, "min": 2, "max": 4, "n": 2}
    assert c["open_loop"]["lambda"] == 0.5
    assert s["coverage"]["1 TTFT parts row wait / migration (DEC-090 6)"] == "measured"
