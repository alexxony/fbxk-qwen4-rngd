# Run: python -m pytest serving/qwen4_port/bench/test_longjob_check.py  (CPU, stdlib + pytest, dry serve_bench runs < 10 s total)
"""serve_bench --max-consec-fail on the dry engine (B=1, batch, soak) and longjob_check.py smoke / arm-wall gates on real dry serve_bench records."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import longjob_check as lj  # noqa: E402


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs")
    for letter, lens in (("A", [64, 80]), ("B", [120, 96])):
        seq = []
        for i, n in enumerate(lens):
            ids = [(7 * i + j) % 1000 + 1 for j in range(n)]
            seq.append({"name": f"{letter}{i}", "ids": ids, "length": n, "ids_sha256": hashlib.sha256(b"".join(x.to_bytes(8, "little") for x in ids)).hexdigest()})
        (d / f"inputs_{letter}.json").write_text(json.dumps({"sequences": seq}))
    return str(d)


def common(inputs, cells="A@1,B@2"):
    return ["--dry-schedule", "--input-set", inputs, "--idle-s", "0", "--post-load-s", "0", "--sampler", "off", "--n-req", "4", "--out-len", "8", "--cells", cells]


def run_sb(out_root, tag, args):
    p = subprocess.run([sys.executable, os.path.join(HERE, "serve_bench.py"), "--out-root", str(out_root), "--process-tag", tag, *args],
                       capture_output=True, text=True, timeout=55)
    path = os.path.join(str(out_root), tag, "bench.jsonl")
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(ln) for ln in f]
    return p.returncode, recs, path


def kinds(recs, k):
    return [r for r in recs if r["kind"] == k]


def test_abort_at_n(tmp_path, inputs):
    rc, recs, _ = run_sb(tmp_path, "a", common(inputs) + ["--max-consec-fail", "3", "--dry-fail", "0:0,0:1,0:2,0:3"])
    assert rc == 1
    (ab,) = kinds(recs, "abort")
    assert ab["reason"] == "consecutive_failures" and ab["n"] == 3 and ab["cell_index"] == 0
    assert [f["req_id"] for f in ab["last_failures"]] == [0, 1, 2]
    assert len([r for r in kinds(recs, "request") if not r["warmup"]]) == 3  # stopped at the 3rd failure
    assert recs[-1]["kind"] == "end" and recs[-1]["run_status"] == "CONSECUTIVE_FAILURES"
    assert not kinds(recs, "cell_end")


def test_n_minus_1_then_success_continues(tmp_path, inputs):
    rc, recs, _ = run_sb(tmp_path, "b", common(inputs) + ["--max-consec-fail", "3", "--dry-fail", "0:0,0:1,0:3,1:0,1:1"])
    assert rc == 1 and not kinds(recs, "abort")
    assert recs[-1]["run_status"] == "REQUEST_FAILURES" and len(kinds(recs, "cell_end")) == 2


def test_streak_spans_cells(tmp_path, inputs):
    rc, recs, _ = run_sb(tmp_path, "c", common(inputs) + ["--warmup", "0", "--max-consec-fail", "3", "--dry-fail", "0:3,1:0,1:1"])
    assert rc == 1
    (ab,) = kinds(recs, "abort")
    assert ab["cell_index"] == 1 and [(f["cell_id"], f["req_id"]) for f in ab["last_failures"]] == [("00_A_C1", 3), ("01_B_C2", 0), ("01_B_C2", 1)]


def test_soak_abort(tmp_path, inputs):
    rc, recs, _ = run_sb(tmp_path, "s", common(inputs, "A@1") + ["--soak-minutes", "0.1", "--max-consec-fail", "3", "--dry-fail", "0:5,0:6,0:7,0:8"])
    assert rc == 1 and kinds(recs, "abort")[0]["n"] == 3 and recs[-1]["run_status"] == "CONSECUTIVE_FAILURES"


@pytest.mark.parametrize("engine", ["batchB", "batchA"])
def test_batch_abort(tmp_path, inputs, engine):
    rc, recs, _ = run_sb(tmp_path, engine, common(inputs, "A@2") + ["--engine", engine, "--slots", "2", "--n-req", "8", "--max-consec-fail", "3",
                                                                     "--dry-fail", "0:2,0:3,0:4"])
    assert rc == 1 and [f["req_id"] for f in kinds(recs, "abort")[0]["last_failures"]] == [2, 3, 4]


def test_off(tmp_path, inputs):
    rc, recs, _ = run_sb(tmp_path, "z", common(inputs, "A@1") + ["--max-consec-fail", "0", "--dry-fail", "0:0,0:1,0:2,0:3"])
    assert rc == 1 and not kinds(recs, "abort") and recs[-1]["run_status"] == "REQUEST_FAILURES"


@pytest.fixture(scope="module")
def smoke(tmp_path_factory, inputs):
    root = tmp_path_factory.mktemp("smoke")
    rc, recs, path = run_sb(root, "ok", common(inputs) + ["--ensure"])
    assert rc == 0 and "t_ns" in recs[0]
    return path


def plan(inputs, cells="A@1,B@2", extra=""):
    return f"--dry-schedule --input-set {inputs} --cells {cells} --ensure --soak-minutes 60 --out-len 8 {extra}"


def test_smoke_match_passes(smoke, inputs):
    assert lj.main(["--plan-args", plan(inputs), "--smoke", smoke]) == 0


def test_smoke_cell_order_refused(smoke, inputs, capsys):
    assert lj.main(["--plan-args", plan(inputs, "B@2,A@1"), "--smoke", smoke]) == 2
    assert "cell order differs" in capsys.readouterr().err


def test_smoke_shape_refused(smoke, inputs):
    assert lj.main(["--plan-args", plan(inputs, "A@1,B@4"), "--smoke", smoke]) == 2
    assert lj.main(["--plan-args", plan(inputs, extra="--engine batchA --slots 4"), "--smoke", smoke]) == 2


def test_smoke_without_ensure_refused(tmp_path, inputs, capsys):
    rc, _, path = run_sb(tmp_path, "ne", common(inputs))
    assert rc == 0
    assert lj.main(["--plan-args", plan(inputs), "--smoke", path]) == 2
    assert "without --ensure" in capsys.readouterr().err


def test_smoke_with_failure_refused(tmp_path, inputs):
    _, _, path = run_sb(tmp_path, "f", common(inputs) + ["--ensure", "--dry-fail", "1:2"])
    assert lj.main(["--plan-args", plan(inputs), "--smoke", path]) == 2


def test_time_gate(smoke, inputs, tmp_path, capsys):
    p = plan(inputs)
    assert lj.main(["--plan-args", p, "--arm-wall", smoke, smoke, "--blocks", "2", "--limit-min", "60"]) == 0
    assert "sum(arm wall)" in capsys.readouterr().out
    assert lj.main(["--plan-args", p, "--arm-wall", smoke, smoke, "--blocks", "2", "--limit-min", "0.0001"]) == 2
    assert "> limit" in capsys.readouterr().err
    assert lj.main(["--arm-wall", smoke, "--blocks", "2", "--limit-min", "60"]) == 2  # dry arm without a dry plan
    assert lj.main(["--blocks", "2", "--limit-min", "60"]) == 2  # no measured arm
    assert lj.main(["--plan-args", p, "--arm-wall", str(tmp_path / "missing.jsonl"), "--blocks", "2", "--limit-min", "60"]) == 2


# ---------------------------------------------------------------- DEC-092: batchA S2, request files, warm-up (dry)
@pytest.fixture(scope="module")
def inputs_l(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs_l")
    for letter, lens in (("A", [64, 80]), ("L", [3000, 2100])):
        seq = []
        for i, n in enumerate(lens):
            ids = [(7 * i + j) % 1000 + 1 for j in range(n)]
            seq.append({"name": f"{letter}{i}", "ids": ids, "length": n, "ids_sha256": hashlib.sha256(b"".join(x.to_bytes(8, "little") for x in ids)).hexdigest()})
        (d / f"inputs_{letter}.json").write_text(json.dumps({"sequences": seq}))
    return str(d)


def s2_args(inputs, slots=4, extra=()):
    return ["--dry-schedule", "--input-set", inputs, "--idle-s", "0", "--post-load-s", "0", "--sampler", "off", "--engine", "batchA", "--slots", str(slots),
            "--schedule", "S2", "--ensure", *extra]


def check_s2(recs):
    reqs = kinds(recs, "request")
    assert reqs and all(r["failure"] is None for r in reqs) and recs[-1]["run_status"] == "OK"
    for r in reqs:
        assert r["ttft_parts_ns"]["migration"] > 0 and r["slices"][-1]["kind"] == "migrate" and r["finish_reason"] in ("length", "stop")
        assert len(r["steps"]["pick_ns"]) == len(r["steps"]["piece"]) == len(r["t_tok_ns"]) - 1 and isinstance(r["ttft_parts_ns"]["interleaved_decode"], int)
    assert kinds(recs, "warmup") and kinds(recs, "warmup_end")[0]["valid"] and kinds(recs, "s2_steps")
    return reqs


def test_s2_dry_fixed_variable_poisson(tmp_path, inputs_l):
    rc, recs, _ = run_sb(tmp_path, "fix", s2_args(inputs_l, extra=("--cells", "A@2,L@4", "--n-req", "8", "--out-len", "8", "--k", "2", "--eager-reset")))
    assert rc == 0 and len(check_s2(recs)) == (2 + 8) + (4 + 8) and recs[0]["schedule"]["policy"] == "S2_k2_eager"  # warm-up min(slots, C) + n_req per cell
    var = tmp_path / "var.jsonl"
    var.write_text("\n".join(json.dumps(x) for x in [{"kind": "spec", "generator": "hand"}, {"t_arr_s": 0.0, "entry": "A0", "max_tokens": 40},
                                                      {"t_arr_s": 0.03, "entry": "L0", "max_tokens": 12}, {"t_arr_s": 0.04, "entry": "A1:50", "max_tokens": 5}]) + "\n")
    rc, recs, _ = run_sb(tmp_path, "var", s2_args(inputs_l, extra=("--requests", str(var), "--k", "2")))
    reqs = check_s2(recs)
    assert rc == 0 and sorted(r["n_tokens"] for r in reqs) == [5, 12, 40]
    long = next(r for r in reqs if r["input"] == "L0")
    assert long["ttft_parts_ns"]["interleaved_decode"] == 4  # A0 decoding while L0 (2 chunks) is admitted: reset | 2 steps | chunk 0 | 2 steps | chunk 1 + migration
    assert recs[0]["cells"][0]["open_loop"]["sha256"] == hashlib.sha256(var.read_bytes()).hexdigest()
    poi = tmp_path / "poi.jsonl"
    g = subprocess.run([sys.executable, os.path.join(HERE, "serve_bench.py"), "--gen-poisson", "20,8,7", "--gen-entries", "A0,L1", "--gen-max-tokens", "4,16",
                        "--requests", str(poi)], capture_output=True, text=True, timeout=30)
    assert g.returncode == 0
    lines = [json.loads(ln) for ln in poi.read_text().splitlines()]
    assert lines[0]["kind"] == "spec" and lines[0]["lambda"] == 20.0 and len(lines) == 9
    rc, recs, _ = run_sb(tmp_path, "poi", s2_args(inputs_l, slots=8, extra=("--requests", str(poi), "--k", "1")))
    assert rc == 0 and len(check_s2(recs)) == 8 and recs[0]["cells"][0]["open_loop"]["lambda"] == 20.0


def test_warm_ref(tmp_path, inputs_l):
    rc4, _, fill4 = run_sb(tmp_path, "fill4", s2_args(inputs_l, slots=4, extra=("--cells", "A@2", "--n-req", "2", "--out-len", "4")))
    rc2, _, fill2 = run_sb(tmp_path, "fill2", s2_args(inputs_l, slots=2, extra=("--cells", "A@2", "--n-req", "2", "--out-len", "4")))
    assert rc4 == rc2 == 0
    rc, recs, _ = run_sb(tmp_path, "ok", s2_args(inputs_l, slots=2, extra=("--cells", "A@2", "--n-req", "2", "--out-len", "4", "--warm-ref", fill2)))
    assert rc == 0 and kinds(recs, "warmup")[0]["verify"]["op_order_equal"] and kinds(recs, "warmup_end")[0]["against"] == "fill"
    rc, recs, _ = run_sb(tmp_path, "bad", s2_args(inputs_l, slots=2, extra=("--cells", "A@2", "--n-req", "2", "--out-len", "4", "--warm-ref", fill4)))
    assert rc == 2 and recs[-1]["run_status"] == "SETUP_ERROR" and not kinds(recs, "request")


def test_smoke_warmup_validity(tmp_path, inputs_l):
    rc, recs, path = run_sb(tmp_path, "a1", s2_args(inputs_l, slots=2, extra=("--schedule", "S1", "--cells", "A@2", "--n-req", "2", "--out-len", "8")))
    assert rc == 0
    p = f"--dry-schedule --input-set {inputs_l} --cells A@2 --ensure --out-len 8 --engine batchA --slots 2"
    assert lj.main(["--plan-args", p, "--smoke", path]) == 0
    assert lj.main(["--plan-args", p + " --schedule S2", "--smoke", path]) == 2  # schedule differs
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(r | {"valid": False, "reasons": ["new traces after warm-up"]} if r["kind"] == "warmup_end" else r) + "\n" for r in recs))
    assert lj.main(["--plan-args", p, "--smoke", str(bad)]) == 2
    none = tmp_path / "none.jsonl"
    none.write_text("".join(json.dumps(r) + "\n" for r in recs if r["kind"] not in ("warmup", "warmup_end")))
    assert lj.main(["--plan-args", p, "--smoke", str(none)]) == 2
