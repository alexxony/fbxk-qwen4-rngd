"""TASK-103 P3 first NPU test N1: 2-chip fusion smoke on driver/firmware 2026.4.0 (DEC-079 note 2026-12-08).

Runs the SDK example furiosa/tcl/examples/tensor_parallel_mlp.py (F-sharded SwiGLU MLP, reduce_scatter over chips)
with 2 chips instead of 4, on the CPU host simulator first and then on furiosa:0 (set_multi_chip(2)), and compares
both against the example's independent torch reference (example tolerance rtol 5e-2, atol 2e-1). Purpose: does a
TCL kernel with one collective compile and run on two RNGD cards at all. Not a Qwen4 accuracy gate.

Writes one JSON line per stage to --out immediately.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

NUM_CHIPS = 2


def log(out: str, rec: dict) -> None:
    rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=["cpu", "furiosa", "both"], default="both")
    args = ap.parse_args()

    import torch
    from furiosa import tcl
    import furiosa.tcl.examples.tensor_parallel_mlp as ex

    # Same bindings as the example, re-derived for 2 chips: F padded 256 -> 128 per chip, T 64 -> 32 per chip.
    def bindings_2chip():
        f_padded = 256
        return {
            "D": 64,
            "T": tcl.SplitAxis(original_size=64, padded_size=64, stride=64 // NUM_CHIPS, name="T"),
            "F": tcl.SplitAxis(original_size=240, padded_size=f_padded, stride=f_padded // NUM_CHIPS, name="F"),
        }

    ex.NUM_CHIPS = NUM_CHIPS  # read by _f_sharded_dram_shape and run()
    ex.example_bindings = bindings_2chip  # read by build_tensor_parallel_mlp_kernel, make_example_inputs, _run_on_furiosa
    log(args.out, {"stage": "setup", "num_chips": NUM_CHIPS, "torch": torch.__version__,
                   "FURIOSA_TORCH_PROFILE": os.environ.get("FURIOSA_TORCH_PROFILE")})

    targets = ["cpu", "furiosa"] if args.target == "both" else [args.target]
    rc = 0
    for target in targets:
        t0 = time.time()
        try:
            ex.run(target)  # asserts against the torch reference inside
            log(args.out, {"stage": f"run_{target}", "ok": True, "seconds": round(time.time() - t0, 2)})
        except Exception as e:  # record and stop: later targets depend on this one
            log(args.out, {"stage": f"run_{target}", "ok": False, "seconds": round(time.time() - t0, 2),
                           "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]})
            rc = 1
            break
    log(args.out, {"stage": "done", "rc": rc})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
