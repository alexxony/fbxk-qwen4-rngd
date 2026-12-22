# TASK-107 gate B2 (DEC-090 section 8) runner of ONE merged batched-decode group of kernels/batch_groups.py at ONE shape (KN-022: one group, one shape, one process).
# Started by run_g2_bu.sh (RUNNER_KIND=group from sim_batch_units.py --g2-shell) with the runner/run_unit.py command line; NOT executed by the author.
#   /root/ksh/tools/job run -n t107_g2_M_GDN_B_B2 --npu npu4,npu5 --timeout 10m --rss-cap 24G --task TASK-107 -- bash /root/ksh/handoff/serving/task107/run_g2_bu.sh --unit M_GDN_B --shape B2
"""TASK-107 group runner: the unchanged TASK-103 runner (runner/run_unit.py, loaded by file path; env T107_RUN_UNIT overrides the path) with its run_body replaced.

Why a second runner: run_unit.py wraps a non-TCL build in a torch Module, places every operand replicated (kernel_input_layouts finds no TCL signature, run_unit.py:336-347)
and compiles without single_program (run_unit.py:664), so it cannot build the program Engine.GroupKern builds. Here, as GroupKern.ensure (engine.py:817-830):
  - every member kernel ``furiosa.torch.kernel(built, name=...)`` (engine.py:442), its argument layouts / mutated arguments from run_unit.kernel_input_layouts with
    placeholder operands (engine.py:449-452);
  - every group operand placed (run_unit.place) in the layout of the member argument that consumes it (batch_groups GROUPS[unit]['src']); the mutated group
    arguments must equal batch_groups.MUT_ARGS (runner keys mut__<member parameter name>);
  - ``furiosa.torch.compile(lambda *t: fn(mods, *t), single_program=True)`` inside the same cache_context, cold call (fresh device copies) then hot call.
Everything else is run_unit.py: setup / sha / env checks (execute), loaders, placement, npu_meta.json format, stages written after every step. The runner-side CPU check is
OFF for groups (the verdict is kernels/judge_g2_batch.py per row and per output); rc 0 = compiled, ran twice, cold == hot bit-identical, compile_fail 0.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import time

RUNNER_DEFAULT = "/root/ksh/handoff/serving/task103/code/runner/run_unit.py"


def _load_runner(path: str):
    sp = importlib.util.spec_from_file_location("t107_group_run_unit", path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules["t107_group_run_unit"] = mod
    sp.loader.exec_module(mod)
    return mod


def _layout_desc(d):
    return None if d is None else {"host_sizes": list(d.host_sizes), "intra_chip_sizes": list(d.intra_chip_sizes),
                                   "inter_chip_axes": [list(x) for x in d.inter_chip_axes], "is_broadcast": d.is_broadcast()}


def make_run_body(RU):
    def run_body(a, run, tol: dict) -> int:
        import torch

        torch.set_num_threads(a.threads)
        kdir = os.path.join(a.code_root, "kernels")
        try:
            RU.import_from_path("spec", os.path.join(kdir, "spec.py"))
            mod_py = RU.import_from_path(f"t103_kernel_{a.module}", os.path.join(kdir, f"{a.module}.py"))
            spec = mod_py.UNITS[a.unit]
            kind = mod_py.RUNNER_KIND[a.unit]
        except (ImportError, AttributeError, KeyError, OSError, SyntaxError, ValueError) as e:
            raise RU.SetupError(f"cannot load {os.path.join(kdir, a.module + '.py')} UNITS / RUNNER_KIND[{a.unit!r}]: {type(e).__name__}: {e}")
        if kind != "group":
            raise RU.SetupError(f"{a.unit} is not a group (RUNNER_KIND {kind!r}): run it with {RU.__file__}")
        shapes = {s.name: s for s in spec.shapes}
        if a.shape not in shapes:
            raise RU.SetupError(f"unit {a.unit} has no shape {a.shape!r}; shapes: {sorted(shapes)}")
        shape = shapes[a.shape]
        cpc, cpc_source = spec.collectives_for(a.shape)
        run.stage("unit_loaded", kind=spec.kind, runner="group single_program", shape_params=shape.params, collectives_used=cpc, collectives_used_source=cpc_source,
                  layer_type=a.layer_type, tol_keys=[list(k) for k in spec.tol_keys], sources=list(spec.sources), weight_layout_notes=spec.weight_layout_notes)

        torch.manual_seed(a.seed)  # run_unit.py:573-594
        layer_state = golden = None
        if a.layer is not None:
            layer_state, ls_info = RU.load_layer_state(a.sdk_layout, a.layer, [p for p in a.state_prefix.split(",") if p], not a.no_verify_sha)
            run.stage("layer_state", **ls_info)
        if a.golden:
            golden, g_info = RU.load_golden(a.golden_manifest, tol["basis"]["golden_manifest_sha256"], a.golden_kind, a.input_set, a.layer)
            run.stage("golden", **g_info)
        t0 = time.perf_counter()
        inputs = spec.make_inputs(shape, layer_state, golden)
        layer_state = golden = None
        in_meta = []
        for i, t in enumerate(inputs):
            if isinstance(t, torch.Tensor):
                nb = t.numel() * t.element_size()
                in_meta.append({"i": i, "shape": list(t.shape), "dtype": str(t.dtype), "bytes": nb,
                                "sha256": RU.tensor_sha256(t) if nb <= RU.HASH_LIMIT_BYTES else "skipped_gt_1GiB"})
            else:
                in_meta.append({"i": i, "value": repr(t)})
        run.stage("inputs", seconds=round(time.perf_counter() - t0, 3), inputs=in_meta, input_source="golden" if a.golden else "synthetic")

        from furiosa import tcl
        import furiosa.torch as ft

        fusion = ft.set_multi_chip(a.num_chips)
        run.stage("set_multi_chip", num_chips=a.num_chips, fusion=str(fusion), available_devices=str(ft.get_available_devices()))
        device = torch.device(a.device)

        gb = spec.build(shape)
        mods, layouts, muts, sites = {}, {}, {}, {}
        for u, builder in gb.members.items():
            built = builder()
            sites[u] = len(RU.COLLECTIVE_RE.findall(built.dsl)) if isinstance(built, tcl.Kernel) else None
            m = ft.kernel(built, name="furiosa::" + re.sub(r"\W", "_", f"t107_{a.unit}_{a.shape}_{u}"))
            names = list(m.signature.parameters)
            lay, mutated = RU.kernel_input_layouts(m, [torch.empty(0)] * len(names))
            mods[u], layouts[u], muts[u] = m, lay, {names.index(x): x for x in mutated if x in names}
        if len(gb.arg_src) != len(inputs):
            raise RU.SetupError(f"{a.unit}: {len(inputs)} inputs, {len(gb.arg_src)} argument sources")
        arg_layouts, mut_idx = [], []
        for i, (u, j) in enumerate(gb.arg_src):
            if j >= len(layouts[u]):
                raise RU.SetupError(f"{a.unit} argument {i}: member {u} has {len(layouts[u])} arguments, source index {j}")
            arg_layouts.append(layouts[u][j])
            if j in muts[u]:
                mut_idx.append((i, muts[u][j]))
        want = dict(mod_py.MUT_ARGS.get(a.unit, {}))
        if {n: i for i, n in mut_idx} != want:
            raise RU.SetupError(f"{a.unit}: mutated group arguments {mut_idx} != MUT_ARGS {want}")
        dsl_sites = sum(sites[u] for u in gb.calls) if all(sites[u] is not None for u in gb.calls) else None
        if dsl_sites is not None and dsl_sites != cpc:
            run.warnings.append(f"collective call sites of the member kernels {dsl_sites} != UnitSpec.{cpc_source} {cpc}")
        run.stage("built", build_kind="group_single_program", calls=list(gb.calls), dsl_sites_per_call=dsl_sites,
                  members={u: {"dsl_sites": sites[u], "arguments": len(layouts[u]), "mutated": sorted(muts[u].values())} for u in mods},
                  mutated_inputs=[n for _, n in mut_idx], input_layouts=[_layout_desc(d) for d in arg_layouts])

        os.makedirs(a.cache_dir, exist_ok=True)  # run_unit.py:617-764 from here, with the group program
        os.makedirs(a.failure_dir, exist_ok=True)
        fail_before = RU.dir_names(a.failure_dir)
        walls: dict = {}
        files: dict = {}
        placements: list = []
        exceptions = 0
        fn = gb.fn

        def one_call(tag: str):
            nonlocal exceptions
            dev_args, desc = [], []
            t = time.perf_counter()
            for x, ds in zip(inputs, arg_layouts):
                d, info = RU.place(ft, torch, x, ds, device)
                dev_args.append(d)
                desc.append(info)
            t_h2d = time.perf_counter() - t
            if not placements:
                placements.extend(desc)
            run.counters["calls_attempted"] += 1
            t = time.perf_counter()
            try:
                result = compiled(*dev_args)
                t_call = time.perf_counter() - t
                t = time.perf_counter()
                outs = {k: v.cpu().contiguous() for k, v in RU.flatten_outputs(result).items()}
                for i, n in mut_idx:
                    outs[f"mut__{n}"] = dev_args[i].cpu().contiguous()
                t_cpu = time.perf_counter() - t
            except BaseException:
                exceptions += 1
                raise
            run.counters["calls_ok"] += 1
            walls[tag] = {"h2d_s": round(t_h2d, 4), "call_s": round(t_call, 4), "to_cpu_s": round(t_cpu, 4), "call_plus_cpu_s": round(t_call + t_cpu, 4)}
            path = os.path.join(a.out_dir, f"{tag}.pt")
            torch.save(outs, path)
            files[tag] = {"file": f"{tag}.pt", "sha256": RU.sha256_file(path), "bytes": os.path.getsize(path)}
            return outs

        with ft.config.cache_context(root_dir=a.cache_dir, ensure=a.ensure, failure_link_dir=a.failure_dir):
            compiled = ft.compile(lambda *t: fn(mods, *t), single_program=True).to(device)  # engine.py:828-829
            run.stage("compile_wrapped", single_program=True)
            try:
                cold = one_call("cold")
            finally:
                new_fail = sorted(RU.dir_names(a.failure_dir) - fail_before)
                run.meta["run"]["compile_fail"] = {"new_failure_entries": new_fail, "exceptions": exceptions, "total": len(new_fail) + exceptions,
                                                   "failure_dir": a.failure_dir}
                run.stage("cold", ok="cold" in walls, wall=walls.get("cold"), new_failure_entries=new_fail, exceptions=exceptions,
                          cache_files_after=RU.count_files(a.cache_dir))
            hot = one_call("hot")
        new_fail = sorted(RU.dir_names(a.failure_dir) - fail_before)
        compile_fail = len(new_fail) + exceptions
        run.stage("hot", ok=True, wall=walls["hot"], new_failure_entries=new_fail, exceptions=exceptions, cache_files_after=RU.count_files(a.cache_dir))
        if a.cache == "iso" and run.meta["run"]["cache"]["files_before"] > 0 and not a.ensure:
            run.warnings.append(f"iso cache dir was not empty ({run.meta['run']['cache']['files_before']} files): the cold call may not have compiled")

        nonfinite = {k: int((~torch.isfinite(v)).sum()) for k, v in cold.items() if v.is_floating_point()}
        cold_hot_same = set(cold) == set(hot) and all(RU.bytes_equal(cold[k], hot[k]) for k in cold)
        tensors = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in cold.items()}
        calls_ok = run.counters["calls_ok"]
        collective = {"measured": cpc * calls_ok, "design_key": f"{a.unit}_{a.shape}_calls{calls_ok}", "counter_kind": "static_design", "execution_count_verified": False,
                      "per_call": cpc, "per_call_source": cpc_source, "calls": calls_ok, "dsl_sites_per_call": dsl_sites,
                      "counter_source": f"STATIC design value UnitSpec.{cpc_source}({cpc}) x calls_ok({calls_ok}) (sum of the member units, engine.py:807-808)"}
        check = {"enabled": False, "pass": None, "reason": "group outputs are judged per row and per output by kernels/judge_g2_batch.py", "layer_type": a.layer_type}
        rc = 0 if cold_hot_same and not compile_fail else 1
        rid = a.record_extra.get("id") or f"g2_{a.unit}_{a.shape}"
        record = {"id": rid, "type": "numeric", "unit": a.unit, "shape": a.shape, "key": "out0", "cold_file": files["cold"]["file"], "hot_file": files["hot"]["file"],
                  "tensors": tensors, "compile_fail": compile_fail, "collective": collective, "input_source": "golden" if a.golden else "synthetic",
                  "spec_tol_keys": [list(k) for k in spec.tol_keys]}
        record.update(a.record_extra)
        run.meta["records"] = [record]
        run.meta["run_status"] = "OK" if rc == 0 else "CHECK_FAILED"
        run.meta["run"].update({
            "compile_fail": {"new_failure_entries": new_fail, "exceptions": exceptions, "total": compile_fail, "failure_dir": a.failure_dir},
            "wall": walls, "files": files, "placements": placements, "rss_peak_gib": round(RU.vm_hwm_gib(), 3), "cold_hot_bit_identical": cold_hot_same,
            "nonfinite": nonfinite, "runner_check": check, "collective_dsl_sites_per_call": dsl_sites, "calls": dict(run.counters),
        })
        run.stage("finished", rc=rc, cold_hot_bit_identical=cold_hot_same, runner_check_pass=None, compile_fail=compile_fail, rss_peak_gib=run.meta["run"]["rss_peak_gib"])
        return rc

    return run_body


def main(argv=None) -> int:
    RU = _load_runner(os.environ.get("T107_RUN_UNIT", RUNNER_DEFAULT))
    RU.run_body = make_run_body(RU)  # execute() calls the module-level name run_body (run_unit.py:535)
    try:
        a = RU.parse(sys.argv[1:] if argv is None else argv)
        return RU.execute(a)
    except RU.SetupError as e:
        print(f"SETUP ERROR: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
