"""TASK-103 P5 minimal inference engine (batch 1, no scheduler) for Qwen4-35B-A3B-FP8 on RNGD 2-chip TP (design P1_DESIGN_DRAFT.md v2.2 section 1.3).

Assembly (one transformer layer; `Engine.layer_forward`, every unit name is the design id of section 3):
  layer 1 only:  U14 PLE (host n-gram rows) -> h = h + ple_out                                         (HF M:1547-1550; the add runs on the host, bf16)
  U2 HC_pre(attn) -> GDN : U4 lin_in -> U6 gdn_prefill (prefill) | U5 gdn_decode (decode) -> U7 lin_out
                    attn : U8 full_in -> U9 indexer qk/state -> [dense: U21 host index + mask] | [sparse: U10 select] -> U11 attention -> U12 full_out
  U3 HC_post -> U2 HC_pre(mlp) -> U13b MoE blockwise (prefill) | U13a MoE activation-stationary (decode) -> U3 HC_post
  after layer 39: (prefill) last real row -> U15 mixer -> U16 lm_head -> host argmax / top-64 / logsumexp.
Units that exist in kernels/: U2 U3 U15 (hc.py), U4 U7 U8 U12 U13a U13b U16 (bf16_variants.py), U9 U10 U21 (indexer.py), U14 (ple.py), U11a U11b U11c (attention.py).
GDN U5 gdn_decode(B=1, Mc=95) and U6 gdn_prefill(P, Mc=95, solver_precision='f32', chunk 32) are the Hv-sharded kernel copies of kernels/sdk_units.py (p3 PASS; the SDK originals
do not compile on the NPU with a replicated ssm cache, design v2.3 5.1; 1 all_gather of the core each). U11 attention (B=1,I=1,A=2056 / B=256,I=1,A=2056 / dense B=1,I=P,A=P) is
  kernels/attention.py (DQ-sharded dispatcher; the SDK plain-tensor adapter full_attention did not compile on the NPU, P3Runs). Fallback A=2112 is NOT wired in the engine.
Units WITHOUT a kernel file (host glue, counted in the phase records as d2h/h2d bytes):
  U1  embed row read     -> `EmbedHost`: os.pread of bf16 rows from sdk_layout shared_chip0.safetensors (no 1 GB host copy), x4 stream repeat on the host (HF M:1662)
  U19 sub-chunk slice / concat -> host torch slices of q [P,4096], kv_gather_index [P,A], U11b outputs
  U20 last-row pick      -> host row of the chunk output hc_out [P,8192] (D2H of the whole chunk, then H2D of one row)
  U21 sparse mask        -> host `kv_valid > 0` (U10 output) + `indexer.dense_gather_index` for c <= 2051 (kernels/indexer.py glue, reference-tested)
  U22 request reset      -> `Runtime.zero(resident)`: copy_ of a host zero tensor into the resident device buffer (KV, compressed keys, tails, GDN ssm/conv)
  PLE residual add       -> host bf16 add
MTP (U17, mtp layer) is NOT part of this engine (out of the P5 scope).
P4 layer gate hooks (engine/p4_layer.py): `Engine.inject` = {"router": (ids i16 [T,8], weights bf16 [T,8]) -> U13a_inj / U13b_inj instead of the device router, "sel": golden indexer_idx rows
[n, Ksel] (position, -1 invalid) -> host gather index + mask instead of the device U10 / causal mask}. With inject None the engine is the plain device-routing / device-selection path.

Placement: every operand reaches a kernel in the DRAM layout that kernel's Dfg asks for (runner/run_unit.py `kernel_input_layouts` + `place`, imported, not
copied). Host tensors are placed per call; device tensors coming from an earlier kernel are compared with `furiosa.torch.get_dram_shape` and redistributed with
`furiosa.torch.copy_from_tensor` only when the layout differs (every redistribution is counted: `conforms`). Resident tensors (weights, KV, states) are placed once;
a unit that needs a resident tensor in another layout raises `LayoutMismatch` (no silent second copy of 20 GB of weights, no lost in-place update of a cache).

Counters are real: calls per (unit, shape), bytes moved, redistributions, RSS (VmHWM), new compile-failure entries, cache file counts. Explicit collectives are the
STATIC design value of the unit (kernels' `UnitSpec.collectives_by_shape`, SDK units 0 as design 5.1) times the real call count; `dsl_sites_per_call` is the real number
of collective call sites in the built kernel text. Execution counts are NOT measured here (design 5.3 "execution count unverified").

Simulation (`simulate=True`): same code path on CPU tensors with `furiosa.torch.kernel(...)` called directly (host simulator, like kernels/sim_*.py). A simulator PASS
is not evidence for the NPU path (KN-002, KN-006).
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
import re
import sys
import time
from typing import Any, NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT_DEFAULT = os.path.dirname(HERE)
COLLECTIVE_RE = re.compile(r"\b(all_reduce|all_gather|reduce_scatter|all_to_all|chip_shuffle)\s*\(")
NUM_CHIPS = 2
GIB = float(1 << 30)
LEVERS = ("T105_PHASE_LITE", "T105_ARGFAST", "T105_SIGLITE", "T105_HOSTCACHE", "T105_RELAYOUT", "T105_FASTCALL", "T105_DIRECT",
          "T105_MERGE_GB", "T105_MERGE_AA", "T105_MERGE_AB", "T105_VMASK",  # TASK-105 env switches, levers.json (Runtime.lev)
          "T106_ARGPLAN", "T106_COPY_ASYNC", "T106_CONFORM_SKIP")  # TASK-106 env switches, task106/levers.json
H2D_ASYNC_MAX = 4 << 20  # T106_COPY_ASYNC: largest host operand copied non_blocking (TASK-045 T045_COPY_H2D_MAX_BYTES default)
KEEP_ASYNC_MAX = 64 << 20  # T106_COPY_ASYNC: bytes of kept-alive sources before the next H2D goes blocking
MERGE_LEVERS = ("T105_MERGE_GB", "T105_MERGE_AA", "T105_MERGE_AB")
# T106_CONFORM_SKIP: units with a kernel variant (shape param `conform_skip`) that takes the operand its producer hands over REPLICATED and keeps its own chip's
# slice inside the kernel (tcl.chip_slice), so Kern._arg finds the layout already right and issues no copy_from_tensor: U7 arg 0 core (U5 / U6),
# U11a / U11c arg 0 q and U12 arg 1 gate (U8). Their Kerns are registered as shape + CS_TAG (own compile name, stats and cache entry), so a process
# that flips the lever keeps both variants; CS_GROUP_UNIT maps the merge groups holding one of them (Engine._merged_decode) to that unit.
# T106_CS_SITES (env, read once per process; unset or empty = every site, every shape) narrows the lever: comma list of CS_SITES keys, each optionally
# limited to one shape name with `SITE:SHAPE` (e.g. `U12:decode,ATT:decode` = decode kernels / groups only, prefill keeps the sealed kernel + conform).
CS_UNITS = ("U7", "U11a", "U11c", "U12")
CS_SITES = {"U7": ("U7",), "U12": ("U12",), "ATT": ("U11a", "U11c")}
CS_GROUP_UNIT = {"M_GDN_B": "U7", "M_ATT_B": "U12"}
CS_TAG = "~cs"


def cs_select() -> dict:
    """{unit: None (every shape) | frozenset of shape names} the T106_CONFORM_SKIP lever applies to, from env T106_CS_SITES."""
    items = [s for s in os.environ.get("T106_CS_SITES", "").replace(" ", "").split(",") if s]
    if not items:
        return dict.fromkeys(CS_UNITS)
    sel: dict = {}
    for it in items:
        site, _, shape = it.partition(":")
        if site not in CS_SITES:
            raise ValueError(f"T106_CS_SITES: unknown site {site!r} in {it!r}; known {sorted(CS_SITES)}")
        for u in CS_SITES[site]:
            if not shape or (u in sel and sel[u] is None):
                sel[u] = None
            else:
                sel[u] = (sel.get(u) or frozenset()) | {shape}
    return sel


def cs_hit(sel: dict, unit: str, shape: str) -> bool:
    """True when the lever's site selection `sel` (cs_select) covers this unit and shape."""
    if unit not in sel:
        return False
    shapes = sel[unit]
    return shapes is None or shape in shapes


def _load(name: str, path: str):
    """File-path import registered in sys.modules before execution (same convention as runner/run_unit.py import_from_path)."""
    path = os.path.abspath(path)
    have = sys.modules.get(name)
    if have is not None:
        if os.path.abspath(getattr(have, "__file__", "") or "") != path:
            raise ImportError(f"module name {name!r} already taken by {getattr(have, '__file__', None)}")
        return have
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    try:
        sp.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


S = _load("t103_eng_state", os.path.join(HERE, "state.py"))

OWN_MODULE = {
    "U2": "hc", "U3": "hc", "U15": "hc",
    "U4": "bf16_variants", "U7": "bf16_variants", "U8": "bf16_variants", "U12": "bf16_variants", "U13a": "bf16_variants", "U13b": "bf16_variants",
    "U13a_inj": "bf16_variants", "U13b_inj": "bf16_variants",
    "U16": "bf16_variants", "U9": "indexer", "U10": "indexer_wide", "U14": "ple", "U5": "sdk_units", "U6": "sdk_units", "U17": "sdk_units",
    "U11a": "attention", "U11b": "attention", "U11c": "attention",  # kernels/attention.py: DQ-sharded dispatcher (the SDK plain-tensor adapter did not compile on the NPU)
    "R1": "relayout", "R2": "relayout",  # TASK-105: R1 U4 -> U5/U6 gather (T105_RELAYOUT), R2 U10 kv_valid -> U11a mask (T105_VMASK), kernels/relayout.py
}


class LayoutMismatch(RuntimeError):
    pass


class Resident:
    """A tensor that lives on the device (or on the host in simulation) for the whole run: weights, KV cache, GDN / indexer state."""

    __slots__ = ("t", "name", "shape", "dtype", "nbytes", "sid")
    _next_sid = 0  # process-wide serial (T105_ARGFAST key: unlike id() never reused)

    def __init__(self, t, name: str):
        self.t, self.name = t, name
        self.shape, self.dtype = tuple(t.shape), t.dtype
        self.nbytes = t.numel() * t.element_size()
        Resident._next_sid += 1
        self.sid = Resident._next_sid


def fit(t, shape):
    """Kernel outputs carry the merged host shape on the NPU; the simulator may hand back the chip-split form. Reshape only when the shape differs."""
    shape = tuple(shape)
    return t if tuple(t.shape) == shape else t.reshape(shape)


def sib_bytes(t) -> int:
    return t.numel() * t.element_size() if hasattr(t, "numel") else 0


# ---------------------------------------------------------------------------------------------------------------- T105_MERGE group bodies
# Decode (T = 1) kernel sequences of Engine.layer_forward / _block_gdn / _block_attn with the same operands; `m` maps unit -> furiosa kernel module (GroupKern).
def _grp_mlp(m, h, inj, blk, hn, hd, hu, hi, moe_w):
    h2 = fit(m["U3"](h, inj, blk), (1, 8192))
    x2, inj2 = m["U2"](h2, hn, hd, hu, hi)
    moe = m["U13a"](fit(x2, (1, 2048)), *moe_w)
    return fit(m["U3"](h2, fit(inj2, (1, 4)), fit(moe[0], (1, 2048))), (1, 8192))


def _grp_gdn_b(m, core, z, norm_w, o_proj, h, inj, hn, hd, hu, hi, *moe_w):
    blk = m["U7"](core, z, norm_w, o_proj)
    return _grp_mlp(m, h, inj, fit(blk, (1, 2048)), hn, hd, hu, hi, moe_w)


def _grp_attn_a(m, h, an, ad, au, ai, qkv, qn, kn, rope, pos3, kc, vc, slots, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck):
    x, inj = m["U2"](h, an, ad, au, ai)
    x = fit(x, (1, 2048))
    q, gate = m["U8"](x, qkv, qn, kn, rope, pos3, kc, vc, slots)
    qi = m["U9"](x, iw1, iw2, iw3, rope_q, rope_g, slot_idx, group_idx, tail_idx, tail, ck)  # updates tail / ck in place; qi is unused on the dense path
    return fit(inj, (1, 4)), fit(q, (1, 4096)), fit(gate, (1, 4096)), qi


def _grp_attn_b(m, ctx, gate, o_proj, h, inj, hn, hd, hu, hi, *moe_w):
    blk = m["U12"](ctx, gate, o_proj)
    return _grp_mlp(m, h, inj, fit(blk, (1, 2048)), hn, hd, hu, hi, moe_w)


# ---------------------------------------------------------------------------------------------------------------- runtime
class Runtime:
    """Process-wide state: furiosa import, set_multi_chip(2) once, compile cache context, kernel registry, counters, phases."""
    h2d_keep: list | tuple = ()  # T106_COPY_ASYNC: host sources of queued non_blocking H2D copies (a list once the lever copied)
    h2d_keep_bytes = 0
    copy_stats: dict | None = None  # T106_COPY_ASYNC real counts (report key "copy_async"), None until the lever path runs

    def __init__(self, simulate: bool, code_root: str = CODE_ROOT_DEFAULT, device: str = "furiosa:0", cache_dir: str | None = None, ensure: bool = False,
                 failure_dir: str | None = None, threads: int = 4, log_path: str | None = None):
        prof_level = os.environ.get("FURIOSA_TORCH_PROFILE")
        allowed = ("warn", "trace") if os.environ.get("T105_TRACE_RUN") == "1" else ("warn",)  # trace only in a TASK-105 profiler process (t105_prof.py --trace)
        if prof_level not in allowed:
            raise RuntimeError(f"FURIOSA_TORCH_PROFILE={prof_level!r}, must be 'warn' before the furiosa import (KN-013); use run_p5_engine.sh")
        if any(m == "furiosa" or m.startswith("furiosa.") for m in sys.modules):
            raise RuntimeError("furiosa was imported before the profile check")
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.simulate = simulate
        self.code_root = code_root
        self.ru = _load("t103_run_unit", os.path.join(code_root, "runner", "run_unit.py"))  # helpers only: place, build_callable, kernel_input_layouts, load_layer_state
        kdir = os.path.join(code_root, "kernels")
        self.ru.import_from_path("spec", os.path.join(kdir, "spec.py"))
        self.mods = {n: self.ru.import_from_path(f"t103_kernel_{n}", os.path.join(kdir, f"{n}.py"))
                     for n in ("hc", "bf16_variants", "indexer", "indexer_wide", "ple", "attention", "sdk_units", "relayout")}
        from furiosa import tcl
        import furiosa.torch as ft

        self.tcl, self.ft = tcl, ft
        self.fusion = ft.set_multi_chip(NUM_CHIPS)  # process-global, before any allocation / compile
        self.device = None if simulate else torch.device(device)
        self.cache_dir, self.ensure, self.failure_dir = cache_dir, ensure, failure_dir
        self.stack = contextlib.ExitStack()
        if not simulate:
            os.makedirs(cache_dir, exist_ok=True)
            os.makedirs(failure_dir, exist_ok=True)
            self.stack.enter_context(ft.config.cache_context(root_dir=cache_dir, ensure=ensure, failure_link_dir=failure_dir))
        self.failure_baseline = self.ru.dir_names(failure_dir) if failure_dir else set()
        self.kerns: dict[tuple[str, str], Kern] = {}
        self.cur: S.Phase | None = None
        self.phases: list[dict] = []
        self.log_path = log_path
        self._zeros: dict = {}
        self.exceptions = 0
        self.conform_log: list[dict] = []
        # TASK-105 P6 host levers (env, read once; all off = the DEC-082 sealed behaviour). Every lever keeps the kernels and their operand values unchanged.
        self.lev = {k: os.environ.get(k, "0") == "1" for k in LEVERS}
        self.cs_sel = cs_select()  # T106_CONFORM_SKIP sites / shapes (T106_CS_SITES)

    # ------------------------------------------------------------------ bookkeeping
    def rss_gib(self) -> float:
        return round(self.ru.vm_hwm_gib(), 3)

    def new_failure_entries(self) -> list[str]:
        return sorted(self.ru.dir_names(self.failure_dir) - self.failure_baseline) if self.failure_dir else []

    @contextlib.contextmanager
    def phase(self, name: str, **info):
        ph = S.Phase(name, **info)
        prev, self.cur = self.cur, ph
        lite = self.lev["T105_PHASE_LITE"] and name == "decode"  # decode: no cache-dir walk / failure-dir listing per token (ensure=True cannot compile; prefill phases keep them)
        cache0 = None if lite else (self.ru.count_files(self.cache_dir) if self.cache_dir else 0)
        fail0 = 0 if lite else len(self.new_failure_entries())
        t0 = time.perf_counter()
        err = None
        try:
            yield ph
        except BaseException as e:  # noqa: BLE001 - recorded, re-raised
            err = f"{type(e).__name__}: {str(e)[:500]}"
            self.exceptions += 1
            raise
        finally:
            ph.seconds = round(time.perf_counter() - t0, 4)
            rec = {"utc": self.ru.utc(), "phase": ph.name, **ph.info, "seconds": ph.seconds, "rss_hwm_gib": self.rss_gib(), "calls": dict(ph.calls),
                   "total_calls": sum(ph.calls.values()), "explicit_collectives_static": ph.explicit_collectives, "h2d_mb": round(ph.h2d_bytes / 1e6, 3),
                   "d2h_mb": round(ph.d2h_bytes / 1e6, 3), "conforms": ph.conforms,
                   "cache_files_before": cache0, "cache_files_after": None if lite else (self.ru.count_files(self.cache_dir) if self.cache_dir else 0),
                   "new_failure_entries_total": None if lite else len(self.new_failure_entries()),
                   "new_failure_entries_in_phase": None if lite else len(self.new_failure_entries()) - fail0}
            if err:
                rec["error"] = err
            self.phases.append(rec)
            if self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            print(json.dumps({k: rec[k] for k in ("phase", "seconds", "rss_hwm_gib", "total_calls") if k in rec} | {k: v for k, v in ph.info.items()}, default=str), flush=True)
            self.cur = prev

    def count(self, h2d: int = 0, d2h: int = 0) -> None:
        if self.cur is not None:
            self.cur.h2d_bytes += h2d
            self.cur.d2h_bytes += d2h

    # ------------------------------------------------------------------ tensors
    def to_host(self, t):
        """Device tensor -> contiguous host tensor (D2H, counted). Host tensors pass through."""
        if self.simulate or t.device.type == "cpu":
            return t
        out = t.cpu().contiguous()
        if self.h2d_keep:  # T106_COPY_ASYNC: the blocking D2H returned, so every earlier queued H2D has run (h2d_release)
            self.h2d_release()
        self.count(d2h=sib_bytes(out))
        return out

    def _copy_st(self) -> dict:
        if self.copy_stats is None:
            self.h2d_keep = []
            self.copy_stats = {"h2d_async": 0, "h2d_sync": 0, "releases": 0, "keep_max": 0, "keep_bytes_max": 0}
        return self.copy_stats

    def h2d_kept(self, src, nbytes: int) -> None:
        """T106_COPY_ASYNC: keep the host source of a queued non_blocking H2D alive (the SDK copy reads it when the DMA runs)."""
        st = self._copy_st()
        self.h2d_keep.append(src)
        self.h2d_keep_bytes += nbytes
        st["h2d_async"] += 1
        st["keep_max"] = max(st["keep_max"], len(self.h2d_keep))
        st["keep_bytes_max"] = max(st["keep_bytes_max"], self.h2d_keep_bytes)

    def h2d_release(self, sync_h2d: bool = False) -> None:
        """T106_COPY_ASYNC: a blocking copy just returned. Work on one stream runs in submission order (furiosa/torch/_C/stream/__init__.pyi:110), so every
        H2D queued before it has completed and its source can go (single-threaded engine: everything in the list was queued before)."""
        st = self._copy_st()
        if sync_h2d:
            st["h2d_sync"] += 1
        if self.h2d_keep:
            st["releases"] += 1
            self.h2d_keep.clear()
            self.h2d_keep_bytes = 0

    def host_zeros(self, shape, dtype):
        key = (tuple(shape), dtype)
        z = self._zeros.get(key)
        if z is None:
            z = self._zeros[key] = self.torch.zeros(*shape, dtype=dtype)
        return z

    def zero(self, r: Resident) -> None:
        """U22: zero fill of a resident buffer in place (host zeros copied into the device layout, same copy_ the runner uses to fill a placed tensor)."""
        if self.simulate:
            r.t.zero_()
        else:
            r.t.copy_(self.host_zeros(r.shape, r.dtype))
            self.count(h2d=r.nbytes)

    def kern(self, unit: str, shape: str, cs: bool | None = None) -> "Kern":
        """cs: T106_CONFORM_SKIP variant of a CS_UNITS unit (None = the lever as set now; GroupKern passes its own)."""
        if (self.lev["T106_CONFORM_SKIP"] if cs is None else cs) and cs_hit(self.cs_sel, unit, shape):
            shape += CS_TAG
        k = self.kerns.get((unit, shape))
        if k is None:
            k = self.kerns[(unit, shape)] = Kern(self, unit, shape)
        return k

    def group(self, name: str, units: tuple[str, ...], fn) -> "GroupKern":
        """T105_MERGE: one furiosa program (single_program) that runs the decode kernels `units` in the order `fn` calls them (registered like a Kern).
        T106_CONFORM_SKIP: a group holding a CS_UNITS unit is its own program `decode` + CS_TAG built from the variant kernels."""
        shape = "decode" + CS_TAG if self.lev["T106_CONFORM_SKIP"] and any(cs_hit(self.cs_sel, u, "decode") for u in units) else "decode"
        k = self.kerns.get((name, shape))
        if k is None:
            k = self.kerns[(name, shape)] = GroupKern(self, name, units, fn, shape)
        return k

    # ------------------------------------------------------------------ report
    def report(self) -> dict:
        ks = {}
        for (u, s), k in sorted(self.kerns.items()):
            ks[f"{u}:{s}"] = k.stats()
        return {"kernels": ks, "conform_log": self.conform_log[:50], "exceptions": self.exceptions, "new_failure_entries": self.new_failure_entries(),
                "rss_hwm_gib": self.rss_gib()} | ({} if self.copy_stats is None else {"copy_async": dict(self.copy_stats)})

    def close(self) -> None:
        self.stack.close()


_NOTGT = object()  # T106_ARGPLAN: _Plan.tgt slot not computed yet (a computed target may be None = broadcast)


class _Plan:
    """T106_ARGPLAN per-kernel call plan, built once from the FASTCALL / DIRECT capture `fast` (Kern._call_capture) and filled on the first planned calls."""

    __slots__ = ("sig", "tgt", "res", "tensor", "group", "key", "run", "finish", "mut", "gfd", "outmap", "nraw")

    def __init__(self, k: "Kern", fast, gfd):
        self.sig = fast[3]  # SIGLITE operand signature of the capture: ((shape, dtype), ...)
        self.tgt = [_NOTGT] * len(self.sig)  # Kern._target per argument for the fixed (shape, dtype) of sig
        self.res: set[tuple[int, int]] = set()  # (arg index, Resident.sid) checked by Kern._arg and against sig once
        self.tensor = k.rt.torch.Tensor
        self.group = isinstance(k, GroupKern)
        self.key = f"{k.unit}:{k.shape}"
        self.run, self.finish, self.mut, self.gfd = fast[4][0].run, fast[4][1], fast[1], gfd
        self.outmap = None  # None = not learned, False = normal finish only, (True, j) = raw[j], (False, None) = tuple(raw), (False, idx) = raw[idx...]
        self.nraw: int | None = None

    def learn(self, raw, out) -> None:
        """Positional map of the normal finish `out` (reconstructor + unflatten) over the raw outputs `raw` of the same call, by object identity."""
        pos: dict[int, int] = {}
        for j, t in enumerate(raw):
            pos.setdefault(id(t), j)
        if type(out) in (tuple, list):
            idx = tuple(pos.get(id(t), -1) for t in out)
            self.outmap = False if -1 in idx else (False, None if idx == tuple(range(len(raw))) else idx)
        else:
            j = pos.get(id(out))
            self.outmap = False if j is None else (True, j)
        self.nraw = len(raw)


class Kern:
    """One (unit, shape) kernel: built lazily, wrapped with furiosa.torch.compile on the NPU, called directly in simulation."""
    plan = None  # T106_ARGPLAN: None = not built, False = normal path only (plan_reason), else the _Plan of this kernel (Kern._plan_ready)
    plan_reason: str | None = None
    plan_calls = plan_miss = plan_fin_fallback = 0  # real counts: planned calls, calls whose operand signature differed, outputs finished the normal way

    def __init__(self, rt: Runtime, unit: str, shape: str):
        self.rt, self.unit, self.shape = rt, unit, shape
        self.mod = self.compiled = self.layouts = None
        self.mut_idx: set[int] = set()
        self.dsl_sites: int | None = None
        self.res_ok: set[tuple[int, int]] = set()  # T105_ARGFAST: (arg index, Resident.sid) whose layout was checked once
        self.fast = None  # T105_FASTCALL: None = not captured yet, False = normal path only, else (compiled module, mutation info, weights, operand signature)
        self.fast_calls = self.direct_calls = 0
        self.direct_reason: str | None = None  # T105_DIRECT: why _direct_plan accepted / refused this kernel
        if unit in OWN_MODULE:
            um = rt.mods[OWN_MODULE[unit]]
            self.spec = um.UNITS[unit]
            shp = {s.name: s for s in self.spec.shapes}
            cs = shape.endswith(CS_TAG)
            base = shape[:-len(CS_TAG)] if cs else shape
            if base not in shp or (cs and unit not in CS_UNITS):
                raise KeyError(f"unit {unit} has no shape {shape!r}; shapes {sorted(shp)}")
            # T106_CONFORM_SKIP variant: the same Shape with `conform_skip` set, read by the unit's build (bf16_variants.build_u7 / build_u12, attention.build)
            self.shape_obj = type(shp[base])(base, {**shp[base].params, "conform_skip": True}) if cs else shp[base]
            self.kind = self.spec.kind
            self.static_per_call, self.static_source = self.spec.collectives_for(base)  # chip_slice of a replicated operand is not a collective
            self._builder = lambda: self.spec.build(self.shape_obj)
            self.params = dict(self.shape_obj.params)
        else:
            raise KeyError(f"unknown unit {unit}")
        self.calls = 0
        self.ok = 0
        self.first_s: float | None = None
        self.sum_s = 0.0
        self.sigs: dict[str, int] = {}
        self.build_s: float | None = None

    # ------------------------------------------------------------------ build
    def ensure(self) -> None:
        if self.mod is not None:
            return
        rt, ru = self.rt, self.rt.ru
        t0 = time.perf_counter()
        built = self._builder()
        if isinstance(built, rt.tcl.Kernel):
            self.dsl_sites = len(COLLECTIVE_RE.findall(built.dsl))
        if isinstance(built, (rt.tcl.Kernel, rt.tcl.KernelFunction)):
            # furiosa.torch names an unnamed kernel op `furiosa::<kernel>_<process-wide counter>` and that name is part of the compile cache key (key.bin holds `indexer_select_44` / `_102` /
            # `_109` for the same graph), so a cache filled by one process misses in another that builds its kernels in a different order. A fixed name per (unit, shape) fixes the key.
            mod = rt.ft.kernel(built, name="furiosa::" + re.sub(r"\W", "_", f"t103_{self.unit}_{self.shape}"))
        else:
            mod, _kind = ru.build_callable(rt.ft, rt.tcl, built)
        self.mod = mod
        if rt.simulate:
            self.compiled = mod
        else:
            n = len(mod.signature.parameters)
            self.layouts, mutated = ru.kernel_input_layouts(mod, [rt.torch.empty(0)] * n)
            names = list(mod.signature.parameters)
            self.mut_idx = {names.index(m) for m in mutated if m in names}
            self.compiled = rt.ft.compile(mod).to(rt.device)
        self.build_s = round(time.perf_counter() - t0, 3)

    # ------------------------------------------------------------------ operands
    def resident(self, i: int, host, name: str = "") -> Resident:
        """Place a host tensor ONCE in the layout argument `i` of this kernel asks for."""
        rt = self.rt
        if rt.simulate:
            return Resident(host, name)
        self.ensure()
        dev, _desc = rt.ru.place(rt.ft, rt.torch, host, self.layouts[i], rt.device)
        rt.count(h2d=sib_bytes(host))
        return Resident(dev, name)

    def place_host(self, i: int, host):
        """T105_HOSTCACHE: place a host operand once for argument `i` (same `place` as a per-call host operand) so several calls of this kernel can share the device copy."""
        rt = self.rt
        if rt.simulate:
            return host
        self.ensure()
        if i in self.mut_idx:
            raise LayoutMismatch(f"{self.unit}:{self.shape} arg {i} is mutated in place; a shared device copy would carry the update to the next call")
        if rt.lev["T106_COPY_ASYNC"]:
            return self._h2d(i, host)
        dev, _desc = rt.ru.place(rt.ft, rt.torch, host, self.layouts[i], rt.device)
        rt.count(h2d=sib_bytes(host))
        return dev

    def _h2d(self, i: int, host):
        """T106_COPY_ASYNC: run_unit.place (runner/run_unit.py:350-368) of a host operand for argument `i` with non_blocking=True: the same allocation (Tensor.to for
        a broadcast layout, else furiosa.torch.empty of the _target layout, the construction place uses) and the same copy call (copy_from.aten_to_copy /
        aten_copy_from -> memory.copy, furiosa/torch/_custom_ops/copy_from.py:36-48, 53-78), only the host no longer waits for the queue. The SDK copy does not
        stage the CPU source (TASK-045 measurement, code/handoff_task045/engine/t045_copy.py:4-7), so the copy reads a private clone of the contiguous source
        (same size / stride / dtype; no engine code sets furiosa DRAM metadata on host tensors) kept alive by Runtime.h2d_kept until the next blocking copy.
        Anything else (non-contiguous, > H2D_ASYNC_MAX, a layout place would reject, kept-alive bytes over KEEP_ASYNC_MAX) -> the blocking place, which also
        releases the kept sources (counted h2d_sync)."""
        rt = self.rt
        torch = rt.torch
        ds = self.layouts[i]
        nb = sib_bytes(host)
        if (isinstance(host, torch.Tensor) and host.device.type == "cpu" and host.is_contiguous() and nb <= H2D_ASYNC_MAX
                and rt.h2d_keep_bytes + nb <= KEEP_ASYNC_MAX
                and (ds is None or ds.is_broadcast() or (ds.dtype == host.dtype and len(ds.host_sizes) == host.dim()))):
            src = host.clone()
            tgt = self._target(src, ds)
            if tgt is None:
                dev = src.to(rt.device, non_blocking=True)
            else:
                dev = rt.ft.empty(tgt, rt.device)
                dev.copy_(src, non_blocking=True)
            rt.h2d_kept(src, nb)
        else:
            dev, _desc = rt.ru.place(rt.ft, torch, host, ds, rt.device)
            rt.h2d_release(sync_h2d=True)
        rt.count(h2d=nb)
        return dev

    def _target(self, t, ds):
        """Layout a tensor `t` must have for argument layout `ds` (None = broadcast), same construction as run_unit.place."""
        if ds is None or ds.is_broadcast():
            return None
        if list(ds.host_sizes) == list(t.shape):
            return ds
        ru = self.rt.ru
        return self.rt.ft.ir.FlatDramShape(list(t.shape), ru.contiguous_strides(list(t.shape)), list(ds.intra_chip_sizes), list(ds.intra_chip_strides),
                                           list(ds.inter_chip_axes), t.dtype)

    def _same(self, cur, tgt) -> bool:
        return cur.is_broadcast() if tgt is None else cur == tgt

    def _arg(self, i: int, x):
        rt = self.rt
        torch = rt.torch
        if isinstance(x, Resident):
            if rt.simulate:
                return x.t
            ds = self.layouts[i]
            fast = rt.lev["T105_ARGFAST"]
            if fast and (i, x.sid) in self.res_ok:  # a resident keeps its layout for the whole run (only updated in place by kernels)
                return x.t
            cur = rt.ft.get_dram_shape(x.t, ensure=False, default_broadcast=True)
            if ds is not None and not self._same(cur, self._target(x.t, ds)):
                raise LayoutMismatch(f"{self.unit}:{self.shape} arg {i} wants layout {ds}, resident {x.name!r} has {cur}")
            if fast:
                self.res_ok.add((i, x.sid))
            return x.t
        if not isinstance(x, torch.Tensor):
            return x
        if rt.simulate:
            return x
        ds = self.layouts[i]
        if x.device.type == "cpu":
            if rt.lev["T106_COPY_ASYNC"]:
                return self._h2d(i, x)
            dev, _desc = rt.ru.place(rt.ft, torch, x, ds, rt.device)
            rt.count(h2d=sib_bytes(x))
            return dev
        cur = rt.ft.get_dram_shape(x, ensure=False, default_broadcast=True)
        tgt = self._target(x, ds)
        if self._same(cur, tgt):
            return x
        if i in self.mut_idx:
            raise LayoutMismatch(f"{self.unit}:{self.shape} arg {i} is mutated in place but its layout {cur} differs from the required {ds}")
        if tgt is None:
            tgt = rt.ft.ir.FlatDramShape.new_as_broadcast_strided(list(x.shape), list(x.stride()), x.dtype)
        y = rt.ft.copy_from_tensor(x, tgt, rt.device)
        if rt.cur is not None:
            rt.cur.conforms += 1
        if len(rt.conform_log) < 200:
            rt.conform_log.append({"unit": self.unit, "shape": self.shape, "arg": i, "from": str(cur), "to": str(tgt)})
        return y

    # ------------------------------------------------------------------ call
    def __call__(self, *args):
        if self.rt.lev["T106_ARGPLAN"] and self._plan_ready():
            return self._call_plan(args)
        rt = self.rt
        self.ensure()
        cargs = [self._arg(i, a) for i, a in enumerate(args)]
        if rt.lev["T105_SIGLITE"]:  # same counts, json only in stats()
            sig = tuple((tuple(a.shape), a.dtype) if hasattr(a, "shape") else repr(a) for a in cargs)
        else:
            sig = json.dumps([[list(a.shape), str(a.dtype)] if hasattr(a, "shape") else repr(a) for a in cargs])
        self.sigs[sig] = self.sigs.get(sig, 0) + 1
        self.calls += 1
        t0 = time.perf_counter()
        fast = self.fast
        if fast and rt.lev["T105_FASTCALL"] and sig == fast[3]:
            lifted = [*fast[2], *cargs]
            if fast[4] is not None and rt.lev["T105_DIRECT"]:
                # CompileModule.forward (furiosa/torch/_module/runnable.py:253-265) without flatten / Runnable.forward wrappers / reconstruction, valid only for the
                # module shapes _direct_plan accepted: no weights, no zero-sized inputs, reconstruction = identity
                with rt.torch._C._AutoDispatchBelowAutograd():
                    out = fast[4][1](fast[4][0].run(tuple(lifted)))
                self.direct_calls += 1
            else:
                with rt.torch._C._AutoDispatchBelowAutograd():
                    out = fast[0](*lifted)
            rt.torch.autograd.graph.increment_version(fast[1].mutated_inputs(lifted))
            self.fast_calls += 1
        elif fast is None and rt.lev["T105_FASTCALL"] and not rt.simulate:
            out = self._call_capture(cargs, sig)
        else:
            out = self.compiled(*cargs)
        dt = time.perf_counter() - t0
        self.ok += 1
        if self.first_s is None:
            self.first_s = round(dt, 4)
        self.sum_s += dt
        ph = rt.cur
        if ph is not None:
            key = f"{self.unit}:{self.shape}"
            ph.calls[key] = ph.calls.get(key, 0) + 1
            ph.explicit_collectives += self.static_per_call
        return tuple(out) if isinstance(out, list) else out

    def _call_capture(self, cargs, sig):
        """T105_FASTCALL: one normal call through the furiosa region (`_LowerRegion.forward_real`, furiosa/torch/_module/_region/__init__.py:820-855) that records
        the compiled module, mutation info and lifted weights `_compiled_for` returns for these operands. Later calls with the same operand signature call that
        compiled module directly, the same two statements forward_real runs after its cache lookup (:847-855): no compile-key rebuild, weight binding, dynamo /
        profiler wrappers. Kern._arg puts every operand in this kernel's fixed layout, so the compile key (shapes, dtypes, DRAM layouts) cannot change while the
        signature (shapes, dtypes) is the same. Regions of another type or with a grad pattern keep the normal path (self.fast stays False)."""
        reg = self.compiled
        if not (hasattr(reg, "_compiled_for") and hasattr(reg, "_bind_weights") and type(reg).__name__ == "_LowerRegion"):
            self.fast = False
            return reg(*cargs)
        got = {}
        orig = reg._compiled_for

        def spy(flat_inputs, **kw):
            res = orig(flat_inputs, **kw)
            got["res"], got["kw"] = res, kw
            got["same_inputs"] = len(flat_inputs) == len(cargs) and all(a is b for a, b in zip(flat_inputs, cargs))  # the region saw exactly our operands
            return res

        reg._compiled_for = spy
        try:
            out = reg(*cargs)
        finally:
            del reg._compiled_for  # back to the class method
        kw = got.get("kw")
        if kw is None or kw.get("requires_grad_pattern") is not None or not got.get("same_inputs"):
            self.fast = False
        else:
            weights = list(kw["weights"].values())
            plan, self.direct_reason = self._direct_plan(got["res"][0], weights, cargs)
            self.fast = (got["res"][0], got["res"][1], weights, sig, plan)
        return out

    @staticmethod
    def _direct_plan(cm, weights, cargs):
        """T105_DIRECT: (loaded ir.Runnable, finish) when CompileModule.forward (furiosa/torch/_module/runnable.py:253-265) reduces to
        `unflatten(reconstruct(runnable.run(inputs)))` without passthrough or zero-sized outputs: a CompileModule with no module weights and no weights lifted by the
        region, every operand a tensor with numel > 0 (flatten_inputs keeps them in order, exported_program.py:196-210), and a reconstructor whose zero-sized,
        constant and passthrough tables are empty (exported_program.py:271-288; base reordering is kept, the reconstructor itself runs). Else (None, reason)."""
        rec = getattr(cm, "output_reconstructor", None)
        mw = getattr(cm, "module_weight", None)
        if type(cm).__name__ != "CompileModule" or rec is None or mw is None:
            return None, f"module {type(cm).__name__}"
        if weights or len(mw.weights) != 0:
            return None, f"weights region {len(weights)} module {len(mw.weights)}"
        if rec._zero_sized or rec._constants or rec._passthrough_by_index:
            return None, f"reconstructor zero {len(rec._zero_sized)} const {len(rec._constants)} passthrough {len(rec._passthrough_by_index)}"
        if not all(hasattr(a, "numel") and a.numel() > 0 for a in cargs):
            return None, "operand not a tensor or zero-sized"

        def unused(_x):
            raise RuntimeError("T105_DIRECT: the reconstructor asked for a passthrough / zero-sized output it was checked not to have")

        unflatten = mw.unflatten_outputs
        return (cm.runnable.loaded(), lambda raw: unflatten(rec(raw, unused, unused))), "ok"

    # ------------------------------------------------------------------ T106_ARGPLAN
    def _plan_ready(self) -> bool:
        """T106_ARGPLAN gate, evaluated per call because the profilers flip Runtime.lev inside one process (task106 t106_prof.py set_config, t106_abba.py set_levers).
        The plan replaces only the path FASTCALL + DIRECT + SIGLITE + ARGFAST already take for a captured direct kernel (__call__ fast branch with fast[4] set), so
        it needs those four levers on and a capture with a direct plan and a SIGLITE tensor-only signature; anything else stays on the normal path."""
        lev = self.rt.lev
        if not (lev["T105_FASTCALL"] and lev["T105_DIRECT"] and lev["T105_SIGLITE"] and lev["T105_ARGFAST"]):
            return False
        plan = self.plan
        if plan is None:
            fast = self.fast
            if fast is None:
                return False  # not captured yet: this call captures on the normal path (_call_capture)
            if not fast or fast[4] is None:
                self.plan, self.plan_reason = False, f"no direct path ({self.direct_reason})"
            elif not (isinstance(fast[3], tuple) and all(isinstance(s, tuple) for s in fast[3])):
                self.plan, self.plan_reason = False, "captured signature is not a SIGLITE tensor-only tuple"
            else:
                gfd = getattr(getattr(importlib.import_module("furiosa.torch._C"), "tensor", None), "_get_furiosa_dram_shape", None)
                if gfd is None:
                    self.plan, self.plan_reason = False, "furiosa.torch._C.tensor._get_furiosa_dram_shape missing"
                else:
                    plan = self.plan = _Plan(self, fast, gfd)
                    self.plan_reason = "ok"
        return bool(plan)

    def _call_plan(self, args):
        """T106_ARGPLAN: __call__ of a captured direct kernel with the per-call work fixed per kernel. Same operands, same program, same outputs as the normal path:
        - resident (i, sid) pairs whose layout check (_arg, ARGFAST) and signature entry fast[3][i] passed once return `.t` (Resident never rebinds `.t`; kernels
          update residents in place, Runtime.zero copies into them, so shape / dtype stay those of the check);
        - a device operand whose (shape, dtype) equals fast[3][i] reads its DRAM shape with the C getter get_dram_shape calls for a real furiosa tensor
          (furiosa/torch/_tensor/__init__.py:13-14, 72-76; exact torch.Tensor class only, so no FakeTensor) and compares it with the _target of that fixed
          (shape, dtype, layouts[i]), built once (_target reads nothing else). No metadata or a different layout -> Kern._arg (conform, counted as before);
        - host operands and everything else -> Kern._arg; group kernels pass device tensors through as GroupKern._arg does;
        - every operand matching fast[3] == the normal `sig == fast[3]` test, so the sig tuple is not rebuilt; any mismatch builds it as the normal path does
          (counted plan_miss) and dispatches exactly like __call__;
        - outputs: CompileModule.forward's finish (reconstructor + unflatten_outputs) is a fixed positional map of the raw outputs for a direct plan (frozen
          reconstructor without zero-sized / constant / passthrough slots, exported_program.py:260-261, 300-338; out_spec fixed at :44, tree_unflatten :116).
          The map is read once from the normal finish of the same raw list by object identity; a raw list of another length, or a finish that is not a flat
          tuple / list / single tensor of raw outputs, keeps the normal finish (counted plan_finish_fallback). Skipped: the `unflatten_outputs` profiler span."""
        p, rt = self.plan, self.rt
        self.plan_calls += 1
        sig, tgt, res, Tensor = p.sig, p.tgt, p.res, p.tensor
        hit = len(args) == len(sig)
        cargs = []
        for i, x in enumerate(args):
            cls = x.__class__
            if cls is Resident:
                if (i, x.sid) in res:
                    cargs.append(x.t)
                    continue
                a = self._arg(i, x)
                if hit and isinstance(a, Tensor) and a.shape == sig[i][0] and a.dtype == sig[i][1]:
                    res.add((i, x.sid))
                else:
                    hit = False
                cargs.append(a)
                continue
            if cls is Tensor and hit and x.shape == sig[i][0] and x.dtype == sig[i][1]:
                if p.group:
                    if x.device.type != "cpu":  # GroupKern._arg returns a device tensor as is
                        cargs.append(x)
                        continue
                elif x.device.type == "furiosa":
                    cur = p.gfd(x)
                    if cur is not None:
                        t = tgt[i]
                        if t is _NOTGT:
                            t = tgt[i] = self._target(x, self.layouts[i])
                        if cur.is_broadcast() if t is None else cur == t:
                            cargs.append(x)
                            continue
            a = self._arg(i, x)
            if hit and not (isinstance(a, Tensor) and a.shape == sig[i][0] and a.dtype == sig[i][1]):
                hit = False
            cargs.append(a)
        if hit:
            s = sig
        else:
            s = tuple((tuple(a.shape), a.dtype) if hasattr(a, "shape") else repr(a) for a in cargs)
            self.plan_miss += 1
        self.sigs[s] = self.sigs.get(s, 0) + 1
        self.calls += 1
        t0 = time.perf_counter()
        if hit or s == sig:
            with rt.torch._C._AutoDispatchBelowAutograd():  # fast[2] (region weights) is empty for a direct plan (_direct_plan), so lifted == cargs
                raw = p.run(tuple(cargs))
                om = p.outmap
                if om and len(raw) == p.nraw:
                    out = raw[om[1]] if om[0] else (tuple(raw) if om[1] is None else tuple([raw[j] for j in om[1]]))
                else:
                    out = p.finish(raw)
                    if om is None:
                        p.learn(raw, out)
                    else:
                        self.plan_fin_fallback += 1
            self.direct_calls += 1
            rt.torch.autograd.graph.increment_version(p.mut.mutated_inputs(cargs))
            self.fast_calls += 1
        else:
            out = self.compiled(*cargs)
        dt = time.perf_counter() - t0
        self.ok += 1
        if self.first_s is None:
            self.first_s = round(dt, 4)
        self.sum_s += dt
        ph = rt.cur
        if ph is not None:
            ph.calls[p.key] = ph.calls.get(p.key, 0) + 1
            ph.explicit_collectives += self.static_per_call
        return tuple(out) if isinstance(out, list) else out

    def stats(self) -> dict:
        return {"unit": self.unit, "shape": self.shape, "kind": self.kind, "calls": self.calls, "calls_ok": self.ok, "first_call_dispatch_s": self.first_s,
                "call_dispatch_s_sum": round(self.sum_s, 4), "build_s": self.build_s, "static_collectives_per_call": self.static_per_call,
                "static_collectives_source": self.static_source, "dsl_sites_per_call": self.dsl_sites, "distinct_arg_signatures": len(self.sigs),
                "fast_path": None if self.fast is None else bool(self.fast), "fast_calls": self.fast_calls,
                "direct_path": bool(self.fast and self.fast[4] is not None), "direct_calls": self.direct_calls, "direct_reason": self.direct_reason,
                "arg_signatures": [{"count": c, "args": json.loads(s) if isinstance(s, str) else [[list(x[0]), str(x[1])] if isinstance(x, tuple) else x for x in s]}
                                   for s, c in list(self.sigs.items())[:4]]} | ({} if self.plan is None else {
            "plan": bool(self.plan), "plan_reason": self.plan_reason, "plan_calls": self.plan_calls, "plan_miss": self.plan_miss,
            "plan_finish_fallback": self.plan_fin_fallback})


class GroupKern(Kern):
    """T105_MERGE: decode kernels of ONE compiler config run as one furiosa program (`furiosa.torch.compile(fn, single_program=True)`).
    Kernels built with another config cannot share a compilation ("TCL kernels ... have different compiler configs in the same compilation", TASK-105
    out/merge/ml2.json, ml5.json: U5 gdn_decode with hierarchical_tactic_population=False, U11a attention), so the engine merges runs of same-config kernels only.
    Operands are device tensors already in the layout the first consuming kernel asks for (residents, `_hdev` copies, or a `Kern._arg` conform done by the
    caller); a host operand is an error. Calls go through Kern.__call__ (FASTCALL / DIRECT apply); static collectives = sum over the units."""

    def __init__(self, rt: Runtime, name: str, units: tuple[str, ...], fn, shape: str = "decode"):
        self.rt, self.unit, self.shape, self.units, self.fn = rt, name, shape, tuple(units), fn
        self.cs = shape.endswith(CS_TAG)  # T106_CONFORM_SKIP group: its CS_UNITS parts are the variant kernels whatever the lever is later
        self.mod = self.compiled = self.layouts = None
        self.mut_idx: set[int] = set()
        self.dsl_sites = None
        self.res_ok: set[tuple[int, int]] = set()
        self.fast = None
        self.fast_calls = self.direct_calls = 0
        self.direct_reason = None
        self.kind = "group"
        parts = [rt.kern(u, "decode", self.cs) for u in self.units]
        self.static_per_call = sum(p.static_per_call for p in parts)
        self.static_source = "sum of " + "+".join(self.units)
        self.params = {}
        self.calls = self.ok = 0
        self.first_s = None
        self.sum_s = 0.0
        self.sigs = {}
        self.build_s = None

    def ensure(self) -> None:
        if self.compiled is not None:
            return
        rt = self.rt
        t0 = time.perf_counter()
        mods = {}
        for u in self.units:
            k = rt.kern(u, "decode", self.cs)
            k.ensure()
            mods[u] = k.mod
        fn = self.fn
        self.mod = lambda *t: fn(mods, *t)
        self.compiled = self.mod if rt.simulate else rt.ft.compile(self.mod, single_program=True).to(rt.device)
        self.build_s = round(time.perf_counter() - t0, 3)

    def _arg(self, i: int, x):
        if isinstance(x, Resident):
            return x.t
        if isinstance(x, self.rt.torch.Tensor) and x.device.type == "cpu" and not self.rt.simulate:
            raise LayoutMismatch(f"group {self.unit} arg {i}: host operand (groups take device operands only)")
        return x

    def stats(self) -> dict:
        return super().stats() | {"units": list(self.units)}


# ---------------------------------------------------------------------------------------------------------------- host helpers
class EmbedHost:
    """U1: bf16 embedding rows by os.pread from the replicated `embed_tokens.weight` of sdk_layout shared_chip0.safetensors (no 1 GB host copy)."""

    def __init__(self, rt: Runtime, sdk_layout: str):
        torch = rt.torch
        with open(os.path.join(sdk_layout, "layout_manifest.json"), encoding="utf-8") as f:
            man = json.load(f)
        name = man["units"]["shared"]["files"]["0"]["name"]
        self.path = os.path.join(sdk_layout, name)
        import struct

        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        ent = header["embed_tokens.weight"]
        if ent["dtype"] != "BF16" or len(ent["shape"]) != 2 or ent["shape"][1] != 2048:
            raise ValueError(f"embed_tokens.weight header unexpected: {ent}")
        self.vocab, self.dim = ent["shape"]
        self.base = 8 + n + ent["data_offsets"][0]
        self.fd = os.open(self.path, os.O_RDONLY)
        self.torch = torch
        self.preads = 0
        self.bytes_read = 0

    def rows(self, ids):
        torch = self.torch
        ids = [int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]
        if ids and (min(ids) < 0 or max(ids) >= self.vocab):
            raise IndexError(f"token id outside [0,{self.vocab})")
        rb = self.dim * 2
        buf = bytearray(len(ids) * rb)
        cache: dict[int, bytes] = {}
        for k, i in enumerate(ids):
            data = cache.get(i)
            if data is None:
                data = os.pread(self.fd, rb, self.base + i * rb)
                if len(data) != rb:
                    raise IOError(f"short pread of embedding row {i}")
                cache[i] = data
                self.preads += 1
                self.bytes_read += rb
            buf[k * rb:(k + 1) * rb] = data
        return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(len(ids), self.dim).clone()

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class Call(NamedTuple):
    shape: str  # "decode" or "P<bucket>"
    T: int  # rows handed to the kernels (bucket, or 1)
    p0: int  # absolute position of row 0
    n: int  # real rows
    prefill: bool
    ids: Any  # int64 [T] token ids (padding rows = eos)
    rope_off: int = 0  # RoPE position of row r = p0 + r + rope_off while the cache index stays p0 + r (MTP layer: 1 = stream_driver.mtp_forward position_offset)


MOE_KEYS = ("moe.router_weight", "moe.expert_up_weight", "moe.expert_up_scale", "moe.expert_gate_weight", "moe.expert_gate_scale", "moe.expert_down_weight",
            "moe.expert_down_scale", "moe.shared_expert_gate_weight", "moe.shared_expert_up_weight", "moe.shared_expert_gate_proj_weight",
            "moe.shared_expert_down_weight")


def enumerate_shapes(layers, prompt_lengths, decode_positions, lev: dict | None = None) -> list[dict]:
    """Every (unit, shape) the engine will call for these prompts / decode positions, from the SAME plan rules as Engine (design 4).
    Compared by run_model with the (unit, shape) pairs that really completed a call (`shapes.enumerated` / `compiled` of the judge meta, KN-025).
    `lev` = Runtime.lev (TASK-105 levers): RELAYOUT adds R1; the MERGE_* groups replace their units on the decode path Engine.layer_forward takes."""
    lev = lev or {}
    relayout = lev.get("T105_RELAYOUT", False)
    merging = any(lev.get(k, False) for k in MERGE_LEVERS) and lev.get("T105_HOSTCACHE", False) and relayout
    out: set[tuple[str, str]] = set()
    gdn_layers = [l for l in layers if not S.is_attention(l) and l != S.MTP_LAYER]
    has_gdn = any(not S.is_attention(l) for l in layers)
    has_attn = any(S.is_attention(l) for l in layers)
    has_ple = S.PLE_LAYER in layers

    def add_layer_units(sh: str, prefill: bool, dense_chunk0: bool, sparse: bool):
        if has_ple:
            out.add(("U14", sh))
        mlp_units = {("U2", sh), ("U3", sh), ("U13b" if prefill else "U13a", sh)}
        if not prefill and merging:
            if gdn_layers:  # head U2 U4 R1 U5, tail group or separate
                out.update({("U2", sh), ("U4", sh), ("R1", sh), ("U5", "decode")})
                out.update({("M_GDN_B", sh)} if lev.get("T105_MERGE_GB") else {("U7", sh)} | mlp_units)
            if has_attn and (not sparse or lev.get("T105_VMASK")):
                out.update({("M_ATT_A", sh)} if lev.get("T105_MERGE_AA") else {("U2", sh), ("U8", sh), ("U9", sh)})
                out.add(("U11a", "decode"))
                out.update({("M_ATT_B", sh)} if lev.get("T105_MERGE_AB") else {("U12", sh)} | mlp_units)
                if sparse:
                    out.update({("U10", "decode"), ("R2", sh)})
            elif has_attn:
                out.update(mlp_units | {("U8", sh), ("U9", sh), ("U12", sh), ("U11a", "decode"), ("U10", "decode")})
            return
        out.update(mlp_units)
        if has_gdn:
            out.update({("U4", sh), ("U7", sh), ("U6", sh) if prefill else ("U5", "decode")})
            if relayout:
                out.add(("R1", sh))
        if has_attn:
            out.update({("U8", sh), ("U9", sh), ("U12", sh)})
            if prefill:
                out.add(("U11c", sh) if dense_chunk0 else ("U11b", "B256"))
                if not dense_chunk0:
                    out.add(("U10", sh) if int(sh[1:]) <= 1024 else ("U10", "P1024"))  # TASK-114 U10 row split
            else:
                out.add(("U11a", "decode"))
                if sparse:
                    out.add(("U10", "decode"))

    for length in prompt_lengths:
        for ch in S.plan_chunks(length):
            add_layer_units(f"P{ch.P}", True, ch.p0 == 0, ch.p0 > 0)
    for pos in decode_positions:
        add_layer_units("decode", False, False, pos + 1 > S.DENSE_MAX_VISIBLE)
    out.update({("U15", "decode"), ("U16", "decode")})
    if lev.get("T106_CONFORM_SKIP"):  # Runtime.kern / Runtime.group register the variants as shape + CS_TAG (sites: T106_CS_SITES)
        sel = cs_select()
        out = {(u, s + CS_TAG) if cs_hit(sel, u, s) or cs_hit(sel, CS_GROUP_UNIT.get(u, ""), s) else (u, s) for u, s in out}
    return [{"unit": u, "shape": s} for u, s in sorted(out)]


# ---------------------------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, rt: Runtime, layers: list[int], sdk_layout: str, snapshot: str, verify_sha: bool = False):
        self.rt = rt
        self.layers = sorted(layers)
        if any(l < 0 or (l >= S.NUM_LAYERS and l != S.MTP_LAYER) for l in self.layers):
            raise ValueError(f"layers outside 0..{S.NUM_LAYERS - 1}: {self.layers}")
        self.sdk, self.snapshot, self.verify = sdk_layout, snapshot, verify_sha
        self.bv, self.hcm, self.ix, self.plm = (rt.mods[n] for n in ("bf16_variants", "hc", "indexer", "ple"))
        self.w: dict[int, dict] = {}
        self.shared: dict[str, Any] = {}
        self.st: dict[str, Any] = {"kv": {}, "ck": {}, "tail": {}, "ssm": None, "conv": None}
        self.req: S.RequestState | None = None
        self.embed: EmbedHost | None = None
        self.ngram = None
        self.rope = None  # Resident [Re,32,2,2] (U8)
        self.RV = None  # host [Re,32,2,2] indexer RoPE rows
        self.residents: list[Resident] = []
        self.torch = rt.torch
        self.inject: dict | None = None  # P4 injection of the current layer call (see module docstring), set by the driver around layer_forward
        self._memo_key, self._memo, self._const = None, {}, {}  # T105_HOSTCACHE shared device operands (_hdev)

    # ------------------------------------------------------------------ load
    def _res(self, unit: str, shape: str, i: int, host, name: str) -> Resident:
        r = self.rt.kern(unit, shape).resident(i, host, name)
        return r

    def load(self) -> None:
        rt = self.rt
        with rt.phase("load_shared"):
            self._load_shared()
        for l in self.layers:
            with rt.phase("load_layer", layer=l):
                self._load_layer(l)
                gc.collect()
        with rt.phase("load_state"):
            self._init_state()

    def _load_shared(self) -> None:
        rt, torch, ru = self.rt, self.torch, self.rt.ru
        self.embed = EmbedHost(rt, self.sdk)
        state, _info = ru.load_layer_state(self.sdk, "shared", ["lm_head.", "hyper_connection_mixer."], self.verify)
        self.shared["lm_head"] = self._res("U16", "decode", 1, self.bv._host(state["lm_head.lm_head_weight"], "lm_head.lm_head_weight"), "lm_head")
        mw = self.hcm._hc_weights(state, self.hcm.MIXER_HC, False)
        self.shared["mixer"] = [self._res("U15", "decode", 1, mw["norm"].reshape(4, 2048).contiguous(), "mixer.norm"),
                                self._res("U15", "decode", 2, mw["down"], "mixer.down"), self._res("U15", "decode", 3, mw["up"], "mixer.up")]
        del state
        if any(S.is_attention(l) for l in self.layers):
            rope = self.bv.build_rope_table(S.RE)  # bf16 [Re,32,2,2] from HF cos/sin (design 6.5)
            self.rope = self._res("U8", "decode", 4, rope, "rope_table")
            cos, sin = self.bv.hf_rope(torch.arange(S.RE))
            self.RV = self.ix.rope_val_from_cos_sin(cos[0], sin[0]).contiguous()  # [Re,32,2,2] rows for U9 (kernels/indexer.py)
        if S.PLE_LAYER in self.layers:
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

            hp = os.path.join(rt.code_root, "host")
            if hp not in sys.path:
                sys.path.insert(0, hp)
            from ngram_host import NGramHost

            cfg = Qwen4MoeConfig.from_pretrained(self.snapshot).text_config
            self.ngram = NGramHost(self.snapshot, S.PLE_LAYER, cfg)

    def _load_layer(self, l: int) -> None:
        rt, bv, hc = self.rt, self.bv, self.hcm
        state, _info = rt.ru.load_layer_state(self.sdk, "MTP0" if l == S.MTP_LAYER else str(l), [], self.verify)
        w: dict[str, Any] = {}
        for tag, pfx in (("hc_attn", hc.ATTN_HC), ("hc_mlp", hc.MLP_HC)):
            h = hc._hc_weights(state, pfx, True)
            w[tag] = [self._res("U2", "decode", 1, h["norm"].reshape(4, 2048).contiguous(), f"L{l}.{tag}.norm"), self._res("U2", "decode", 2, h["down"], f"L{l}.{tag}.down"),
                      self._res("U2", "decode", 3, h["up"], f"L{l}.{tag}.up"), self._res("U2", "decode", 4, h["inject"], f"L{l}.{tag}.inject")]
        if S.is_attention(l):
            w["full_in"] = [self._res("U8", "decode", 1, bv._host(state["full_in.qkv_weight"], "full_in.qkv_weight"), f"L{l}.qkv"),
                            self._res("U8", "decode", 2, bv._host(state["full_in.q_norm_weight"], "full_in.q_norm_weight"), f"L{l}.q_norm"),
                            self._res("U8", "decode", 3, bv._host(state["full_in.k_norm_weight"], "full_in.k_norm_weight"), f"L{l}.k_norm")]
            w["full_out"] = [self._res("U12", "decode", 2, bv._host(state["full_out.o_proj_weight"], "full_out.o_proj_weight"), f"L{l}.o_proj")]
            ix = self.ix
            w["idx"] = [self._res("U9", "decode", 1, ix._stored_view(state, "self_attn.indexer.index_qk_proj.weight", (ix.HN * ix.DIX, ix.HIDDEN), (ix.HN, ix.DIX, ix.HIDDEN)), f"L{l}.idx_qk"),
                        self._res("U9", "decode", 2, state["self_attn.indexer.q_layernorm.weight"].contiguous(), f"L{l}.idx_qn"),
                        self._res("U9", "decode", 3, state["self_attn.indexer.k_layernorm.weight"].contiguous(), f"L{l}.idx_kn")]
        else:
            w["lin_in"] = [self._res("U4", "decode", 1 + j, bv._host(state[k], k), f"L{l}.{k}")
                           for j, k in enumerate(("lin_in.qkvz_weight", "lin_in.ba_weight", "lin_in.a_log", "lin_in.dt_bias"))]
            w["conv"] = self._res("U5", "decode", 1, state["gdn.conv_weight"].contiguous(), f"L{l}.conv_weight")
            w["lin_out"] = [self._res("U7", "decode", 2 + j, bv._host(state[k], k), f"L{l}.{k}") for j, k in enumerate(("lin_out.norm_weight", "lin_out.o_proj_weight"))]
        w["moe"] = [self._res("U13a", "decode", 1 + j, bv._host(state[k], k), f"L{l}.{k}") for j, k in enumerate(MOE_KEYS)]
        if l == S.MTP_LAYER:  # U17 weights of unit MTP0 (kernels/sdk_units.py make_inputs_u17 order: enorm, hnorm [4,2048], e_proj, h_proj)
            w["mtp_in"] = [self._res("U17", "decode", 2, state["pre_fc_norm_embedding.weight"].contiguous(), "mtp.enorm"),
                           self._res("U17", "decode", 3, state["pre_fc_norm_hidden.weight"].reshape(4, 2048).contiguous(), "mtp.hnorm"),
                           self._res("U17", "decode", 4, state["fc_embedding.weight"].contiguous(), "mtp.e_proj"),
                           self._res("U17", "decode", 5, state["fc_hidden.weight"].contiguous(), "mtp.h_proj")]
        if l == S.PLE_LAYER:
            pl = self.plm
            hs, ed, hd, hc4 = pl.HS_WIDTH, pl.EMB_DIM, pl.HIDDEN, pl.HC
            w["ple"] = [self._res("U14", "decode", 4, pl._stored_view(state, "ple.key_proj.weight", (hs, ed), (hc4, hd, ed)), "ple.key"),
                        self._res("U14", "decode", 5, pl._stored_view(state, "ple.value_proj.weight", (hd, ed), (hd, ed)), "ple.value"),
                        self._res("U14", "decode", 6, pl._stored_view(state, "ple.norm_key.weight", (hs,), (hc4, hd)), "ple.norm_key"),
                        self._res("U14", "decode", 7, pl._stored_view(state, "ple.norm_query.weight", (hs,), (hc4, hd)), "ple.norm_query"),
                        self._res("U14", "decode", 8, pl._stored_view(state, "ple.norm_conv.weight", (hs,), (hc4, hd)), "ple.norm_conv"),
                        self._res("U14", "decode", 9, pl._stored_view(state, "ple.conv1d.weight", (hs, 1, pl.CONV_K), (hs, pl.CONV_K)), "ple.conv")]
        self.w[l] = w
        del state

    def _init_state(self) -> None:
        torch, rt, ix = self.torch, self.rt, self.ix
        z = torch.zeros
        for l in self.layers:
            if S.is_attention(l):
                self.st["kv"][l] = (self._res("U8", "decode", 6, z(S.NB, 1, 2, 256, dtype=torch.bfloat16), f"L{l}.k_cache"),
                                    self._res("U8", "decode", 7, z(S.NB, 1, 2, 256, dtype=torch.bfloat16), f"L{l}.v_cache"))
                self.st["tail"][l] = self._res("U9", "decode", 9, z(ix.GROUP, ix.DIX, dtype=torch.bfloat16), f"L{l}.tail_k")
                self.st["ck"][l] = self._res("U9", "decode", 10, z(S.GCAP + 1, ix.DIX, dtype=torch.bfloat16), f"L{l}.ck_cache")
        if any(not S.is_attention(l) for l in self.layers):
            self.st["ssm"] = self._res("U5", "decode", 4, z(S.MC, 32, 128, 128, dtype=torch.float32), "gdn.ssm_cache")
            self.st["conv"] = self._res("U5", "decode", 5, z(S.MC, 3, 8192, dtype=torch.bfloat16), "gdn.conv_cache")
        self.residents = [r for l in self.st["kv"].values() for r in l] + list(self.st["tail"].values()) + list(self.st["ck"].values())
        self.residents += [r for r in (self.st["ssm"], self.st["conv"]) if r is not None]

    # ------------------------------------------------------------------ request lifecycle (U22)
    def start_request(self) -> None:
        """U22: zero every resident state buffer, fresh n-gram history and PLE conv state."""
        rt = self.rt
        with rt.phase("reset_state_U22", residents=len(self.residents)):
            for r in self.residents:
                rt.zero(r)
            self.req = S.RequestState(self.ngram.new_state() if self.ngram is not None else None)

    # ------------------------------------------------------------------ host index helpers
    def _rv_rows(self, start: int, count: int):
        torch = self.torch
        out = torch.zeros(count, *self.RV.shape[1:], dtype=self.RV.dtype)
        hi = min(start + count, S.RE)
        if hi > start:
            out[: hi - start] = self.RV[start:hi]
        return out

    def _rv_at(self, pos):
        torch = self.torch
        out = torch.zeros(len(pos), *self.RV.shape[1:], dtype=self.RV.dtype)
        for i, p in enumerate(pos.tolist()):
            if 0 <= p < S.RE:
                out[i] = self.RV[p]
        return out

    # ------------------------------------------------------------------ one layer
    def layer_forward(self, l: int, h, c: Call, cap: dict | None = None):
        K, rt, T = self.rt.kern, self.rt, c.T
        sh, w = c.shape, self.w[l]
        if l == S.PLE_LAYER:
            h = self._ple(h, c, w, cap)
        if (any(rt.lev[k] for k in MERGE_LEVERS) and rt.lev["T105_HOSTCACHE"] and rt.lev["T105_RELAYOUT"] and not c.prefill and cap is None and not self.inject
                and l != S.MTP_LAYER
                and (not S.is_attention(l) or c.p0 + 1 <= S.DENSE_MAX_VISIBLE or rt.lev["T105_VMASK"])):
            return self._merged_decode(l, h, c, w)
        x, inj = K("U2", sh)(h, *w["hc_attn"])
        x, inj = fit(x, (T, 2048)), fit(inj, (T, 4))
        blk = self._block_attn(l, x, c, w, cap) if S.is_attention(l) else self._block_gdn(l, x, c, w)
        blk = fit(blk, (T, 2048))
        if cap is not None:
            cap["block_out"] = rt.to_host(blk).clone()
        h = fit(K("U3", sh)(h, inj, blk), (T, 8192))
        x2, inj2 = K("U2", sh)(h, *w["hc_mlp"])
        x2, inj2 = fit(x2, (T, 2048)), fit(inj2, (T, 4))
        if cap is not None:
            cap["mlp_in"] = rt.to_host(x2).clone()
        inj_r = self.inject.get("router") if self.inject else None
        if inj_r is not None:  # P4: golden routing injected (DEC-077 p4 row); weights are MOE_KEYS[1:] (no router weight)
            moe_out = K("U13b_inj" if c.prefill else "U13a_inj", sh)(x2, inj_r[1], inj_r[0], *w["moe"][1:])
        else:
            moe_out = K("U13b" if c.prefill else "U13a", sh)(x2, *w["moe"])
        if isinstance(moe_out, (tuple, list)):  # kernels now return (moe_output, topk_score, expert_ids): the router choice is an output (DEC-077 router rule)
            if cap is not None:
                cap["router_w"], cap["router_ids"] = rt.to_host(moe_out[1]).clone(), rt.to_host(moe_out[2]).clone()
            moe_out = moe_out[0]
        mlp = fit(moe_out, (T, 2048))
        if cap is not None:
            cap["mlp_out"] = rt.to_host(mlp).clone()
        return fit(K("U3", sh)(h, inj2, mlp), (T, 8192))

    def _merged_decode(self, l: int, h, c: Call, w):
        """T105_MERGE_* decode layer (same kernels and operands as layer_forward + _block_gdn / dense _block_attn with RELAYOUT and HOSTCACHE): GDN  U2 -> U4 -> R1 -> U5 ->
        [U7 U3 U2 U13a U3] (9 -> 5 launches);  attention  [U2 U8 U9] -> U11a -> [U12 U3 U2 U13a U3] (9 -> 3). A bracket is one program when its lever is on
        (else the same body runs as separate Kern calls). The layout conforms the separate path does in Kern._arg (U7 core, U11a q, U12 gate) are done here
        with the consumer Kern's _arg before the group call, the same copy_from_tensor. With T106_CONFORM_SKIP those Kerns are the replicated-input variants, so the
        same _arg calls find the layout already right and copy nothing (Runtime.kern, CS_UNITS)."""
        K, torch = self.rt.kern, self.torch
        if isinstance(h, torch.Tensor) and h.device.type == "cpu" and not self.rt.simulate:  # PLE layer: the host add's result, placed as the sealed U2 call places it
            k2 = K("U2", "decode")
            k2.ensure()
            h = k2._arg(0, h)
        if not S.is_attention(l):
            slot = S.gdn_slot(l)
            # GDN head stays separate: [U2 U4 R1] and [U4 R1] as one program changed the decode logits bytes, [U2 U4] kept them but saved nothing
            # (TASK-105 out/prof/p9.json, p10.json); U5 has its own compiler config.
            x, inj = K("U2", "decode")(h, *w["hc_attn"])
            mixed, z, beta, g = K("U4", "decode")(fit(x, (1, 2048)), *w["lin_in"])
            mixed, g, beta = (fit(t, s) for t, s in zip(K("R1", "decode")(fit(mixed, (1, 8192)), fit(g, (1, 32)), fit(beta, (1, 32))), ((1, 8192), (1, 32), (1, 32))))
            inj, z = fit(inj, (1, 4)), fit(z, (1, 32, 128))
            gi = self._hdev(c, "U5", "decode", 6, lambda: torch.tensor([slot], dtype=torch.int32), layer=l)
            si = self._hdev(c, "U5", "decode", 7, lambda: torch.tensor([slot], dtype=torch.int32), layer=l)
            core = K("U5", "decode")(mixed, w["conv"], g, beta, self.st["ssm"], self.st["conv"], gi, si)
            k7 = K("U7", "decode")
            k7.ensure()
            core = k7._arg(0, fit(core, (1, 32, 128)))
            return self._grp("T105_MERGE_GB", "M_GDN_B", ("U7", "U3", "U2", "U13a", "U3"), _grp_gdn_b)(core, z, *w["lin_out"], h, inj, *w["hc_mlp"], *w["moe"])
        ix = self.ix
        kc, vc = self.st["kv"][l]
        H = lambda u, i, make: self._hdev(c, u, "decode", i, make)  # noqa: E731
        ar = torch.arange(1)
        pos3 = H("U8", 5, lambda: (c.p0 + c.rope_off + ar).clamp(max=S.RE - 1).to(torch.int32).reshape(1, 1).expand(3, 1).contiguous())
        slots = H("U8", 8, lambda: torch.where(ar < c.n, c.p0 + ar + 1, torch.zeros_like(ar)).to(torch.int32).reshape(1, 1))
        lazy: dict = {}

        def hi(k):
            if "hi" not in lazy:
                lazy["hi"] = ix.host_indices(c.p0, c.n, 1)
            return lazy["hi"][k]

        _wn, wg = ix.window_geometry(1)
        rope_q = H("U9", 4, lambda: self._rv_rows(c.p0 + c.rope_off, 1))
        rope_g = H("U9", 5, lambda: self._rv_at((c.p0 // ix.GROUP + torch.arange(wg)) * ix.GROUP + c.rope_off))
        hidx = [H("U9", 6, lambda: hi("slot_idx")), H("U9", 7, lambda: hi("group_idx")), H("U9", 8, lambda: hi("tail_idx"))]
        inj, q, gate, _qi = self._grp("T105_MERGE_AA", "M_ATT_A", ("U2", "U8", "U9"), _grp_attn_a)(h, *w["hc_attn"], *w["full_in"], self.rope, pos3, kc, vc, slots,
                                                                                                 *w["idx"], rope_q, rope_g, *hidx, self.st["tail"][l], self.st["ck"][l])

        if c.p0 + 1 > S.DENSE_MAX_VISIBLE:  # sparse (T105_VMASK): U10 -> R2 mask on the device instead of the host `to_host(kv_valid) > 0` (one sync per layer)
            hd = ix.host_indices(c.p0, 1, 1)
            # [U10 R2] as one program (T105_MERGE_SP) kept the bytes but saved nothing (out/prof/p13.json): separate calls
            sel = K("U10", "decode")(fit(_qi, (1, 4, 128)), self.st["ck"][l], H("U10", 2, lambda: hd["complete"]), H("U10", 3, lambda: hd["complete4"]),
                                     H("U10", 4, lambda: hd["query_counts"]))
            sel_idx, mask = sel[0], K("R2", "decode")(fit(sel[1], (1, S.A_PAD)))
            ctx = K("U11a", "decode")(q, sel_idx, kc.t, vc.t, mask)
        else:
            def dense(j):
                if "dense" not in lazy:
                    lazy["dense"] = ix.dense_gather_index(c.p0 + 1, S.A_PAD)
                return lazy["dense"][j]

            ctx = K("U11a", "decode")(q, H("U11a", 1, lambda: dense(0)), kc.t, vc.t, H("U11a", 4, lambda: dense(1)))
        k12 = K("U12", "decode")
        k12.ensure()
        gate = k12._arg(1, gate)
        return self._grp("T105_MERGE_AB", "M_ATT_B", ("U12", "U3", "U2", "U13a", "U3"), _grp_attn_b)(fit(ctx, (1, 4096)), gate, *w["full_out"], h, inj, *w["hc_mlp"],
                                                                                                      *w["moe"])

    def _grp(self, lever: str, name: str, units: tuple[str, ...], fn):
        """The group program when `lever` is on, else the same body `fn` with every unit called as its own Kern (the separate path, conforms in Kern._arg)."""
        if self.rt.lev[lever]:
            return self.rt.group(name, units, fn)
        K = self.rt.kern
        m = {u: K(u, "decode") for u in units}
        return lambda *a: fn(m, *a)

    def _ple(self, h, c: Call, w, cap):
        rt, torch = self.rt, self.torch
        emb = self.ngram.rows(c.ids, self.req.ngram, n_valid=c.n)  # bf16 [T,2048]; padding rows are eos (HF conv_mask rule M:1654-1658)
        state = self.req.ple_state if self.req.ple_state is not None else torch.zeros(self.plm.CONV_STATE, self.plm.HS_WIDTH, dtype=torch.bfloat16)
        sidx = (c.n + torch.arange(self.plm.CONV_STATE)).to(torch.int32)
        out, new_state = rt.kern("U14", c.shape)(h, emb, state, sidx, *w["ple"])
        self.req.ple_state = new_state
        ple_out = fit(rt.to_host(out), (c.T, 8192))
        if cap is not None:
            cap["ple_out"] = ple_out.clone()
        return rt.to_host(h) + ple_out  # bf16 add on the host (HF M:1547-1550 rounds to bf16 too)

    def _hdev(self, c: Call, unit: str, shape: str, i: int, make, layer: int | None = None):
        """T105_HOSTCACHE: host operand of argument `i`, placed once and shared. layer None = shared by every layer of the same Call (memo dropped when the Call changes),
        else kept for the run (per-layer constants). Off (or with P4 injection) = the host tensor itself, placed per call as sealed."""
        if not self.rt.lev["T105_HOSTCACHE"] or self.inject:
            return make()
        if layer is None:
            key = (c.shape, c.p0, c.n, c.rope_off, c.prefill)
            if self._memo_key != key:
                self._memo_key, self._memo = key, {}
            memo, k = self._memo, (unit, shape, i)
        else:
            memo, k = self._const, (layer, unit, shape, i)
        v = memo.get(k)
        if v is None:
            v = memo[k] = self.rt.kern(unit, shape).place_host(i, make())
        return v

    def _block_gdn(self, l: int, x, c: Call, w):
        K, torch, T = self.rt.kern, self.torch, c.T
        slot = S.gdn_slot(l)
        mixed, z, beta, g = K("U4", c.shape)(x, *w["lin_in"])
        mixed, z, beta, g = fit(mixed, (T, 8192)), fit(z, (T, 32, 128)), fit(beta, (T, 32)), fit(g, (T, 32))
        if self.rt.lev["T105_RELAYOUT"]:  # R1: the replicated mixed / g / beta U5 / U6 ask for, gathered on the device (sealed: copy_from_tensor in Kern._arg)
            mixed, g, beta = (fit(t, s) for t, s in zip(K("R1", c.shape)(mixed, g, beta), ((T, 8192), (T, 32), (T, 32))))
        if c.prefill:
            sh = c.shape
            mask = self._hdev(c, "U6", sh, 4, lambda: torch.arange(T) < c.n)
            gather = self._hdev(c, "U6", sh, 7, lambda: torch.tensor([slot], dtype=torch.int32), layer=l)
            scatter = self._hdev(c, "U6", sh, 8, lambda: torch.tensor(S.gdn_scatter_index(l, T // S.GDN_CHUNK), dtype=torch.int32), layer=l)
            core = K("U6", sh)(mixed, w["conv"], g, beta, mask, self.st["ssm"], self.st["conv"], gather, scatter)
        else:
            gi = self._hdev(c, "U5", "decode", 6, lambda: torch.tensor([slot], dtype=torch.int32), layer=l)
            si = self._hdev(c, "U5", "decode", 7, lambda: torch.tensor([slot], dtype=torch.int32), layer=l)
            core = K("U5", "decode")(mixed, w["conv"], g, beta, self.st["ssm"], self.st["conv"], gi, si)
        core = fit(core, (T, 32, 128))
        return K("U7", c.shape)(core, z, *w["lin_out"])

    def _block_attn(self, l: int, x, c: Call, w, cap: dict | None = None):
        K, rt, torch, ix = self.rt.kern, self.rt, self.torch, self.ix
        T, sh = c.T, c.shape
        kc, vc = self.st["kv"][l]
        ar = torch.arange(T)
        H = lambda u, s, i, make: self._hdev(c, u, s, i, make)  # noqa: E731
        pos3 = H("U8", sh, 5, lambda: (c.p0 + c.rope_off + ar).clamp(max=S.RE - 1).to(torch.int32).reshape(1, T).expand(3, T).contiguous())
        slots = H("U8", sh, 8, lambda: torch.where(ar < c.n, c.p0 + ar + 1, torch.zeros_like(ar)).to(torch.int32).reshape(1, T))  # padded rows write the reserved slot 0
        q, gate = K("U8", sh)(x, *w["full_in"], self.rope, pos3, kc, vc, slots)
        q, gate = fit(q, (T, 4096)), fit(gate, (T, 4096))
        lazy: dict = {}  # host-side index tensors, computed only when an operand is not already shared (T105_HOSTCACHE)

        def hi(k):
            if "hi" not in lazy:
                lazy["hi"] = ix.host_indices(c.p0, c.n, T)
            return lazy["hi"][k]

        wn, wg = ix.window_geometry(T)
        rope_q = H("U9", sh, 4, lambda: self._rv_rows(c.p0 + c.rope_off, T))
        rope_g = H("U9", sh, 5, lambda: self._rv_at((c.p0 // ix.GROUP + torch.arange(wg)) * ix.GROUP + c.rope_off))
        qi = K("U9", sh)(x, *w["idx"], rope_q, rope_g, H("U9", sh, 6, lambda: hi("slot_idx")), H("U9", sh, 7, lambda: hi("group_idx")),
                         H("U9", sh, 8, lambda: hi("tail_idx")), self.st["tail"][l], self.st["ck"][l])
        A = S.A_PAD
        sel_inj = self.inject.get("sel") if self.inject else None  # golden indexer_idx rows [n, Ksel] of this call (position, -1 invalid)
        if sel_inj is not None:
            sel_pad = torch.full((T, sel_inj.shape[1]), -1, dtype=torch.int32)
            sel_pad[:c.n] = sel_inj.to(torch.int32)
        if not c.prefill:
            vis = c.p0 + 1
            if sel_inj is not None:
                idx, mask = ix.assemble_gather_and_mask(sel_pad, A)
            elif vis <= S.DENSE_MAX_VISIBLE:
                def dense(j):
                    if "dense" not in lazy:
                        lazy["dense"] = ix.dense_gather_index(vis, A)
                    return lazy["dense"][j]

                idx = H("U11a", "decode", 1, lambda: dense(0))  # U21 host path, design 6.1 item 3
                mask = H("U11a", "decode", 4, lambda: dense(1))
            else:
                hd = ix.host_indices(c.p0, 1, 1)
                sel = K("U10", "decode")(fit(qi, (1, 4, 128)), self.st["ck"][l].t, H("U10", "decode", 2, lambda: hd["complete"]), H("U10", "decode", 3, lambda: hd["complete4"]),
                                         H("U10", "decode", 4, lambda: hd["query_counts"]))
                if cap is not None:
                    cap["indexer_groups"] = fit(rt.to_host(sel[2]), (1, -1)).clone()
                idx = sel[0]
                valid = fit(rt.to_host(sel[1]), (1, A)) > 0
                mask = valid.reshape(1, 1, A)
            ctx = K("U11a", "decode")(q, idx, kc.t, vc.t, mask)
        elif c.p0 == 0:
            idx = H("U11c", sh, 1, lambda: torch.arange(1, T + 1, dtype=torch.int32).reshape(1, T))  # dense chunk 0: slot of position t is t + 1 (design 4 row "chunk 0")
            if sel_inj is not None:  # visibility of the golden selection (== causal while c <= 2048, design 6.1)
                vis_m = torch.zeros(T, T + 1, dtype=torch.bool)
                vis_m.scatter_(1, torch.where(sel_pad >= 0, sel_pad, torch.full_like(sel_pad, T)).long(), True)
                m = vis_m[:, :T].clone()
                if cap is not None:
                    cap["dense_equals_causal"] = torch.tensor(bool(torch.equal(m[:c.n, :c.n], torch.tril(torch.ones(c.n, c.n, dtype=torch.bool)))))
            else:
                m = None  # causal; built only when the operand is not already shared

            def chunk0_mask():
                mm = m if m is not None else torch.tril(torch.ones(T, T, dtype=torch.bool))
                mm[c.n:] = False
                mm[c.n:, 0] = True  # padded queries attend slot 0 only (rows are discarded, a fully masked row would be undefined)
                return mm.reshape(1, T, T)

            ctx = K("U11c", sh)(q, idx, kc.t, vc.t, H("U11c", sh, 4, chunk0_mask))
        else:
            if sel_inj is not None:
                idx_h, mask_h = ix.assemble_gather_and_mask(sel_pad, A)
                valid_h = mask_h.reshape(T, A)
            else:
                if T <= 1024:  # TASK-114: indexer_wide U10 lowers at Gcap 24,576 only for T <= 1,024 (t114_u10wide3)
                    sels = [(T, K("U10", sh)(fit(qi, (T, 4, 128)), self.st["ck"][l].t, H("U10", sh, 2, lambda: hi("complete")), H("U10", sh, 3, lambda: hi("complete4")),
                                             H("U10", sh, 4, lambda: hi("query_counts"))))]
                else:  # TASK-114 U10 row split into P1024 calls (make_code_c.py WIDE_SUBS)
                    qi_h = fit(rt.to_host(qi), (T, 4, 128))
                    sels = [(1024, K("U10", "P1024")(qi_h[r0:r0 + 1024].contiguous(), self.st["ck"][l].t,
                                                     *(hi(k)[r0:r0 + 1024].contiguous() for k in ("complete", "complete4", "query_counts"))))
                            for r0 in range(0, T, 1024)]
                if cap is not None:
                    cap["indexer_groups"] = torch.cat([fit(rt.to_host(s[2]), (n, -1)) for n, s in sels]).clone()
                idx_h = torch.cat([fit(rt.to_host(s[0]), (n, A)) for n, s in sels])
                valid_h = torch.cat([fit(rt.to_host(s[1]), (n, A)) for n, s in sels]) > 0
            q_h = rt.to_host(q)
            parts = []
            for s0 in range(0, T, S.SUBCHUNK):  # U19 slice / concat on the host
                vm = valid_h[s0:s0 + S.SUBCHUNK].clone()
                vm[~vm.any(dim=1), 0] = True  # rows without any live entry (padded queries) read the reserved slot 0
                part = K("U11b", "B256")(q_h[s0:s0 + S.SUBCHUNK].contiguous(), idx_h[s0:s0 + S.SUBCHUNK].contiguous(), kc.t, vc.t, vm.reshape(S.SUBCHUNK, 1, A))
                parts.append(fit(rt.to_host(part), (S.SUBCHUNK, 4096)))
            ctx = torch.cat(parts, dim=0)
        return K("U12", sh)(fit(ctx, (T, 4096)), gate, *w["full_out"])

    # ------------------------------------------------------------------ MTP layer input (U17)
    def mtp_input(self, emb, prev):
        """U17 on the NPU, one row per call (the kernel exists for T=1 only): next-token embedding rows [n,2048] and main stream rows [n,8192] -> MTP layer input stream [n,8192] (host)."""
        K, rt, torch = self.rt.kern, self.rt, self.torch
        w = self.w[S.MTP_LAYER]["mtp_in"]
        rows = [fit(rt.to_host(K("U17", "decode")(emb[i:i + 1].contiguous(), prev[i:i + 1].contiguous(), *w)), (1, 8192)) for i in range(emb.shape[0])]
        return torch.cat(rows) if rows else torch.zeros(0, 8192, dtype=torch.bfloat16)

    # ------------------------------------------------------------------ logits
    def logits_row(self, hrow):
        """U15 mixer + U16 lm_head on ONE row [1,8192] (host or device) -> f32 host logits [V] (HF: bf16 lm_head output cast to f32)."""
        K, rt = self.rt.kern, self.rt
        mixed = K("U15", "decode")(hrow, *self.shared["mixer"])
        out = K("U16", "decode")(fit(mixed, (1, 2048)), self.shared["lm_head"])
        return fit(rt.to_host(out), (1, self.bv.VOCAB)).reshape(-1).float()

    # ------------------------------------------------------------------ model passes
    def prefill(self, ids: list[int], row_cb=None, all_rows: bool = False):
        """Prefill `ids` (positions 0..len-1) in chunks of 2048 with buckets {256,1024,2048}. Returns the f32 logits of the LAST row (position len-1).
        row_cb(position, logits) is called for the last row of every chunk, or for every real row with all_rows (U15+U16 once per row)."""
        rt, torch, req = self.rt, self.torch, self.req
        if req is None:
            raise RuntimeError("start_request() first")
        if req.pos != 0:
            raise RuntimeError("prefill continues from position 0 only (one prefill per request)")
        last = None
        plan = S.plan_chunks(len(ids))
        for ci, ch in enumerate(plan):
            with rt.phase("prefill_chunk", chunk=ci, p0=ch.p0, n=ch.n, P=ch.P):
                ids_pad = torch.tensor(list(ids[ch.p0:ch.p0 + ch.n]) + [S.EOS] * (ch.P - ch.n), dtype=torch.long)
                emb = self.embed.rows(ids_pad)  # U1
                h = emb.repeat(1, 4).contiguous()  # HF M:1662 hidden_states.repeat(1, 1, hc_count)
                call = Call(f"P{ch.P}", ch.P, ch.p0, ch.n, True, ids_pad)
                for l in self.layers:
                    h = self.layer_forward(l, h, call)
                hh = fit(rt.to_host(h), (ch.P, 8192))  # U20: last row picked on the host
                rows = range(ch.n) if all_rows else [ch.n - 1]
                for r in rows:
                    lg = self.logits_row(hh[r:r + 1].contiguous())
                    if row_cb is not None:
                        row_cb(ch.p0 + r, lg)
                    last = lg
                self._check_collectives(rt.cur, True)
        req.pos = len(ids)
        req.ids = list(ids)
        return last

    def decode(self, token: int, pos: int):
        """One token at absolute position `pos` -> f32 logits [V] of position `pos`."""
        rt, torch, req = self.rt, self.torch, self.req
        if pos != req.pos:
            raise RuntimeError(f"decode position {pos} != request position {req.pos}")
        with rt.phase("decode", pos=pos):
            ids = torch.tensor([int(token)], dtype=torch.long)
            h = self.embed.rows(ids).repeat(1, 4).contiguous()
            call = Call("decode", 1, pos, 1, False, ids)
            for l in self.layers:
                h = self.layer_forward(l, h, call)
            lg = self.logits_row(h)
            self._check_collectives(rt.cur, False)
        req.pos += 1
        req.ids.append(int(token))
        return lg

    def _check_collectives(self, ph, prefill: bool) -> None:
        """Static explicit collectives counted from the calls of this phase vs the arithmetic of the design table (design v2.3 5.1 / 5.2): decode GDN layer 3 (U5 1 + U7 1 + U13a 1),
        attention layer 2 (U12 1 + U13a 1); prefill chunk GDN 6 (U4 1 + U6 1 + U7 1 + U13b 3), attention 6 (U8 1 + U9 1 + U12 1 + U13b 3), PLE +1 (U14). U15, U16 are 0.
        The design totals (111 decode, ~242-243 prefill chunk) additionally contain the lm_head / sampler / U20 collectives (design 5.1, 5.2), which this engine does not issue."""
        if prefill:
            exp = sum(6 + (1 if l == S.PLE_LAYER else 0) for l in self.layers)
        else:
            exp = sum(2 if S.is_attention(l) else 3 for l in self.layers)
        if self.rt.lev["T105_RELAYOUT"]:  # R1: 3 all_gather per GDN layer (kernels/relayout.py)
            exp += 3 * sum(not S.is_attention(l) for l in self.layers)
        ph.info["expected_static_collectives"] = exp
        ph.info["static_collectives_match"] = (ph.explicit_collectives == exp)

    def close(self) -> None:
        if self.embed is not None:
            self.embed.close()
        if self.ngram is not None:
            self.ngram.close()
