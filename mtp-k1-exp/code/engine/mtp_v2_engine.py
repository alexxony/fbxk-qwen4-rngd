"""TASK-172 slice 1 (DEC-143 plan A): V2 verify of the MTP K=1 speculative decode on the UNMERGED kernel path, around ONE loaded sealed Engine
(engine.py is imported, never edited; sha checked at construction). V2 = one sequence, two consecutive positions [t0 @ p0, d1 @ p0+1] as one T=2 call
(n=2), or [t0 @ p0, padding] (n=1). Design: handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md (v3) sections 1-4; gate spec handoff/serving/task172/PREREG_slice1.md section 1.
E = engine/engine.py, ST = engine/state.py, H = engine/mtp_v2_host.py, IX = kernels/indexer.py, BA = engine/batch_engine_a.py, BU = kernels/batch_units.py,
VU = kernels/v2_units.py, P4 = engine/p4_layer.py.

decode_pair = Engine.layer_forward with merge levers off (E:1112-1144) at T=2, every kernel its own Kern call:
  PLE layer 1   U14 'decode' (T=1, sealed) once per REAL row with the request's n-gram history / conv state (E:1220-1230, per-row form BA:1271-1287), host bf16 add.
                The state after t0 (functional kernel output E:1225-1226, n-gram history copy) is kept; commit(False) puts it back (v3 section 1 "PLE").
  GDN layer     U2 V2 -> U4 V2 -> R1 V2 (E:1121-1122, 1252-1255) -> host row split -> U5 'decode' (sealed B=1 program, operand order E:1265) once per real row with the
                (gather, scatter) slots of H.GdnRoles.call0 / call1 (row 0: current slot in place; row 1: current slot, already holding row 0's update, -> partner
                slot) -> host concat of the two cores [2,32,128] -> U7 (E:1267) -> U3 -> U2 -> U13a -> U3 V2 (E:1127-1144).
                R1s (v3 section 4: R1 body at T=2 + row split, 6 replicated outputs) is realised HERE as R1 'V2' + a host row split, and the "core 2 concat" of
                M_GDN_B2c as a host concat: on the simulator these are slices / a cat of host tensors (same bytes). On the NPU they are one D2H + H2D per GDN
                layer on this unmerged path; the merged path below keeps both on the device.
                n=1: the second U5 is skipped and row 0's core is used for row 1 (v3 section 1).
  attention     U2 V2 -> U8 V2 (pos3 [3,2] E:1275; kv_scatter [1,2] from H.host_indices_v2, sealed operand form E:1276-1277) -> U9 V2 (operand order E:1287-1290,
                index vectors of H.host_indices_v2) -> dense (p0 + 1 <= 2051, E:1297-1300): H.dense_gather_index_v2 | sparse: U10 V2 (operands E:1310-1311) +
                R2 V2 (device mask, E:1195-1197) | injected golden selection (E:1292-1299) -> U11a V2~cs (E:1317) -> U12 V2~cs (E:1355) -> U3 -> U2 -> U13a -> U3 V2.
                KV needs no rollback (v3 section 1: slot p0+2 is rewritten by the next round's U8 before any U11a reads it).
  variant       's' = plain U7 'V2', 'r' = the U7~cs kernel 'V2r' (H.v2_shape('U7~cs'), VU). Both take the host-concatenated core; nothing else differs.
  n=1           row 1 is padding: its input is a copy of row 0 (h2[1] / ids2[1] / row 1 of an injection are ignored), so every token-wise unit sees a finite row;
                index vectors come from H (query_counts copy, kv_scatter DUMMY 0, tail [4,5,6,6] at r0=3). No second U5 / U14.

Merged path (constructor merged=True or set_mode(merged=True); v3 section 3 `_merged_v2` = the T=2 form of Engine._merged_decode E:1146-1211, precedent BA:1297-1344).
Groups = kernels/v2_groups.py (VG): one single_program each, built like E.GroupKern (BA BGroupKern BA:820-873) from the V2 Kerns of this module:
  taken when    merged and cap is None and no injection is set (the sealed rule E:1117-1120: captures and the golden routing kernel need the separate kernels);
                otherwise the unmerged path above runs. counters['pair_paths'] says which path each call took.
  GDN layer     U2 V2 -> U4 V2 -> R1 V2 -> R1s -> U5 'decode' x n (roles as above) -> conform of each core -> [M_GDN_B2c_<variant>: cat(core0, core1) U7 U3 U2 U13a U3].
                R1s = row r of the three replicated R1 outputs as the device VIEW t[r:r+1]: aten::slice.Tensor is a native view of furiosa-torch 2026.6.0b0
                (server site-packages furiosa/torch/_db/aten_config.py:13-14, 42; views are not registered as eager programs, _register.py:163-165), so no program,
                launch or host copy is added, and the view has the broadcast layout of a [1, W] tensor (_tensor/_dram_shape_utils.py:66-77) the sealed U5 asks for;
                row 1 sits at a non-zero storage offset. [unverified] a view at a non-zero offset as an operand of the sealed U5 program has not run on the NPU.
                r1s='host' keeps the unmerged form instead (D2H of the three outputs, host split, H2D per operand; counters['r1s_host_roundtrips'] per layer).
                Conform: each core [1, 32, 128] goes through _arg(0) of the sealed U7 'decode' Kern before the group call (variant s: plain kernel, the
                copy_from_tensor of E:1168-1170, two per n=2 layer; variant r: the 'decode~cs' Kern, replicated input, no copy expected). n=1: the row-0 core twice.
  attention     [M_ATT_A V2: U2 U8 U9] -> dense: host index / mask placed for U11a | sparse: U10 V2 + R2 V2 -> U11a V2~cs -> conform of gate (U12 V2~cs _arg(1),
                E:1206-1208) -> [M_ATT_B V2~cs: U12 U3 U2 U13a U3]. Host operands (U8 5, 8; U9 4..8; U10 2..4; U11a 1, 4) are placed once per round and shared by
                its attention layers (E._hdev E:1232-1247, BA:1005-1010), keyed by (p0, n), the fault set and the two index functions of H.
  PLE layer     as the unmerged path (_ple_pair: U14 x n, host add), then the GDN form.
  input         a host h2 gets the n=1 row copy and is placed as the sealed U2 call places it (E:1153-1156); a device h2 (a previous `_merged_v2` output) is used
                as is. `_merged_v2` returns the device output of the last group; decode_pair moves it to the host.
  conforms      counters['conforms'][layer type] = copy_from_tensor conforms Kern._arg issued inside decode_pair on either path (E:556-560 counts them in the open
                phase; decode_pair opens a private state.Phase when the driver has none). counters['conform_args'] = the explicit pre-group _arg calls of the
                merged path. The simulator has no layouts: conforms stay 0 there, conform_args does not.
  fallback      a group that does not compile under the RSS cap is not retried with a larger cap (DEC-090:39): run merged=False.

Sealed T=1 paths (reference T1 and state build), Calls as P4 run_sequence (P4:154-190):
  prefill       Engine.layer_forward with Call('P<bucket>', P, p0, n, True, ids_pad) per chunk of state.plan_chunks (P4:171, 181-182; padding rows P4:128-141, 165).
  decode_t1     Engine.layer_forward with Call('decode', 1, p, 1, False, ids) (P4:184). A cap dict is always passed, which keeps the sealed call on the unmerged path
                (E:1117-1120 takes _merged_decode only when cap is None and inject is unset), the same kernel list as decode_pair.
  T1 vs roles   the sealed decode reads and writes the PERSISTENT GDN slot (E:1251, 1263-1265). decode_t1 therefore raises for a GDN layer whose current role slot is
                the partner slot (an odd number of accepted n=2 rounds since start_request). A T1 reference run is its own request on the same engine:
                start_request -> prefill -> decode_t1 ...; no state is copied between slots, the sealed path is not patched.

Roles: H.GdnRoles over the GDN layers that run rounds in the request (start_request(layers=...); default every loaded layer). The driver runs decode_pair for every
such layer of a round, then commit(accepted) once (commit(True) raises in GdnRoles when a layer of the table got no d1 call; commit(False) after every n=1 round).
Index tensors of U5 are built per slot number and picked by the role table (v3 section 1).

Faults (R-M4, PREREG section 1 "fault injection"): each acts only when its name is in `faults` and counts every action in counters['fault_<name>'].
  skip_role_swap          commit(True) leaves the role table unchanged.
  layer_misalign          a GDN layer uses the slots of the next GDN layer (model order, cyclic): gather / scatter slot numbers shifted by the ordinal difference.
  no_host_restore         commit(False) does not put back the PLE state / n-gram history of "after t0".
  mask_row1_drop_p0p1     host-built mask (dense or injected selection) of row 1 hides KV slot p0+1 (n=2).
  u5_second_reads_stale   the pre-round state of the current slot is copied to GDN slot 94 (last prefill temporary slot, ST:12, 29-30; idle in decode) before the
                          first U5 and the second U5 gathers that copy, so it does not see t0's update. Simulator only (the copy is a host tensor write).
Index faults are applied by the driver by replacing H.host_indices_v2 / H.dense_gather_index_v2 (looked up through the module at every call).

Counters (real counts): kern_calls {'unit:shape': calls issued by decode_pair / logits_pair}, u5_calls, u14_calls, pair_calls {n1, n2}, t1_calls, prefill_chunks,
commits {accepted, rejected}, role_swaps (GDN layers whose current slot changed), host_restores, window_nonzero_overwrites {r0: U9 scatters of a real key into a window
row that was non-zero just before the call; window = [tail_k | zero rows] IX:226-228}, nonfinite_rows (rows of decode_pair / logits_pair outputs with a non-finite
value), nonfinite_pad_rows (padding rows among them), fault_<name>. kern_calls_all() adds the Kern.calls of every kernel of the Runtime (sealed paths included).
GDN modes (`gdn`, constructor + set_mode; default 'u5x2'): 'u5x2' = the sealed U5 'decode' once per real row + the core join (above); 'u5v' = ONE kernels/u5v.py
`K('U5v', 'V2')` call per GDN layer (PREREG_U5V): operands (mixed2 [2, 8192], conv_weight, g2, beta2, ssm, conv, gather i32[1], scatter i32[2]) -> core [2, 32, 128]
replicated, fed straight into M_GDN_B2c_<variant> argument 0 (merged) or U7 'V2' / 'V2r' (unmerged). The R1 'V2' outputs go in whole (no row views, no `_join_cores`).
gather = the layer's current role slot (GdnRoles.call0), scatter = [current, partner] for n=2 (call0 / call1 scatter slots), [current, 0] for n=1 (slot 0 = the
placeholder slot, state.py:10; the second step of an n=1 call is the padding row and writes there). Roles / commit / rollback are unchanged (GdnRoles). Fault
u5_second_reads_stale does not exist in this mode (the second step reads the first step's state inside the kernel): NotImplementedError.
Merged-path counters: pair_paths {merged, unmerged}, conforms / conform_args {layer type}, u5v_calls (U5v kernel calls; u5_calls stays 0 in that mode),
r1s_view_rows (rows handed to U5 as device views; 0 in u5v mode), r1s_host_roundtrips,
window_probes (D2H reads of tail_k for window_nonzero_overwrites; `window_probe = False` skips the read, one host sync per attention layer, for timing runs: the
overwrite counter then stays where it was and window_probes shows that nothing was read). A group call is one kern_calls entry '<group>:<shape>'; its members are not
counted separately.

inject (set by the driver around a call, None = device routing / selection): Engine.inject (E docstring "P4 layer gate hooks") with the rows of the call's real positions:
"router" (expert ids i16 [rows, 8], weights bf16 [rows, 8]), "sel" golden indexer_idx rows i32 [rows, Ksel]. prefill slices / pads them per chunk (P4:146-150).

A simulator PASS is not evidence for the NPU path (KN-002, KN-006): nothing here has run on the NPU.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import batch_engine_a as BA  # noqa: E402  (BKern: Kern of a re-bound unit spec, BA:793-822; check_sealed_engine BA:730-735; no torch / furiosa at module level)
import mtp_v2_host as H  # noqa: E402

E = H.eng  # the sealed engine module
S = E.S
T2 = 2
VARIANTS = {"s": "U7", "r": "U7" + E.CS_TAG}  # H.v2_shape unit name of the U7 binding
FAULTS = ("skip_role_swap", "layer_misalign", "no_host_restore", "mask_row1_drop_p0p1", "u5_second_reads_stale")
STALE_SLOT = S.MC - 1  # 94: scratch slot of fault u5_second_reads_stale
V2_UNITS = ("U2", "U3", "U4", "U7", "U8", "U9", "U10", "U11a", "U12", "U13a", "U13a_inj", "U15", "U16", "R1", "R2")  # kernels/v2_units.py UNITS
R1S = ("view", "host")  # merged path: rows of the R1 'V2' outputs as device views | D2H + host split (the unmerged form)
JOINS = ("dev", "host")  # core join before M_GDN_B2c: eager aten::cat on the device | D2H of both cores + host cat + H2D of one [2, 32, 128] operand
GDN_MODES = ("u5x2", "u5v")  # GDN pair path: the sealed U5 'decode' twice + core join | the one two-step kernel kernels/u5v.py (module docstring "GDN modes")
U5V = ("U5v", "V2")  # (unit, shape) of the two-step kernel
GDN_GROUP = "M_GDN_B2c"  # kernels/v2_groups.py group name + '_' + variant
GROUP_BASES = (GDN_GROUP, "M_ATT_A", "M_ATT_B")  # merged groups; group_off names the ones that run as separate Kern calls instead (diagnosis, TASK-172 NPU merged bug)


class _CountedKern:
    """Member Kern of a group body run separately (group_off): counts the call under 'unit:shape' like V2Engine._call."""

    __slots__ = ("k", "c")

    def __init__(self, k, counts: dict):
        self.k, self.c = k, counts

    def __call__(self, *a):
        key = f"{self.k.unit}:{self.k.shape}"
        self.c[key] = self.c.get(key, 0) + 1
        return self.k(*a)


LAYER_KINDS = ("linear_attention", "linear_attention_ple", "indexed_attention")  # tol p4_layer row names (engine/run_model.py:136-139)


def layer_kind(l: int) -> str:
    return LAYER_KINDS[2] if S.is_attention(l) else LAYER_KINDS[1] if l == S.PLE_LAYER else LAYER_KINDS[0]


class V2Engine:
    def __init__(self, rt, layers, sdk_layout: str, snapshot: str, variant: str = "r", faults: frozenset = frozenset(), merged: bool = False, r1s: str = "view",
                 group_off=(), join: str = "dev", gdn: str = "u5x2"):
        if not isinstance(rt, E.Runtime):
            raise RuntimeError(f"Runtime of another engine module copy: {type(rt).__module__} (need {E.__file__})")
        BA.check_sealed_engine(E)
        if variant not in VARIANTS:
            raise ValueError(f"variant {variant!r}: 's' (plain U7) or 'r' (U7~cs)")
        if r1s not in R1S:
            raise ValueError(f"r1s {r1s!r}: one of {R1S}")
        layers = sorted({int(l) for l in layers})
        if not layers or layers[0] < 0 or layers[-1] >= S.NUM_LAYERS:
            raise ValueError(f"layers {layers}: slice 1 runs main layers 0..{S.NUM_LAYERS - 1} only (no MTP layer)")
        self.rt, self.torch, self.variant = rt, rt.torch, variant
        self.merged, self.r1s = bool(merged), r1s
        self.group_off = self._check_group_off(group_off)  # merged groups run as separate Kern calls (their bodies, member by member); () = every group merged
        if join not in JOINS:
            raise ValueError(f"join {join!r}: one of {JOINS}")
        self.join = join  # how the two U5 core rows become the ONE core operand of M_GDN_B2c (see _join_cores)
        if gdn not in GDN_MODES:
            raise ValueError(f"gdn {gdn!r}: one of {GDN_MODES}")
        self.gdn = gdn
        # layout check / conform of the chained device operands of a group call (see _check_group_args). Default OFF since 2026-12-23T04:1xZ: NPU diag d2
        # (out/v2_merged_npu_diag_d2.json) had all_nocheck OK in every run and group_arg_conformed 0, and the check costs device-shape reads per group call (E1 a2/b2).
        self.group_arg_check = False
        self.diag_group_args: list | None = None  # a list: one record per checked group operand (layout found / wanted)
        self.window_probe = True  # False: no D2H of tail_k per attention layer (window_nonzero_overwrites is then not counted, see window_probes)
        self.set_faults(faults)
        # shape names; H.v2_shape raises unless the lever set is on14 (a missed CS mapping would silently pick the non-cs kernel, BU:23-24)
        self.shapes = {u: H.v2_shape(VARIANTS[variant] if u == "U7" else u, rt.lev, rt.cs_sel) for u in V2_UNITS}
        self.eng = E.Engine(rt, layers, sdk_layout, snapshot)
        self.gdn_layers = tuple(l for l in layers if not S.is_attention(l))
        self.roles = H.GdnRoles(layers=self.gdn_layers)
        self.inject: dict | None = None
        self.counters: dict = {}
        self.reset_counters()
        self.VU = self.VG = None
        self._kerns: dict = {}
        self._groups: dict = {}  # group name -> its single_program Kern
        self._memo_key, self._memo = None, {}  # merged path: host operands of the round
        self._slot_dev: dict = {}  # (U5 argument index, slot) -> placed i32[1] index
        self._u5v_dev: dict = {}  # (gather slot, (scatter slot 0, scatter slot 1)) -> placed (i32[1], i32[2]) index operands of U5v
        self._u5v_mod = None  # kernels/u5v.py, loaded on first use (it imports furiosa.tcl; the module must load before Runtime is built without it)
        self._keep = None  # (PLE conv state, n-gram history) after t0 of the open n=2 round
        self._round: dict[int, int] = {}  # layer -> n of the decode_pair calls since the last commit

    def set_faults(self, faults) -> None:
        """Replace the active fault set (read at every call; one engine instance serves every fault case)."""
        faults = frozenset(faults)
        unknown = sorted(faults - set(FAULTS))
        if unknown:
            raise ValueError(f"unknown faults {unknown}; known {FAULTS}")
        self.faults = faults

    @staticmethod
    def _check_group_off(group_off) -> frozenset:
        off = frozenset(group_off)
        if not off <= set(GROUP_BASES):
            raise ValueError(f"group_off {sorted(off)}: known groups {GROUP_BASES}")
        return off

    def set_mode(self, merged: bool | None = None, variant: str | None = None, r1s: str | None = None, group_off=None, join: str | None = None,
                 gdn: str | None = None) -> None:
        """Switch the path (merged groups / separate kernels), the M_GDN_B2c variant and the R1s form of this ONE engine instance (None = keep; as set_faults, one
        loaded engine serves every arm of a comparison). Between rounds only: the calls of a round and its commit belong to one program set."""
        if self._round:
            raise RuntimeError(f"set_mode inside a round (layer -> n {self._round}); commit first")
        if variant is not None and variant != self.variant:
            if variant not in VARIANTS:
                raise ValueError(f"variant {variant!r}: 's' (plain U7) or 'r' (U7~cs)")
            self.variant = variant
            self.shapes["U7"] = H.v2_shape(VARIANTS[variant], self.rt.lev, self.rt.cs_sel)
            if self.VU is not None:
                self._kerns["U7"] = self._v2_kern("U7", self.shapes["U7"])
        if r1s is not None:
            if r1s not in R1S:
                raise ValueError(f"r1s {r1s!r}: one of {R1S}")
            self.r1s = r1s
        if group_off is not None:
            self.group_off = self._check_group_off(group_off)
        if join is not None:
            if join not in JOINS:
                raise ValueError(f"join {join!r}: one of {JOINS}")
            self.join = join
        if gdn is not None:
            if gdn not in GDN_MODES:
                raise ValueError(f"gdn {gdn!r}: one of {GDN_MODES}")
            self.gdn = gdn
        if merged is not None:
            self.merged = bool(merged)
        if self.merged and self.VU is not None:
            self._load_groups()

    def reset_counters(self) -> None:
        self.counters.clear()
        self.counters.update({"kern_calls": {}, "u5_calls": 0, "u5v_calls": 0, "u14_calls": 0, "pair_calls": {"n1": 0, "n2": 0}, "t1_calls": 0, "prefill_chunks": 0,
                              "commits": {"accepted": 0, "rejected": 0}, "role_swaps": 0, "host_restores": 0,
                              "window_nonzero_overwrites": dict.fromkeys(range(4), 0), "nonfinite_rows": 0, "nonfinite_pad_rows": 0,
                              **{f"fault_{f}": 0 for f in FAULTS},
                              "pair_paths": {"merged": 0, "unmerged": 0}, "conforms": dict.fromkeys(LAYER_KINDS, 0), "conform_args": dict.fromkeys(LAYER_KINDS, 0),
                              "r1s_view_rows": 0, "r1s_host_roundtrips": 0, "window_probes": 0, "group_arg_checks": 0, "group_arg_conformed": 0, "group_off_calls": {},
                              "core_join_calls": 0, "core_join_eager_calls": 0, "core_join_host_roundtrips": 0})

    def kern_calls_all(self) -> dict:
        """Kern.calls of every kernel of the Runtime (V2 and sealed paths), 'unit:shape' -> calls."""
        return {f"{u}:{s}": k.calls for (u, s), k in sorted(self.rt.kerns.items())}

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        rt = self.rt
        self.eng.load()
        kdir = os.path.join(rt.code_root, "kernels")
        self.VU = sys.modules["spec"].load_kernel_module("v2_units", kdir)  # kernels/spec.py registered by Runtime (E:206); the form of BA:915-916
        dup = [n for n, m in rt.mods.items() if sys.modules.get(f"t103_kernel_{n}") is not m]
        if dup:
            raise ImportError(f"a second copy of the sealed kernel modules {dup} was loaded (v2_units from another directory)")
        for u, sh in self.shapes.items():  # registered like BA:945-950; built on first call (Kern.ensure)
            self._kerns[u] = self._v2_kern(u, sh)
        if self.merged:
            self._load_groups()

    def _v2_kern(self, unit: str, shape: str):
        k = self.rt.kerns.get((unit, shape))
        if k is None:
            k = self.rt.kerns[(unit, shape)] = BA._kern_classes(E)[0](self.rt, unit, shape, self.VU.UNITS[unit])
        return k

    def _load_groups(self) -> None:
        if self.VG is None:  # kernels/v2_groups.py next to v2_units.py; it loads batch_groups / batch_units (no furiosa import) and reuses the registered v2_units
            self.VG = sys.modules["spec"].load_kernel_module("v2_groups", os.path.join(self.rt.code_root, "kernels"))

    def _group(self, base: str):
        """The single_program Kern of a merged group, registered like BA.NpuBackend.group (BA:952-966) and built on first call. Members = the V2 Kerns of this
        module in the shapes the group was defined with (a missed CS mapping would silently put another kernel in the program, BU:23-24), plus the layout-only
        sealed Kerns of the group (VG GROUPS[name]['layout']: argument layouts for the conform, never called)."""
        name = f"{base}_{self.variant}" if base == GDN_GROUP else base
        k = self._groups.get(name)
        if k is None:
            rt, g = self.rt, self.VG.GROUPS[name]
            shape = H.v2_shape(name, rt.lev, rt.cs_sel)
            if shape != self.VG.GROUP_SHAPE[name]:
                raise RuntimeError(f"{name}: shape {shape!r} of the lever set differs from the group definition {self.VG.GROUP_SHAPE[name]!r}")
            members = {u: self._kerns[u] for u in dict.fromkeys(g["calls"])}
            got = {u: (m.unit, m.shape) for u, m in members.items()}
            if got != g["members"]:
                raise RuntimeError(f"{name}: member kernels {got} differ from the group definition {g['members']}")
            for u, (unit, sh) in g["layout"].items():
                m = rt.kerns.get((unit, sh))
                if m is None:
                    m = rt.kerns[(unit, sh)] = E.Kern(rt, unit, sh)  # sealed spec; a '~cs' name = its conform_skip variant (E:411-416)
                members[u] = m
            k = rt.kerns.get((name, shape))
            if k is None:
                k = rt.kerns[(name, shape)] = BA._kern_classes(E)[1](rt, name, shape, members, g["calls"], g["body"], g["src"])
            self._groups[name] = k
        return k

    # ------------------------------------------------------------------ request lifecycle
    def start_request(self, layers=None) -> None:
        """Sealed U22 (E:1086-1092: every resident state buffer zeroed, fresh n-gram history / PLE state) + role table back to the persistent slots + V2 host
        bookkeeping cleared. layers = the loaded layers that run rounds in this request (None = all): the role table holds their GDN layers."""
        self.eng.start_request()
        act = tuple(self.eng.layers) if layers is None else tuple(sorted({int(l) for l in layers}))
        if not set(act) <= set(self.eng.layers):
            raise ValueError(f"layers {act} not among the loaded {self.eng.layers}")
        gdn = tuple(l for l in act if not S.is_attention(l))
        if self.roles.layers != gdn:
            self.roles = H.GdnRoles(layers=gdn)
        self.roles.reset()
        self._keep, self._round = None, {}

    # ------------------------------------------------------------------ helpers
    def _ids(self, ids, n: int):
        torch = self.torch
        t = ids.reshape(-1).long() if isinstance(ids, torch.Tensor) else torch.tensor([int(i) for i in (ids if isinstance(ids, (list, tuple)) else [ids])], dtype=torch.long)
        if t.numel() < n:
            raise ValueError(f"{t.numel()} token ids for {n} rows")
        return t

    def _call(self, k, *args):
        kc = self.counters["kern_calls"]
        key = f"{k.unit}:{k.shape}"
        kc[key] = kc.get(key, 0) + 1
        return k(*args)

    def _sealed(self, l: int, h, call, cap):
        e = self.eng
        e.inject = self.inject
        try:
            return e.layer_forward(l, h, call, cap)
        finally:
            e.inject = None

    def _pair_rows(self, t, n: int):
        """Per-row injection operand -> [2, width]; n=1: row 1 = row 0 (the padding row's input is a copy of row 0)."""
        t = t.reshape(-1, t.shape[-1])
        if t.shape[0] < n:
            raise ValueError(f"injection has {t.shape[0]} rows, the call has {n} real rows")
        return (self.torch.cat([t[:1], t[:1]]) if n == 1 else t[:T2]).contiguous()

    def _slot_index(self, k5, arg: int, slot: int):
        v = self._slot_dev.get((arg, slot))
        if v is None:
            v = self._slot_dev[(arg, slot)] = k5.place_host(arg, self.torch.tensor([slot], dtype=self.torch.int32))  # operand form E:1263-1264
        return v

    def _u5v_kern(self):
        """The Kern of the two-step GDN kernel ('U5v', 'V2'), registered on first use like the V2 units (_v2_kern). The UnitSpec is UNITS['U5v'] of v2_units or, when that
        module does not carry it, of kernels/u5v.py (loaded under the registry key of the kernel modules, one copy)."""
        rt = self.rt
        k = rt.kerns.get(U5V)
        if k is None:
            spec = getattr(self.VU, "UNITS", {}).get(U5V[0]) if self.VU is not None else None
            if spec is None:
                spec = getattr(self._u5v(), "UNITS", {}).get(U5V[0])
            if spec is None:
                raise RuntimeError("gdn='u5v': no UnitSpec 'U5v' in kernels/v2_units.py or kernels/u5v.py")
            k = rt.kerns[U5V] = BA._kern_classes(E)[0](rt, *U5V, spec)
        return k

    def _u5v(self):
        """kernels/u5v.py (lazy: it imports furiosa.tcl, like the indexer in mtp_v2_host)."""
        if self._u5v_mod is None:
            self._u5v_mod = sys.modules["spec"].load_kernel_module("u5v", os.path.join(self.rt.code_root, "kernels"))
        return self._u5v_mod

    def _u5v_call(self, l: int, n: int, mixed, g, beta, w):
        """ONE U5v call of GDN layer l: operands = the whole R1 'V2' outputs mixed [2, 8192], g / beta [2, 32] (rows of the two positions; n=1: row 1 = the padding row
        = a copy of row 0), index operands from the role table: gather = current slot, scatter = [call0 scatter, call1 scatter] (n=2) | [call0 scatter, 0] (n=1).
        Returns the replicated core [2, 32, 128] (device; the simulator: host)."""
        if "u5_second_reads_stale" in self.faults:
            raise NotImplementedError("fault u5_second_reads_stale: the second step of U5v reads the first step's state inside the kernel (no slot to redirect)")
        c, e = self.counters, self.eng
        slots = self._gdn_slots(l, n)  # (gather, scatter) of call0 [, call1]; the GDN faults act here
        gs = slots[0][0]
        if n == 2 and slots[1][0] != gs:
            raise RuntimeError(f"layer {l}: the d1 call gathers slot {slots[1][0]}, the t0 call slot {gs} (U5v reads one slot)")
        sc = (slots[0][1], slots[1][1] if n == 2 else 0)
        k = self._u5v_kern()
        idx = self._u5v_dev.get((gs, sc))
        if idx is None:
            gi, si = self._u5v().u5v_indices(gs, sc)  # asserts sc[0] != sc[1]
            idx = self._u5v_dev[(gs, sc)] = (k.place_host(6, gi), k.place_host(7, si))
        core = self._call(k, mixed, w["conv"], g, beta, e.st["ssm"], e.st["conv"], *idx)
        c["u5v_calls"] += 1
        return E.fit(core, (T2, 32, 128))

    # ------------------------------------------------------------------ sealed T=1 paths
    def prefill(self, l: int, h_rows, ids, p_start: int, n: int, cap: dict | None = None):
        """Sealed prefill of rows [p_start, p_start + n) of layer l (state build). h_rows [n, 8192] bf16 real rows, ids [n] their token ids; p_start must be a chunk
        start of state.plan_chunks(p_start + n) (0 or a multiple of 2048). Padding rows: zeros, layer 0 the eos embedding x4 (P4:128-141). Returns the real rows
        [n, 8192] (host); cap gets the real rows of every per-row capture + 'hc_out'."""
        e, rt, torch = self.eng, self.rt, self.torch
        ids_t = self._ids(ids, n)
        if h_rows.shape[0] != n or ids_t.numel() != n:
            raise ValueError(f"prefill: {h_rows.shape[0]} rows / {ids_t.numel()} ids for n={n}")
        plan = [ch for ch in S.plan_chunks(p_start + n) if ch.p0 >= p_start]
        if not plan or plan[0].p0 != p_start:
            raise ValueError(f"prefill: p_start={p_start} is not a chunk start of plan_chunks({p_start + n})")
        inj_all, outs, caps = self.inject, [], {}
        try:
            for ch in plan:
                a, P = ch.p0 - p_start, ch.P
                hin = torch.zeros(P, 8192, dtype=torch.bfloat16)
                hin[:ch.n] = h_rows[a:a + ch.n]
                if l == 0 and P > ch.n:
                    hin[ch.n:] = e.embed.rows(torch.full((P - ch.n,), S.EOS, dtype=torch.long)).repeat(1, 4)
                ids_pad = torch.cat([ids_t[a:a + ch.n], torch.full((P - ch.n,), S.EOS, dtype=torch.long)])  # P4:165
                if inj_all:
                    self.inject = {}
                    if "router" in inj_all:  # P4:146-147
                        ri, rw = inj_all["router"]
                        self.inject["router"] = (e.bv._routing_rows(ri[a:a + ch.n], P, True).to(torch.int16).contiguous(),
                                                 e.bv._routing_rows(rw[a:a + ch.n], P, False).to(torch.bfloat16).contiguous())
                    if "sel" in inj_all:  # P4:150
                        self.inject["sel"] = inj_all["sel"][a:a + ch.n].to(torch.int32).contiguous()
                c: dict | None = {} if cap is not None else None
                out = E.fit(rt.to_host(self._sealed(l, hin.contiguous(), E.Call(f"P{P}", P, ch.p0, ch.n, True, ids_pad), c)), (P, 8192))  # P4:171
                self.counters["prefill_chunks"] += 1
                outs.append(out[:ch.n])
                for k, v in (c or {}).items():
                    if v.dim() >= 1 and v.shape[0] == P:
                        caps.setdefault(k, []).append(v[:ch.n])
        finally:
            self.inject = inj_all
        h_out = torch.cat(outs).contiguous()
        if cap is not None:
            cap.update({k: torch.cat(v).contiguous() for k, v in caps.items()})
            cap["hc_out"] = h_out
        return h_out

    def decode_t1(self, l: int, h_row, p: int, ids, cap: dict | None = None):
        """Sealed T=1 decode of position p of layer l (reference T1): h_row [1, 8192], ids = its token id. Returns [1, 8192] (host)."""
        if not S.is_attention(l) and l in self.roles.layers and self.roles.current(l) != S.gdn_slot(l):
            raise RuntimeError(f"decode_t1 layer {l}: the confirmed GDN state is in the partner slot {self.roles.current(l)}, the sealed decode uses slot "
                               f"{S.gdn_slot(l)} (engine.py:1251); run the T1 reference as its own request")
        c = cap if cap is not None else {}
        out = E.fit(self.rt.to_host(self._sealed(l, h_row, E.Call("decode", 1, p, 1, False, self._ids(ids, 1)[:1]), c)), (1, 8192))  # P4:184
        self.counters["t1_calls"] += 1
        if cap is not None:
            cap["hc_out"] = out
        return out

    # ------------------------------------------------------------------ V2
    def decode_pair(self, l: int, h2, p0: int, n: int, ids2, cap: dict | None = None):
        """Layer l on rows [t0 @ p0, d1 @ p0+1] (n=2) or [t0 @ p0, padding] (n=1): h2 [2, 8192] bf16, ids2 the token ids of the rows. Returns h_out [2, 8192] (host);
        row 1 of an n=1 call is the padding row. cap keys as Engine.layer_forward (+ 'indexer_groups' [2, K] when U10 ran). With `merged` set, a call without
        cap and without injection runs the merged groups (_merged_v2); any other call runs the separate kernels."""
        rt, torch, e, c = self.rt, self.torch, self.eng, self.counters
        if n not in (1, 2):
            raise ValueError(f"decode_pair: n={n}")
        w = e.w[l]
        ids = self._ids(ids2, n)
        merged = self.merged and cap is None and not self.inject  # E:1117-1120
        ph = rt.cur
        if ph is None:  # Kern._arg counts a layout conform only in an open phase (E:556-560)
            rt.cur = S.Phase("v2_pair", layer=l)
        cf0 = rt.cur.conforms
        try:
            out = E.fit(rt.to_host(self._merged_v2(l, h2, p0, n, ids, w)), (T2, 8192)) if merged else self._unmerged_v2(l, h2, p0, n, ids, w, cap)
        finally:
            c["conforms"][layer_kind(l)] += rt.cur.conforms - cf0
            rt.cur = ph
        c["pair_calls"][f"n{n}"] += 1
        c["pair_paths"]["merged" if merged else "unmerged"] += 1
        bad = ~torch.isfinite(out.float()).all(dim=1)
        c["nonfinite_rows"] += int(bad.sum())
        if n == 1:
            c["nonfinite_pad_rows"] += int(bad[1])
        self._round[l] = n
        if cap is not None:
            cap["hc_out"] = out
        return out

    def _unmerged_v2(self, l: int, h2, p0: int, n: int, ids, w, cap):
        """Engine.layer_forward with the merge levers off (E:1112-1144) at T=2: every kernel its own Kern call. Returns the host output [2, 8192]."""
        rt, torch, fit, K = self.rt, self.torch, E.fit, self._kerns
        h = fit(rt.to_host(h2), (T2, 8192)).clone()
        if n == 1:
            h[1] = h[0]
        if l == S.PLE_LAYER:  # E:1115-1116
            h = self._ple_pair(h, n, ids, w, cap)
        x, inj = self._call(K["U2"], h, *w["hc_attn"])  # E:1121
        x, inj = fit(x, (T2, 2048)), fit(inj, (T2, 4))
        blk = self._attn_pair(l, x, p0, n, w, cap) if S.is_attention(l) else self._gdn_pair(l, x, n, w)  # E:1123
        blk = fit(blk, (T2, 2048))
        if cap is not None:
            cap["block_out"] = rt.to_host(blk).clone()
        h = fit(self._call(K["U3"], h, inj, blk), (T2, 8192))  # E:1127
        x2, inj2 = self._call(K["U2"], h, *w["hc_mlp"])  # E:1128
        x2, inj2 = fit(x2, (T2, 2048)), fit(inj2, (T2, 4))
        if cap is not None:
            cap["mlp_in"] = rt.to_host(x2).clone()
        inj_r = self.inject.get("router") if self.inject else None
        if inj_r is not None:  # E:1132-1134: (x2, weights, ids, MOE_KEYS[1:])
            moe_out = self._call(K["U13a_inj"], x2, self._pair_rows(inj_r[1], n).to(torch.bfloat16), self._pair_rows(inj_r[0], n).to(torch.int16), *w["moe"][1:])
        else:
            moe_out = self._call(K["U13a"], x2, *w["moe"])  # E:1136
        if isinstance(moe_out, (tuple, list)):  # E:1137-1140
            if cap is not None:
                cap["router_w"], cap["router_ids"] = rt.to_host(moe_out[1]).clone(), rt.to_host(moe_out[2]).clone()
            moe_out = moe_out[0]
        mlp = fit(moe_out, (T2, 2048))
        if cap is not None:
            cap["mlp_out"] = rt.to_host(mlp).clone()
        return fit(rt.to_host(self._call(K["U3"], h, inj2, mlp)), (T2, 8192))  # E:1144

    def _ple_pair(self, h, n: int, ids, w, cap):
        """Engine._ple (E:1220-1230) once per real row at T=1; the state after t0 is kept for commit(False)."""
        rt, torch, e = self.rt, self.torch, self.eng
        pl, req, k14 = e.plm, e.req, rt.kern("U14", "decode")
        sidx = (1 + torch.arange(pl.CONV_STATE)).to(torch.int32)  # E:1224 with n = 1
        outs = []
        for r in range(n):
            emb = e.ngram.rows(ids[r:r + 1], req.ngram, n_valid=1)  # E:1222 (advances the history)
            state = req.ple_state if req.ple_state is not None else torch.zeros(pl.CONV_STATE, pl.HS_WIDTH, dtype=torch.bfloat16)  # E:1223
            out, new_state = self._call(k14, h[r:r + 1].contiguous(), emb, state, sidx, *w["ple"])  # E:1225
            req.ple_state = new_state  # E:1226
            self.counters["u14_calls"] += 1
            po = E.fit(rt.to_host(out), (1, 8192))
            outs.append(po)
            h[r:r + 1] = h[r:r + 1] + po  # E:1230 host bf16 add
            if r == 0 and n == 2:
                self._keep = (new_state, req.ngram.copy())
        if n == 1:
            outs.append(outs[0])
            h[1] = h[0]
        if cap is not None:
            cap["ple_out"] = torch.cat(outs).clone()
        return h

    def _misalign(self, l: int) -> int:
        """Slot offset of fault layer_misalign: ordinal of the next GDN layer (model order, cyclic) minus the ordinal of l (slot = base + ordinal, ST:41-49, H.GdnRoles)."""
        nxt = next(k for k in [*range(l + 1, S.NUM_LAYERS), *range(l)] if not S.is_attention(k))
        return S.gdn_ordinal(nxt) - S.gdn_ordinal(l)

    def _gdn_slots(self, l: int, n: int) -> list:
        """(gather, scatter) slot pair of each U5 call of GDN layer l this round (H.GdnRoles call0 / call1), after the GDN faults."""
        rt, c = self.rt, self.counters
        slots = [self.roles.call0(l)] + ([self.roles.call1(l)] if n == 2 else [])
        if "layer_misalign" in self.faults:
            d = self._misalign(l)
            slots = [(gs + d, ss + d) for gs, ss in slots]
            c["fault_layer_misalign"] += 1
        if n == 2 and "u5_second_reads_stale" in self.faults:
            if not rt.simulate:
                raise NotImplementedError("fault u5_second_reads_stale copies a GDN slot on the host: simulator only")
            ssm, conv = self.eng.st["ssm"], self.eng.st["conv"]
            cur = slots[0][0]
            ssm.t[STALE_SLOT], conv.t[STALE_SLOT] = ssm.t[cur], conv.t[cur]
            slots[1] = (STALE_SLOT, slots[1][1])
            c["fault_u5_second_reads_stale"] += 1
        return slots

    def _gdn_pair(self, l: int, x, n: int, w):
        rt, torch, e, fit, K, c = self.rt, self.torch, self.eng, E.fit, self._kerns, self.counters
        mixed, z, beta, g = self._call(K["U4"], x, *w["lin_in"])  # E:1252
        mixed, z, beta, g = fit(mixed, (T2, 8192)), fit(z, (T2, 32, 128)), fit(beta, (T2, 32)), fit(g, (T2, 32))
        mixed, g, beta = (fit(rt.to_host(t), s) for t, s in zip(self._call(K["R1"], mixed, g, beta), ((T2, 8192), (T2, 32), (T2, 32))))  # E:1254-1255 (T105_RELAYOUT on in on14)
        if self.gdn == "u5v":  # one two-step kernel: core [2, 32, 128] straight into U7 (no per-row cores, no join)
            return self._call(K["U7"], self._u5v_call(l, n, mixed, g, beta, w), z, *w["lin_out"])
        ssm, conv = e.st["ssm"], e.st["conv"]
        k5 = rt.kern("U5", "decode")
        cores = []
        for r, (gs, ss) in enumerate(self._gdn_slots(l, n)):  # host row split = R1s on the simulator
            core = self._call(k5, mixed[r:r + 1].contiguous(), w["conv"], g[r:r + 1].contiguous(), beta[r:r + 1].contiguous(), ssm, conv,
                              self._slot_index(k5, 6, gs), self._slot_index(k5, 7, ss))  # E:1265
            c["u5_calls"] += 1
            cores.append(fit(rt.to_host(core), (1, 32, 128)))
        if n == 1:
            cores.append(cores[0])
        return self._call(K["U7"], torch.cat(cores).contiguous(), z, *w["lin_out"])  # E:1267

    def _attn_pair(self, l: int, x, p0: int, n: int, w, cap):
        rt, torch, e, fit, K, ix, c = self.rt, self.torch, self.eng, E.fit, self._kerns, self.eng.ix, self.counters
        kc, vc = e.st["kv"][l]
        hi = H.host_indices_v2(p0, n)  # through the module: the driver's index faults replace it
        ar = torch.arange(T2)
        pos3 = (p0 + ar).clamp(max=S.RE - 1).to(torch.int32).reshape(1, T2).expand(3, T2).contiguous()  # E:1275 (rope_off 0: main layers)
        q, gate = self._call(K["U8"], x, *w["full_in"], e.rope, pos3, kc, vc, hi["kv_scatter"].reshape(1, T2).contiguous())  # E:1276-1277
        q, gate = fit(q, (T2, 4096)), fit(gate, (T2, 4096))
        _wn, wg = ix.window_geometry(T2)
        self._probe_window(l, p0, hi["slot_idx"])
        qi = self._call(K["U9"], x, *w["idx"], e._rv_rows(p0, T2), e._rv_at((p0 // ix.GROUP + torch.arange(wg)) * ix.GROUP),
                        hi["slot_idx"], hi["group_idx"], hi["tail_idx"], e.st["tail"][l], e.st["ck"][l])  # E:1287-1290
        A = S.A_PAD
        sel_inj = self.inject.get("sel") if self.inject else None
        host_mask = True
        if sel_inj is not None:  # E:1292-1299
            idx, mask = ix.assemble_gather_and_mask(self._pair_rows(sel_inj, n).to(torch.int32), A)
        elif p0 + 1 <= S.DENSE_MAX_VISIBLE:  # E:1297, 1300
            idx, mask = H.dense_gather_index_v2(p0, n)
        else:
            host_mask = False
            sel = self._call(K["U10"], fit(qi, (T2, 4, 128)), e.st["ck"][l].t, hi["complete"], hi["complete4"], hi["query_counts"])  # E:1310-1311
            if cap is not None:
                cap["indexer_groups"] = fit(rt.to_host(sel[2]), (T2, -1)).clone()
            idx, mask = sel[0], self._call(K["R2"], fit(sel[1], (T2, A)))  # E:1195-1197
        if host_mask and n == 2 and "mask_row1_drop_p0p1" in self.faults:
            mask, acted = self._drop_row1_mask(idx, mask, p0)
            c["fault_mask_row1_drop_p0p1"] += int(acted)
        ctx = self._call(K["U11a"], q, idx, kc.t, vc.t, mask)  # E:1317
        return self._call(K["U12"], fit(ctx, (T2, 4096)), gate, *w["full_out"])  # E:1355

    def _probe_window(self, l: int, p0: int, slot_idx) -> None:
        """counters['window_nonzero_overwrites'][r0]: real keys this call scatters into a window row that is non-zero now (one read of tail_k before U9)."""
        if not self.window_probe:
            return
        ix, c = self.eng.ix, self.counters
        tail_before = self.rt.to_host(self.eng.st["tail"][l].t)
        c["window_probes"] += 1
        r0 = p0 % ix.GROUP
        for s in slot_idx.tolist():  # window rows >= GROUP are the zero rows (IX:226-227)
            if s < ix.GROUP and bool((tail_before[s] != 0).any()):
                c["window_nonzero_overwrites"][r0] += 1

    @staticmethod
    def _drop_row1_mask(idx, mask, p0: int):
        """Fault mask_row1_drop_p0p1 on a host-built (idx, mask): row 1 loses the gather entries of KV slot p0+1. Returns (mask, acted)."""
        hide = idx[1] == p0 + 1
        if not bool((hide & mask[1, 0]).any()):
            return mask, False
        mask = mask.clone()
        mask[1, 0][hide] = False
        return mask, True

    # ------------------------------------------------------------------ V2, merged groups
    def _conform(self, k, i: int, x, kind: str):
        """The explicit layout conform of the sealed merged decode: the consumer Kern's _arg before the group call (E:1168-1170, 1206-1208). A copy_from_tensor it
        issues is counted by Kern._arg in the open phase (E:556-560 -> counters['conforms'] in decode_pair); this call itself is counted in conform_args."""
        k.ensure()
        self.counters["conform_args"][kind] += 1
        return k._arg(i, x)

    def _check_group_args(self, base: str, k, args: tuple) -> tuple:
        """Layout check of the device operands a group call takes that are not Residents (the chained activations: cores, z, h, inj, ctx, gate). A group program does
        not conform its operands (GroupKern._arg, engine.py:831-837); the separate Kern calls do (Kern._arg, engine.py:540-562). The sealed T=1 merged decode relies on
        the producer layout being the consumer one; at T=2 every such operand goes through the consuming MEMBER's _arg (the layout of VG GROUPS[name]['src']), which is a
        no-op when the layout is right and the same copy_from_tensor the separate path issues otherwise (counted in the open phase, counters['conforms']).
        group_arg_conformed counts the operands whose layout was NOT the wanted one (real count: layout read before the _arg call)."""
        rt, torch, c = self.rt, self.torch, self.counters
        if rt.simulate or not self.group_arg_check:
            return args
        out = list(args)
        for i, x in enumerate(args):
            if not (isinstance(x, torch.Tensor) and x.device.type != "cpu"):
                continue  # a Resident (checked once by the group Kern), a host tensor (the group refuses it) or a non-tensor
            u, j = k.arg_src[i]
            m = k.members[u]
            m.ensure()
            c["group_arg_checks"] += 1
            cur = rt.ft.get_dram_shape(x, ensure=False, default_broadcast=True)
            tgt = m._target(x, m.layouts[j])  # None = the member wants a broadcast operand (Kern._arg, engine.py:552-555)
            same = m._same(cur, tgt)
            if not same:
                c["group_arg_conformed"] += 1
            if self.diag_group_args is not None:
                self.diag_group_args.append({"group": k.unit, "arg": i, "name": self.VG.GROUPS[k.unit]["args"][i], "member": f"{u}:{m.shape}", "member_arg": j,
                                             "same": bool(same), "found": str(cur), "wanted": str(tgt if tgt is not None else "broadcast")})
            out[i] = m._arg(j, x)
        return tuple(out)

    def _run_group(self, base: str, args: tuple):
        """One group call: the merged single_program (operands layout-checked) or, with `base` in group_off, the same body over the member Kerns."""
        name = f"{base}_{self.variant}" if base == GDN_GROUP else base
        if base not in self.group_off:
            k = self._group(base)
            return self._call(k, *self._check_group_args(base, k, args))
        g = self.VG.GROUPS[name]
        c = self.counters
        c["group_off_calls"][name] = c["group_off_calls"].get(name, 0) + 1
        m = {u: _CountedKern(self._kerns[u], c["kern_calls"]) for u in dict.fromkeys(g["calls"])}
        return g["body"](m, *args)

    def _join_cores(self, c0, c1, kind: str):
        """The ONE core operand [2, 32, 128] of M_GDN_B2c (the rows of the two sealed U5 'decode' calls; n=1: the row-0 core twice), in the DRAM layout of argument 0 of the
        group's U7 member (V2 plain / V2r conform_skip). The first form joined the rows with torch.cat inside the group program and was wrong in the engine (diag d1).
          dev   torch.cat on the device: the SDK registers aten::cat for furiosa tensors as a custom op (furiosa/torch/_register.py:109-110, _custom_ops/cat_stack.py
                _CatRunner): ONE allocation (aten_empty_memory_format, broadcast layout, _custom_ops/empty.py:28-46) + one device copy per row into a slice view
                (copy_ -> aten_copy_from -> memory.copy, copy_from.py:36-48). No kernel, no compile, no new program; U5 has no out operand (sdk_units.py gdn_decode_hv_shard
                returns the replicated core, :464-505). The broadcast [2, 32, 128] is then the U5 output layout: variant r (U7~cs, replicated argument 0) needs no conform,
                variant s conforms it ONCE (copy_from_tensor) instead of the two core conforms of the unmerged form.
          host  D2H of both cores (2 syncs), host cat, H2D into the argument-0 layout of U7 (place_host): a host round trip per GDN layer.
        counters: core_join_calls (every join), core_join_eager_calls (dev), core_join_host_roundtrips (host)."""
        rt, torch, c = self.rt, self.torch, self.counters
        k7 = self._kerns["U7"]
        c["core_join_calls"] += 1
        if self.join == "host":
            c["core_join_host_roundtrips"] += 1
            core = torch.cat([rt.to_host(c0), rt.to_host(c1)]).contiguous()
            k7.ensure()
            return k7.place_host(0, core)
        c["core_join_eager_calls"] += 1
        return self._conform(k7, 0, torch.cat([c0, c1]), kind)

    def _round_ops(self, p0: int, n: int) -> dict:
        """Memo of the round's host operands (host values by name, placed copies by (unit, shape, argument)); dropped when anything they depend on changes."""
        key = (p0, n, self.faults, H.host_indices_v2, H.dense_gather_index_v2)  # through the module: the driver's index faults replace the functions
        if self._memo_key != key:
            self._memo_key, self._memo = key, {}
        return self._memo

    def _merged_v2(self, l: int, h2, p0: int, n: int, ids, w):
        """Engine._merged_decode (E:1146-1211) at T=2 (module docstring "Merged path"). h2 [2, 8192] host or device, ids the token ids of the real rows, w = eng.w[l].
        Returns the device output [2, 8192] of the layer's last group (the simulator: a host tensor)."""
        rt, torch, e, fit, K, c = self.rt, self.torch, self.eng, E.fit, self._kerns, self.counters
        kind = layer_kind(l)
        h = h2
        if l == S.PLE_LAYER or h.device.type == "cpu":
            h = fit(rt.to_host(h), (T2, 8192)).clone()
            if n == 1:
                h[1] = h[0]
            if l == S.PLE_LAYER:  # E:1115-1116
                h = self._ple_pair(h, n, ids, w, None)
            K["U2"].ensure()
            h = K["U2"]._arg(0, h)  # host rows placed as the sealed U2 call places them (E:1153-1156, BA:1299-1302); the simulator returns the host tensor
        if not S.is_attention(l):
            x, inj = self._call(K["U2"], h, *w["hc_attn"])  # E:1160
            mixed, z, beta, g = self._call(K["U4"], fit(x, (T2, 2048)), *w["lin_in"])  # E:1161
            mixed, g, beta = (fit(t, s) for t, s in zip(self._call(K["R1"], fit(mixed, (T2, 8192)), fit(g, (T2, 32)), fit(beta, (T2, 32))),
                                                        ((T2, 8192), (T2, 32), (T2, 32))))  # E:1162
            inj, z = fit(inj, (T2, 4)), fit(z, (T2, 32, 128))
            if self.gdn == "u5v":  # R1 'V2' outputs whole into U5v, its core [2, 32, 128] whole into the group (argument 0): no row views, no join
                core = self._u5v_call(l, n, mixed, g, beta, w)
                return self._run_group(GDN_GROUP, (core, z, *w["lin_out"], h, inj, *w["hc_mlp"], *w["moe"]))
            if self.r1s == "host":  # the unmerged form: D2H of the three outputs, host row split, H2D of every U5 operand
                mixed, g, beta = (rt.to_host(t) for t in (mixed, g, beta))
                rows = [tuple(t[r:r + 1].contiguous() for t in (mixed, g, beta)) for r in range(n)]
                c["r1s_host_roundtrips"] += 1
            else:  # R1s: device views of row r (no program, no copy)
                rows = [tuple(t[r:r + 1] for t in (mixed, g, beta)) for r in range(n)]
                c["r1s_view_rows"] += n
            ssm, conv, k5 = e.st["ssm"], e.st["conv"], rt.kern("U5", "decode")
            cores = []
            for (mr, gr, br), (gs, ss) in zip(rows, self._gdn_slots(l, n)):
                core = self._call(k5, mr, w["conv"], gr, br, ssm, conv, self._slot_index(k5, 6, gs), self._slot_index(k5, 7, ss))  # E:1165-1167
                c["u5_calls"] += 1
                cores.append(fit(core, (1, 32, 128)))
            if GDN_GROUP in self.group_off:  # the unmerged form: host rows, host cat (the U7 Kern places it)
                core = torch.cat([rt.to_host(cores[0]), rt.to_host(cores[-1])]).contiguous()
            else:
                core = self._join_cores(cores[0], cores[-1], kind)  # n=1: the row-0 core twice
            return self._run_group(GDN_GROUP, (core, z, *w["lin_out"], h, inj, *w["hc_mlp"], *w["moe"]))  # E:1171
        ix, A = e.ix, S.A_PAD
        kc, vc = e.st["kv"][l]
        k8, k9, k10, k11 = K["U8"], K["U9"], K["U10"], K["U11a"]
        memo = self._round_ops(p0, n)

        def host(name: str, make):
            if name not in memo:
                memo[name] = make()
            return memo[name]

        def dev(k, i: int, make):
            key = (k.unit, k.shape, i)
            if key not in memo:
                memo[key] = k.place_host(i, make())
            return memo[key]

        hi = lambda name: host("hi", lambda: H.host_indices_v2(p0, n))[name]  # noqa: E731
        ar = torch.arange(T2)
        pos3 = dev(k8, 5, lambda: (p0 + ar).clamp(max=S.RE - 1).to(torch.int32).reshape(1, T2).expand(3, T2).contiguous())  # E:1177
        slots = dev(k8, 8, lambda: hi("kv_scatter").reshape(1, T2).contiguous())  # E:1178
        _wn, wg = ix.window_geometry(T2)
        rope_q = dev(k9, 4, lambda: e._rv_rows(p0, T2))  # E:1187
        rope_g = dev(k9, 5, lambda: e._rv_at((p0 // ix.GROUP + torch.arange(wg)) * ix.GROUP))  # E:1188
        hidx = [dev(k9, 6, lambda: hi("slot_idx")), dev(k9, 7, lambda: hi("group_idx")), dev(k9, 8, lambda: hi("tail_idx"))]
        self._probe_window(l, p0, hi("slot_idx"))
        inj, q, gate, qi = self._run_group("M_ATT_A", (h, *w["hc_attn"], *w["full_in"], e.rope, pos3, kc, vc, slots, *w["idx"], rope_q, rope_g, *hidx,
                                                       e.st["tail"][l], e.st["ck"][l]))  # E:1189-1190
        if p0 + 1 > S.DENSE_MAX_VISIBLE:  # sparse, E:1192-1198
            sel = self._call(k10, fit(qi, (T2, 4, 128)), e.st["ck"][l], dev(k10, 2, lambda: hi("complete")), dev(k10, 3, lambda: hi("complete4")),
                             dev(k10, 4, lambda: hi("query_counts")))
            ctx = self._call(k11, q, sel[0], kc.t, vc.t, self._call(K["R2"], fit(sel[1], (T2, A))))
        else:  # dense, E:1199-1205 with the V2 rows of H
            def dense():
                def make():
                    idx, mask = H.dense_gather_index_v2(p0, n)
                    acted = False
                    if n == 2 and "mask_row1_drop_p0p1" in self.faults:
                        mask, acted = self._drop_row1_mask(idx, mask, p0)
                    return idx, mask, acted

                return host("dense", make)

            c["fault_mask_row1_drop_p0p1"] += int(dense()[2])
            ctx = self._call(k11, q, dev(k11, 1, lambda: dense()[0]), kc.t, vc.t, dev(k11, 4, lambda: dense()[1]))
        gate = self._conform(K["U12"], 1, gate, kind)  # E:1206-1208
        return self._run_group("M_ATT_B", (fit(ctx, (T2, 4096)), gate, *w["full_out"], h, inj, *w["hc_mlp"], *w["moe"]))  # E:1209

    def commit(self, accepted: bool) -> None:
        """End of the round. accepted (n=2 only): the slots the d1 calls wrote become current. Rejected / n=1: roles unchanged, PLE state and n-gram history
        back to "after t0" (v3 section 2 R-M3: the state of a t0-only decode)."""
        c, roles = self.counters, self.roles
        if accepted:
            if any(n != 2 for n in self._round.values()):
                raise RuntimeError(f"commit(True) after an n=1 call (layer -> n {self._round}): there is no draft row to accept")
            if "skip_role_swap" in self.faults and roles.layers:
                roles.commit(False)
                c["fault_skip_role_swap"] += 1
            else:
                before = [roles.current(l) for l in roles.layers]
                roles.commit(True)
                c["role_swaps"] += sum(b != roles.current(l) for b, l in zip(before, roles.layers))
            c["commits"]["accepted"] += 1
        else:
            roles.commit(False)
            if self._keep is not None:
                if "no_host_restore" in self.faults:
                    c["fault_no_host_restore"] += 1
                else:
                    self.eng.req.ple_state, self.eng.req.ngram = self._keep
                    c["host_restores"] += 1
            c["commits"]["rejected"] += 1
        self._keep, self._round = None, {}

    # ------------------------------------------------------------------ state / logits
    def snapshot_state(self, l: int, p_next: int) -> dict:
        """Host copies of the confirmed state of layer l when the next confirmed position is p_next (v3 section 2 R-M3 list): GDN layer gdn_ssm / gdn_conv of the
        CURRENT role slot; PLE layer also ple_state [9, 8192] (zeros before the first call, E:1223) and ngram (history ids); attention layer tail_prefix
        tail_k[:p_next % 4], ck_complete (rows g < p_next // 4), kv = stack(k, v) of slots 1..p_next."""
        rt, torch, e = self.rt, self.torch, self.eng
        host = lambda r: rt.to_host(r.t)  # noqa: E731
        out: dict = {}
        if S.is_attention(l):
            ix = e.ix
            kc, vc = e.st["kv"][l]
            out["tail_prefix"] = host(e.st["tail"][l])[:p_next % ix.GROUP].clone()
            out["ck_complete"] = host(e.st["ck"][l])[:min(p_next // ix.GROUP, S.GCAP)].clone()
            out["kv"] = torch.stack([host(kc)[1:p_next + 1], host(vc)[1:p_next + 1]])
        else:
            cur = self.roles.current(l) if l in self.roles.layers else S.gdn_slot(l)
            out["gdn_ssm"], out["gdn_conv"] = host(e.st["ssm"])[cur].clone(), host(e.st["conv"])[cur].clone()
        if l == S.PLE_LAYER:
            pl, st = e.plm, e.req.ple_state
            shape = (pl.CONV_STATE, pl.HS_WIDTH)
            out["ple_state"] = torch.zeros(*shape, dtype=torch.bfloat16) if st is None else E.fit(rt.to_host(st), shape).clone()
            out["ngram"] = e.req.ngram.prev.clone()
        return out

    def logits_pair(self, h2):
        """U15 (BU.build_u15b) + U16 at T=2 with the main mixer / lm_head (E:1366-1371 at T=2, the form of BA:1346-1350) -> f32 host logits [2, V]."""
        e, c = self.eng, self.counters
        mixed = self._call(self._kerns["U15"], h2, *e.shared["mixer"])
        out = self._call(self._kerns["U16"], E.fit(mixed, (T2, 2048)), e.shared["lm_head"])
        lg = E.fit(self.rt.to_host(out), (T2, e.bv.VOCAB)).float()
        c["nonfinite_rows"] += int((~self.torch.isfinite(lg).all(dim=1)).sum())
        return lg

    def close(self) -> None:
        self.eng.close()
