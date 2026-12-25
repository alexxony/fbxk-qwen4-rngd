"""TASK-172 slice 2 (DEC-143 plan A, handoff/serving/task172/PREREG_slice2_DRAFT.md sections 0-1): the MTP LAYER runtime of the MTP K=1 speculative decode on the sealed engine.
Design: handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md. E = engine/engine.py (sealed, imported, never edited), H = mtp_v2_host.py, V2E = mtp_v2_engine.py, SU = kernels/sdk_units.py,
VU = kernels/v2_units.py (UNITS['U17'] = the sealed U17 at the shape 'T128'), P4 = engine/p4_layer.py.

MtpLayer(eng, *, merged=True, chain="host", faults=(), strict=True, check_finite=True, log=False)      eng = the loaded-or-to-be-loaded sealed engine.Engine (V2Engine.eng)
  load()                  after eng.load(): layer 40 weights (Engine._load_layer(40) = E:1030-1057: hc_attn / hc_mlp / full_in / idx / full_out / moe / mtp_in = U17 weights), the MTP
                          mixer (MTP0 unit keys hyper_connection_mixer.*, the way E:1008-1012 loads the body mixer; U15 'decode' resident args 1-3), the MTP state residents
                          (k / v cache, tail_k, ck_cache, the way E:1070-1078 makes them) and the U17 'T128' Kern (kernels/v2_units.py UNITS['U17']). Layer 40 is NOT put into
                          eng.layers (Engine.prefill / decode and V2Engine run `eng.layers` only: the MTP block must stay out of the body chain, PREREG_slice2 section 1.1);
                          its residents are appended to eng.residents, so the sealed U22 `start_request` zeroes them. NOTE: eng.st["kv" | "tail" | "ck"] and eng.w gain the key 40.
  start_request()         host bookkeeping only (the residents are zeroed by eng.start_request()): valid_rows = 0.
  prefill(ids, fill=True) -> f32 logits [V] of the last prompt row (the sealed Engine.prefill chunk loop, E:1374-1402, with the chunk output `hh` kept): after every chunk
                          fill_chunk(ch, ids, hh); `last_hc` = hh row L-1 [1, 8192] (the hc39 of the first draft). One prefill per request, after eng.start_request().
  fill_chunk(ch, ids, hh) -> rows written   MTP rows j in [ch.p0, min(ch.p0 + ch.n, L - 1)) = pairs (hh[j - p0], emb(ids[j + 1])) (v3 section 1; PREREG_slice2 1.1): U17 'T128' x ceil(nm / 128)
                          (zero padded) -> D2H -> host concat [P, 8192] (rows >= nm zero, P4:128-141) -> U2 -> U8 -> U9 at the chunk's bucket 'P<P>' with rope_off = 1
                          (the KV / indexer-key part of Engine._block_attn, E:1269-1295; U10 / U11 / U12 / MoE are not run: the state only depends on the layer input).
  fill_prompt(ids, hc_rows) -> rows written   the same for G1 drivers without a body model: hc_rows = [L, 8192] (golden hc39), chunk plan = state.plan_chunks(L).
  draft(row, hc, tok, *, merged=None, cap=None, capture=False) -> Draft   one T=1 draft step of MTP row `row` (pair (hc [1, 8192] bf16 = hc39[row], tok = token at position row + 1)):
                          U17 'decode' -> MTP layer -> U15 (MTP mixer) -> U16 (shared lm_head) -> D2H [1, V] -> host topk 64 (the sealed pick, VM:91-95). merged: Engine._merged_decode(40,
                          h, Call('decode', 1, row, 1, False, ids, rope_off=1), w) = M_ATT_A [U2 U8 U9] -> (sparse: U10 -> R2) -> U11a -> M_ATT_B [U12 U3 U2 U13a U3]; unmerged / `cap` /
                          eng.inject set: Engine.layer_forward(40, ...) (E:1112-1144, the sealed P4-verified path; also the one `cap` capture and golden injection of a G1 driver use).
                          Writes KV slot row + 1, the tail / ck keys. Returns Draft(token, top2, row, ns, logits, hc_out) (logits / hc_out only with capture).
  fill_row(row, hc, tok, *, merged=None)    the hole fill: U17 'decode' -> M_ATT_A (merged, 2 launches) | U2 U8 U9 separate (unmerged): KV slot row + 1 and the indexer keys only.
  snapshot(p_next)        V2Engine.snapshot_state(40, p_next)-shaped dict of the MTP state (tail_prefix, ck_complete, kv) for R-M3 / I-M.
  counters                real counts: mtp_fill_calls (chunks with nm > 0), mtp_fill_rows, mtp_draft_calls, hole_fills, u17_t128_calls, u17_decode_calls, kern_calls {'unit:shape': n}
                          (Phase.calls of every MTP phase, i.e. the Kern.__call__ count incl. group programs), launches {fill, draft, hole}, paths {merged, unmerged}, calls_by_rope_off, rope_off_violations (MTP Calls whose rope_off != 1),
                          draft_dense / draft_sparse, nonfinite_draft_rows, draft_ns_sum / hole_ns_sum / fill_ns_sum (time.perf_counter_ns), faults_applied, shadow {checked, match,
                          checked_n2, match_n2, stale} (filled by V2Model).
log=True keeps `self.log`: one dict per MTP Call in call order (op fill | draft | hole; shape, p0, n, T, rope_off, prefill, src = {"round_p0", "h_row", ...} given by the caller; fill: hc_rows,
tok_positions, tokens; draft / hole: row, tok, draft, top2, merged, sparse) = the data a checker enumerates independently (hc39 rows, tokens, positions, rope_off == 1 on every Call).
Host plan functions (pure Python, no torch): mtp_prompt_plan(L), mtp_round_rows(p0, accepted).
Phases: the draft / hole fill run in `rt.phase("decode", mtp=...)` so that T105_PHASE_LITE applies (E:243 skips the cache-directory walks for the name 'decode' only); a consumer that counts
'decode' phases as rounds / tokens must skip the records that carry the key `mtp`. The prompt fill runs in `rt.phase("mtp_fill_chunk", ...)` after the chunk's own phase (its collectives
must not enter the chunk's `_check_collectives`, E:1421-1431).
Faults (engine-side synthetic defects, PREREG_slice2 S2-G1 injection list and S2-G3 "합성 확인"): rope_off0 (every MTP Call rope_off 0), main_mixer (the body mixer instead of the MTP mixer),
skip_hole_fill / swap_fill_draft / accept_hc_row0 / reject_tok_d1 (applied by V2Model._mtp_update), t128_swap (the U17 T128 blocks are concatenated in reversed order; acts with >= 2 blocks),
t128_pad_leak (the pad rows of the last block hold copies of its last real row and the layer call counts them as real rows). Any of skip_hole_fill / swap_fill_draft turns the contiguity check (strict) off.
Nothing here has run on the NPU or in the simulator. A simulator run is not evidence for the NPU path (KN-002, KN-006). Unverified on the NPU: the U17 'T128' compile, the sealed MTP resident
layouts being accepted by U17 'T128' (Kern._arg raises LayoutMismatch loudly if not), the merged group path with layer-40 weights (E:1118 excluded layer 40 from layer_forward's merge, reason not recorded),
chain='dev' (the layout of the U17 output vs U2 'decode' arg 0; conformed with U2's _arg, counted in Phase.conforms).
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any, NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mtp_v2_engine as V2E  # noqa: E402  (no torch / furiosa at module level)
import mtp_v2_host as H  # noqa: E402

E = H.eng  # the sealed engine module
S = E.S
BA = V2E.BA
TOPK = 64  # bench/serve_bench.py:82, mtp_v2_model.TOPK
U17, T128 = "U17", "T128"
ROWS_T128 = 128  # rows of one U17 'T128' call (T < 129: replicated, sdk_units.token_sharded)
ROPE_OFF = 1  # MTP row j: RoPE position j + 1, cache slot j + 1 (E:901, stream_driver.mtp_forward position_offset)
CHAINS = ("host", "dev")
FAULTS = ("rope_off0", "main_mixer", "skip_hole_fill", "swap_fill_draft", "accept_hc_row0", "reject_tok_d1", "t128_swap", "t128_pad_leak")
NO_STRICT_FAULTS = frozenset({"skip_hole_fill", "swap_fill_draft"})


class Draft(NamedTuple):
    token: int  # host greedy pick (rank 0) of the MTP logits row
    top2: tuple  # (rank 0, rank 1) token ids
    row: int  # MTP row j = the position of hc39 (the draft is for position j + 2)
    ns: int  # perf_counter_ns of the whole step: U17 -> layer -> U15 -> U16 -> D2H -> pick
    logits: Any  # f32 [V] host, only with capture=True
    hc_out: Any  # [1, 8192] host copy of the MTP layer output (the pre-mixer stream), only with capture=True
    mixed: Any  # [1, 2048] host copy of the U15 (MTP mixer) output, only with capture=True


# ====================================================================================================== host plans (pure Python)
def mtp_prompt_plan(length: int) -> list[dict]:
    """Per chunk of state.plan_chunks(length): the MTP rows nm = |[p0, min(p0 + n, L - 1))| the prompt fill writes, its U17 'T128' call count and the row ranges: row j pairs the main
    stream row j (hc rows [p0, p0 + nm)) with the embedding of token j + 1 (token positions [p0 + 1, p0 + 1 + nm)). The last chunk's row L - 1 is the first draft, not a fill row."""
    out = []
    for ci, ch in enumerate(S.plan_chunks(length)):
        nm = max(0, min(ch.p0 + ch.n, length - 1) - ch.p0)
        out.append({"chunk": ci, "p0": ch.p0, "n": ch.n, "P": ch.P, "nm": nm, "u17_calls": -(-nm // ROWS_T128), "hc_rows": (ch.p0, ch.p0 + nm),
                    "tok_positions": (ch.p0 + 1, ch.p0 + 1 + nm)})
    return out


def mtp_round_rows(p0: int, accepted: bool) -> dict:
    """MTP rows after the V2 round of t0 @ p0 (committed tokens [a0] | [d1, a1]; PREREG_slice2 1.1 pseudo code). Rejected / n=1: no hole, the draft is row p0 (hc = row 0 of the round's
    h, token = a0). Accepted: hole fill row p0 (hc = h row 0, token = d1 = tokens[0]) THEN the draft row p0 + 1 (hc = h row 1, token = a1 = tokens[1]). The draft's token is always tokens[-1]."""
    if accepted:
        return {"hole_row": p0, "hole_hc_row": 0, "hole_tok_index": 0, "draft_row": p0 + 1, "hc_row": 1, "tok_index": 1, "p_next": p0 + 2}
    return {"hole_row": None, "hole_hc_row": None, "hole_tok_index": None, "draft_row": p0, "hc_row": 0, "tok_index": 0, "p_next": p0 + 1}


# ====================================================================================================== runtime
def _new_counters() -> dict:
    return {"mtp_fill_calls": 0, "mtp_fill_rows": 0, "mtp_draft_calls": 0, "hole_fills": 0, "u17_t128_calls": 0, "u17_decode_calls": 0, "kern_calls": {},
            "launches": {"fill": 0, "draft": 0, "hole": 0}, "paths": {"merged": 0, "unmerged": 0}, "calls_by_rope_off": {}, "rope_off_violations": 0, "draft_dense": 0, "draft_sparse": 0,
            "nonfinite_draft_rows": 0, "mtp_eos_stops": 0, "draft_ns_sum": 0, "hole_ns_sum": 0, "fill_ns_sum": 0, "faults_applied": dict.fromkeys(FAULTS, 0),
            "shadow": {"checked": 0, "match": 0, "checked_n2": 0, "match_n2": 0, "stale": 0}}


class MtpLayer:
    def __init__(self, eng, *, merged: bool = True, chain: str = "host", faults=(), strict: bool = True, check_finite: bool = True, log: bool = False):
        if chain not in CHAINS:
            raise ValueError(f"chain {chain!r}: one of {CHAINS}")
        self.e, self.rt, self.torch = eng, eng.rt, eng.rt.torch
        self.merged, self.chain, self.check_finite = bool(merged), chain, bool(check_finite)
        self.set_faults(faults)
        self._strict = bool(strict)
        self.VU = None
        self.mixer: list = []
        self.residents: list = []
        self.loaded = False
        self.valid_rows = 0  # MTP rows 0..valid_rows-1 are written (contiguous); writes must start at <= valid_rows when strict
        self.last_hc = None  # [1, 8192] host: hc39 of the last prompt row (first draft's hc)
        self.last_calls: dict = {}  # Phase.calls of the last draft / hole fill
        self.log: list | None = [] if log else None
        self.counters = _new_counters()

    # ------------------------------------------------------------------ configuration
    def set_faults(self, faults) -> None:
        faults = frozenset(faults)
        unknown = sorted(faults - set(FAULTS))
        if unknown:
            raise ValueError(f"unknown MTP faults {unknown}; known {FAULTS}")
        self.faults = faults

    @property
    def strict(self) -> bool:
        return self._strict and not (self.faults & NO_STRICT_FAULTS)

    def set_mode(self, merged: bool | None = None, chain: str | None = None) -> None:
        """Switch the draft / hole-fill path of this ONE loaded layer (G2 byte comparison merged vs unmerged in one process)."""
        if chain is not None:
            if chain not in CHAINS:
                raise ValueError(f"chain {chain!r}: one of {CHAINS}")
            self.chain = chain
        if merged is not None:
            self.merged = bool(merged)

    def reset_counters(self) -> dict:
        self.counters = _new_counters()
        return self.counters

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        e, rt, torch = self.e, self.rt, self.torch
        if self.loaded:
            raise RuntimeError("MtpLayer.load called twice")
        if e.embed is None or not e.shared:
            raise RuntimeError("MtpLayer.load: load the sealed engine first (Engine.load / V2Engine.load)")
        if S.MTP_LAYER in e.layers:
            raise RuntimeError(f"layer {S.MTP_LAYER} is in Engine.layers: the MTP block would run in the body chain")
        self.VU = sys.modules["spec"].load_kernel_module("v2_units", os.path.join(rt.code_root, "kernels"))  # kernels/spec.py registered by Runtime (E:206)
        with rt.phase("load_mtp"):
            e._load_layer(S.MTP_LAYER)  # E:1030-1057 incl. w["mtp_in"] (U17 weights of unit MTP0)
            state, _info = rt.ru.load_layer_state(e.sdk, "MTP0", ["hyper_connection_mixer."], e.verify)  # the MTP mixer: E:1008-1012 on the MTP0 unit
            mw = e.hcm._hc_weights(state, e.hcm.MIXER_HC, False)
            self.mixer = [e._res("U15", "decode", 1, mw["norm"].reshape(4, 2048).contiguous(), "mtp_mixer.norm"),
                          e._res("U15", "decode", 2, mw["down"], "mtp_mixer.down"), e._res("U15", "decode", 3, mw["up"], "mtp_mixer.up")]
            del state
            l, ix, z = S.MTP_LAYER, e.ix, torch.zeros  # state residents: E:1070-1078 for layer 40
            kc = e._res("U8", "decode", 6, z(S.NB, 1, 2, 256, dtype=torch.bfloat16), f"L{l}.k_cache")
            vc = e._res("U8", "decode", 7, z(S.NB, 1, 2, 256, dtype=torch.bfloat16), f"L{l}.v_cache")
            tail = e._res("U9", "decode", 9, z(ix.GROUP, ix.DIX, dtype=torch.bfloat16), f"L{l}.tail_k")
            ck = e._res("U9", "decode", 10, z(S.GCAP + 1, ix.DIX, dtype=torch.bfloat16), f"L{l}.ck_cache")
            e.st["kv"][l], e.st["tail"][l], e.st["ck"][l] = (kc, vc), tail, ck
            self.residents = [kc, vc, tail, ck]
            e.residents.extend(self.residents)  # U22: Engine.start_request zeroes them with the body state
        k = rt.kerns.get((U17, T128))
        if k is None:  # registered like V2Engine._v2_kern (mtp_v2_engine.py:258-262): the UnitSpec of kernels/v2_units.py, built on the first call
            rt.kerns[(U17, T128)] = BA._kern_classes(E)[0](rt, U17, T128, self.VU.UNITS[U17])
        self.loaded = True

    def start_request(self) -> None:
        self.valid_rows = 0
        self.last_hc = None

    # ------------------------------------------------------------------ helpers
    def _need_loaded(self) -> None:
        if not self.loaded:
            raise RuntimeError("MtpLayer not loaded")

    def _rope_off(self) -> int:
        ro = 0 if "rope_off0" in self.faults else ROPE_OFF
        c = self.counters
        c["calls_by_rope_off"][ro] = c["calls_by_rope_off"].get(ro, 0) + 1
        if ro != ROPE_OFF:
            c["faults_applied"]["rope_off0"] += 1
            c["rope_off_violations"] += 1
        return ro

    def _call_rec(self, op: str, c, src, hc=None) -> dict | None:
        """Log entry of one MTP Call (log=True): the Call fields the sealed code derives pos3 / rope_q / rope_g from (E:1275,1287-1288: pos3 = p0 + rope_off + r, rope_q rows p0 + rope_off + r,
        rope_g positions (p0 // 4 + g) * 4 + rope_off, KV slot p0 + r + 1) so a checker recomputes them independently, plus `src` = where the pair came from (hc39 row / token source)."""
        if self.log is None:
            return None
        rec = {"op": op, "shape": c.shape, "p0": c.p0, "n": c.n, "T": c.T, "rope_off": c.rope_off, "prefill": c.prefill, "src": src, "hc_sum": None if hc is None else float(hc.float().sum())}
        self.log.append(rec)
        return rec

    def _check_row(self, row: int, what: str) -> None:
        if not 0 <= row <= H.MAX_POS:
            raise ValueError(f"MTP {what}: row {row} outside [0, {H.MAX_POS}]")
        if self.strict and row > self.valid_rows:
            raise RuntimeError(f"MTP {what}: row {row} > valid_rows {self.valid_rows}: rows {self.valid_rows}..{row - 1} were never written (a hole)")

    def _written(self, upto: int) -> None:
        self.valid_rows = max(self.valid_rows, upto)

    def _check_merged_ok(self, row: int, sparse: bool) -> None:
        lev = self.rt.lev
        if not (any(lev[k] for k in E.MERGE_LEVERS) and lev["T105_HOSTCACHE"] and lev["T105_RELAYOUT"] and (not sparse or lev["T105_VMASK"])):
            raise RuntimeError(f"merged MTP step at row {row} needs the merge levers + T105_HOSTCACHE + T105_RELAYOUT (+ T105_VMASK when sparse): the on14 lever set (E:1113-1117)")

    def _place_h(self, h):
        """The placement Engine._merged_decode does for a host h (E:1149-1152), for host AND device h: the layout U2 'decode' arg 0 asks for (a device h of another layout is conformed, counted)."""
        k2 = self.rt.kern("U2", "decode")
        k2.ensure()
        return k2._arg(0, h)

    def _u17_row(self, hc, tok: int):
        """U17 'decode' on one pair: emb(tok) [1, 2048] (host pread, E:1411) and hc [1, 8192] -> the MTP layer input stream [1, 8192] (device; host when chain == 'host')."""
        e, rt = self.e, self.rt
        emb = e.embed.rows([int(tok)])
        prev = hc.reshape(1, 8192).contiguous()
        out = rt.kern(U17, "decode")(emb, prev, *e.w[S.MTP_LAYER]["mtp_in"])
        self.counters["u17_decode_calls"] += 1
        return E.fit(rt.to_host(out), (1, 8192)) if self.chain == "host" else E.fit(out, (1, 8192))

    def _ops(self, c, T: int, sh: str) -> tuple:
        """Host operands of U8 / U9 (shared device copies through Engine._hdev) of one MTP call: pos3, slots, rope_q, rope_g, [slot_idx, group_idx, tail_idx]
        (E:1166-1177 for T = 1 / 'decode', E:1273-1296 for a prefill bucket). rope_off = c.rope_off enters pos3, rope_q and rope_g alike (the `rope_mixed` defect is excluded)."""
        e, torch, ix = self.e, self.torch, self.e.ix
        ar = torch.arange(T)
        Hd = lambda u, i, make: e._hdev(c, u, sh, i, make)  # noqa: E731
        pos3 = Hd("U8", 5, lambda: (c.p0 + c.rope_off + ar).clamp(max=S.RE - 1).to(torch.int32).reshape(1, T).expand(3, T).contiguous())
        slots = Hd("U8", 8, lambda: torch.where(ar < c.n, c.p0 + ar + 1, torch.zeros_like(ar)).to(torch.int32).reshape(1, T))  # padded rows write the reserved slot 0
        lazy: dict = {}

        def hi(k):
            if "hi" not in lazy:
                lazy["hi"] = ix.host_indices(c.p0, c.n, T)
            return lazy["hi"][k]

        _wn, wg = ix.window_geometry(T)
        rope_q = Hd("U9", 4, lambda: e._rv_rows(c.p0 + c.rope_off, T))
        rope_g = Hd("U9", 5, lambda: e._rv_at((c.p0 // ix.GROUP + torch.arange(wg)) * ix.GROUP + c.rope_off))
        hidx = [Hd("U9", 6, lambda: hi("slot_idx")), Hd("U9", 7, lambda: hi("group_idx")), Hd("U9", 8, lambda: hi("tail_idx"))]
        return pos3, slots, rope_q, rope_g, hidx

    def _account(self, ph, kind: str) -> None:
        c = self.counters
        self.last_calls = dict(ph.calls)
        kc = c["kern_calls"]
        for k, v in ph.calls.items():
            kc[k] = kc.get(k, 0) + v
        c["launches"][kind] += sum(ph.calls.values())

    # ------------------------------------------------------------------ prompt fill
    def fill_chunk(self, ch, ids, hh) -> int:
        """MTP rows [ch.p0, ch.p0 + nm) of one prompt chunk (see the module docstring). hh = host bf16 [>= nm, 8192]: the main stream after layer 39 of the chunk rows (hh[r] = row p0 + r)."""
        e, rt, torch = self.e, self.rt, self.torch
        self._need_loaded()
        length = len(ids)
        nm = max(0, min(ch.p0 + ch.n, length - 1) - ch.p0)
        if nm == 0:
            return 0
        if self.strict and ch.p0 > self.valid_rows:
            raise RuntimeError(f"MTP prompt fill: chunk p0={ch.p0} > valid_rows {self.valid_rows} (a chunk was skipped)")
        T, sh, w, K = ch.P, f"P{ch.P}", e.w[S.MTP_LAYER], rt.kern
        ro = self._rope_off()
        t_start = time.perf_counter_ns()
        with rt.phase("mtp_fill_chunk", chunk_p0=ch.p0, n=ch.n, nm=nm, P=ch.P) as ph:
            emb = e.embed.rows([int(t) for t in ids[ch.p0 + 1:ch.p0 + 1 + nm]])  # [nm, 2048]
            prev = hh[:nm]
            k128 = K(U17, T128)
            mix = torch.zeros(T, 8192, dtype=torch.bfloat16)  # rows >= nm stay zero (P4:128-141)
            blocks = []
            for s in range(0, nm, ROWS_T128):
                m = min(ROWS_T128, nm - s)
                eb = torch.zeros(ROWS_T128, 2048, dtype=torch.bfloat16)
                pb = torch.zeros(ROWS_T128, 8192, dtype=torch.bfloat16)
                eb[:m], pb[:m] = emb[s:s + m], prev[s:s + m]
                leak = "t128_pad_leak" in self.faults and s + ROWS_T128 >= nm and m < ROWS_T128
                if leak:  # fault: the pad rows of the last block carry a copy of its last real row
                    eb[m:], pb[m:] = eb[m - 1].clone(), pb[m - 1].clone()
                out = k128(eb, pb, *w["mtp_in"])
                self.counters["u17_t128_calls"] += 1
                blocks.append((E.fit(rt.to_host(out), (ROWS_T128, 8192)), m, leak))
            if "t128_swap" in self.faults and len(blocks) > 1:
                blocks.reverse()  # fault: the blocks are concatenated in the wrong order
                self.counters["faults_applied"]["t128_swap"] += 1
            s = 0
            n_eff = nm
            for blk, m, leak in blocks:
                mm = min(blk.shape[0] if leak else m, T - s)
                mix[s:s + mm] = blk[:mm]
                s += mm
                if leak:
                    n_eff = min(T, s)
                    self.counters["faults_applied"]["t128_pad_leak"] += 1
            ids_pad = torch.tensor([int(t) for t in ids[ch.p0:ch.p0 + nm]] + [S.EOS] * (T - nm), dtype=torch.long)
            c = E.Call(sh, T, ch.p0, n_eff, True, ids_pad, ro)
            rec = self._call_rec("fill", c, None, prev)
            x, _inj = K("U2", sh)(mix, *w["hc_attn"])
            x = E.fit(x, (T, 2048))
            pos3, slots, rope_q, rope_g, hidx = self._ops(c, T, sh)
            kc, vc = e.st["kv"][S.MTP_LAYER]
            K("U8", sh)(x, *w["full_in"], e.rope, pos3, kc, vc, slots)  # KV scatter (q / gate discarded)
            K("U9", sh)(x, *w["idx"], rope_q, rope_g, *hidx, e.st["tail"][S.MTP_LAYER], e.st["ck"][S.MTP_LAYER])  # tail / ck update (qi discarded)
        self._account(ph, "fill")
        cn = self.counters
        cn["mtp_fill_calls"] += 1
        cn["mtp_fill_rows"] += nm
        cn["fill_ns_sum"] += time.perf_counter_ns() - t_start
        self._written(ch.p0 + nm)
        if rec is not None:
            rec.update({"hc_rows": (ch.p0, ch.p0 + nm), "tok_positions": (ch.p0 + 1, ch.p0 + 1 + nm), "tokens": [int(t) for t in ids[ch.p0 + 1:ch.p0 + 1 + nm]], "u17_t128_calls": -(-nm // ROWS_T128)})
        return nm

    def prefill(self, ids, fill: bool = True):
        """The sealed Engine.prefill (E:1374-1402) with the chunk output hh kept and the MTP prompt fill after every chunk. Returns f32 logits [V] of the last prompt row."""
        e, rt, torch = self.e, self.rt, self.torch
        self._need_loaded()
        req = e.req
        if req is None:
            raise RuntimeError("start_request() first")
        if req.pos != 0:
            raise RuntimeError("prefill continues from position 0 only (one prefill per request)")
        last = None
        for ci, ch in enumerate(S.plan_chunks(len(ids))):
            with rt.phase("prefill_chunk", chunk=ci, p0=ch.p0, n=ch.n, P=ch.P):
                ids_pad = torch.tensor(list(ids[ch.p0:ch.p0 + ch.n]) + [S.EOS] * (ch.P - ch.n), dtype=torch.long)
                h = e.embed.rows(ids_pad).repeat(1, 4).contiguous()  # U1 + the 4-stream repeat (E:1387-1388)
                call = E.Call(f"P{ch.P}", ch.P, ch.p0, ch.n, True, ids_pad)
                for l in e.layers:
                    h = e.layer_forward(l, h, call)
                hh = E.fit(rt.to_host(h), (ch.P, 8192))  # U20: the whole chunk to the host (E:1392)
                last = e.logits_row(hh[ch.n - 1:ch.n].contiguous())
                e._check_collectives(rt.cur, True)
            if fill:
                self.fill_chunk(ch, ids, hh)
            self.last_hc = hh[ch.n - 1:ch.n].clone()  # the last chunk's row ends up as hc39[L - 1]
        req.pos = len(ids)
        req.ids = list(ids)
        return last

    def fill_prompt(self, ids, hc_rows) -> int:
        """Prompt fill from given main-stream rows (G1: golden hc39 [L, 8192]); the chunk plan and the per-chunk calls are those of prefill()."""
        torch = self.torch
        total = 0
        for ch in S.plan_chunks(len(ids)):
            hh = torch.zeros(ch.P, 8192, dtype=torch.bfloat16)
            hh[:ch.n] = hc_rows[ch.p0:ch.p0 + ch.n]
            total += self.fill_chunk(ch, ids, hh)
            self.last_hc = hh[ch.n - 1:ch.n].clone()
        return total

    # ------------------------------------------------------------------ draft / hole fill
    def draft(self, row: int, hc, tok: int, *, merged: bool | None = None, cap: dict | None = None, capture: bool = False, src=None) -> Draft:
        e, rt, torch = self.e, self.rt, self.torch
        self._need_loaded()
        self._check_row(row, "draft")
        use_merged = (self.merged if merged is None else bool(merged)) and cap is None and e.inject is None
        sparse = row + 1 > S.DENSE_MAX_VISIBLE
        if use_merged:
            self._check_merged_ok(row, sparse)
        ro = self._rope_off()
        K, w = rt.kern, e.w[S.MTP_LAYER]
        hc_out = lg = mixed_h = None
        with rt.phase("decode", mtp="draft", row=row, merged=int(use_merged)) as ph:
            t_start = time.perf_counter_ns()
            h = self._u17_row(hc, tok)
            call = E.Call("decode", 1, row, 1, False, torch.tensor([int(tok)], dtype=torch.long), ro)
            rec = self._call_rec("draft", call, src, hc)
            if use_merged:
                if self.chain == "dev":
                    h = self._place_h(h)
                h = e._merged_decode(S.MTP_LAYER, h, call, w)
            else:
                h = e.layer_forward(S.MTP_LAYER, h, call, cap)
            if capture:
                hc_out = E.fit(rt.to_host(h), (1, 8192)).clone()
            mixed = K("U15", "decode")(h, *(e.shared["mixer"] if "main_mixer" in self.faults else self.mixer))
            if capture:
                mixed_h = E.fit(rt.to_host(mixed), (1, 2048)).clone()
            out = K("U16", "decode")(E.fit(mixed, (1, 2048)), e.shared["lm_head"])
            lgf = E.fit(rt.to_host(out), (1, e.bv.VOCAB)).reshape(-1).float()
            idx = torch.topk(lgf, TOPK)[1]
            tokn, top2 = int(idx[0]), (int(idx[0]), int(idx[1]))
            ns = time.perf_counter_ns() - t_start
            if capture:
                lg = lgf
        c = self.counters
        if self.check_finite and not bool(torch.isfinite(lgf).all()):
            c["nonfinite_draft_rows"] += 1
        if "main_mixer" in self.faults:
            c["faults_applied"]["main_mixer"] += 1
        self._account(ph, "draft")
        c["mtp_draft_calls"] += 1
        c["paths"]["merged" if use_merged else "unmerged"] += 1
        c["draft_sparse" if sparse else "draft_dense"] += 1
        c["draft_ns_sum"] += ns
        self._written(row + 1)
        if rec is not None:
            rec.update({"row": row, "tok": int(tok), "draft": tokn, "top2": top2, "merged": use_merged, "sparse": sparse})
        return Draft(tokn, top2, row, ns, lg, hc_out, mixed_h)

    def fill_row(self, row: int, hc, tok: int, *, merged: bool | None = None, src=None) -> int:
        """Hole fill of MTP row `row` (the accepted round's row p0): the KV slot row + 1 and the indexer keys, no draft. Returns the ns of the step."""
        e, rt, torch = self.e, self.rt, self.torch
        self._need_loaded()
        self._check_row(row, "hole fill")
        use_merged = self.merged if merged is None else bool(merged)
        if use_merged:
            self._check_merged_ok(row, False)
        ro = self._rope_off()
        K, w = rt.kern, e.w[S.MTP_LAYER]
        with rt.phase("decode", mtp="hole", row=row, merged=int(use_merged)) as ph:
            t_start = time.perf_counter_ns()
            h = self._u17_row(hc, tok)
            call = E.Call("decode", 1, row, 1, False, torch.tensor([int(tok)], dtype=torch.long), ro)
            rec = self._call_rec("hole", call, src, hc)
            pos3, slots, rope_q, rope_g, hidx = self._ops(call, 1, "decode")
            kc, vc = e.st["kv"][S.MTP_LAYER]
            tail, ck = e.st["tail"][S.MTP_LAYER], e.st["ck"][S.MTP_LAYER]
            if use_merged:  # Engine._merged_decode E:1186-1190 up to the M_ATT_A group (outputs discarded)
                h = self._place_h(h)
                e._grp("T105_MERGE_AA", "M_ATT_A", ("U2", "U8", "U9"), E._grp_attn_a)(h, *w["hc_attn"], *w["full_in"], e.rope, pos3, kc, vc, slots, *w["idx"], rope_q, rope_g, *hidx, tail, ck)
            else:
                x, _inj = K("U2", "decode")(h, *w["hc_attn"])
                x = E.fit(x, (1, 2048))
                K("U8", "decode")(x, *w["full_in"], e.rope, pos3, kc, vc, slots)
                K("U9", "decode")(x, *w["idx"], rope_q, rope_g, *hidx, tail, ck)
            ns = time.perf_counter_ns() - t_start
        self._account(ph, "hole")
        c = self.counters
        c["hole_fills"] += 1
        c["hole_ns_sum"] += ns
        c["paths"]["merged" if use_merged else "unmerged"] += 1
        self._written(row + 1)
        if rec is not None:
            rec.update({"row": row, "tok": int(tok), "merged": use_merged})
        return ns

    # ------------------------------------------------------------------ state list
    def snapshot(self, p_next: int) -> dict:
        """The MTP state after the confirmed position p_next (I-M, PREREG_slice2 1.1): tail_prefix = tail_k[:p_next % 4], ck_complete = ck rows g < p_next // 4, kv = stack(k, v) of slots 1..p_next."""
        self._need_loaded()
        rt, torch, e = self.rt, self.torch, self.e
        host = lambda r: rt.to_host(r.t)  # noqa: E731
        kc, vc = e.st["kv"][S.MTP_LAYER]
        return {"tail_prefix": host(e.st["tail"][S.MTP_LAYER])[:p_next % e.ix.GROUP].clone(),
                "ck_complete": host(e.st["ck"][S.MTP_LAYER])[:min(p_next // e.ix.GROUP, S.GCAP)].clone(),
                "kv": torch.stack([host(kc)[1:p_next + 1], host(vc)[1:p_next + 1]])}


# ====================================================================================================== --dry: host-only checks (no torch / furiosa)
def _dry() -> int:
    """Pure-Python self check of the host plans against independent brute-force implementations + the MTP shape enumeration (mtp_v2_shapes.py). Returns the number of failures."""
    import mtp_v2_shapes as MS  # noqa: PLC0415

    bad: list[str] = []
    lens = [1, 2, 3, 5, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 2050, 2051, 2052, 4096, 4097, 4608]
    for L in lens:  # (a) prompt plan: every row j in [0, L-1) exactly once, hc row j, token position j + 1 <= L - 1; independent chunk walk
        plan = mtp_prompt_plan(L)
        seen: list[int] = []
        p0 = 0
        while p0 < L:  # the chunk walk written out (CHUNK 2048, bucket = smallest P >= n)
            n = min(S.CHUNK, L - p0)
            P = next(b for b in S.BUCKETS if b >= n)
            rows = list(range(p0, min(p0 + n, L - 1)))
            if P < n:
                bad.append(f"bucket {P} < n {n}")
            seen.append(len(rows))
            p0 += n
        if [d["nm"] for d in plan] != seen:
            bad.append(f"plan L={L}: nm {[d['nm'] for d in plan]} != {seen}")
        if sum(d["nm"] for d in plan) != L - 1:
            bad.append(f"plan L={L}: sum nm {sum(d['nm'] for d in plan)} != {L - 1}")
        for d in plan:
            if d["nm"] and (d["tok_positions"][1] - 1 > L - 1 or d["u17_calls"] != (d["nm"] + 127) // 128 or d["P"] < d["nm"]):
                bad.append(f"plan L={L} chunk {d['chunk']}: {d}")
    # (b) round bookkeeping: simulate the valid-row set under every accept / reject / n=1 pattern of 6 rounds from several p0; I-M: rows 0..p_next-1 valid after every round, no hole
    import itertools  # noqa: PLC0415

    for start in (1, 2, 3, 4, 5, 2046, 2047, 2048, 2049, 2050, 2051):
        for pat in itertools.product((0, 1, 2), repeat=6):  # 0 = rejected n=2, 1 = accepted n=2, 2 = n=1
            valid = set(range(start))  # prompt fill rows 0..start-2 + first draft row start-1 = rows 0..start-1 (p0 of the first round = start)
            p0 = start
            for step, kind in enumerate(pat):
                n, _reg = H.round_plan(p0, 2 if kind != 2 else 1)
                acc = kind == 1 and n == 2
                rr = mtp_round_rows(p0, acc)
                if rr["hole_row"] is not None:
                    if rr["hole_row"] not in valid and rr["hole_row"] != max(valid) + 1:
                        bad.append(f"hole row {rr['hole_row']} is itself a hole (start {start} pat {pat})")
                    valid.add(rr["hole_row"])
                if rr["draft_row"] != max(valid) + 1:
                    bad.append(f"draft row {rr['draft_row']} leaves a hole after {max(valid)} (start {start} pat {pat} step {step})")
                valid.add(rr["draft_row"])
                p0 = rr["p_next"]
                if valid != set(range(p0)):
                    bad.append(f"I-M: valid {len(valid)} rows != 0..{p0 - 1} (start {start} pat {pat} step {step})")
                    break
    # (c) shape enumeration with the MTP path
    lev = MS.lev_on14()
    os.environ.setdefault("T106_CS_SITES", "U12:decode,ATT:decode")
    cs = E.cs_select()
    for merged in (True, False):
        rows = MS.enumerate_shapes_v2([128, 2048], [128, 129, 2049, 2050, 2051], lev, mtp="live", mtp_merged=merged, cs_sel=cs)
        have = {(d["unit"], d["shape"]) for d in rows}
        need = {("U17", "T128"), ("U17", "decode"), ("U15", "decode"), ("U16", "decode"), ("U10", "decode")}
        need |= {("M_ATT_A", "decode"), ("M_ATT_B", "decode~cs"), ("U11a", "decode~cs"), ("R2", "decode")} if merged else {("U2", "decode"), ("U8", "decode"), ("U9", "decode"), ("U12", "decode~cs")}
        miss = sorted(need - have)
        if miss:
            bad.append(f"shapes merged={merged}: missing {miss}")
        off = MS.enumerate_shapes_v2([128, 2048], [128, 129, 2049, 2050, 2051], lev, cs_sel=cs)
        if {(d["unit"], d["shape"]) for d in off} - have:
            bad.append("shapes: mtp != off lost a pair of the mtp == off list")
        if any("mtp" in d["origin"] for d in off):
            bad.append("shapes: mtp == off list carries an mtp origin")
    for b in bad[:20]:
        print("DRY FAIL", b)
    print(f"dry: {'FAIL' if bad else 'ok'} ({len(bad)} failures; plans {len(lens)} lengths, round patterns, shape lists merged / unmerged)")
    return len(bad)


if __name__ == "__main__":
    if "--dry" in sys.argv[1:]:
        raise SystemExit(1 if _dry() else 0)
    print(__doc__)
