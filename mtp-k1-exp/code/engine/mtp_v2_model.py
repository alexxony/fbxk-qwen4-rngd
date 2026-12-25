"""TASK-172 slice 1 stage 2 (DEC-143 plan A, E3 / G3): the verify-only V2 MODEL = all 40 main layers + logits of the MTP K=1 speculative decode, without an MTP layer.
Wraps mtp_v2_engine.V2Engine (one loaded sealed Engine inside; engine.py is imported, never edited). Design: handoff/serving/task170/MTP_DESIGN_v3_DRAFT.md sections 1-3, 6;
plan: handoff/serving/task172/PREREG_slice1.md section 3.2 (stage 2 = E3, final T2 re-judgement) and PREREG_slice1_DEV1.md.
E = engine/engine.py (sealed), H = mtp_v2_host.py, V2E = mtp_v2_engine.py, SB = bench/serve_bench.py.

Contract (owner VerifyModel; the E3 bench codes against it)
  V2Model(rt, sdk_layout, snapshot, variant="r", merged=True, *, layers=None, r1s="view", gdn="u5x2")   layers None = main layers 0..39 (a subset is the CPU dry run only);
                          gdn = V2Engine GDN mode ('u5x2' | 'u5v', mtp_v2_engine.py docstring "GDN modes"); V2Model.v2.set_mode(gdn=...) switches it between rounds
  load()                  weights + state of V2Engine / the sealed Engine inside (V2Engine.load -> Engine.load), called once after the constructor
  start_request()         sealed U22 (state zeroed, fresh n-gram / PLE state) + GDN role table back to the persistent slots
  prefill(ids) -> int     sealed Engine.prefill (E:1374, bucket chunks of state.plan_chunks, U15 + U16 'decode' on the last row of each chunk), first greedy token
                          = pick of the last row (SB:504-505, `int(torch.topk(lg, 64)[1][0])`). No MTP layer is touched.
  verify_round(t0, d1, p0, force_accept=False) -> dict
                          one V2 round: rows [t0 @ p0, d1 @ p0+1] over the layers + U15 / U16 'V2' (V2Engine.logits_pair), host greedy pick of each real row.
                          n, regime = H.round_plan(p0, 2 if d1 is not None else 1): n=1 when d1 is None or the plan says so (position cap, the dense / sparse
                          boundary 2051: p0 = 2050 is a dense n=1 round); a d1 given to an n=1 round is dropped (counters model.d1_dropped_plan).
                          "match" = "accepted" = the recorded comparison d1 == a0 (n=2 only).
                          a0 = argmax of row 0 (the token after t0). accepted = (n == 2 and d1 == a0) is the COMPARISON result. The commit is accepted
                          (V2Engine.commit(True): GDN roles swap) iff n == 2 and (accepted or force_accept); force_accept = teacher-forced timing run (PREREG 3.2): the round
                          never takes the reject path, tokens = [d1, a1] although d1 != a0 (returned key committed_accept says what was committed, accepted stays the comparison).
                          committed tokens: [a0] when rejected or n=1, [d1, a1] when committed accepted. The last committed token is the next t0, p_next = p0 + len(tokens).
                          Returns {"n", "regime", "accepted", "committed_accept", "tokens", "argmax": [a0, a1 | None (n=1: row 1 is padding)], "top2": [[i0, i1] per real row],
                          "p_next", "t_done_ns" (time.perf_counter_ns() after pick + commit, the point where the next round can start), "logits" (f32 [2, V] host)}.
  decode_t1(t, p) -> int  sealed Engine.decode (E:1404, T=1, merged sealed path) + pick: the reference / arm A of an IN-PROCESS comparison. Only valid in a request that
                          never ran a V2 round (Engine.decode needs pos == request position; V2 rounds do not advance it) and with every GDN role at the persistent slot.
  counters                the V2Engine counters dict (same object): nonfinite_rows / nonfinite_pad_rows (REAL counts: logits rows after every round; with probe_layers also the
                          output rows of every layer), commits {accepted, rejected} (V2Engine.commit: an n=1 round and a rejected round both count as "rejected"), pair_calls,
                          pair_paths, conforms, u5_calls, u14_calls, kern_calls ... plus counters["model"]: rounds_n1 / rounds_n2, prefills, t1_decodes, forced_accepts,
                          d1_dropped_plan, picks, round_ns_sum. reset_counters() resets both.
  snapshot(p_next, layers=None) -> {layer: V2Engine.snapshot_state dict}   the R-M3 state list of every layer (one D2H of the GDN ssm / conv caches for all GDN layers)

Chained device path: with merged=True and no injection every layer is V2Engine._merged_v2 and the device output of a layer is the device input of the next layer
(the sealed Engine.prefill / decode chain the same way, E:1388-1391, 1411-1413); V2Engine.decode_pair would D2H after every layer (mtp_v2_engine.py decode_pair:
`rt.to_host(self._merged_v2(...))`) and add ~40 syncs to a round that the sealed T=1 step does not have. The bookkeeping decode_pair does on that path (conform counts of the
open phase, pair_calls, pair_paths, the round table commit() checks) is repeated here. The PLE layer pulls its input to the host as the sealed _ple does (E:1220-1230).
`probe_layers` (default False; the G3 gate sets True) adds one D2H per layer to count non-finite output rows. merged=False runs V2Engine.decode_pair per layer (host chained).
The round runs inside Runtime.phase("decode", ...) like Engine.decode (E:1404-1419): T105_PHASE_LITE applies to the phase name "decode" (no cache-directory walk per round).

MTP layer (TASK-172 slice 2, PREREG_slice2_DRAFT.md; engine/mtp_v2_mtp.py MtpLayer): V2Model(..., mtp='off' | 'shadow' | 'live', mtp_merged=True, mtp_chain='host', mtp_faults=(), ignore_eos=True)
  mtp='off' (default): nothing below exists; every method behaves and returns exactly as before (no MtpLayer is built, no extra key in counters / round dict).
  mtp != 'off': load() also loads the MTP layer (MtpLayer.load); start_request() resets its host bookkeeping; prefill() uses MtpLayer.prefill (sealed chunk loop + MTP prompt fill) and then drafts
                the first MTP row L-1 from (hh[L-1], g0) -> pending draft (prefill(ids, first_draft=False) skips it); verify_round(...) additionally returns "h" (host bf16 [2, 8192], the main stream
                after layer 39, one D2H per round after logits_pair) and, after commit, updates the MTP state and makes the next pending draft:
                  accepted n=2 (committed_accept): hole fill row p0 (hc = h[0], token = d1) THEN draft row p0+1 (hc = h[1], token = a1);  rejected / n=1: draft row p0 (hc = h[0], token = a0)
                  (mtp_v2_mtp.mtp_round_rows). r["mtp"] = {"draft", "top2", "row", "hole_row", "hc_row", "tok", "draft_ns", "hole_ns", "skipped", "cmp"} (data of every pair used), r["t_verify_done_ns"] = the
                  old t_done_ns point (after pick + commit), r["t_done_ns"] = after the MTP update (the point where the next round can start).
  d1 argument: None = n=1 round, int = the caller's draft (oracle / injected, honoured in every mode), V2Model.PENDING = the model's own pending draft (live only; raises when there is none, or when it
                belongs to another t0 / p0). 'shadow': the caller's d1 drives verify, the pending draft is only compared with the round's a0 (would-be acceptance: counters["mtp"]["shadow"] checked / match
                (+ _n2), r["mtp"]["cmp"] = {"draft", "a0", "match"}); outputs are those of mtp='off' with the same d1. 'live': PENDING drives verify.
  verify_round(..., draft_next=True, remaining_after=None): draft_next=False (or remaining_after == 0, or EOS in tokens with ignore_eos=False) skips the hole fill and the next draft (last round of a request).
                ignore_eos=True (default, DEC-089 section 3 fixed-N timing): an EOS among the committed tokens never stops the draft chain; r["eos_in_tokens"] reports it either way.
  set_mtp(mode): switch off / shadow / live between requests of a model that was built with mtp != 'off' (the OFF arm of an ON / OFF comparison inside one process).
  decode_t1 raises while mtp != 'off' (the sealed decode would leave the MTP rows unfilled). mtp_snapshot(p_next) = MtpLayer.snapshot.
Nothing here has run on the NPU. A simulator run is not evidence for the NPU path (KN-002, KN-006).
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mtp_v2_engine as V2E  # noqa: E402  (no torch / furiosa at module level)
import mtp_v2_host as H  # noqa: E402
import mtp_v2_mtp as M  # noqa: E402  (MTP layer runtime; no torch / furiosa at module level)

E = H.eng  # the sealed engine module
S = E.S
TOPK = 64  # bench/serve_bench.py:82, engine/sampling.py:27 (the sealed pick)
MTP_MODES = ("off", "shadow", "live")


class _Pending:
    """Sentinel for verify_round(d1=PENDING): use the model's own pending MTP draft (mtp='live')."""

    def __repr__(self) -> str:
        return "PENDING"


PENDING = _Pending()
MODEL_KEYS = ("rounds_n1", "rounds_n2", "prefills", "t1_decodes", "forced_accepts", "d1_dropped_plan", "picks", "round_ns_sum")


class V2Model:
    def __init__(self, rt, sdk_layout: str, snapshot: str, variant: str = "r", merged: bool = True, *, layers=None, r1s: str = "view", gdn: str = "u5x2",
                 mtp: str = "off", mtp_merged: bool = True, mtp_chain: str = "host", mtp_faults=(), mtp_strict: bool = True, mtp_log: bool = False, ignore_eos: bool = True):
        if mtp not in MTP_MODES:
            raise ValueError(f"mtp {mtp!r}: one of {MTP_MODES}")
        self.rt, self.torch = rt, rt.torch
        self.layers = tuple(range(S.NUM_LAYERS)) if layers is None else tuple(sorted({int(l) for l in layers}))
        self.v2 = V2E.V2Engine(rt, self.layers, sdk_layout, snapshot, variant=variant, merged=bool(merged), r1s=r1s, gdn=gdn)
        self.v2.window_probe = False  # no D2H of tail_k per attention layer (timing); the G3 driver switches it on
        self.e = self.v2.eng
        self.probe_layers = False
        self._pos: int | None = None  # position of the next t0 (set by prefill / verify_round / decode_t1)
        self.mtp_mode = mtp
        self.ignore_eos = bool(ignore_eos)
        self.mtp = None if mtp == "off" else M.MtpLayer(self.e, merged=mtp_merged, chain=mtp_chain, faults=mtp_faults, strict=mtp_strict, log=mtp_log)
        self._pending = None  # (draft token, p_next = position of the t0 it is for, tok = that t0, row = MTP row it came from)
        self.reset_counters()

    # ------------------------------------------------------------------ counters
    @property
    def counters(self) -> dict:
        return self.v2.counters

    def reset_counters(self) -> None:
        self.v2.reset_counters()
        self.v2.counters["model"] = dict.fromkeys(MODEL_KEYS, 0)
        if self.mtp is not None:
            self.v2.counters["mtp"] = self.mtp.reset_counters()  # the same dict object as MtpLayer.counters

    # ------------------------------------------------------------------ lifecycle
    def load(self) -> None:
        self.v2.load()
        if self.mtp is not None:
            self.mtp.load()

    def start_request(self) -> None:
        self.v2.start_request()
        self._pos = None
        if self.mtp is not None:
            self.mtp.start_request()
            self._pending = None

    def set_mtp(self, mode: str) -> None:
        """off | shadow | live between requests; 'shadow' / 'live' need a model constructed with mtp != 'off' (the MTP layer must be loaded)."""
        if mode not in MTP_MODES:
            raise ValueError(f"mtp {mode!r}: one of {MTP_MODES}")
        if mode != "off" and self.mtp is None:
            raise RuntimeError("set_mtp: the model was constructed with mtp='off' (no MTP layer loaded)")
        self._pos, self._pending = None, None
        self.mtp_mode = mode

    def close(self) -> None:
        self.v2.close()

    # ------------------------------------------------------------------ greedy pick (the sealed one)
    def _pick(self, row):
        """row = f32 logits [V]; SB:504-505 / sampling.greedy: int(torch.topk(lg, 64)[1][0]). Returns (token, [rank 0, rank 1] token ids)."""
        idx = self.torch.topk(row, TOPK)[1]
        self.counters["model"]["picks"] += 1
        return int(idx[0]), [int(idx[0]), int(idx[1])]

    # ------------------------------------------------------------------ prefill / T=1
    def prefill(self, ids: list[int], first_draft: bool = True) -> int:
        if self.mtp_mode != "off":
            ids = [int(i) for i in ids]
            lg = self.mtp.prefill(ids)  # sealed chunk loop + MTP prompt fill (rows 0..L-2)
            self._pos = len(ids)
            self.counters["model"]["prefills"] += 1
            g0 = self._pick(lg)[0]
            self._pending = None
            if first_draft:
                d = self.mtp.draft(len(ids) - 1, self.mtp.last_hc, g0, src={"prefill_row": len(ids) - 1, "token": "g0"})  # first draft = MTP row L-1 = (hc39[L-1], g0)
                self._pending = (d.token, len(ids), g0, len(ids) - 1)
            return g0
        lg = self.e.prefill([int(i) for i in ids])  # E:1374: needs start_request(); one prefill per request; logits f32 [V] of the last prompt row
        self._pos = len(ids)
        self.counters["model"]["prefills"] += 1
        return self._pick(lg)[0]

    def decode_t1(self, t: int, p: int) -> int:
        if self.mtp_mode != "off":
            raise RuntimeError("decode_t1 with mtp != 'off': the sealed decode would leave the MTP rows unfilled; set_mtp('off') and start a new request")
        v2 = self.v2
        stray = [l for l in v2.roles.layers if v2.roles.current(l) != S.gdn_slot(l)]
        if stray:
            raise RuntimeError(f"decode_t1: the confirmed GDN state of layers {stray[:4]}... is in the partner slot (odd number of committed accepted rounds); the sealed decode "
                               f"reads the persistent slot (E:1251); run it as its own request")
        lg = self.e.decode(int(t), int(p))  # E:1404: raises when p != the request position
        self._pos = p + 1
        self.counters["model"]["t1_decodes"] += 1
        return self._pick(lg)[0]

    # ------------------------------------------------------------------ V2 round
    def _layers(self, h, p0: int, n: int, ids):
        """The 40 (or the loaded) layers of one round. Merged: device chained _merged_v2 + the bookkeeping of V2Engine.decode_pair; else decode_pair per layer."""
        v2, rt, torch = self.v2, self.rt, self.torch
        c = v2.counters
        chained = v2.merged and not v2.inject  # E:1117-1120: the merged groups run only without capture / injection
        ph = rt.cur
        for l in self.layers:
            if chained:
                cf0 = ph.conforms
                h = v2._merged_v2(l, h, p0, n, ids, self.e.w[l])
                c["conforms"][V2E.layer_kind(l)] += ph.conforms - cf0
                c["pair_calls"][f"n{n}"] += 1
                c["pair_paths"]["merged"] += 1
                v2._round[l] = n  # the table commit(True) checks (mtp_v2_engine.py commit)
                if self.probe_layers:
                    hh = E.fit(rt.to_host(h), (2, 8192))
                    bad = ~torch.isfinite(hh.float()).all(dim=1)
                    c["nonfinite_rows"] += int(bad.sum())
                    if n == 1:
                        c["nonfinite_pad_rows"] += int(bad[1])
            else:
                h = v2.decode_pair(l, h, p0, n, ids)  # counts everything itself, host output
        return h

    def verify_round(self, t0: int, d1, p0: int, force_accept: bool = False, *, draft_next: bool = True, remaining_after: int | None = None) -> dict:
        v2, rt, torch, e = self.v2, self.rt, self.torch, self.e
        mtp_on = self.mtp_mode != "off"
        pend = None
        if mtp_on:
            pend = self._pending
            if pend is not None and (pend[1] != p0 or pend[2] != int(t0)):
                self.mtp.counters["shadow"]["stale"] += 1
                pend = None
            self._pending = None
        if d1 is PENDING:
            if self.mtp_mode != "live":
                raise ValueError("d1=PENDING needs mtp='live'")
            if pend is None:
                raise RuntimeError(f"d1=PENDING: no pending MTP draft for t0={t0} at p0={p0}")
            d1 = pend[0]
        if self._pos is not None and p0 != self._pos:
            raise RuntimeError(f"verify_round: p0={p0} != the next position of the request {self._pos}")
        n, regime = H.round_plan(p0, 2 if d1 is not None else 1)
        mc = v2.counters["model"]
        if d1 is not None and n == 1:
            mc["d1_dropped_plan"] += 1
        id_list = [int(t0), int(d1) if n == 2 else int(t0)]
        h = e.embed.rows(id_list).repeat(1, 4).contiguous()  # U1 + the 4-stream repeat, as Engine.decode (E:1411-1412) for two rows
        ids = torch.tensor(id_list, dtype=torch.long)
        t_start = time.perf_counter_ns()
        with rt.phase("decode", pos=p0, n=n, v2=1):
            h = self._layers(h, p0, n, ids)
            lg = v2.logits_pair(h)  # U15 + U16 'V2' (counts non-finite logits rows), f32 host [2, V]
            hh = E.fit(rt.to_host(h), (2, 8192)).clone() if mtp_on else None  # R_last: the main stream after layer 39 (hc39 of the round's rows), one D2H
        picks = [self._pick(lg[r]) for r in range(n)]
        a = [p[0] for p in picks]
        accepted = n == 2 and int(d1) == a[0]
        commit_acc = n == 2 and (accepted or bool(force_accept))
        if commit_acc and not accepted:
            mc["forced_accepts"] += 1
        v2.commit(commit_acc)
        tokens = [int(d1), a[1]] if commit_acc else [a[0]]
        eos_stop = False
        if mtp_on and not self.ignore_eos and S.EOS in tokens:  # the request ends at the first EOS: a token behind it (a1 of an accepted round) is dropped
            tokens, eos_stop = tokens[:tokens.index(S.EOS) + 1], True
        p_next = p0 + len(tokens)
        self._pos = p_next
        mc[f"rounds_n{n}"] += 1
        t_done = time.perf_counter_ns()
        mc["round_ns_sum"] += t_done - t_start
        r = {"n": n, "regime": regime, "accepted": accepted, "match": accepted, "committed_accept": commit_acc, "tokens": tokens, "argmax": [a[0], a[1] if n == 2 else None],
             "top2": [p[1] for p in picks], "p_next": p_next, "t_done_ns": t_done, "logits": lg}
        if mtp_on:
            r["h"] = hh
            r["t_verify_done_ns"] = t_done
            r["eos_in_tokens"] = S.EOS in tokens
            r["eos_stop"] = eos_stop
            if eos_stop:
                self.mtp.counters["mtp_eos_stops"] += 1
            cmp = None
            if pend is not None:  # would-be acceptance: the draft made for position p0 + 1 against the round's own pick of that position
                sh = self.mtp.counters["shadow"]
                cmp = {"draft": pend[0], "a0": a[0], "match": pend[0] == a[0]}
                sh["checked"] += 1
                sh["match"] += int(cmp["match"])
                if n == 2:
                    sh["checked_n2"] += 1
                    sh["match_n2"] += int(cmp["match"])
            more = draft_next and (remaining_after is None or remaining_after > 0) and (self.ignore_eos or not r["eos_in_tokens"])
            self._mtp_update(r, int(d1) if (n == 2 and d1 is not None) else None, p0, more, cmp)
            r["t_done_ns"] = time.perf_counter_ns()
        return r

    def _mtp_update(self, r: dict, d1, p0: int, more: bool, cmp) -> None:
        """MTP state after a committed round (module docstring): [hole fill row p0, THEN] draft; sets the pending draft for the next round (p_next, tokens[-1])."""
        mt, h, toks, acc = self.mtp, r["h"], r["tokens"], r["committed_accept"]
        rr = M.mtp_round_rows(p0, acc)
        out = {"draft": None, "top2": None, "row": None, "hole_row": None, "hc_row": None, "tok": None, "draft_ns": 0, "hole_ns": 0, "skipped": not more, "cmp": cmp}
        r["mtp"] = out
        if not more:
            return
        fa, fc = mt.faults, mt.counters["faults_applied"]
        hc_row, tok = rr["hc_row"], toks[-1]
        if "accept_hc_row0" in fa and acc:
            hc_row = 0
            fc["accept_hc_row0"] += 1
        if "reject_tok_d1" in fa and not acc and d1 is not None:
            tok = d1
            fc["reject_tok_d1"] += 1
        hole = acc and "skip_hole_fill" not in fa
        if acc and not hole:
            fc["skip_hole_fill"] += 1
        swap = hole and "swap_fill_draft" in fa
        if swap:
            fc["swap_fill_draft"] += 1

        def do_hole():
            out["hole_row"] = rr["hole_row"]
            out["hole_ns"] = mt.fill_row(rr["hole_row"], h[rr["hole_hc_row"]:rr["hole_hc_row"] + 1], toks[rr["hole_tok_index"]], src={"round_p0": p0, "h_row": rr["hole_hc_row"], "token": "d1"})

        if hole and not swap:
            do_hole()
        d = mt.draft(rr["draft_row"], h[hc_row:hc_row + 1], tok, src={"round_p0": p0, "h_row": hc_row, "token": "a1" if acc else "a0"})
        if swap:
            do_hole()
        out.update({"draft": d.token, "top2": d.top2, "row": rr["draft_row"], "hc_row": hc_row, "tok": tok, "draft_ns": d.ns})
        self._pending = (d.token, r["p_next"], toks[-1], rr["draft_row"])

    def mtp_snapshot(self, p_next: int) -> dict:
        """MtpLayer.snapshot: the MTP state list (tail prefix, complete ck rows, KV slots 1..p_next) for I-M / R-M3."""
        if self.mtp is None:
            raise RuntimeError("mtp_snapshot: the model was constructed with mtp='off'")
        return self.mtp.snapshot(p_next)

    # ------------------------------------------------------------------ R-M3 state list
    def snapshot(self, p_next: int, layers=None) -> dict:
        """V2Engine.snapshot_state of every layer (v3 section 2 R-M3 list for the next confirmed position p_next). The GDN ssm / conv caches (95 slots, ~200 MB f32) are copied
        to the host ONCE for all GDN layers instead of once per layer; the PLE layer and the attention layers use V2Engine.snapshot_state itself."""
        v2, rt, e = self.v2, self.rt, self.e
        ssm_h = conv_h = None
        out: dict = {}
        for l in (self.layers if layers is None else layers):
            if S.is_attention(l) or l == S.PLE_LAYER:
                out[l] = v2.snapshot_state(l, p_next)
                continue
            if ssm_h is None:
                ssm_h, conv_h = rt.to_host(e.st["ssm"].t), rt.to_host(e.st["conv"].t)
            cur = v2.roles.current(l) if l in v2.roles.layers else S.gdn_slot(l)
            out[l] = {"gdn_ssm": ssm_h[cur].clone(), "gdn_conv": conv_h[cur].clone()}
        return out
