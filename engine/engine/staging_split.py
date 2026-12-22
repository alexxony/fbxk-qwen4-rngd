#!/usr/bin/env python3
"""TASK-109 DEC-094 Selected Approach 1, 3, 4: staging bookkeeping lite (L0), prefill layer-group split (L2), n-gram row precompute (L2b) for
batch_engine_a.BatchEngineA. No torch / furiosa import; engine.py, ngram_host.py untouched (sealed, DEC-082).

L0  staging_phases(rt, lite, S): while a staging piece runs, rt.phase is replaced (instance attribute, identity-guarded, removed afterwards) by a
    recorder with the fields of Runtime.phase (engine.py:240-270) whose cache / failure fields are null (no cache-dir walk, no failure-dir listing: the
    engine.py:244 decode treatment). Compile detection moves to --ensure, cell-boundary cache / failure checks and "no new trace after the warm-up".
L2  SPLIT_PLAN: static table, per chunk class 'P<bucket>/dense|sparse' (dense = chunk 0, U11c; sparse = p0 > 0) the layer ids where a new layer group
    starts ('cuts') and the n-gram piece size in rows ('ngram_rows', 0 = no L2b). pieces_for(n, layers, S) turns a prompt into the admission's piece
    list. SplitDriver.group runs one group: the loop body of Engine.prefill (engine.py:1385-1399) with the same calls in the same order, cut between
    layer_forward calls; group 0 also runs :1386-1389, the last group :1392-1399, where the sealed Engine._check_collectives (:1421-1432) is called ONCE
    on a phase whose explicit_collectives is the sum over the chunk's groups (its verdict lands in the last group's phase record).
L2b SplitDriver.ngram: the chunk's rows of NGramHost.rows (ngram_host.py:239-247) ahead of time, in row pieces: piece 0 runs hash_ids on the whole
    padded chunk (:243, state = the staging request's NGramState after the previous chunk's PLE layer), every piece runs read_rows on its row range
    (:244; read_rows is row-wise: each output row is its own id's bytes * weight_scale, :225-236, so the concatenation is the same bytes). During the
    PLE layer (state.PLE_LAYER) of that chunk only, e.ngram is an NgramProxy whose rows() checks ids / state / coverage, returns the concatenated rows
    and calls the ORIGINAL state.advance (:245-246); e.ngram is restored right after layer_forward (identity guard, FAIL-013).

derive(costs, ...) computes SPLIT_PLAN from the measured layer costs (load_costs: t109_m0 M2 synced per-layer ms + pre / post, M1 empty phase, t109_m5
M5 layer-1 base and n-gram share) and tau (median piece cap: dense 95, sparse 80 ms, ITL_LEVER_DESIGN_v2.md section C), assuming L0 and L2b:
  pre  = measured pre (U1 + phase entry) - empty_phase / 2 (L0 drops the entry walk; the exit walk is outside 'post');
  PLE  = M5 layer1_base, minus l2b_removable (hash_ids + read_rows + rest of rows) when L2b is on for the class;
  L2b on  <=> pre + layer 0 + full PLE layer > tau (the first piece cannot hold them); n-gram pieces of NGRAM_ROWS rows (P2048: 2 pieces);
  greedy: layers are added to the current group while its estimate stays <= tau; the last group carries post (U20 + logits) + MIGRATE_MS (the finish
  of the last chunk) and is kept even when that exceeds tau (nothing left to cut).
  Unmeasured classes: P1024/sparse = per-field linear interpolation in P between P256/sparse and P2048/sparse; P256/dense = linear extrapolation in P
  from P1024/dense and P2048/dense, clamped at 0 [estimates, no per-layer measurement].
  python3 staging_split.py --derive <m0_m0.json> <m0_m5.json>   prints the derived plan, its estimates and its sha (test_staging_split checks the
  derived plan == SPLIT_PLAN when the two files are present).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
import time
from typing import NamedTuple

TAU_MS = {"dense": 95.0, "sparse": 80.0}  # ITL_LEVER_DESIGN_v2.md section C: piece median caps (U = 150, p99 / median 1.12 dense, 1.30 sparse)
MIGRATE_MS = 3.8  # ITL_LEVER_DESIGN_v2.md section C table (migration of the finish piece)
NGRAM_ROWS = 1024  # L2b piece size (DEC-094 Selected Approach 4: P2048 -> 2 pieces of 1024)
PLAN_SOURCES = {  # sha256 of the measurement files derive() read for SPLIT_PLAN (handoff/serving/task109/out, server jobs t109_m0 / t109_m5)
    "m0_m0.json": "110b70a0320f543489474ae749e0f1111173389f0a45fed6ff123ba9e51a2679",
    "m0_m5.json": "3c0bbc85cb130bdf1de978ea1f72036e12983c4435cfaa7ce7cbcd3bc2ea6ef4",
}
# derive(load_costs(m0_m0.json, m0_m5.json)) with TAU_MS / MIGRATE_MS / NGRAM_ROWS (estimated group ms in the comments, from the same run):
SPLIT_PLAN = {
    "P1024/dense": {"cuts": [9], "ngram_rows": 0},  # [0-8] 93.6 | [9-39] + post + migrate 87.4   (1K prompt: 2 pieces)
    "P1024/sparse": {"cuts": [3, 11, 19, 27, 35], "ngram_rows": 1024},  # [estimate] n-gram 49.1 | [0-2] 49.8 | 8-layer groups 73.0-79.3 | [35-39] 71.5
    "P2048/dense": {"cuts": [4, 25], "ngram_rows": 1024},  # n-gram 2 x 44.0 | [0-3] 92.8 | [4-24] 93.7 | [25-39] + post + migrate 80.7
    "P2048/sparse": {"cuts": [1, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39], "ngram_rows": 1024},  # n-gram 2 x 48.8 | [0] 28.8 | [1-2] 74.5 | [3-6] 78.9 |
    #                                                    attention + 3 GDN 68.0-70.4 x 8 | [39] + post + migrate 62.4
    "P256/dense": {"cuts": [], "ngram_rows": 0},  # [estimate] one group 54.6
    "P256/sparse": {"cuts": [19], "ngram_rows": 0},  # [0-18] 73.1 | [19-39] + post + migrate 76.7
}


def plan_sha(plan: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(SPLIT_PLAN if plan is None else plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def class_key(ch) -> str:
    return f"P{ch.P}/{'dense' if ch.p0 == 0 else 'sparse'}"


class Piece(NamedTuple):
    """One staging piece of an admission. kind 'ngram': rows lo..hi (inclusive) of chunk ci's n-gram embedding; 'layers': layer ids lo..hi (inclusive,
    the members of e.layers in that range) of chunk ci. g = index of the piece among its chunk's pieces of the same kind; first / last of that kind."""
    kind: str
    seq: int
    ci: int
    ch: tuple
    g: int
    lo: int
    hi: int
    first: bool
    last: bool


def layer_groups(layers, cuts) -> list[list[int]]:
    """e.layers split before every cut layer id (layers above the last cut, e.g. MTP 40, stay in the last group); empty groups dropped."""
    bounds = sorted(cuts)
    out: list[list[int]] = [[] for _ in range(len(bounds) + 1)]
    for l in layers:
        out[sum(l >= b for b in bounds)].append(l)
    return [g for g in out if g]


def pieces_for(n: int, layers, S, plan: dict | None = None) -> list[Piece]:
    plan = SPLIT_PLAN if plan is None else plan
    out: list[Piece] = []
    for ci, ch in enumerate(S.plan_chunks(n)):
        ent = plan[class_key(ch)]
        rr = ent["ngram_rows"]
        if rr and S.PLE_LAYER in layers:
            rngs = [(r, min(r + rr, ch.P) - 1) for r in range(0, ch.P, rr)]
            out += [Piece("ngram", len(out) + j, ci, ch, j, lo, hi, j == 0, j == len(rngs) - 1) for j, (lo, hi) in enumerate(rngs)]
        grs = layer_groups(layers, ent["cuts"])
        out += [Piece("layers", len(out) + g, ci, ch, g, gr[0], gr[-1], g == 0, g == len(grs) - 1) for g, gr in enumerate(grs)]
    return out


# ======================================================================================================== L0 lite phase recorder
def _lite_phase(rt, S):
    @contextlib.contextmanager
    def phase(name: str, **info):
        ph = S.Phase(name, **info)
        prev, rt.cur = rt.cur, ph
        t0 = time.perf_counter()
        err = None
        try:
            yield ph
        except BaseException as e:  # noqa: BLE001 - recorded, re-raised (Runtime.phase engine.py:251-254)
            err = f"{type(e).__name__}: {str(e)[:500]}"
            rt.exceptions += 1
            raise
        finally:
            ph.seconds = round(time.perf_counter() - t0, 4)
            rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "phase": ph.name, **ph.info, "seconds": ph.seconds, "rss_hwm_gib": rt.rss_gib(),
                   "calls": dict(ph.calls), "total_calls": sum(ph.calls.values()), "explicit_collectives_static": ph.explicit_collectives,
                   "h2d_mb": round(ph.h2d_bytes / 1e6, 3), "d2h_mb": round(ph.d2h_bytes / 1e6, 3), "conforms": ph.conforms,
                   "cache_files_before": None, "cache_files_after": None, "new_failure_entries_total": None, "new_failure_entries_in_phase": None,
                   "lite": True}
            if err:
                rec["error"] = err
            rt.phases.append(rec)
            if getattr(rt, "log_path", None):
                with open(rt.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            print(json.dumps({k: rec[k] for k in ("phase", "seconds", "rss_hwm_gib", "total_calls")} | dict(ph.info), default=str), flush=True)
            rt.cur = prev
    return phase


@contextlib.contextmanager
def staging_phases(rt, lite: bool, S):
    """L0: rt.phase -> lite recorder for the duration of one staging piece (lite False: nothing changes)."""
    if not lite:
        yield
        return
    if "phase" in vars(rt):
        raise RuntimeError("rt.phase is already an instance attribute (nested staging_phases?)")
    fn = rt.phase = _lite_phase(rt, S)
    try:
        yield
    finally:
        cur = vars(rt).pop("phase", None)
        if cur is not fn:
            raise RuntimeError("rt.phase was replaced during a staging piece")


# ======================================================================================================== L2b proxy, L2 driver
class NgramProxy:
    """e.ngram during the PLE layer of one chunk: rows() serves the precomputed rows (same ids, same state object, unchanged history, every row covered),
    then calls the original state.advance; anything else goes to the real NGramHost."""

    def __init__(self, orig, pre: dict, torch):
        self._orig, self._pre, self._torch, self.used = orig, pre, torch, 0

    def rows(self, ids, state, n_valid=None, advance=True):
        p = self._pre
        flat = ids.reshape(-1).long()  # ngram_host.py:242
        bad = [why for why, b in (("second rows() call", self.used), ("another state object", state is not p["state"]),
                                  ("state history moved", not state.prev.equal(p["prev"])), ("ids differ", not flat.equal(p["ids"])),
                                  ("rows not all precomputed", p["next"] != flat.numel())) if b]
        if bad:
            raise RuntimeError(f"L2b n-gram proxy refused chunk {p['ci']}: {bad}")
        self._orig.calls += 1  # ngram_host.py:241 (the real counters: read_rows already counted its preads)
        emb = p["parts"][0] if len(p["parts"]) == 1 else self._torch.cat(p["parts"], dim=0)
        if advance:
            state.advance(flat, n_valid)  # ngram_host.py:245-246, the original NGramState.advance
        self.used += 1
        return emb

    def __getattr__(self, name):
        return getattr(self._orig, name)


class SplitDriver:
    """Pieces of one staging admission on the sealed Engine `e` (engine module `eng`): ngram(ids, pc), group(ids, pc, row_cb) -> logits of the chunk's
    last real row after its last group, else None. Order is checked (groups of a chunk in order, n-gram pieces in row order before the chunk's groups)."""

    def __init__(self, e, eng):
        self.e, self.eng = e, eng
        self.cur: dict | None = None  # chunk in progress: ci, next group, h, call, collectives of the closed groups
        self.pre: dict | None = None  # n-gram precompute of chunk pre['ci']

    def _ids_pad(self, ids, ch):
        S, torch = self.eng.S, self.e.torch
        return torch.tensor(list(ids[ch.p0:ch.p0 + ch.n]) + [S.EOS] * (ch.P - ch.n), dtype=torch.long)  # engine.py:1386

    def ngram(self, ids, pc: Piece) -> None:
        e, rt, ch = self.e, self.e.rt, pc.ch
        if self.cur is not None:
            raise RuntimeError(f"n-gram piece of chunk {pc.ci} while chunk {self.cur['ci']} is running")
        with rt.phase("prefill_ngram", chunk=pc.ci, p0=ch.p0, n=ch.n, P=ch.P, rows=[pc.lo, pc.hi]):
            if pc.first:
                st = e.req.ngram
                flat = self._ids_pad(ids, ch).reshape(-1).long()  # the ids the chunk's Call will carry, as rows() reshapes them (ngram_host.py:242)
                self.pre = {"ci": pc.ci, "ids": flat, "state": st, "prev": st.prev.clone(), "row_ids": e.ngram.hash_ids(flat, st), "parts": [], "next": 0}
            p = self.pre
            if p is None or p["ci"] != pc.ci or p["next"] != pc.lo:
                raise RuntimeError(f"n-gram piece rows {pc.lo}..{pc.hi} of chunk {pc.ci} out of order ({None if p is None else (p['ci'], p['next'])})")
            p["parts"].append(e.ngram.read_rows(p["row_ids"][pc.lo:pc.hi + 1]).flatten(-2))  # ngram_host.py:244 on a row range
            p["next"] = pc.hi + 1

    def group(self, ids, pc: Piece, row_cb=None):
        e, eng = self.e, self.eng
        rt, torch, fit, S, ch = e.rt, e.torch, eng.fit, eng.S, pc.ch
        if pc.first:
            if self.cur is not None:
                raise RuntimeError(f"chunk {pc.ci} starts while chunk {self.cur['ci']} is running")
        elif self.cur is None or self.cur["ci"] != pc.ci or self.cur["g"] != pc.g:
            raise RuntimeError(f"group {pc.g} of chunk {pc.ci} out of order ({None if self.cur is None else (self.cur['ci'], self.cur['g'])})")
        pre = self.pre if self.pre is not None and self.pre["ci"] == pc.ci else None
        members = [l for l in e.layers if pc.lo <= l <= pc.hi]
        if pre is not None and S.PLE_LAYER in members and pre["next"] != ch.P:
            raise RuntimeError(f"chunk {pc.ci}: PLE layer with n-gram rows 0..{pre['next'] - 1} of {ch.P} precomputed")
        lg = None
        with rt.phase("prefill_chunk", chunk=pc.ci, p0=ch.p0, n=ch.n, P=ch.P, group=pc.g, layers=[pc.lo, pc.hi]) as ph:  # :1385
            if pc.first:
                ids_pad = self._ids_pad(ids, ch)  # :1386
                emb = e.embed.rows(ids_pad)  # :1387 U1
                h = emb.repeat(1, 4).contiguous()  # :1388
                call = eng.Call(f"P{ch.P}", ch.P, ch.p0, ch.n, True, ids_pad)  # :1389
                self.cur = {"ci": pc.ci, "g": 0, "h": h, "call": call, "coll": 0}
            cur = self.cur
            h, call = cur["h"], cur["call"]
            for l in members:  # :1390-1391
                if pre is not None and l == S.PLE_LAYER:
                    h = self._ple_layer(l, h, call, pre)
                else:
                    h = e.layer_forward(l, h, call)
            cur["h"] = h
            if pc.last:
                hh = fit(rt.to_host(h), (ch.P, 8192))  # :1392 U20
                r = ch.n - 1  # :1393
                lg = e.logits_row(hh[r:r + 1].contiguous())  # :1395
                if row_cb is not None:  # :1396-1397
                    row_cb(ch.p0 + r, lg)
                agg = S.Phase("prefill_chunk", chunk=pc.ci, p0=ch.p0, n=ch.n, P=ch.P)
                agg.explicit_collectives = cur["coll"] + ph.explicit_collectives
                e._check_collectives(agg, True)  # :1399 over the whole chunk (sum of its groups)
                ph.info.update(agg.info)
                ph.info["collectives_summed_groups"] = pc.g + 1
                self.cur = None
                if pre is not None:
                    self.pre = None
            else:
                cur["coll"] += ph.explicit_collectives
                cur["g"] += 1
        return lg

    def _ple_layer(self, l, h, call, pre):
        e = self.e
        orig = e.ngram
        proxy = NgramProxy(orig, pre, e.torch)
        e.ngram = proxy
        try:
            h = e.layer_forward(l, h, call)
        finally:
            now = e.ngram
            e.ngram = orig
            if now is not proxy:
                raise RuntimeError("e.ngram was replaced during the PLE layer (proxy identity lost); restored the original NGramHost")
        if proxy.used != 1:
            raise RuntimeError(f"L2b proxy served {proxy.used} rows() calls in the PLE layer (expected 1)")
        return h


# ======================================================================================================== plan derivation (measured costs)
def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def load_costs(m0_path: str, m5_path: str, S) -> dict:
    """Per chunk class: pre / post / layers (ms, synced) and the PLE layer split (full = M5 base, ngram = l2b_removable)."""
    with open(m0_path, encoding="utf-8") as f:
        m0 = json.load(f)
    with open(m5_path, encoding="utf-8") as f:
        m5 = json.load(f)
    entry = m0["stages"]["M1"]["summary"]["empty_phase_ms"]["mean"] / 2
    src = {"P1024/dense": ("1024", 0), "P2048/dense": ("4352", 0), "P2048/sparse": ("4352", 1), "P256/sparse": ("4352", 2)}
    out = {}
    for key, (L, ci) in src.items():
        m2 = m0["stages"]["M2"]["lengths"][L]
        sync = [r for r in m2["runs"] if r["mode"] == "sync"]
        t5 = m5["stages"]["M5"]["lengths"][L]["table"][ci]
        out[key] = {"pre": _mean(r["chunks"][ci]["pre_ms"] for r in sync) - entry, "post": _mean(r["chunks"][ci]["post_ms"] for r in sync),
                    "layers": list(m2["table"][ci]["per_layer_sync_ms"]), "ple_full": t5["layer1_base_ms"]["mean"], "ple_ngram": t5["l2b_removable_ms"],
                    "measured": True}

    def lin(a, b, Pa, Pb, P):
        f = (P - Pa) / (Pb - Pa)
        g = lambda x, y: max(0.0, x + (y - x) * f)  # noqa: E731
        return {"pre": g(a["pre"], b["pre"]), "post": g(a["post"], b["post"]), "layers": [g(x, y) for x, y in zip(a["layers"], b["layers"])],
                "ple_full": g(a["ple_full"], b["ple_full"]), "ple_ngram": g(a["ple_ngram"], b["ple_ngram"]), "measured": False}

    out["P1024/sparse"] = lin(out["P256/sparse"], out["P2048/sparse"], 256, 2048, 1024)
    out["P256/dense"] = lin(out["P1024/dense"], out["P2048/dense"], 1024, 2048, 256)
    return out


def derive(costs: dict, S, tau: dict = TAU_MS, migrate_ms: float = MIGRATE_MS, ngram_rows: int = NGRAM_ROWS) -> tuple[dict, dict]:
    plan, est = {}, {}
    for key in sorted(costs):
        c = costs[key]
        P, path = int(key[1:].split("/")[0]), key.split("/")[1]
        T = tau[path]
        lay = list(c["layers"])
        l2b = c["pre"] + lay[0] + c["ple_full"] > T
        lay[S.PLE_LAYER] = c["ple_full"] - c["ple_ngram"] if l2b else c["ple_full"]
        groups, start, cur = [], 0, c["pre"] + lay[0]
        for l in range(1, S.NUM_LAYERS):
            if cur + lay[l] > T:
                groups.append([start, l - 1, cur])
                start, cur = l, lay[l]
            else:
                cur += lay[l]
        groups.append([start, S.NUM_LAYERS - 1, cur + c["post"] + migrate_ms])
        npc = math.ceil(P / ngram_rows) if l2b else 0
        plan[key] = {"cuts": [g[0] for g in groups[1:]], "ngram_rows": ngram_rows if l2b else 0}
        est[key] = {"groups_ms": [[g[0], g[1], round(g[2], 1)] for g in groups], "ngram_ms": [round(c["ple_ngram"] / npc, 1)] * npc if npc else [],
                    "measured": c["measured"], "tau": T, "over_tau": [[g[0], g[1]] for g in groups if g[2] > T]}
    return plan, est


def piece_cost_ms(costs: dict, S, migrate_in_last: bool = False):
    """FakeBackend time model from load_costs (s2_predict): piece -> ms (n-gram share by rows; group 0 + pre; last group + post)."""
    def cost(pc: Piece) -> float:
        c = costs[class_key(pc.ch)]
        P = pc.ch.P
        if pc.kind == "ngram":
            return c["ple_ngram"] * (pc.hi - pc.lo + 1) / P
        l2b = SPLIT_PLAN[class_key(pc.ch)]["ngram_rows"] > 0
        ms = sum((c["ple_full"] - (c["ple_ngram"] if l2b else 0.0)) if l == S.PLE_LAYER else c["layers"][l] for l in range(pc.lo, min(pc.hi, S.NUM_LAYERS - 1) + 1))
        if pc.first:
            ms += c["pre"]
        if pc.last:
            ms += c["post"] + (MIGRATE_MS if migrate_in_last else 0.0)
        return ms
    return cost


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3 or argv[0] != "--derive":
        print("usage: staging_split.py --derive <m0_m0.json> <m0_m5.json>", file=sys.stderr)
        return 2
    import os  # noqa: PLC0415
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import engine as eng  # noqa: PLC0415 - state.py through engine.py (no torch at import)

    plan, est = derive(load_costs(argv[1], argv[2], eng.S), eng.S)
    print(json.dumps({"plan": plan, "plan_sha256": plan_sha(plan), "equals_SPLIT_PLAN": plan == SPLIT_PLAN, "estimates": est}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
