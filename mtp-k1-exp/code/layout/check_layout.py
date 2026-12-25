# Run (server, submitted by the conductor as a job, see handoff/serving/task103/run_p2_L_check.sh):
#   /root/ksh/tools/job run -n t103_p2_L_check --npu none --rss-cap 24G --task TASK-103 --timeout 30m -- bash /root/ksh/handoff/serving/task103/run_p2_L_check.sh
"""TASK-103 P2-L layout check (design P1_DESIGN_DRAFT.md v2.1 section 2.3 "변환 검증", P2-0 row; KN-002 independent reference).

Independent of convert_sdk_layout.py (nothing is imported from it): the inverse transforms below are written here from the SDK
axis tables (furiosa-kernels 2026.6.0b0 kernels/qwen3_5_moe/activation_stationary_moe.py:28-33, qwen3_5/optimized/lin_in_w16a16.py:18-21,
lin_out_w16a16.py:20, full_in_w16a16.py:19, full_out_w16a16.py:18, lm_head.py:36, mlp_w16a16.py:20-22) and use the manifest only for the
chip axis position, the output keys and the list of source keys. Reference tensors come from the HF snapshot read by this file.

Layers 0 (GDN), 1 (GDN + PLE), 3 (sparse attention) x experts 0, 77, 160, 255, plus the `shared` unit:
  (1) FP8 payload: converted up/gate/down chip pieces -> cat over chips on the manifest shard axis -> inverse reshape -> compared bit for bit
      with the HF merge of the same checkpoint tensors (transformers.core_model_loading MergeModulelist(dim=0) + Concatenate(dim=1) in
      dot_natural_key order; gate is the first half of gate_up, up the second, modeling_qwen4_moe.py:676-677,698). The HF ops are applied
      to uint8 views of the FP8 bytes (same bits, no dtype-dependent kernel). All 256 experts are compared; the 4 sampled experts are
      also reported one by one.
  (2) scales: inverse of the converted bf16 scales compared bit for bit with `HF-merged F32 weight_scale_inv .to(bfloat16)`.
  (3) BF16 projections (GDN in_proj_qkv/z/b/a, out_proj, A_log, dt_bias, conv1d, attention q/k/v/o, shared expert, router, lm_head, embed):
      chip 0 and chip 1 pieces inverted and joined, compared bit for bit with the stored checkpoint tensor.
  (4) replicated tensors: bit equal to the checkpoint tensor and chip 0 == chip 1.
  (5) manifest: sha256 of every tensor in the chip files equals the manifest value; the key set of each chip file equals the manifest's;
      manifest global_shape / shard_axis equal this file's own expectation derived from the checkpoint shapes.
The result JSON (--out) is rewritten after every check. Exit code 1 if any check failed or a step raised.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import traceback

import torch
from safetensors import safe_open

SNAPSHOT_DEFAULT = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c"
LAYOUT_DEFAULT = "/root/.cache/huggingface/ksh/t103/sdk_layout"
LP = "model.language_model.layers."

# own expectation of the shard axis position per tensor class (SDK signatures cited in the module docstring)
EXPECT_SHARD_AXIS = {
    "expert_up_weight": 1, "expert_up_scale": 1, "expert_gate_weight": 1, "expert_gate_scale": 1,
    "expert_down_weight": 3, "expert_down_scale": 2,
    "lin_in_qkvz_weight": 0, "lin_in_ba_weight": 1, "lin_in_a_log": 0, "lin_in_dt_bias": 0, "lin_out_o_proj_weight": 1,
    "full_in_qkv_weight": 0, "full_out_o_proj_weight": 1,
    "shared_expert_gate_proj_weight": 0, "shared_expert_up_weight": 0, "shared_expert_down_weight": 1,
    "lm_head_weight": 0,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    return torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


class Result:
    def __init__(self, path: str, meta: dict):
        self.path = path
        self.doc = {"meta": meta, "checks": [], "errors": [], "summary": {}}
        self.flush()

    def add(self, cid: str, ok: bool, **details) -> bool:
        self.doc["checks"].append({"id": cid, "ok": bool(ok), **details})
        self.flush()
        return bool(ok)

    def error(self, where: str, exc: BaseException) -> None:
        self.doc["errors"].append({"where": where, "error": repr(exc)[:500], "trace": traceback.format_exc()[-1500:]})
        self.flush()

    def flush(self) -> None:
        checks = self.doc["checks"]
        self.doc["summary"] = {"checks": len(checks), "failed": sum(1 for c in checks if not c["ok"]), "errors": len(self.doc["errors"]),
                               "all_pass": bool(checks) and all(c["ok"] for c in checks) and not self.doc["errors"]}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.doc, f, indent=1)
        os.replace(tmp, self.path)


class Source:
    """Checkpoint reader written for this check (HF snapshot, safetensors)."""

    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "model.safetensors.index.json")) as f:
            self.wm = json.load(f)["weight_map"]
        self.handles: dict[str, object] = {}
        self.stack: contextlib.ExitStack | None = None

    @contextlib.contextmanager
    def session(self):
        with contextlib.ExitStack() as st:
            self.stack, self.handles = st, {}
            try:
                yield self
            finally:
                self.handles = {}
                self.stack = None

    def get(self, key: str) -> torch.Tensor:
        p = os.path.join(self.root, self.wm[key])
        if p not in self.handles:
            self.handles[p] = self.stack.enter_context(safe_open(p, framework="pt", device="cpu"))
        return self.handles[p].get_tensor(key)

    def clone(self, key: str) -> torch.Tensor:
        return self.get(key).clone()

    def shape(self, key: str) -> tuple[int, ...]:
        with safe_open(os.path.join(self.root, self.wm[key]), framework="pt", device="cpu") as f:
            return tuple(f.get_slice(key).get_shape())


class Layout:
    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "layout_manifest.json")) as f:
            self.manifest = json.load(f)
        self.nchips = int(self.manifest["num_chips"])

    def entries(self, unit: str, chip: int | None = None) -> list[dict]:
        part = self.manifest["units"][unit]
        return [e for e in part["entries"] if chip is None or e["chip"] == chip]

    def entry(self, unit: str, out_key: str, chip: int = 0) -> dict:
        hits = [e for e in self.entries(unit, chip) if e["out_key"] == out_key]
        if len(hits) != 1:
            raise KeyError(f"{unit} chip{chip} {out_key}: {len(hits)} manifest entries")
        return hits[0]

    @contextlib.contextmanager
    def open_unit(self, unit: str):
        with contextlib.ExitStack() as st:
            fs = [st.enter_context(safe_open(os.path.join(self.root, f"{unit}_chip{c}.safetensors"), framework="pt", device="cpu"))
                  for c in range(self.nchips)]
            yield fs


def join_chips(fs, lay: Layout, unit: str, out_key: str) -> tuple[torch.Tensor, dict]:
    """cat of the chip pieces along the manifest shard axis (= SDK global array). FP8 pieces are joined as uint8 bytes (same bits)."""
    e0 = lay.entry(unit, out_key, 0)
    ax = e0["shard_axis"]
    if ax is None:
        raise ValueError(f"{out_key} is replicated")
    pieces = [fs[c].get_tensor(out_key) for c in range(lay.nchips)]
    if pieces[0].dtype == torch.float8_e4m3fn:
        pieces = [p.view(torch.uint8) for p in pieces]
    return torch.cat(pieces, dim=ax), e0


# ---------------------------------------------------------------------------------------------
# independent inverse transforms (from the SDK axis tables)
# ---------------------------------------------------------------------------------------------
def inv_expert_in(g: torch.Tensor) -> torch.Tensor:  # f8[E, Fo, Fi, GroupSizeF, DGroup, GroupSizeD] -> [E, F, D]
    E, fo, fi, gf, dg, gd = g.shape
    return g.reshape(E, fo * fi * gf, dg * gd)


def inv_expert_down(g: torch.Tensor) -> torch.Tensor:  # f8[E, DGroup, GroupSizeD, Fo, Fi, GroupSizeF] -> [E, D, F]
    E, dg, gd, fo, fi, gf = g.shape
    return g.reshape(E, dg * gd, fo * fi * gf)


def inv_scale_in(g: torch.Tensor) -> torch.Tensor:  # bf16[E, Fo, Fi, DGroup] -> [E, F/128, D/128]
    E, fo, fi, dg = g.shape
    return g.reshape(E, fo * fi, dg)


def inv_scale_down(g: torch.Tensor) -> torch.Tensor:  # bf16[E, DGroup, Fo, Fi] -> [E, D/128, F/128]
    E, dg, fo, fi = g.shape
    return g.reshape(E, dg, fo * fi)


def expected_expert_shapes(E: int, F: int, D: int, C: int, blk: int) -> dict[str, list[int]]:
    fi = F // (blk * C)
    dg = D // blk
    up = [E, C, fi, blk, dg, blk]
    return {"expert_up_weight": up, "expert_gate_weight": up, "expert_down_weight": [E, dg, blk, C, fi, blk],
            "expert_up_scale": [E, C, fi, dg], "expert_gate_scale": [E, C, fi, dg], "expert_down_scale": [E, dg, C, fi]}


# ---------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------
def check_shapes(R: Result, lay: Layout, unit: str, expect: dict[str, list[int]]) -> None:
    for cls, gshape in expect.items():
        for c in range(lay.nchips):
            hits = [e for e in lay.entries(unit, c) if e["class"] == cls]
            for e in hits:
                ok = e["global_shape"] == gshape and e["shard_axis"] == EXPECT_SHARD_AXIS[cls]
                piece = list(gshape)
                piece[EXPECT_SHARD_AXIS[cls]] = piece[EXPECT_SHARD_AXIS[cls]] // lay.nchips
                ok = ok and e["shape"] == piece
                R.add(f"{unit}/manifest_shape/{e['out_key']}/chip{c}", ok, expected_global=gshape, manifest_global=e["global_shape"],
                      expected_shard_axis=EXPECT_SHARD_AXIS[cls], manifest_shard_axis=e["shard_axis"], stored_shape=e["shape"])
            if not hits:
                R.add(f"{unit}/manifest_shape/{cls}/chip{c}", False, error="no manifest entry of this class")


def check_experts(R: Result, src: Source, lay: Layout, fs, unit: str, L: int, samples: list[int], blk: int) -> None:
    from transformers.core_model_loading import Concatenate, MergeModulelist, dot_natural_key

    C = lay.nchips
    prefix = f"{LP}{L}.mlp.experts."
    names = {}
    E = 0
    while f"{prefix}{E}.gate_proj.weight" in src.wm:
        E += 1
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for kind in ("weight", "weight_scale_inv"):
            keys = {e: f"{prefix}{e}.{proj}.{kind}" for e in range(E)}
            ordered = sorted(keys.items(), key=lambda kv: dot_natural_key(kv[1]))
            if [e for e, _ in ordered] != list(range(E)):
                raise ValueError(f"HF natural key order of {proj}.{kind} is not 0..{E - 1}")
            names[(proj, kind)] = [k for _, k in ordered]
    sp_gu = ["mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"]
    sp_d = ["mlp.experts.*.down_proj.weight"]

    def hf_merge(kind: str, as_u8: bool):
        def load(proj):
            out = []
            for k in names[(proj, kind)]:
                t = src.get(k)
                out.append(t.view(torch.uint8) if as_u8 else t)
            return out

        gate, up = load("gate_proj"), load("up_proj")
        merged = MergeModulelist(dim=0).convert({sp_gu[0]: gate, sp_gu[1]: up}, source_patterns=sp_gu, target_patterns=["mlp.experts.gate_up_proj"])
        del gate, up
        gu = Concatenate(dim=1).convert(merged, source_patterns=sp_gu, target_patterns=["mlp.experts.gate_up_proj"])["mlp.experts.gate_up_proj"]
        down = load("down_proj")
        dn = MergeModulelist(dim=0).convert({sp_d[0]: down}, source_patterns=sp_d, target_patterns=["mlp.experts.down_proj"])["mlp.experts.down_proj"]
        return gu, dn

    # --- payload
    gu, dn = hf_merge("weight", as_u8=True)  # uint8 [E, 2F, D], [E, D, F]
    F = gu.shape[1] // 2
    D = gu.shape[2]
    ref = {"gate": gu[:, :F], "up": gu[:, F:], "down": dn}
    for name in ("gate", "up", "down"):
        glob, e0 = join_chips(fs, lay, unit, f"moe.expert_{name}_weight")
        inv = (inv_expert_down(glob) if name == "down" else inv_expert_in(glob)).view(torch.uint8)
        eq_all = torch.equal(inv, ref[name])
        R.add(f"{unit}/payload/{name}/all_{E}_experts", eq_all, shape=list(inv.shape), dtype=e0["dtype"], shard_axis=e0["shard_axis"])
        for e in samples:
            R.add(f"{unit}/payload/{name}/expert{e}", torch.equal(inv[e], ref[name][e]), bytes=int(inv[e].numel()))
        del glob, inv
    del gu, dn, ref
    # --- scales
    gu, dn = hf_merge("weight_scale_inv", as_u8=False)  # f32 [E, 2F/128, D/128], [E, D/128, F/128]
    fb = gu.shape[1] // 2
    refs = {"gate": gu[:, :fb].to(torch.bfloat16), "up": gu[:, fb:].to(torch.bfloat16), "down": dn.to(torch.bfloat16)}
    exact32 = {"gate": gu[:, :fb], "up": gu[:, fb:], "down": dn}
    for name in ("gate", "up", "down"):
        glob, e0 = join_chips(fs, lay, unit, f"moe.expert_{name}_scale")
        inv = inv_scale_down(glob) if name == "down" else inv_scale_in(glob)
        eq_all = bits_equal(inv, refs[name])
        back_exact = torch.equal(inv.to(torch.float32), exact32[name])  # bf16 scale carries the F32 value exactly
        R.add(f"{unit}/scale/{name}/all_{E}_experts", eq_all, dtype=e0["dtype"], f32_value_exact=bool(back_exact), shape=list(inv.shape))
        for e in samples:
            R.add(f"{unit}/scale/{name}/expert{e}", bits_equal(inv[e], refs[name][e]))
        del glob, inv
    del gu, dn, refs, exact32
    R.add(f"{unit}/experts_geometry", True, E=E, F=F, D=D, block=blk, chips=C)


def check_bf16(R: Result, src: Source, lay: Layout, fs, unit: str, L: int) -> None:
    C = lay.nchips
    P = f"{LP}{L}."

    def cmp(cid: str, got: torch.Tensor, ref_key: str, ref: torch.Tensor | None = None) -> None:
        ref = src.get(ref_key) if ref is None else ref
        R.add(f"{unit}/bf16/{cid}", bits_equal(got, ref), shape=list(got.shape), ref=ref_key)

    # shared expert (BF16)
    for out, key, cls in (("moe.shared_expert_gate_proj_weight", "mlp.shared_expert.gate_proj.weight", 0),
                          ("moe.shared_expert_up_weight", "mlp.shared_expert.up_proj.weight", 0),
                          ("moe.shared_expert_down_weight", "mlp.shared_expert.down_proj.weight", 1)):
        g, _ = join_chips(fs, lay, unit, out)
        ref = src.get(P + key)
        got = g.reshape(ref.shape)  # [F.o,F.i,D] -> [F,D] / [D,F.o,F.i] -> [D,F]
        cmp(out, got, P + key, ref)
    # GDN
    if P + "linear_attn.in_proj_qkv.weight" in src.wm:
        r_qkv, r_z = src.get(P + "linear_attn.in_proj_qkv.weight"), src.get(P + "linear_attn.in_proj_z.weight")
        Hv = src.shape(P + "linear_attn.A_log")[0]
        Dhv = src.shape(P + "linear_attn.norm.weight")[0]
        Dconv, D = r_qkv.shape
        nv = Hv * Dhv
        nq = (Dconv - nv) // 2  # Hk * Dhk
        rq, rv = nq // C, nv // C
        g, _ = join_chips(fs, lay, unit, "lin_in.qkvz_weight")  # [C, rq*2+rv*2, D]
        qs, ks, vs, zs = [], [], [], []
        for c in range(C):
            p = g[c]
            qs.append(p[:rq]); ks.append(p[rq:2 * rq]); vs.append(p[2 * rq:2 * rq + rv]); zs.append(p[2 * rq + rv:])
        cmp("lin_in.qkvz_weight->in_proj_qkv", torch.cat([torch.cat(qs), torch.cat(ks), torch.cat(vs)]), P + "linear_attn.in_proj_qkv.weight", r_qkv)
        cmp("lin_in.qkvz_weight->in_proj_z", torch.cat(zs), P + "linear_attn.in_proj_z.weight", r_z)
        g, _ = join_chips(fs, lay, unit, "lin_in.ba_weight")  # [2, C, Hv_i, D]
        cmp("lin_in.ba_weight[0]->in_proj_b", g[0].reshape(Hv, -1), P + "linear_attn.in_proj_b.weight")
        cmp("lin_in.ba_weight[1]->in_proj_a", g[1].reshape(Hv, -1), P + "linear_attn.in_proj_a.weight")
        for out, key in (("lin_in.a_log", "linear_attn.A_log"), ("lin_in.dt_bias", "linear_attn.dt_bias")):
            g, _ = join_chips(fs, lay, unit, out)
            cmp(f"{out}->{key}", g.reshape(Hv), P + key)
        g, _ = join_chips(fs, lay, unit, "lin_out.o_proj_weight")  # [D, C, cols]
        cmp("lin_out.o_proj_weight->out_proj", g.reshape(g.shape[0], -1), P + "linear_attn.out_proj.weight")
        # conv weight: replicated, chip-major rows
        conv = fs[0].get_tensor("gdn.conv_weight")
        R.add(f"{unit}/bf16/gdn.conv_weight chip0==chip1", bits_equal(conv, fs[1].get_tensor("gdn.conv_weight")))
        Dc = Dconv // C
        cq, ck, cv = [], [], []
        for c in range(C):
            blk = conv[c * Dc:(c + 1) * Dc]
            cq.append(blk[:rq]); ck.append(blk[rq:2 * rq]); cv.append(blk[2 * rq:])
        cmp("gdn.conv_weight->conv1d.weight", torch.cat([torch.cat(cq), torch.cat(ck), torch.cat(cv)]).unsqueeze(1), P + "linear_attn.conv1d.weight")
    # attention
    if P + "self_attn.q_proj.weight" in src.wm:
        qp, kp, vp = (src.get(P + f"self_attn.{n}_proj.weight") for n in "qkv")
        rq, rk = qp.shape[0] // C, kp.shape[0] // C
        g, _ = join_chips(fs, lay, unit, "full_in.qkv_weight")  # [C, rq+2rk, D]
        qs, ks, vs = [], [], []
        for c in range(C):
            p = g[c]
            qs.append(p[:rq]); ks.append(p[rq:rq + rk]); vs.append(p[rq + rk:])
        cmp("full_in.qkv_weight->q_proj", torch.cat(qs), P + "self_attn.q_proj.weight", qp)
        cmp("full_in.qkv_weight->k_proj", torch.cat(ks), P + "self_attn.k_proj.weight", kp)
        cmp("full_in.qkv_weight->v_proj", torch.cat(vs), P + "self_attn.v_proj.weight", vp)
        g, _ = join_chips(fs, lay, unit, "full_out.o_proj_weight")  # [D, C, cols]
        cmp("full_out.o_proj_weight->o_proj", g.reshape(g.shape[0], -1), P + "self_attn.o_proj.weight")


def check_replicated(R: Result, src: Source, lay: Layout, fs, unit: str) -> None:
    """Every replicated manifest entry except the conv weight (checked in check_bf16): equals the checkpoint tensor, chip0 == chip1."""
    for e in lay.entries(unit, 0):
        if e["shard_axis"] is not None or e["class"] == "gdn_conv_weight":
            continue
        keys = e["src_keys"]
        if not (isinstance(keys, list) and len(keys) == 1):
            R.add(f"{unit}/replicated/{e['out_key']}", False, error=f"unexpected src_keys {keys}")
            continue
        t0, t1 = fs[0].get_tensor(e["out_key"]), fs[1].get_tensor(e["out_key"])
        ref = src.get(keys[0])
        R.add(f"{unit}/replicated/{e['out_key']}", bits_equal(t0, ref) and bits_equal(t0, t1), src=keys[0], dtype=e["dtype"],
              unverified=e["unverified"], basis_kind=e["basis_kind"])


def check_manifest_files(R: Result, lay: Layout, fs, unit: str) -> None:
    for c in range(lay.nchips):
        entries = lay.entries(unit, c)
        manifest_keys = {e["out_key"] for e in entries}
        file_keys = set(fs[c].keys())
        bad_sha = []
        for e in entries:
            if sha256_tensor(fs[c].get_tensor(e["out_key"])) != e["sha256"]:
                bad_sha.append(e["out_key"])
        R.add(f"{unit}/manifest_files/chip{c}", manifest_keys == file_keys and not bad_sha, tensors=len(entries),
              only_in_file=sorted(file_keys - manifest_keys)[:5], only_in_manifest=sorted(manifest_keys - file_keys)[:5], sha_mismatch=bad_sha[:5])


def run_layer(R: Result, src: Source, lay: Layout, L: int, samples: list[int], blk: int) -> None:
    unit = f"L{L:02d}"
    log(f"{unit}: checking")
    if unit not in lay.manifest["units"]:
        R.add(f"{unit}/present", False, error="unit missing from layout_manifest.json")
        return
    C = lay.nchips
    with src.session(), lay.open_unit(unit) as fs:
        # own shape expectation from the checkpoint
        g0 = src.shape(f"{LP}{L}.mlp.experts.0.gate_proj.weight")  # [F, D]
        E = 0
        while f"{LP}{L}.mlp.experts.{E}.gate_proj.weight" in src.wm:
            E += 1
        expect = expected_expert_shapes(E, g0[0], g0[1], C, blk)
        P = f"{LP}{L}."
        Fs, D = src.shape(P + "mlp.shared_expert.gate_proj.weight")
        expect.update({"shared_expert_gate_proj_weight": [C, Fs // C, D], "shared_expert_up_weight": [C, Fs // C, D],
                       "shared_expert_down_weight": [D, C, Fs // C]})
        if P + "linear_attn.in_proj_qkv.weight" in src.wm:
            Dconv = src.shape(P + "linear_attn.in_proj_qkv.weight")[0]
            zdim = src.shape(P + "linear_attn.in_proj_z.weight")[0]
            Hv = src.shape(P + "linear_attn.A_log")[0]
            o_cols = src.shape(P + "linear_attn.out_proj.weight")[1]
            expect.update({"lin_in_qkvz_weight": [C, (Dconv + zdim) // C, D], "lin_in_ba_weight": [2, C, Hv // C, D],
                           "lin_in_a_log": [C, Hv // C], "lin_in_dt_bias": [C, Hv // C], "lin_out_o_proj_weight": [D, C, o_cols // C]})
        if P + "self_attn.q_proj.weight" in src.wm:
            qr = src.shape(P + "self_attn.q_proj.weight")[0]
            kr = src.shape(P + "self_attn.k_proj.weight")[0]
            oc = src.shape(P + "self_attn.o_proj.weight")[1]
            expect.update({"full_in_qkv_weight": [C, (qr + 2 * kr) // C, D], "full_out_o_proj_weight": [D, C, oc // C]})
        check_shapes(R, lay, unit, expect)
        check_experts(R, src, lay, fs, unit, L, samples, blk)
        check_bf16(R, src, lay, fs, unit, L)
        check_replicated(R, src, lay, fs, unit)
        check_manifest_files(R, lay, fs, unit)


def run_shared(R: Result, src: Source, lay: Layout) -> None:
    unit = "shared"
    log("shared: checking")
    if unit not in lay.manifest["units"]:
        R.add("shared/present", False, error="unit missing from layout_manifest.json")
        return
    C = lay.nchips
    with src.session(), lay.open_unit(unit) as fs:
        V, D = src.shape("lm_head.weight")
        check_shapes(R, lay, unit, {"lm_head_weight": [C, V // C, D]})
        g, _ = join_chips(fs, lay, unit, "lm_head.lm_head_weight")
        R.add("shared/bf16/lm_head.lm_head_weight->lm_head.weight", bits_equal(g.reshape(V, D), src.get("lm_head.weight")), shape=[V, D])
        del g
        check_replicated(R, src, lay, fs, unit)  # embed_tokens, final mixer
        check_manifest_files(R, lay, fs, unit)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="result JSON, rewritten after every check")
    ap.add_argument("--layout-dir", default=LAYOUT_DEFAULT)
    ap.add_argument("--snapshot", default=SNAPSHOT_DEFAULT)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--layers", default="0,1,3")
    ap.add_argument("--experts", default="0,77,160,255")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    layers = [int(x) for x in args.layers.split(",") if x]
    samples = [int(x) for x in args.experts.split(",") if x]

    R = Result(args.out, {"layout_dir": args.layout_dir, "snapshot": args.snapshot, "layers": layers, "experts": samples,
                          "threads": args.threads, "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    try:
        import transformers
        R.doc["meta"]["transformers"] = transformers.__version__
        lay = Layout(args.layout_dir)
        R.doc["meta"]["manifest_units_done"] = len(lay.manifest["units_done"])
        R.doc["meta"]["manifest_totals"] = lay.manifest["totals"]
        src = Source(args.snapshot)
        with open(os.path.join(args.snapshot, "config.json")) as f:
            cfg = json.load(f)
        blk = int((cfg.get("quantization_config") or {}).get("weight_block_size", [128, 128])[0])
        R.doc["meta"]["weight_block_size"] = blk
        R.flush()
    except Exception as e:  # noqa: BLE001
        R.error("setup", e)
        return 1
    for L in layers:
        try:
            run_layer(R, src, lay, L, samples, blk)
        except Exception as e:  # noqa: BLE001
            R.error(f"layer {L}", e)
    try:
        run_shared(R, src, lay)
    except Exception as e:  # noqa: BLE001
        R.error("shared", e)
    s = R.doc["summary"]
    log(f"checks {s['checks']}, failed {s['failed']}, errors {s['errors']}, all_pass {s['all_pass']}")
    return 0 if s["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
