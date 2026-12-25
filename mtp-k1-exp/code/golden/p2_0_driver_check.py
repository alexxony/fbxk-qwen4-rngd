# 실행 예(서버, 지휘가 job으로 제출): /root/ksh/tools/job run -n t103_p2_0 --npu none --rss-cap 24G --task TASK-103 --timeout 20m -- /root/ksh/env/conda_torch2606b0/bin/python <REPO>/serving/qwen4_port/golden/p2_0_driver_check.py --out /root/ksh/handoff/serving/task103/out/p2_0_driver_check.json --threads 4
"""TASK-103 P2-0: layer-streaming driver vs the full HF model, bit for bit (design P1_DESIGN_DRAFT.md section 7.3, P2-0 row).

What it checks (tiny random-initialized Qwen4MoeTextConfig, seed fixed, CPU, bf16, eager attention and eager experts):
  1. HF Qwen4MoeForCausalLM forward (reference, independent of the driver) vs stream_driver.Qwen4StreamDriver with
     ModuleWeightSource (same weights, sliced from the HF state_dict). torch.equal on: the embedding stream, every layer
     boundary hyper-connection stream, block outputs, MoE outputs, router top-k ids and weights, indexer indices, PLE
     output, mixer output and the logits. Two input lengths: one that stays in the dense regime and one that is long
     enough for the sparse indexer to drop tokens (context >= (budget//group + 1) * group).
  2. The MTP path: driver.mtp_forward vs HF MtpModel.forward_layer (HF builds MtpLayerHC itself), same weights.
  3. Controls so the check cannot pass vacuously: HF run twice must reproduce itself bit for bit; a driver run with one
     deliberately scaled weight must be detected as different; coverage counters (compared tensors, events, sparse-dropping
     queries) are counted, never fixed. Every counter below is a measured value.
The result JSON is rewritten after every step (--out). Exit code 0 only if every condition holds.

Out of scope here (separate work): the SDK layout converter and the n-gram pread comparison. SafetensorsWeightSource
(stream_driver.py) is not exercised by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_driver as sd  # noqa: E402

import transformers  # noqa: E402
from transformers.modeling_layers import MtpModel  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM  # noqa: E402


class Report:
    """Collects steps and rewrites the JSON file after each one."""

    def __init__(self, path: str):
        self.path = path
        self.doc: dict = {"task": "TASK-103", "stage": "P2-0", "steps": [], "pass": None}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.flush()

    def flush(self) -> None:
        with open(self.path, "w") as f:
            json.dump(self.doc, f, indent=1, sort_keys=False)

    def step(self, name: str, **fields) -> dict:
        rec = {"name": name, "t": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        self.doc["steps"].append(rec)
        self.flush()
        return rec


def small_config() -> Qwen4MoeTextConfig:
    """4 layers: linear, linear (PLE, idx 1), linear, indexed attention. Sizes are tiny, structure is the real one."""
    vocab = 512
    return Qwen4MoeTextConfig(
        vocab_size=vocab,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hidden_act="silu",
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        eos_token_id=vocab - 1,
        bos_token_id=vocab - 1,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8,
        seed=1234,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        num_mtp_layers=1,
    )


@torch.no_grad()
def randomize(module: torch.nn.Module, seed: int) -> None:
    """Random values for every float parameter so no path is multiplied by zero (HF init zeros the PLE conv etc.).
    A_log and dt_bias keep the HF initialization (log U(0.01, 16), ones)."""
    g = torch.Generator().manual_seed(seed)
    for name, p in module.named_parameters():
        if not p.is_floating_point() or name.endswith("A_log") or name.endswith("dt_bias"):
            continue
        if p.dim() == 1:
            std = 0.1
        elif "embed_tokens" in name:
            std = 1.0
        else:
            std = 1.0 / math.sqrt(p.shape[-1])
        p.copy_(torch.randn(p.shape, generator=g) * std)


def build_hf(config: Qwen4MoeTextConfig, seed: int):
    # Same implementation choice the driver makes (eager attention, eager experts); set before the model reads it.
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    torch.manual_seed(seed)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # like from_pretrained(dtype=bf16): float buffers built with an explicit dtype stay f32
    try:
        model = Qwen4MoeForCausalLM(config)
        mtp_model = MtpModel(model, config.num_mtp_layers)
    finally:
        torch.set_default_dtype(prev)
    randomize(model, seed)
    randomize(mtp_model.layers, seed + 1)
    return model.eval(), mtp_model.eval()


class Store:
    def __init__(self):
        self.t: dict[tuple[int, str], torch.Tensor] = {}

    def emit(self, idx: int, name: str, tensor: torch.Tensor) -> None:
        if (idx, name) in self.t:
            raise AssertionError(f"duplicate event {(idx, name)}")
        self.t[(idx, name)] = tensor.detach().clone()


def attach_hf_hooks(hf: Qwen4MoeForCausalLM, store: Store) -> list:
    handles = []
    for i, layer in enumerate(hf.model.layers):
        handles += sd.capture_layer_outputs(layer, i, store.emit)

    def embed_hook(_m, _a, out):
        store.emit(-1, "embed_raw", out)

    def mixer_hook(_m, _a, out):
        store.emit(len(hf.model.layers), "mixed", out)

    handles.append(hf.model.embed_tokens.register_forward_hook(embed_hook))
    handles.append(hf.model.hyper_connection_mixer.register_forward_hook(mixer_hook))
    return handles


@torch.no_grad()
def run_hf(hf: Qwen4MoeForCausalLM, ids: torch.Tensor) -> tuple[Store, torch.Tensor]:
    store = Store()
    handles = attach_hf_hooks(hf, store)
    try:
        logits = hf(input_ids=ids, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()
    store.t[(-1, "hc_in")] = store.t.pop((-1, "embed_raw")).repeat(1, 1, hf.config.hc_count)
    return store, logits.detach().clone()


@torch.no_grad()
def run_driver(config, source, ids: torch.Tensor) -> tuple[Store, sd.StreamOutput, sd.Qwen4StreamDriver]:
    store = Store()
    drv = sd.Qwen4StreamDriver(config, source, on_layer=store.emit)
    out = drv.forward(ids)
    return store, out, drv


def compare(a: dict, b: dict) -> dict:
    """torch.equal on every key; counts are measured from the dicts."""
    recs, n_equal = [], 0
    for key in sorted(set(a) | set(b)):
        layer, name = key
        if key not in a or key not in b:
            recs.append({"layer": layer, "name": name, "equal": False, "missing_in": "reference" if key not in a else "driver"})
            continue
        x, y = a[key], b[key]
        same_meta = x.shape == y.shape and x.dtype == y.dtype
        eq = bool(same_meta and torch.equal(x, y))
        rec = {"layer": layer, "name": name, "equal": eq, "shape": list(x.shape), "dtype": str(x.dtype)}
        if not same_meta:
            rec["driver_shape"], rec["driver_dtype"] = list(y.shape), str(y.dtype)
        elif not eq:
            rec["max_abs_diff" if x.is_floating_point() else "n_mismatch"] = (
                (x.float() - y.float()).abs().max().item() if x.is_floating_point() else int((x != y).sum())
            )
        n_equal += eq
        recs.append(rec)
    return {"n_compared": len(recs), "n_equal": n_equal, "all_equal": n_equal == len(recs) and len(recs) > 0, "tensors": recs}


def expected_keys(config) -> set:
    keys = {(-1, "hc_in"), (config.num_hidden_layers, "mixed")}
    for i, t in enumerate(config.layer_types):
        keys |= {(i, n) for n in ("hc_out", "block_out", "mlp_out", "router_topk_idx", "router_topk_w")}
        if t != "linear_attention":
            keys.add((i, "indexer_idx"))
        if (i + 1) in config.ple_layer_ids:
            keys.add((i, "ple_out"))
    return keys


def indexer_stats(idx_t: torch.Tensor, budget: int, group: int) -> dict:
    """Per query: valid KV indices vs the visible context c = t + 1 (HF select_compression_indices, M:1182-1244)."""
    T = idx_t.shape[1]
    dense_checked = dense_viol = dropping = 0
    for t in range(T):
        row = idx_t[0, t]
        valid = torch.sort(row[row >= 0]).values
        c = t + 1
        full = torch.equal(valid, torch.arange(c, dtype=valid.dtype))
        if c // group <= budget // group:  # every complete group fits the budget: selection must be dense
            dense_checked += 1
            dense_viol += int(not full)
        elif valid.numel() < c:
            dropping += 1
    return {"queries": T, "dense_regime_queries": dense_checked, "dense_equivalence_violations": dense_viol, "queries_dropping_tokens": dropping}


class PerturbedSource(sd.ModuleWeightSource):
    """Negative control: one shared-expert weight of layer 2 doubled (exact in bf16, changes every later output)."""

    def layer_state(self, idx):
        st = dict(super().layer_state(idx))
        if idx == 2:
            st["mlp.shared_expert.down_proj.weight"] = st["mlp.shared_expert.down_proj.weight"] * 2
        return st


def make_ids(config, length: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    eos = config.eos_token_id
    ids = torch.randint(0, eos, (1, length), generator=g)  # excludes eos
    ids[0, length // 2] = eos  # one eos in the middle exercises the n-gram segment rule (M:830-852)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="result JSON, rewritten after every step")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lengths", default="13,101", help="comma separated input lengths: first dense regime, then sparse regime")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    rep = Report(args.out)
    failures: list[str] = []

    config = small_config()
    budget, group = config.indexer_budget, config.indexer_compress_ratio
    lengths = [int(x) for x in args.lengths.split(",")]
    rep.step(
        "env",
        torch=torch.__version__,
        transformers=transformers.__version__,
        threads=torch.get_num_threads(),
        seed=args.seed,
        lengths=lengths,
        layer_types=config.layer_types,
        ple_layer_ids=config.ple_layer_ids,
        indexer_budget=budget,
        index_group_size=group,
        min_context_for_sparse=(budget // group + 1) * group,
        attn_implementation="eager",
        experts_implementation="eager",
    )

    t0 = time.time()
    hf, hf_mtp = build_hf(config, args.seed)
    n_params = sum(p.numel() for p in hf.parameters())
    rep.step("build_hf", seconds=round(time.time() - t0, 2), n_params=n_params,
             param_dtypes=sorted({str(p.dtype) for p in hf.parameters()}),
             hf_attn_implementation=hf.config._attn_implementation, hf_experts_implementation=hf.config._experts_implementation)

    expected = expected_keys(config)
    source = sd.ModuleWeightSource(hf, hf_mtp)
    all_stats: list[dict] = []
    total_compared = total_equal = 0
    layers_run_expected = 0
    long_hf = None

    for L in lengths:
        ids = make_ids(config, L, args.seed + L)
        tag = f"L{L}"
        try:
            t0 = time.time()
            hf1, logits1 = run_hf(hf, ids)
            hf2, logits2 = run_hf(hf, ids)
            repeat = compare(hf1.t, hf2.t)
            repeat_equal = repeat["all_equal"] and torch.equal(logits1, logits2)
            rep.step(f"{tag}_hf_repeat", seconds=round(time.time() - t0, 2), hf_reproducible=bool(repeat_equal),
                     n_compared=repeat["n_compared"], n_equal=repeat["n_equal"])
            if not repeat_equal:
                failures.append(f"{tag}: HF forward is not bit-reproducible with itself")
            keyset_ok = set(hf1.t) == expected
            if not keyset_ok:
                failures.append(f"{tag}: HF hook events differ from expected set: missing={sorted(expected - set(hf1.t))} extra={sorted(set(hf1.t) - expected)}")

            attn_layer = next(i for i, t in enumerate(config.layer_types) if t != "linear_attention")
            stats = indexer_stats(hf1.t[(attn_layer, "indexer_idx")], budget, group)
            stats["length"] = L
            all_stats.append(stats)
            if stats["dense_equivalence_violations"]:
                failures.append(f"{tag}: dense-regime indexer selection != all visible tokens ({stats['dense_equivalence_violations']} queries)")

            t0 = time.time()
            drv_store, out, drv = run_driver(config, source, ids)
            layers_run_expected += config.num_hidden_layers
            cmp_ = compare(hf1.t, drv_store.t)
            logits_equal = bool(torch.equal(logits1, out.logits)) and logits1.shape == out.logits.shape and logits1.dtype == out.logits.dtype
            driver_keyset_ok = set(drv_store.t) == expected
            total_compared += cmp_["n_compared"] + 1
            total_equal += cmp_["n_equal"] + int(logits_equal)
            rep.step(
                f"{tag}_driver_vs_hf",
                seconds=round(time.time() - t0, 2),
                all_equal=bool(cmp_["all_equal"] and logits_equal),
                logits_equal=logits_equal,
                logits_shape=list(out.logits.shape),
                logits_dtype=str(out.logits.dtype),
                logits_max_abs_diff=None if logits_equal else (logits1.float() - out.logits.float()).abs().max().item(),
                driver_event_set_matches_expected=driver_keyset_ok,
                n_compared=cmp_["n_compared"],
                n_equal=cmp_["n_equal"],
                driver_layers_run=drv.layers_run,
                indexer=stats,
                tensors=cmp_["tensors"],
            )
            if not (cmp_["all_equal"] and logits_equal):
                failures.append(f"{tag}: driver differs from HF ({cmp_['n_compared'] - cmp_['n_equal']} tensors, logits_equal={logits_equal})")
            if not driver_keyset_ok:
                failures.append(f"{tag}: driver event set != expected")
            if drv.layers_run != config.num_hidden_layers:
                failures.append(f"{tag}: driver ran {drv.layers_run} layers, expected {config.num_hidden_layers}")

            # MTP (previous hidden state = last decoder layer stream, tokens shifted by one, RoPE positions + 1)
            t0 = time.time()
            try:
                ids_m = ids[:, 1:].contiguous()
                prev_hf = hf1.t[(config.num_hidden_layers - 1, "hc_out")][:, :-1].contiguous()
                mstore_hf = Store()
                handles = sd.capture_layer_outputs(hf_mtp.layers[0].mtp_block, sd.MTP_IDX_BASE, mstore_hf.emit)
                try:
                    with torch.no_grad():
                        pos3d = (torch.arange(ids_m.shape[1]) + 1).view(1, 1, -1)
                        mixed_ref = hf_mtp.forward_layer(0, prev_hf, pos3d, None, input_ids=ids_m)
                        logits_ref = hf_mtp._project_to_logits(mixed_ref[:, -1:, :])
                finally:
                    for h in handles:
                        h.remove()
                mstore_hf.t[(sd.MTP_IDX_BASE, "mixed")] = mixed_ref.detach().clone()
                mstore_drv = Store()
                drv_m = sd.Qwen4StreamDriver(config, source, on_layer=mstore_drv.emit)
                prev_drv = out.hc_last[:, :-1].contiguous()
                with torch.no_grad():
                    mout = drv_m.mtp_forward(ids_m, prev_drv, position_offset=1, logits_to_keep=1)
                mcmp = compare(mstore_hf.t, mstore_drv.t)
                mlogits_equal = bool(torch.equal(logits_ref, mout.logits)) and logits_ref.shape == mout.logits.shape
                total_compared += mcmp["n_compared"] + 1
                total_equal += mcmp["n_equal"] + int(mlogits_equal)
                rep.step(f"{tag}_mtp", seconds=round(time.time() - t0, 2), all_equal=bool(mcmp["all_equal"] and mlogits_equal),
                         logits_equal=mlogits_equal, n_compared=mcmp["n_compared"], n_equal=mcmp["n_equal"], tensors=mcmp["tensors"])
                if not (mcmp["all_equal"] and mlogits_equal):
                    failures.append(f"{tag}: MTP driver differs from HF MtpModel.forward_layer")
            except Exception:
                tb = traceback.format_exc()
                rep.step(f"{tag}_mtp", error=tb)
                failures.append(f"{tag}: MTP step raised")

            if L == lengths[-1]:
                long_hf = (ids, logits1, hf1)
        except Exception:
            tb = traceback.format_exc()
            rep.step(f"{tag}_error", error=tb)
            failures.append(f"{tag}: step raised")

    # coverage of the two regimes (measured from HF indexer indices)
    short_ok = any(s["queries_dropping_tokens"] == 0 for s in all_stats)
    long_ok = any(s["queries_dropping_tokens"] > 0 for s in all_stats)
    rep.step("regime_coverage", dense_only_input_present=short_ok, sparse_dropping_input_present=long_ok, per_input=all_stats)
    if not (short_ok and long_ok):
        failures.append("regime coverage: need one input without dropped tokens and one with dropped tokens")

    # negative control
    try:
        if long_hf is None:
            raise RuntimeError("no long input was run")
        ids, logits_ref, hf_long_store = long_hf
        ctrl_store, ctrl_out, _ = run_driver(config, PerturbedSource(hf, hf_mtp), ids)
        detected = not torch.equal(ctrl_out.logits, logits_ref)
        first_diff_layer = next(
            (i for i in range(config.num_hidden_layers) if not torch.equal(ctrl_store.t[(i, "hc_out")], hf_long_store.t[(i, "hc_out")])),
            None,
        )
        rep.step("negative_control", perturbed="layer 2 mlp.shared_expert.down_proj.weight x2", difference_detected=bool(detected),
                 first_layer_with_different_hc_out=first_diff_layer)
        if not detected:
            failures.append("negative control not detected: the comparison is vacuous")
    except Exception:
        rep.step("negative_control", error=traceback.format_exc())
        failures.append("negative control raised")

    # coverage counters are measured, so an empty comparison cannot pass
    if total_compared == 0 or total_equal != total_compared:
        failures.append(f"compared={total_compared} equal={total_equal}")
    summary = rep.step("summary", total_compared=total_compared, total_equal=total_equal,
                       driver_layers_run_expected=layers_run_expected, failures=failures, passed=not failures)
    rep.doc["pass"] = not failures
    rep.flush()
    print(json.dumps({"passed": summary["passed"], "compared": total_compared, "equal": total_equal, "failures": failures}))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
