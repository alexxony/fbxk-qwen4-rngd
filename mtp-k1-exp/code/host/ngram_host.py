# Selfcheck (server, submitted by the conductor; reads the snapshot with pread, CPU only, a few seconds; NOT executed by the author):
#   /root/ksh/tools/job run -n t103_ngram_selfcheck --npu none --rss-cap 24G --timeout 10m --task TASK-103 -- \
#     bash /root/ksh/handoff/serving/task103/run_ngram_selfcheck.sh
"""TASK-103 host n-gram embedding rows for the PLE unit U14 (design P1_DESIGN_DRAFT.md v2.1 section 6.2, option A-3).

What it does per call: token ids -> 16 hashed row ids (int64) -> 16 rows x 128 B FP8 read with ``os.pread`` from the snapshot shards ->
``rows.to(weight_scale.dtype) * weight_scale`` (the FP8Embedding formula, FP:468-470) -> bf16 ``[T, 2048]``.

Identity with HF (KN-002): the hash and the segment rule are not re-implemented. ``NGramHost`` builds a genuine
``Qwen4MoeTextNGramEmbedding`` object WITHOUT calling its constructor (the constructor allocates the 160M x 128 table, about 82 GB in f32),
fills the three buffers from the checkpoint, replaces ``ngram_embedding`` by a stub that returns the row ids, and calls the real HF
``forward`` (M:858-908: ``_shift_right_ignore_eos`` M:830-852, hash and ``% head_vocab + head_offset`` M:887-902). The buffers read from the
checkpoint are compared with HF's own recomputation (``_build_layer_multipliers`` M:750-773, ``_find_nth_prime_after`` M:776-793) in
``check_buffers`` so a wrong layer/seed/config fails loudly.

Per-request state (``NGramState``): the previous ``context_len = ngram_size - 1 = 2`` tokens (HF keeps them in conv-state slot 2, M:859-879) and
therefore the eos positions inside that context. A fresh request starts with ``[eos, eos]`` (M:866). HF stores ``input_ids_to_cache`` through
``update_conv_state(..., conv_kernel_size=2)``: the last 2 tokens of ``cat(previous_context, new ids)``; ``NGramState.advance`` does exactly that.

Row reads: safetensors header (8-byte little-endian length + JSON) gives ``data_offsets`` per tensor, rows are read with ``os.pread`` at
``8 + header_len + data_offsets[0] + row * 128``. No mmap (design 6.2: job RSS counts touched mmap pages). Duplicated row ids in one call are
read once. Counters ``rows_read`` / ``bytes_read`` / ``preads`` count what was actually read.

Shard order: numeric (CML:1498-1516 ``dot_natural_key``, CM:2580-2588). ``check_shard_order`` applies HF ``dot_natural_key`` to the real key names
and compares. Global row ``g`` lives in shard ``g // rows_per_shard`` at row ``g % rows_per_shard``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
import types
from dataclasses import dataclass, field

import torch
from torch import nn

NGRAM_PREFIX = "ple.ple_embedding.ngram_embedding."
_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")
FP8_ROW_DIM = 128  # ple_embed_dim 2048 / (heads_per_ngram 8 * (ngram_size 3 - 1)) = 128 (M:807)


@dataclass
class NGramState:
    """Per-request n-gram history: the previous ``context_len`` token ids (int64)."""

    eos_token_id: int
    context_len: int = 2
    prev: torch.Tensor = field(default=None)  # [context_len] int64

    def __post_init__(self):
        if self.prev is None:
            self.prev = torch.full((self.context_len,), self.eos_token_id, dtype=torch.long)  # M:866

    @property
    def eos_in_context(self) -> list[int]:
        """Positions inside the stored context whose token is eos (they start a new segment for the next token)."""
        return [i for i, t in enumerate(self.prev.tolist()) if t == self.eos_token_id]

    def copy(self) -> "NGramState":
        return NGramState(self.eos_token_id, self.context_len, self.prev.clone())

    def advance(self, ids: torch.Tensor, n_valid: int | None = None) -> None:
        """Store the last ``context_len`` tokens of ``cat(prev, ids[:n_valid])`` (HF update_conv_state, M:869-879)."""
        ids = ids.reshape(-1).long()
        if n_valid is not None:
            ids = ids[:n_valid]
        self.prev = torch.cat([self.prev, ids])[-self.context_len:].clone()


class _CtxCache:
    """Minimal cache for HF ``NGramEmbedding.forward``: serves the stored context and ignores the HF-side update (NGramState.advance owns it)."""

    def __init__(self, prev: torch.Tensor):
        self._prev = prev.reshape(1, -1)

    def get_conv_state(self, layer_idx, state_idx=0):
        assert state_idx == 2, "NGramEmbedding reads conv-state slot 2 only (M:861)"
        return self._prev

    def update_conv_state(self, *args, **kwargs):  # M:869-879: result unused by forward
        return None


class _IdStub(nn.Module):
    """Stands in for ``ngram_embedding`` (M:828): returns the ids as ``[..., 1]`` so that HF ``.flatten(-2)`` yields ``[1, T, 16]`` ids."""

    def __init__(self):
        super().__init__()
        self.weight = torch.empty(0)  # M:905-908 probes ngram_embedding.weight.device

    def forward(self, ids):
        return ids.unsqueeze(-1)


def read_header(path: str) -> tuple[dict, int]:
    """safetensors header dict and the absolute byte offset where tensor data starts."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


class NGramHost:
    def __init__(self, snapshot_dir: str, layer_idx: int = 1, config=None, scale_dtype: torch.dtype | None = None):
        """layer_idx: decoder layer holding the PLE (1). config: Qwen4MoeTextConfig (default: loaded from the snapshot)."""
        from transformers.models.qwen4_moe import modeling_qwen4_moe as M

        self.M = M
        self.dir = snapshot_dir
        self.layer_idx = layer_idx
        if config is None:
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

            config = Qwen4MoeConfig.from_pretrained(snapshot_dir).text_config
        self.config = config
        with open(os.path.join(snapshot_dir, "model.safetensors.index.json")) as f:
            wm: dict[str, str] = json.load(f)["weight_map"]
        prefix = f"model.language_model.layers.{layer_idx}.{NGRAM_PREFIX}"
        shard_keys = [k for k in wm if k.startswith(prefix + "shard_") and k.endswith(".weight")]
        if not shard_keys:
            raise KeyError(f"no n-gram shards under {prefix}")
        from transformers.core_model_loading import dot_natural_key

        shard_keys.sort(key=dot_natural_key)  # HF order (CML:1498-1516)
        numbers = [int(_SHARD_RE.search(k).group(1)) for k in shard_keys]
        if numbers != list(range(len(numbers))) or len(numbers) != config.split_ngram_parts:
            raise ValueError(f"shards {numbers[:3]}.. ({len(numbers)}) != split_ngram_parts={config.split_ngram_parts}")
        self.shard_keys = shard_keys
        self._hdr: dict[str, tuple[dict, int]] = {}
        self._fd: dict[str, int] = {}
        self.shard_loc: list[tuple[str, int]] = []  # (file path, absolute byte offset of row 0)
        rows = None
        for k in shard_keys:
            path = os.path.join(snapshot_dir, wm[k])
            if path not in self._hdr:
                self._hdr[path] = read_header(path)
            hdr, base = self._hdr[path]
            ent = hdr[k]
            if ent["dtype"] != "F8_E4M3" or len(ent["shape"]) != 2 or ent["shape"][1] != FP8_ROW_DIM:
                raise ValueError(f"{k}: dtype {ent['dtype']} shape {ent['shape']} is not F8_E4M3 [rows,{FP8_ROW_DIM}]")
            if rows is None:
                rows = ent["shape"][0]
            elif ent["shape"][0] != rows:
                raise ValueError(f"{k}: {ent['shape'][0]} rows != {rows}")
            self.shard_loc.append((path, base + ent["data_offsets"][0]))
        self.rows_per_shard = rows
        self.total_rows = rows * len(shard_keys)
        # per-layer buffers and scale, read as stored
        self.layer_multipliers = self._read_small(wm, prefix[: -len("ngram_embedding.")] + "layer_multipliers")
        self.head_vocab_sizes = self._read_small(wm, prefix[: -len("ngram_embedding.")] + "ngram_heads_vocab_sizes")
        self.head_offsets = self._read_small(wm, prefix[: -len("ngram_embedding.")] + "ngram_heads_offsets")
        self.weight_scale = self._read_small(wm, prefix + "weight_scale")
        if scale_dtype is not None:
            self.weight_scale = self.weight_scale.to(scale_dtype)
        self.eos_token_id = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        # genuine HF module object without the 82 GB table
        emb = object.__new__(M.Qwen4MoeTextNGramEmbedding)
        nn.Module.__init__(emb)
        ple_layer_index = config.ple_layer_ids.index(layer_idx + 1)  # M:1531
        emb.layer_idx = layer_idx
        emb.ngram_size = config.ngram_size
        emb.context_len = config.ngram_size - 1
        emb.heads_per_ngram = config.heads_per_ngram
        emb.ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
        emb.ple_layer_index = ple_layer_index
        emb.eos_token_id = self.eos_token_id
        emb.layer_multipliers = nn.Buffer(self.layer_multipliers.clone())
        emb.ngram_heads_vocab_sizes = nn.Buffer(self.head_vocab_sizes.clone())
        emb.ngram_heads_offsets = nn.Buffer(self.head_offsets.clone())
        emb.ngram_embedding = _IdStub()
        self._hf = emb
        # counters (real counts)
        self.rows_read = 0
        self.bytes_read = 0
        self.preads = 0
        self.calls = 0

    # ------------------------------------------------------------------ small tensors
    def _read_small(self, wm: dict, key: str) -> torch.Tensor:
        path = os.path.join(self.dir, wm[key])
        if path not in self._hdr:
            self._hdr[path] = read_header(path)
        hdr, base = self._hdr[path]
        ent = hdr[key]
        dt = {"I64": torch.int64, "BF16": torch.bfloat16, "F32": torch.float32}[ent["dtype"]]
        n0, n1 = ent["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + n0)
            buf = bytearray(f.read(n1 - n0))
        return torch.frombuffer(buf, dtype=dt).reshape(ent["shape"]).clone()

    # ------------------------------------------------------------------ hash (HF code)
    def new_state(self) -> NGramState:
        return NGramState(self.eos_token_id, self._hf.context_len)

    @torch.no_grad()
    def hash_ids(self, ids: torch.Tensor, state: NGramState) -> torch.Tensor:
        """ids [T] -> row ids [T, 16] int64 by calling HF ``Qwen4MoeTextNGramEmbedding.forward`` (M:858-908). Does not advance ``state``."""
        out = self._hf(ids.reshape(1, -1).long(), _CtxCache(state.prev))
        return out.reshape(-1, self._hf.ngram_heads)

    # ------------------------------------------------------------------ rows (pread)
    def _fd_of(self, path: str) -> int:
        fd = self._fd.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fd[path] = fd
        return fd

    @torch.no_grad()
    def read_rows(self, row_ids: torch.Tensor) -> torch.Tensor:
        """row_ids [N] int64 -> bf16 [N, 128] rows * weight_scale. Each distinct id is read once with pread."""
        flat = row_ids.reshape(-1)
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.total_rows):
            raise IndexError(f"n-gram row id outside [0, {self.total_rows})")
        uniq, inv = torch.unique(flat, return_inverse=True)
        buf = torch.empty(uniq.numel(), FP8_ROW_DIM, dtype=torch.uint8)
        view = buf.numpy()
        for i, g in enumerate(uniq.tolist()):
            s, r = divmod(g, self.rows_per_shard)
            path, off0 = self.shard_loc[s]
            data = os.pread(self._fd_of(path), FP8_ROW_DIM, off0 + r * FP8_ROW_DIM)
            if len(data) != FP8_ROW_DIM:
                raise IOError(f"short pread at shard {s} row {r}: {len(data)} bytes")
            view[i] = memoryview(data)
            self.preads += 1
            self.bytes_read += FP8_ROW_DIM
        self.rows_read += uniq.numel()
        scaled = buf.view(torch.float8_e4m3fn).to(self.weight_scale.dtype) * self.weight_scale  # FP:468-470
        return scaled[inv].reshape(*row_ids.shape, FP8_ROW_DIM)

    @torch.no_grad()
    def rows(self, ids: torch.Tensor, state: NGramState, n_valid: int | None = None, advance: bool = True) -> torch.Tensor:
        """ids [T] (padding positions already eos) -> bf16 [T, 2048]. ``n_valid`` = real tokens (state keeps only those). Advances ``state``."""
        self.calls += 1
        ids = ids.reshape(-1).long()
        row_ids = self.hash_ids(ids, state)  # [T, 16]
        emb = self.read_rows(row_ids).flatten(-2)  # [T, 16*128]
        if advance:
            state.advance(ids, n_valid)
        return emb

    def close(self) -> None:
        for fd in self._fd.values():
            os.close(fd)
        self._fd.clear()

    # ------------------------------------------------------------------ checks
    def check_buffers(self) -> dict:
        """Checkpoint buffers vs HF's own recomputation (M:750-793). Raises on mismatch."""
        M, c = self.M, self.config
        ple_idx = self._hf.ple_layer_index
        mult = M._build_layer_multipliers(c.vocab_size, c.ngram_size, ple_idx, c.seed)
        sizes, offs, tot = [], [], 0
        for h in range(self._hf.ngram_heads):
            s = M._find_nth_prime_after(c.ngram_vocab_size_base - 1, ple_idx * self._hf.ngram_heads + h + 1)
            sizes.append(s)
            offs.append(tot)
            tot += s
        ok = (torch.equal(mult, self.layer_multipliers) and torch.equal(torch.tensor(sizes), self.head_vocab_sizes)
              and torch.equal(torch.tensor(offs), self.head_offsets))
        padded = -(-tot // c.make_ngram_vocab_size_divisible_by) * c.make_ngram_vocab_size_divisible_by
        rec = {"buffers_equal_hf_recompute": bool(ok), "padded_vocab_hf": padded, "total_rows_files": self.total_rows,
               "rows_equal": padded == self.total_rows}
        if not (ok and rec["rows_equal"]):
            raise ValueError(f"n-gram buffers/table differ from HF recompute: {rec}")
        return rec

    def check_shard_order(self) -> dict:
        """HF dot_natural_key order of the real key names is shard 0..N-1 (self.shard_keys was sorted with it)."""
        from transformers.core_model_loading import dot_natural_key

        keys = sorted(self.shard_keys, key=dot_natural_key)
        nums = [int(_SHARD_RE.search(k).group(1)) for k in keys]
        ok = nums == list(range(len(nums)))
        if not ok:
            raise ValueError("HF natural order of shard keys is not 0..N-1")
        return {"shard_order_numeric": True, "n_shards": len(nums)}


def _selfcheck(snapshot: str, out_path: str | None) -> int:
    from safetensors import safe_open

    rec: dict = {"stage": "ngram_host_selfcheck", "snapshot": snapshot, "steps": {}}
    t0 = time.time()

    def flush():
        if out_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path + ".tmp", "w") as f:
                json.dump(rec, f, indent=1)
            os.replace(out_path + ".tmp", out_path)

    host = NGramHost(snapshot)
    rec["steps"]["buffers"] = host.check_buffers()
    rec["steps"]["shard_order"] = host.check_shard_order()
    flush()
    # 1. pread rows vs safetensors get_slice (P2-0: shard 0, 1, 127, 4 rows each)
    bad = 0
    n = 0
    for s in (0, 1, len(host.shard_keys) - 1):
        path, _ = host.shard_loc[s]
        with safe_open(path, framework="pt", device="cpu") as f:
            sl = f.get_slice(host.shard_keys[s])
            for r in (0, 1, host.rows_per_shard // 2, host.rows_per_shard - 1):
                ref = sl[r : r + 1].to(host.weight_scale.dtype) * host.weight_scale
                got = host.read_rows(torch.tensor([s * host.rows_per_shard + r]))[0]
                bad += int(not torch.equal(ref[0], got))
                n += 1
    rec["steps"]["pread_vs_get_slice"] = {"rows_compared": n, "mismatches": bad, "weight_scale_dtype": str(host.weight_scale.dtype), "rows_read": host.rows_read, "preads": host.preads}
    flush()
    # 2. incremental (chunk + decode, with eos inside) == one-shot HF (cache None) on the same ids
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 248000, (37,), generator=g)
    ids[11] = host.eos_token_id
    ids[30] = host.eos_token_id
    one = host._hf(ids.reshape(1, -1), None).reshape(-1, 16)  # HF forward with cache=None (initial context eos, eos)
    st = host.new_state()
    parts = [host.hash_ids(ids[:20], st)]
    st.advance(ids[:20])
    parts.append(host.hash_ids(ids[20:23], st))
    st.advance(ids[20:23])
    for t in range(23, 37):
        parts.append(host.hash_ids(ids[t : t + 1], st))
        st.advance(ids[t : t + 1])
    inc = torch.cat(parts)
    rec["steps"]["incremental_equals_oneshot"] = {"tokens": int(ids.numel()), "equal": bool(torch.equal(one, inc)), "eos_positions": [11, 30]}
    # 3. padded chunk: padding ids = eos, state advances by n_valid only
    st2 = host.new_state()
    pad = torch.full((8,), host.eos_token_id)
    pad[:5] = ids[:5]
    host.rows(pad, st2, n_valid=5)
    st3 = host.new_state()
    st3.advance(ids[:5])
    rec["steps"]["padded_chunk_state"] = {"equal": bool(torch.equal(st2.prev, st3.prev))}
    rec["passed"] = bool(bad == 0 and rec["steps"]["incremental_equals_oneshot"]["equal"] and rec["steps"]["padded_chunk_state"]["equal"])
    rec["counters"] = {"rows_read": host.rows_read, "bytes_read": host.bytes_read, "preads": host.preads, "calls": host.calls}
    rec["seconds"] = round(time.time() - t0, 2)
    flush()
    host.close()
    print(json.dumps({"passed": rec["passed"], "out": out_path}))
    return 0 if rec["passed"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--snapshot", default="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.selfcheck:
        return _selfcheck(a.snapshot, a.out)
    ap.error("nothing to do: use --selfcheck or import NGramHost")
    return 2


if __name__ == "__main__":
    sys.exit(main())
