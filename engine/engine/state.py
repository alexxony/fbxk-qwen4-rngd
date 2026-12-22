"""TASK-103 P5 engine: constants, chunk plan and request-state helpers (no furiosa / torch import).

Design (handoff/serving/task103/P1_DESIGN_DRAFT.md v2.2): section 2.2 state sizes, section 4 buckets and fixed axes, section 6.6 GDN snapshot slots,
section 3 row U22 (request state reset).

Layer map (P0_HF_READ.md section 1, same rule as runner/run_unit.py layer_type_of): decoder layer idx is full (indexed) attention iff (idx + 1) % 4 == 0,
else GDN; layer 1 additionally holds the PLE (HF M:1531 `ple_layer_ids.index(layer_idx + 1)`, golden layer_01.pt has `ple_out`).

GDN cache slots (design 6.6, one ssm/conv cache pair `Mc = 95` shared by the 30 GDN layers):
  slot 0                      placeholder (never a live slot)
  slots 1 .. 30               persistent state of GDN layer ordinal j (j = idx - idx // 4) -> slot j + 1
  slots 31 .. 94 (64 slots)   temporary per-chunk snapshots of gdn_prefill (chunk 32, P = 2048 -> Nc = 64 snapshots; the last one goes to the layer slot)
"""
from __future__ import annotations

from typing import NamedTuple

NUM_LAYERS = 40
PLE_LAYER = 1
MTP_LAYER = 40  # pseudo layer id of the MTP decoder block (sdk_layout unit MTP0, HF MtpLayerHC): an indexed-attention layer with its own caches, input stream from U17
EOS = 248044  # config eos_token_id, inputs_manifest.json eos_token_id
BUCKETS = (256, 1024, 2048)  # design 4 prefill buckets P
CHUNK = 2048  # design 4: prefill chunk
NB = 98305  # KV slots, slot 0 reserved (DUMMY), slot of position p is p + 1
RE = 98305  # RoPE table rows (C + 1)
GCAP = 24576  # compressed key rows of the indexer (design 4 fixed axes)
A_PAD = 2056  # sparse gather width (design 4)
MC = 95  # GDN cache slots
GDN_TEMP0 = 31
GDN_TEMP = 64
GDN_CHUNK = 32  # gdn_prefill chunk size (leaf.py CHUNK_SIZE, design 3 U6)
SUBCHUNK = 256  # U11b query batch B (design 3 U11b), U19 slice size
DENSE_MAX_VISIBLE = 2051  # c <= 2051: HF selection = every visible token (design 6.1)
CERTIFIED_MAX_TOKENS = 4608  # design 2.4: prompt + generated <= 4608


def is_attention(layer: int) -> bool:
    return layer == MTP_LAYER or (layer + 1) % 4 == 0


def gdn_ordinal(layer: int) -> int:
    """0..29 among the GDN layers (attention layers 3, 7, ... are skipped)."""
    if is_attention(layer):
        raise ValueError(f"layer {layer} is an attention layer")
    return layer - layer // 4


def gdn_slot(layer: int) -> int:
    return 1 + gdn_ordinal(layer)


def attn_ordinal(layer: int) -> int:
    if not is_attention(layer):
        raise ValueError(f"layer {layer} is a GDN layer")
    return layer // 4


class Chunk(NamedTuple):
    p0: int  # absolute position of the first token of the chunk
    n: int  # real tokens
    P: int  # compiled bucket (n <= P)


def bucket_for(n: int) -> int:
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"no bucket >= {n} in {BUCKETS}")


def plan_chunks(length: int) -> list[Chunk]:
    """Design 4: chunks of 2048, the last chunk (r tokens) uses b(r) = min{P >= r}; right padding."""
    if length <= 0:
        raise ValueError("empty prompt")
    out, p0 = [], 0
    while p0 < length:
        n = min(CHUNK, length - p0)
        out.append(Chunk(p0, n, bucket_for(n)))
        p0 += n
    return out


def gdn_scatter_index(layer: int, num_chunks32: int) -> list[int]:
    """scatter_index[Nc] of gdn_prefill: chunks 0..Nc-2 -> temporary slots, the last chunk -> the persistent slot of the layer (design 6.6)."""
    if num_chunks32 - 1 > GDN_TEMP:
        raise ValueError(f"Nc={num_chunks32} needs more than {GDN_TEMP} temporary slots")
    return [GDN_TEMP0 + c for c in range(num_chunks32 - 1)] + [gdn_slot(layer)]


class Phase:
    """One timed engine phase (prefill chunk, decode step, load). Filled by engine.Runtime.phase()."""

    def __init__(self, name: str, **info):
        self.name = name
        self.info = dict(info)
        self.calls: dict[str, int] = {}
        self.explicit_collectives = 0  # sum of the STATIC per-call design value of every call (execution count unverified, design 5.3)
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.conforms = 0
        self.seconds = 0.0


class RequestState:
    """Per-request host state: next position, n-gram history, PLE conv state (device tensor or None = zeros)."""

    def __init__(self, ngram_state):
        self.pos = 0
        self.ngram = ngram_state
        self.ple_state = None
        self.ids: list[int] = []
