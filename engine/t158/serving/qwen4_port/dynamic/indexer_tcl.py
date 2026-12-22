"""B4 U10b: one global threshold per row, TASK-114 blocked compaction, leased KV bases."""
from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import bf16, i32
from furiosa.kernels.common.contract import einsum_dpe
from furiosa.kernels.common.math import reduce_sum_i32
from furiosa.kernels.common.ops import positive_mask
from furiosa.kernels.common.tensor import broadcast_to
from furiosa.kernels.common.topk_select import kth_key_radix1_impl, topk_keep_mask_impl

from spec import load_kernel_module

ix = load_kernel_module('indexer')
wide = load_kernel_module('indexer_wide')
pool = load_kernel_module('indexer_batch')


def _compact(gid, keep, B, G, Gb, K):
    # One filter over 24576 (id, flag) pairs exceeds 128 KiB even for B=1.
    # Preserve ascending order and distinguish real group 0 from zero fill.
    positive = wide._add_const_i32(gid, 1)
    parts = []
    for b in range(G.size // Gb.size):
        if b == 0:
            Gbx = Gb
        else:
            Gbx = tcl.Axis(Gb.size, name=f'Gb{b}')
        Kbx = tcl.Axis(K.size, name=f'Kb{b}')
        ids = tcl.slice(positive, G, b * Gb.size, output_axis=Gbx)
        flags = tcl.slice(keep, G, b * Gb.size, output_axis=Gbx)
        parts.append(ix._compact_ids(ids, flags, Kbx, [Gbx]))
    C = tcl.Axis((G.size // Gb.size) * K.size)
    flat: i32[B, C] = tcl.concat(parts, output_axis_at=(C, 1))
    selected = ix._compact_ids(flat, flat, K, [C])
    return wide._add_const_i32(selected, -1)


@tcl.kernel
def select_pool(q: bf16[B, Hq, Dix].broadcast(), ck_pool: bf16[Gp, Dix].broadcast(),
                complete: i32[B].broadcast(), complete4: i32[B].broadcast(),
                query_counts: i32[B].broadcast(), slot_base: i32[B].broadcast(),
                Gc: tcl.Axis, K: tcl.Axis, G: tcl.Axis, A: tcl.Axis, Gb: tcl.Axis
                ) -> (i32[B, A], i32[B, A], i32[B, K], i32[B]):
    tcl.static_assert(Gp.size == B.size * Gc.size)
    tcl.static_assert(Gc.size == G.size + 1)
    tcl.static_assert(G.size % Gb.size == 0)
    tcl.static_assert(A.size > K.size * 4 + 3)
    ck3 = tcl.reshape(ck_pool, to=[B, Gc, Dix])
    ck = tcl.slice(ck3, Gc, 0, output_axis=G)
    score = einsum_dpe(q, ck, [B, Hq, G], tcl.f32)
    values = ix._score_relu_sum(score, ix.SCORE_SCALE, [Hq])
    garange: i32[G] = tcl.arange(G, element_type=tcl.i32)
    gid: i32[B, G] = broadcast_to(garange, [B, G])
    valid = ix._valid_mask(gid, complete)
    key = ix._score_key(values, valid, ix._invert_mask(valid))
    threshold = kth_key_radix1_impl(key, K, B, G)
    keep = topk_keep_mask_impl(key, threshold, K, B, G)
    sel = _compact(gid, keep, B, G, Gb, K)
    smask = ix._valid_mask(sel, complete)
    groups = ix._and_or(sel, smask, ix._invert_mask(smask))
    Gs = tcl.Axis(ix.GROUP)
    J = tcl.Axis(ix.TAIL)
    K4 = tcl.Axis(K.size * 4)
    P = tcl.Axis(A.size - K.size * 4 - 3)
    selected: i32[B, K, Gs] = broadcast_to(sel, [B, K, Gs])
    offsets: i32[Gs] = tcl.arange(Gs, element_type=tcl.i32)
    tok = ix._token_slot(selected, offsets, smask)
    rows = tcl.reshape(tok, to=[B, K4])
    jvec: i32[J] = tcl.arange(J, element_type=tcl.i32)
    last: i32[B, J] = broadcast_to(complete4, [B, J])
    pos = ix._add_i32(last, jvec)
    tail = ix._tail_slot(pos, ix._valid_mask(pos, query_counts))
    pad: i32[B, P] = tcl.full(0, axes=[B, P], element_type=tcl.i32)
    local: i32[B, A] = tcl.concat([rows, tail, pad], output_axis_at=(A, 1))
    # A nonzero DUMMY address is not a live token.
    mask: i32[B, A] = positive_mask(local)
    count: i32[B] = reduce_sum_i32(mask, [A])
    base: i32[B, A] = broadcast_to(slot_base, [B, A])
    gather: i32[B, A] = ix._add_i32(local, base)
    return gather, mask, groups, count


def build_u10b(shape):
    p = shape.params
    bindings = pool.bind_u10b(p['B'], p['Gcap'], p['K'], p['A'])
    _, bindings['Gb'] = wide.wide_blocks(p['Gcap'], block=p['Gb'], k=p['K'])
    return select_pool.instantiate(bindings=bindings, strict=True, config=ix._cfg({'T': p['B']}))
