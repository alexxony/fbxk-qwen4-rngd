"""CPU-only B4 projection, compressed-key and grouped-query attention cases."""
import torch

from fixtures import BASES, POS, indices
from geometry import A, BATCH, BT, DIX, GC, GP, GROUP, K, NB, RE

_BF = torch.bfloat16
_D, _HQ, _HKV, _DH = 2048, 16, 2, 256


def _signs(gen, *shape):
    return torch.randint(2, shape, generator=gen, dtype=torch.int8).mul_(2).sub_(1).to(_BF)


def _projection(heads, width, gen):
    # Orthogonal dense rows let us vary the signs independently in every head
    # while keeping dot products dyadic and each projected RMS a power of two.
    basis = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=_BF)
    basis = basis.repeat(1, _D // BATCH) * _signs(gen, _D)
    x = basis * torch.tensor([4, 8, 16, 32], dtype=_BF)[:, None] / _D
    code = _signs(gen, heads, width, BATCH)
    # One live component per NeoX pair avoids a rounding-sensitive sum.
    # Replacing four other unit magnitudes by 3 restores the 32 missing squares.
    code[:, :32:2] = 0
    code[:, 33:64:2] = 0
    code[:, 64:68] *= 3
    code[1::2] *= 2
    weight = code.reshape(-1, BATCH) @ basis
    raw = (x @ weight.T).reshape(BATCH, heads, width)
    gains = torch.tensor([-0.5, 1, 3], dtype=_BF)
    col = torch.arange(width)
    return x, weight, raw, gains[col % 3], gains[(col + 1) % 3]


def _rope(positions):
    # Keep FP32 angles, but avoid vector pow and FP32 trig at BF16 rounding boundaries.
    freq = torch.tensor([10000.0 ** (-i / 32) for i in range(32)], dtype=torch.float32)
    angle = (torch.as_tensor(positions, dtype=torch.float32)[:, None] * freq).double()
    c, s = angle.cos().to(_BF), angle.sin().to(_BF)
    return torch.stack((c, -s, s, c), -1).reshape(-1, 32, 2, 2)


def _norm_rotate(raw, weight, table):
    x = raw.double()
    norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    y = (norm * (1 + weight.double())).to(_BF)
    a, b = y[..., :64].double().chunk(2, -1)
    c = table[:, None, :, 0, 0].double()
    s = table[:, None, :, 1, 0].double()
    y[..., :32], y[..., 32:64] = a * c - b * s, b * c + a * s
    return y


def _guard(rows, *shape):
    # Nonzero sentinels on both sides of every scatter, including scratch rows.
    pool = torch.empty(rows, *shape, dtype=_BF)
    pool.view(rows, -1)[:] = (torch.arange(rows, dtype=torch.int32) % 127 + 32)[:, None]
    pool.view(rows, -1)[:, 1::2].neg_()
    return pool


def _u8():
    # Per chip: eight (query, gate) head pairs followed by one key and one value.
    x, w, raw, qn, kn = _projection(2 * (_HQ + _HKV), _DH, torch.Generator().manual_seed(15808))
    chips = raw.view(BATCH, _HKV, -1, _DH)
    query = chips[:, :, :-2:2].reshape(BATCH, _HQ, _DH)
    gate = chips[:, :, 1:-2:2].reshape(BATCH, -1).contiguous()
    rows = _rope(POS)
    # Hash the full device input. A wrong gather reads a finite value outside [-1, 1].
    rope = torch.full((RE, *rows.shape[1:]), 2.0, dtype=rows.dtype)
    rope[list(POS)] = rows
    pos3 = torch.tensor(POS, dtype=torch.int32).repeat(3, 1)
    q = _norm_rotate(query, qn, rows)
    k = _norm_rotate(chips[:, :, -2], kn, rows)
    kc = _guard(NB, 1, _HKV, _DH)
    vc = -kc
    kc_out, vc_out = kc.clone(), vc.clone()
    for b, (base, pos) in enumerate(zip(BASES, POS)):
        dst = base + pos + 1
        kc_out[dst, 0] = k[b]
        vc_out[dst, 0] = chips[b, :, -1]
    args = (x, w, qn, kn, rope, pos3, kc, vc, indices()['kv_scatter_index'].view(1, BATCH))
    return args, {'out0': q.flatten(1), 'out1': gate, 'mut__k_cache': kc_out, 'mut__v_cache': vc_out}


def _u9b():
    gen = torch.Generator().manual_seed(15809)
    x, w, raw, qn, kn = _projection(5, DIX, gen)
    rq = _rope(POS)
    rg = _rope([p - p % GROUP for p in POS] + [0])
    q = _norm_rotate(raw[:, :-1], qn, rq)
    tail = torch.zeros(BT, DIX, dtype=_BF)
    ck = _guard(GP, DIX)
    ck_out = ck.clone()
    ck_out[-1].zero_()  # shared all-zero group replaces the last trash row
    tail_out = torch.zeros_like(tail)
    for b, pos in enumerate(POS):
        group, used = divmod(pos, GROUP)
        new = raw[b, -1]
        start = b * GROUP
        prev = tail[start:start + used]
        if used:
            # Different historical keys; the final one keeps the padded RMS exact.
            prev[:-1] = new * _signs(gen, used - 1, DIX)
            prev[-1] = 4 * new * _signs(gen, DIX) - new - prev[:-1].sum(0)
        keys = torch.cat((prev, new[None]))
        mean = (keys.float().sum(0) / GROUP).to(_BF)
        ck_out[b * GC + group] = _norm_rotate(mean.view(1, 1, DIX), kn, rg[b:b + 1])[0, 0]
        if used + 1 < GROUP:
            tail_out[start:start + used + 1] = keys
    idx = indices()
    args = (x, w.view(5, DIX, _D), qn, kn, rq, rg, idx['slot_idx'], idx['group_idx'], idx['tail_idx'], tail, ck)
    return args, {'out0': q, 'mut__tail_pool': tail_out, 'mut__ck_pool': ck_out}


def _gqa(query, keys, values):
    # Only causal, selected tokens enter the oracle; no masked DUMMY materialization.
    q = query.double().reshape(_HKV, _HQ // _HKV, _DH)
    logits = (q @ keys.double().permute(1, 2, 0)) / (_DH ** 0.5)
    return (logits.softmax(-1) @ values.double().transpose(0, 1)).reshape(-1).to(_BF)


def _u11a():
    gen = torch.Generator().manual_seed(15811)
    query = torch.zeros(BATCH, _HQ, _DH, dtype=_BF)
    gather = torch.tensor(BASES, dtype=torch.int32)[:, None].repeat(1, A)
    mask = torch.zeros(BATCH, 1, A, dtype=torch.bool)
    kc = torch.zeros(NB, 1, _HKV, _DH, dtype=_BF)
    vc = torch.zeros_like(kc)
    out = torch.empty(BATCH, _HQ * _DH, dtype=_BF)
    head = torch.arange(_HQ)
    kv = head // (_HQ // _HKV)
    for b, (base, pos) in enumerate(zip(BASES, POS)):
        # Sample whole groups across the visible prefix, leaving holes before
        # the fixed tail columns for short rows, just as in sparse decode.
        complete, tail = divmod(pos + 1, GROUP)
        groups = torch.linspace(0, complete - 1, min(complete, K), dtype=torch.float64).long()
        prefix = (groups[:, None] * GROUP + torch.arange(GROUP)).flatten()
        suffix = torch.arange(complete * GROUP, pos + 1)
        slots = torch.cat((prefix, suffix)) + base + 1
        mask[b, 0, :prefix.numel()] = True
        mask[b, 0, K * GROUP:K * GROUP + tail] = True
        gather[b, mask[b, 0]] = slots.int()

        # Two prominent tokens per head. The scaled gap 249/128 is close to
        # log(7): nonuniform softmax, rounding to a stable 7:1 BF16 mixture.
        n = slots.numel()
        scale = 2 ** b
        query[b, head, head] = scale
        query[b, head, head + _HQ] = -scale
        first = (n - 1 - head * max(1, n // _HQ)) % n
        second = (first + 1) % n
        keys = torch.zeros(n, _HKV, _DH, dtype=_BF)
        keys[:, :, :_HQ] = -2048 / scale
        keys[:, :, _HQ:2 * _HQ] = 16 / scale
        keys[first, kv, head] = 16 / scale
        keys[second, kv, head] = -15.125 / scale
        values = _signs(gen, n, _HKV, _DH) * scale
        kc[slots, 0], vc[slots, 0] = keys, values
        kc[base, 0, :, :_HQ] = 2048  # ignoring even one masked address wins the softmax
        vc[base] = 128
        out[b] = _gqa(query[b], keys, values)
    return (query.flatten(1), gather, kc, vc, mask), {'out0': out}


def make_case(unit):
    return {'U8': _u8, 'U9b': _u9b, 'U11a': _u11a}[unit]()
