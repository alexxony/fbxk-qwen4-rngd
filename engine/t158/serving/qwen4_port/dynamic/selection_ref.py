"""Independent CPU references for dynamic group selection and state migration."""

import torch

from fixtures import BASES, POS, indices
from geometry import A, ARENA, BATCH, BLOCK, BT, DIX, GC, GDN, GP, GROUP, K, MC, MS, NB, RE
from migration import ck_indices, gdn_indices, kv_blocks

_HQ = 4
_KV_BASE = 32785
_KV_VALID = BLOCK + 37
_CK_ROW = 2
_GDN_ROW = 1
_bf16, _f32, _i32 = torch.bfloat16, torch.float32, torch.int32


def _selection_inputs():
    q = torch.zeros((BATCH, _HQ, DIX), dtype=_bf16)
    ck = torch.full((BATCH, GC, DIX), -0.5, dtype=_bf16)
    for row, pos in enumerate(POS):
        x, y = row, DIX - 1 - row
        q[row, 0, x], q[row, 2, x] = 1, -1
        q[row, 1, y], q[row, 3, y] = row + 1, -0.5
        complete = (pos + 1) // GROUP
        ck[row, :complete, x] = 1
        ck[row, :complete, y] = 0
        # A future group and the trash row must not participate, even if they score high.
        ck[row, complete:, y] = 12

    # Row 0 has 509 groups above a cutoff shared by five groups over all
    # three blocks. A negative dot product on head 0 wins via head 2 instead.
    ck[0, :508, -1] = 2
    ck[0, [8191, 8192, 9000, 16383, 16384], 0] = -2
    ck[0, (POS[0] + 1) // GROUP - 1, -1] = 3
    # Row 1 has a different set of winners and exactly zero tail tokens.
    ck[1, 1:1023:2, -2] = 1
    ck[1, (POS[1] + 1) // GROUP - 1, -2] = 2
    host = indices()
    return (q, ck.view(GP, DIX), host['complete'], host['complete4'], host['query_counts'], host['slot_base'])


def _selection_expected(q, ck):
    # Compute mathematical scores only for visible complete groups. The host
    # operand vectors above are not used to compute the expected outputs.
    ck = ck.view(BATCH, GC, DIX)
    groups = torch.full((BATCH, K), -1, dtype=_i32)
    local = torch.zeros((BATCH, A), dtype=_i32)
    offsets = torch.arange(1, GROUP + 1, dtype=_i32)
    for row, pos in enumerate(POS):
        complete, tail = divmod(pos + 1, GROUP)
        if complete:
            dots = ck[row, :complete].float() @ q[row].float().T
            scores = dots.clamp_min_(0).sum(dim=1).mul_(DIX ** -0.5)
            # The input order is ascending group ID, so stability resolves
            # equal scores before restoring positional order for the gather.
            best = scores.argsort(descending=True, stable=True)[:K].sort().values.to(_i32)
            groups[row, :best.numel()] = best
            tokens = (GROUP * best[:, None] + offsets).flatten()
            local[row, :tokens.numel()] = tokens
        local[row, GROUP * K:GROUP * K + tail] = GROUP * complete + offsets[:tail]

    mask = (local > 0).to(_i32)
    gather = local + torch.tensor(BASES, dtype=_i32)[:, None]
    return {'out0': gather, 'out1': mask, 'out2': groups, 'out3': mask.sum(dim=1, dtype=_i32)}


def _payload(shape, dtype, origin):
    result = torch.empty(shape, dtype=dtype)
    flat = result.view(shape[0], -1)
    sign = 1 if origin > 0 else -1
    cols = torch.arange(flat.shape[1], dtype=_i32).remainder_(31).mul_(sign).add_(origin)
    flat.copy_(cols.to(dtype))
    # Encode distinct rows in base 128 using exactly representable digits.
    # Repeat the digits so every head shard distinguishes row swaps.
    row = torch.arange(shape[0], dtype=_i32)
    low = row.remainder(128).mul_(sign).add_(origin)
    mid = row.div(128, rounding_mode='floor').remainder_(128).mul_(sign).add_(origin)
    high = row.div(128**2, rounding_mode='floor').mul_(sign).add_(origin)
    flat[:, ::32].copy_(low[:, None].to(dtype))
    flat[:, 1::32].copy_(mid[:, None].to(dtype))
    flat[:, 2::32].copy_(high[:, None].to(dtype))
    return result


def _i32_vectors(pair):
    return tuple(torch.tensor(values, dtype=_i32) for values in pair)


def _copy_span(stage, pool, start, dst, size):
    result = pool.clone()
    result[dst:dst + size].copy_(stage[start:start + size])
    return result


def _first(dst):
    return torch.tensor([dst], dtype=_i32)


def _migration_kv():
    # Exercise the final partial block: normal nonzero source rows and
    # repeated DUMMY reads routed into distinct serialized scratch slots.
    _, pair = kv_blocks(_KV_BASE, _KV_VALID)
    vectors = _i32_vectors(pair)
    src, dst, count = BLOCK, _KV_BASE + BLOCK, _KV_VALID + 1 - BLOCK
    args = []
    expected = {'out0': _first(dst)}
    for name, stage_origin, pool_origin in (('k_pool', 1, -1), ('v_pool', 65, -129)):
        stage = _payload((RE, 1, 2, 256), _bf16, stage_origin)
        pool = _payload((NB, 1, 2, 256), _bf16, pool_origin)
        result = _copy_span(stage, pool, src, dst, count)
        result[ARENA:ARENA + BLOCK - count].copy_(stage[0])
        args.append((stage, pool))
        expected[f'mut__{name}'] = result
    (k_stage, k_pool), (v_stage, v_pool) = args
    return (k_stage, v_stage, k_pool, v_pool, *vectors), expected


def _migration_ck():
    vectors = _i32_vectors(ck_indices(_CK_ROW))
    ck_stage = _payload((GC, DIX), _bf16, 1)
    tail_stage = _payload((GROUP, DIX), _bf16, 65)
    ck_pool = _payload((GP, DIX), _bf16, -1)
    tail_pool = _payload((BT, DIX), _bf16, -129)
    ck_start, tail_start = _CK_ROW * GC, _CK_ROW * GROUP
    return (ck_stage, tail_stage, ck_pool, tail_pool, *vectors), {
        'out0': _first(ck_start),
        'mut__ck_pool': _copy_span(ck_stage, ck_pool, 0, ck_start, GC),
        'mut__tail_pool': _copy_span(tail_stage, tail_pool, 0, tail_start, GROUP),
    }


def _migration_gdn():
    vectors = _i32_vectors(gdn_indices(_GDN_ROW))
    ssm_stage = _payload((MS, 32, 128, 128), _f32, 1)
    conv_stage = _payload((MS, 3, 8192), _bf16, 65)
    ssm_pool = _payload((MC, 32, 128, 128), _f32, -1)
    conv_pool = _payload((MC, 3, 8192), _bf16, -129)
    dst = 1 + _GDN_ROW * GDN
    return (ssm_stage, conv_stage, ssm_pool, conv_pool, *vectors), {
        'out0': _first(dst),
        'mut__ssm_pool': _copy_span(ssm_stage, ssm_pool, 1, dst, GDN),
        'mut__conv_pool': _copy_span(conv_stage, conv_pool, 1, dst, GDN),
    }


def make_case(unit):
    if unit == 'U10b':
        args = _selection_inputs()
        return args, _selection_expected(*args[:2])
    return {'MIG_KV': _migration_kv, 'MIG_CK': _migration_ck, 'MIG_GDN': _migration_gdn}[unit]()
