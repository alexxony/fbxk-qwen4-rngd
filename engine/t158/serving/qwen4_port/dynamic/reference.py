"""Deterministic B4 diagnostic cases, not a replacement for model golden tensors."""
import ctypes
import hashlib
import json

from geometry import dynamic_params

UNITS = tuple(dynamic_params())
# Only these axes are split by the two-chip device, not arbitrary same-numel shapes.
_SPLITS = {
    ('U8', 'out0'): (4, 2, 2048), ('U8', 'out1'): (4, 2, 2048),
    ('U11a', 'out0'): (4, 2, 2048),
    ('MIG_GDN', 'mut__ssm_pool'): (121, 2, 16, 128, 128),
}


def make_case(unit):
    if unit not in UNITS:
        raise ValueError(f'unsupported unit {unit}')
    if unit in ('U8', 'U9b', 'U11a'):
        from projection_ref import make_case as build
    else:
        from selection_ref import make_case as build
    return build(unit)


def describe(tensors):
    result = {}
    for name, tensor in sorted(tensors.items()):
        if tensor.device.type != 'cpu' or not tensor.is_contiguous() or not tensor.numel():
            raise ValueError(f'{name}: expected contiguous nonempty host data')
        buf = (ctypes.c_ubyte * tensor.nbytes).from_address(tensor.data_ptr())
        result[name] = {'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
                        'sha256': hashlib.sha256(buf).hexdigest()}
    return result


def fingerprint(tensors):
    return hashlib.sha256(json.dumps(describe(tensors), sort_keys=True).encode()).hexdigest()


def compare(unit, actual, expected):
    """Deliberately exact diagnostic fixtures. Check full mutated pools including guards."""
    import torch

    if unit not in UNITS or not expected or actual.keys() != expected.keys():
        raise ValueError(f'{unit}: output keys {sorted(actual)} != {sorted(expected)}')
    counts = {}
    for name, ref in expected.items():
        got = actual[name]
        if got.dtype != ref.dtype or got.device.type != 'cpu':
            raise ValueError(f'{unit}/{name}: expected CPU {ref.dtype}, got {got.device} {got.dtype}')
        if got.shape != ref.shape:
            split = _SPLITS.get((unit, name))
            if name in ('mut__k_pool', 'mut__v_pool', 'mut__k_cache', 'mut__v_cache'):
                split = (len(ref), 1, 2, 1, 256)
            if tuple(got.shape) != split:
                raise ValueError(f'{unit}/{name}: shape {tuple(got.shape)} != {tuple(ref.shape)}')
            got = got.reshape(ref.shape)
        # Compare transport bitwise (including signed zero). Arithmetic outputs
        # of the synthetic cases may use either sign for zero, but no NaNs.
        if unit.startswith('MIG_'):
            same = torch.equal(got.contiguous().view(torch.uint8), ref.view(torch.uint8))
        else:
            same = torch.equal(got, ref)
        if not same:
            raise ValueError(f'{unit}/{name}: device result differs from independent CPU reference')
        counts[name] = ref.numel()
    return counts
