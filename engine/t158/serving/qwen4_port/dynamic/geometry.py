"""B4 device shapes and the read-only TASK-114 code_c98w5 staging root."""
import hashlib
import importlib.util
import sys
from pathlib import Path

from kv_pool import KVPool

BATCH = 4
CONTEXT = 98304
RE = CONTEXT + 1
GCAP = CONTEXT // 4
TOTAL = 131072
ARENA = KVPool(TOTAL, BATCH, CONTEXT).physical_size
BLOCK = 2048
NB = ARENA + BLOCK  # serialized migration owns the last block; never leased
GC, GP = GCAP + 1, BATCH * (GCAP + 1)
GROUP, DIX = 4, 128
BT = BATCH * GROUP
K, A, GB = 512, 2056, 8192
GDN = 30
MS, MC = 95, 1 + BATCH * GDN


def dynamic_params():
    """The static inventory and actual BKern constructors consume the same shapes."""
    ck = dict(Gc=GC, Gp=GP, Dix=DIX)
    return {
        'U8': dict(T=BATCH, Nb=NB, Re=RE, Hkv=2, Dh=256, chips=2),
        'U9b': dict(B=BATCH, Nb=NB, Gcap=GCAP, Bt=BT, BWn=BT + GROUP, BWg=BATCH + 1, **ck),
        'U10b': dict(B=BATCH, Nb=NB, Gcap=GCAP, G=GCAP, Gb=GB, K=K, A=A, **ck),
        'U11a': dict(B=BATCH, I=1, T=BATCH, A=A, Nb=NB, mode='decode', conform_skip=True),
        'MIG_KV': dict(B=BATCH, Ns=RE, Nb=NB, L=BLOCK, Bs=1, Hkv=2, Dh=256, chips=2),
        'MIG_CK': dict(B=BATCH, Gs=GROUP, Bt=BT, chips=2, **ck),
        'MIG_GDN': dict(B=BATCH, Ms=MS, Mc=MC, L=GDN, Hv=32, Dhk=128, Dhv=128, Wm1=3, Dconv=8192, chips=2),
    }


# SHA256 of the ordered sha256sum lines. Includes the batch builders next to
# the sealed prefill kernels; a 32K engine with a revised state.py is not valid.
_FILES = ('CAPACITY.json', 'engine/engine.py', 'engine/state.py', 'runner/run_unit.py', 'host/ngram_host.py',
          *(f'kernels/{name}.py' for name in ('spec', 'attention', 'batch_groups', 'batch_units', 'indexer',
            'indexer_batch', 'indexer_wide', 'bf16_variants', 'sdk_units', 'migrate_batch', 'relayout', 'ple', 'hc')))
_SEAL = '4d8426545c7da0bbd4974d0d0b0d5c68cf7537c76915928c1656939b8610f461'


def verify_root(root):
    root = Path(root).resolve()
    digest = hashlib.sha256()
    for name in _FILES:
        path = root / name
        if not path.is_file():
            raise ValueError(f'missing 98K source: {path}')
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f'{sha}  {name}\n'.encode())
    if digest.hexdigest() != _SEAL:
        raise ValueError(f'{root}: not the pinned code_c98w5 runtime')
    return root


def load_engine_module(code_root):
    """Load before Runtime or any SDK import; keep the fixed 32K module namespace separate."""
    path = verify_root(code_root) / 'engine' / 'engine.py'
    name = 't158_engine_98k'
    if name in sys.modules:
        module = sys.modules[name]
        if Path(module.__file__).resolve() != path:
            raise ImportError('another 98K engine is already loaded')
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
