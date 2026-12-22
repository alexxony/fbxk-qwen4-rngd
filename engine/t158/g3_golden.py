"""TASK-158: score the last prefill row and the teacher-forced decode tail."""
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace


_GOLDEN = Path('/root/.cache/huggingface/ksh/t103/golden_v1/golden_manifest.json')
_RUN_MODEL_SHA = '38ac0bda45bf16a3343c65b92783ab0725174bd33d5635ce0942db74051cf82f'
_loaded = None


def _scoring(root: Path):
    """Use run_model's own engine exactly once; never substitute module aliases."""
    global _loaded
    directory = root.resolve() / 'engine'
    path = directory / 'run_model.py'
    imports = {'engine': 'engine.py', 'p4_layer': 'p4_layer.py', 't103_eng_state': 'state.py'}
    for name, filename in imports.items():
        if name in sys.modules:
            origin = getattr(sys.modules[name], '__file__', None)
            if not origin or Path(origin).resolve() != directory / filename:
                raise ImportError(f'{name} already loaded from {origin}, expected {directory / filename}')

    if _loaded is not None:
        if Path(_loaded.__file__) != path:
            raise ImportError('another scoring root is already loaded')
        return _loaded

    if hashlib.sha256(path.read_bytes()).hexdigest() != _RUN_MODEL_SHA:
        raise ValueError(f'unpinned scoring source: {path}')
    # run_model inserts its engine directory before importing engine and p4_layer.
    previous = sys.path.copy()
    try:
        rm = SimpleNamespace(**runpy.run_path(str(path), run_name='t158_g3_run_model'))
    finally:
        sys.path[:] = previous
    for mod, filename in ((rm.eng, 'engine.py'), (rm.p4, 'p4_layer.py'), (rm.eng.S, 'state.py')):
        if Path(mod.__file__).resolve() != directory / filename:
            raise ImportError(f'mixed serving roots: {mod.__file__} != {directory / filename}')
    _loaded = rm
    return rm


class Row:
    name: str
    ids: list[int]

    def __init__(self, rt, rm, args, tol, name, ids, reference, tail=2):
        self.name, self.ids = name, ids
        self._rt, self._rm, self._args, self._tol = rt, rm, args, tol
        self._identity = (name, reference['length'], reference['ids_sha256'])
        self._check_input()
        # ids[-1] is only an NLL target, never a scored position.
        if not 2 <= tail < len(ids):
            raise ValueError('expected a nonempty prefill and at least one decode')
        self._pre = len(ids) - tail
        self._scorer = rm.Scorer(rt.torch, ids)

    def _check_input(self):
        if (self.name, len(self.ids), self._rm.ids_sha(self.ids)) != self._identity:
            raise ValueError(f'{self.name}: input differs from CPU golden')

    def add(self, position: int, logits):
        torch = self._rt.torch
        count = len(self._scorer.rows)
        if type(position) is not int or position >= len(self.ids) - 1 or position != self._pre - 1 + count:
            raise ValueError(f'{self.name}: unexpected position {position} after {count} scores')
        if logits.shape != (self._rt.mods['bf16_variants'].VOCAB,) or logits.dtype != torch.float32:
            raise ValueError(f'{self.name}: expected one full fp32 logits row at {position}')
        if not torch.isfinite(logits).all():
            raise ValueError(f'{self.name}: nonfinite logits at {position}')
        self._scorer.add(position, logits)

    def judge(self) -> dict:
        self._check_input()
        out, _ = self._scorer.tensors()
        pre = self._pre
        if out['positions'].tolist() != list(range(pre - 1, len(self.ids) - 1)):
            raise ValueError(f'{self.name}: expected prefill {pre - 1} and decode {pre}..{len(self.ids) - 2}')
        for key in ('top_val', 'lse', 'nll'):
            if not self._rt.torch.isfinite(out[key]).all():
                raise ValueError(f'{self.name}: nonfinite {key}')
        result = self._rm.golden_compare(self._rt, self._args, self._tol, self.name, out, pre)
        if result['positions'] != len(self.ids) - pre or result['decode_positions'] != len(self.ids) - pre - 1:
            raise ValueError(f'{self.name}: wrong CPU comparison coverage')
        if result['margin_violations'] != 0 or result['decode_margin_violations'] != 0:
            raise ValueError(f"{self.name}: margin violation, mismatches at {result['mismatch_positions']}")
        del result['mismatch_positions']
        if any(isinstance(v, float) and not math.isfinite(v) for v in result.values()):
            raise ValueError(f'{self.name}: nonfinite CPU comparison')
        self._scorer = self._rm.Scorer(self._rt.torch, self.ids)
        return dict(name=self.name, ids_sha256=self._identity[2], prefill_position=pre - 1,
                    decode_position=pre, prefill_nll=float(out['nll'][0]), decode_nll=float(out['nll'][1:].mean()),
                    **result)


def prepare(rt, root: Path, rm, tail=2) -> list[Row]:
    root = root.resolve()
    ru = rt.ru
    if (rm is not _loaded or type(rt) is not rm.eng.Runtime or Path(rm.__file__) != root / 'engine/run_model.py'
            or Path(rt.code_root).resolve() != root or Path(ru.__file__).resolve() != root / 'runner/run_unit.py'):
        raise ValueError('scorer and runtime must share the pinned code root')
    task = Path(ru.TASK_DIR)
    tol, _ = ru.load_tol(str(task / 'out/tol_qwen4_35b_a3b_fp8.json'), ru.TOL_SHA256_EXPECTED)
    basis = tol['basis']
    data = _GOLDEN.read_bytes()
    if hashlib.sha256(data).hexdigest() != basis['golden_manifest_sha256']:
        raise ValueError('CPU golden manifest differs from tolerance basis')
    golden = json.loads(data)
    if golden['inputs_manifest_sha256'] != basis['inputs_manifest_sha256']:
        raise ValueError('CPU golden input basis mismatch')
    args = SimpleNamespace(golden_manifest=str(_GOLDEN))
    rows = []
    for name, length in (('S0', 128), ('M0', 700)):
        ids = rm.load_ids(str(task / 'inputs'), name)
        if len(ids) != length or golden['final'][name]['n_target'] != length - 1:
            raise ValueError(f'{name}: incomplete CPU golden NLL coverage')
        # Fail before the expensive model load. golden_compare checks again at scoring.
        final = golden['final'][name]
        if ru.sha256_file(str(_GOLDEN.parent / final['file'])) != final['sha256']:
            raise ValueError(f'{name}: CPU reference changed')
        rows.append(Row(rt, rm, args, tol, name, ids, golden['inputs'][name], tail))
    return rows
