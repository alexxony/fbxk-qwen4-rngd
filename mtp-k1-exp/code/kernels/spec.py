"""Shared contract between kernel modules, simulator checks and the porting runner (TASK-103, design P1_DESIGN_DRAFT.md v2.1 section 3).

Every kernel module in this package defines ``UNITS: dict[str, UnitSpec]`` keyed by the design unit id (``"U2"``, ``"U13a"``, ...).
The runner (``serving/qwen4_port/runner``) and the simulator checks only talk to kernels through this contract.

Import convention (one way for all callers): kernel modules put their own directory on ``sys.path`` and ``import spec`` (a top-level module), so the
package name ``kernels`` is never needed. Callers load a kernel module by FILE PATH (``load_kernel_module`` below, or the same ``importlib.util`` calls in
runner/run_unit.py), so a foreign ``kernels`` package on ``sys.path`` cannot shadow it.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Shape:
    """One compiled call shape of a unit (design section 4). ``name`` is unique within the unit, e.g. ``"decode"``, ``"P256"``."""

    name: str
    params: dict[str, Any]  # e.g. {"T": 1}, {"T": 2048, "chips": 2}


class KernelInputs(tuple):
    """Return type of a ``make_inputs`` that must hand reference-only values to ``reference`` (a plain tuple is fine otherwise).

    It IS a tuple of the kernel arguments (same order, nothing extra is passed to the kernel); ``reference_extra`` is a dict of values that were computed
    while building the inputs and are needed by ``reference(shape, inputs)`` for the same call (e.g. the HF selection indices of U10). The runner and the
    simulators hand the same object to ``reference`` and never copy it with ``tuple(...)``. No module-level state is involved.
    """

    reference_extra: dict

    def __new__(cls, items, reference_extra: dict | None = None):
        self = super().__new__(cls, items)
        self.reference_extra = dict(reference_extra or {})
        return self


@dataclass(frozen=True)
class UnitSpec:
    unit: str  # design unit id, e.g. "U2"
    kind: str  # "S" SDK as-is, "V" SDK variant, "N" new kernel, "G" glue (design section 3)
    shapes: tuple[Shape, ...]
    # build(shape) -> furiosa.tcl Kernel (or a torch callable for glue units run under torch.furiosa.compile)
    build: Callable[[Shape], Any]
    # make_inputs(shape, layer_state, golden) -> tuple of torch tensors in kernel argument order (or a KernelInputs, which is such a tuple).
    # layer_state: dict of weights for one layer from the SDK layout files (sdk_layout/L{ll}_chip{c}.safetensors, layout_manifest.json);
    # golden: dict of reference tensors for that layer/input (golden_v1) or None for synthetic inputs.
    # Weight views (e.g. hc_norm.weight [8192] -> [4,2048]) are applied INSIDE make_inputs from the stored shape; the runner passes layer_state as stored.
    make_inputs: Callable[..., tuple]
    # reference(shape, inputs) -> torch tensor(s) computed by calling HF modules / functions (independent of the kernel code).
    reference: Callable[..., Any]
    # which tol entries judge this unit: e.g. ("p3_op", "gdn_block", "rel_l2")
    tol_keys: tuple[tuple[str, ...], ...]
    # Explicit tcl.all_reduce/all_gather/reduce_scatter/all_to_all calls in the kernel source (design 5.0), as ONE number for the whole unit.
    # It is only the fallback for a shape that has no entry in ``collectives_by_shape``; for units whose count depends on the shape it is the maximum over shapes.
    collectives_per_call: int
    # Static design value of explicit collectives per call BY SHAPE: {Shape.name: count} (default empty). The count depends on the compiled shape
    # (e.g. decode uses a replicated "broadcast" kernel with 0 collectives, prefill P* the token-sharded kernel with all_gather). A shape with an entry here
    # uses that value, a shape without an entry uses ``collectives_per_call``; the runner records which of the two it used. Keys must be names in ``shapes``.
    collectives_by_shape: dict[str, int] = field(default_factory=dict)
    weight_layout_notes: str = ""  # layout this kernel expects for tensors marked unverified in layout_manifest.json
    sources: tuple[str, ...] = field(default_factory=tuple)  # SDK / HF file:line the kernel is based on

    def __post_init__(self):
        names = {s.name for s in self.shapes}
        unknown = sorted(set(self.collectives_by_shape) - names)
        if unknown:
            raise ValueError(f"{self.unit}: collectives_by_shape has shape names {unknown} that are not in shapes {sorted(names)}")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in self.collectives_by_shape.values()):
            raise ValueError(f"{self.unit}: collectives_by_shape values must be non-negative ints: {self.collectives_by_shape}")

    def collectives_for(self, shape_name: str) -> tuple[int, str]:
        """(static explicit collective count of one call of this shape, which field it came from)."""
        if shape_name in self.collectives_by_shape:
            return self.collectives_by_shape[shape_name], f"collectives_by_shape[{shape_name!r}]"
        return self.collectives_per_call, "collectives_per_call"


def load_kernel_module(name: str, kernels_dir: str | None = None):
    """Load ``<kernels_dir>/<name>.py`` by file path (default: the directory of this file) as module ``t103_kernel_<name>`` and register it in ``sys.modules``
    (needed by TCL / dataclass introspection). Returns the module; a second call returns the registered one."""
    kdir = os.path.abspath(kernels_dir or os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(kdir, f"{name}.py")
    key = f"t103_kernel_{name}"
    mod = sys.modules.get(key)
    if mod is not None and os.path.abspath(getattr(mod, "__file__", "")) == path:
        return mod
    if kdir not in sys.path:
        sys.path.insert(0, kdir)  # the kernel module does `import spec` from its own directory
    sp = importlib.util.spec_from_file_location(key, path)
    if sp is None or sp.loader is None:
        raise ImportError(f"cannot load kernel module from {path}")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[key] = mod
    try:
        sp.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod
