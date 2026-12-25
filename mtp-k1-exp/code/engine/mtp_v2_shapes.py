"""TASK-172 slice 1 stage 2 (KN-025, FAIL-031): shape enumeration of the verify-only V2 model (engine/mtp_v2_model.py) = the sealed `engine.enumerate_shapes`
(E:909-964: sealed prefill chunks of the prompt lengths + the sealed T=1 decode of `t1_positions`) plus every (unit, shape) the V2 verify path calls. Compared with the
(unit, shape) pairs that really completed a call (Kern.ok > 0 of Runtime.kerns, the `shapes.compiled` of run_model.py:150) by `compare()`.

enumerate_shapes_v2(prompt_lengths, decode_positions, lev, *, t1_positions=(), variant="r", merged=True, layers=None, cs_sel=None, gdn="u5x2")
  prompt_lengths    prompt lengths the engine prefills (sealed list: state.plan_chunks buckets, E:954-956)
  decode_positions  p0 of the V2 rounds (n=1 or 2). A round is sparse iff p0 + 1 > DENSE_MAX_VISIBLE (E:1192; mtp_v2_engine.py `_merged_v2` the same test): U10 / R2 'V2' are added
                    for it; p0 = 2050 (n=1) is a dense round (H.round_plan).
  lev               Runtime.lev (on14: H.v2_shape refuses any other lever set)
  t1_positions      positions of sealed T=1 decodes (G3 reference arm), passed to the sealed enumerate_shapes as ITS decode positions; () for a verify-only run.
  layers            loaded layers (default 0..39); has_gdn / has_attention / has_ple decide the units
  merged            True = the merged groups of V2Engine._merged_v2, False = the separate kernels of V2Engine._unmerged_v2
  gdn               V2Engine GDN mode (mtp_v2_engine.GDN_MODES): 'u5x2' = the sealed U5:decode per real row; 'u5v' = U5v:V2 (mtp_v2_engine.U5V) instead of U5:decode in the V2 rows
                    (U5:decode stays in the list only through the sealed T=1 decodes of t1_positions)
V2 rows (variant r, merged), from mtp_v2_engine.py:
  every round   U15:V2 U16:V2 (logits_pair, :653-657)
  GDN layer     U2:V2 U4:V2 R1:V2 (:613-617) + U5:decode (the sealed program, :622) + M_GDN_B2c_<variant>:V2 (:627)          [unmerged: U7:V2r|V2 U3:V2 U13a:V2 instead of the group]
  PLE layer     U14:decode (one T=1 call per real row, :_ple_pair)
  attention     M_ATT_A:V2 (:640) + U11a:V2~cs (:658-662) + M_ATT_B:V2~cs (:667); sparse + U10:V2 + R2:V2                    [unmerged: U2 U3 U8 U9 U11a U12 U13a (+ U10 R2)]
Shape names come from H.v2_shape (the on14 CS mapping) and VG.GROUP_SHAPE names, never typed twice: the group shape is H.v2_shape(<group name>).
Layout-only kernels (U7 'decode~cs' of the conform, the V2 U12 `_arg`) are never called, so they are not part of the list (Kern.ok stays 0).

CLI: python3 mtp_v2_shapes.py --prompts 128,2048 --positions 128:160,2040:2062 [--t1-positions ...] [--variant r|s] [--unmerged] [--layers 0-39]
prints the table (unit shape origin). It needs neither torch nor furiosa; T106_CS_SITES defaults to the on14 value U12:decode,ATT:decode.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import mtp_v2_host as H  # noqa: E402

E = H.eng
S = E.S
VARIANT_U7 = {"s": "U7", "r": "U7" + E.CS_TAG}  # mtp_v2_engine.py VARIANTS
GDN_GROUP = "M_GDN_B2c"


def _positions(spec) -> list[int]:
    out: list[int] = []
    for x in spec or ():
        if isinstance(x, str):
            a, _, b = x.partition(":")
            out.extend(range(int(a), int(b) if b else int(a) + 1))
        else:
            out.append(int(x))
    return out


def v2_pairs(decode_positions, lev: dict, *, variant: str = "r", merged: bool = True, layers=None, cs_sel: dict | None = None, gdn: str = "u5x2") -> set:
    """(unit, shape) pairs the V2 verify path calls for rounds at the p0 values `decode_positions` (see the module docstring)."""
    if variant not in VARIANT_U7:
        raise ValueError(f"variant {variant!r}")
    layers = list(range(S.NUM_LAYERS)) if layers is None else list(layers)
    has_gdn = any(not S.is_attention(l) for l in layers)
    has_attn = any(S.is_attention(l) for l in layers)
    has_ple = S.PLE_LAYER in layers
    sh = lambda unit: H.v2_shape(unit, lev, cs_sel)  # noqa: E731
    pos = _positions(decode_positions)
    if not pos:
        return set()
    sparse = any(p + 1 > S.DENSE_MAX_VISIBLE for p in pos)
    out: set = {("U15", sh("U15")), ("U16", sh("U16"))}
    if has_ple:
        out.add(("U14", "decode"))
    if has_gdn:
        if gdn not in ("u5x2", "u5v"):
            raise ValueError(f"gdn {gdn!r}: u5x2 | u5v")
        out.update({("U2", sh("U2")), ("U4", sh("U4")), ("R1", sh("R1")), ("U5v", "V2") if gdn == "u5v" else ("U5", "decode")})
        if merged:
            g = f"{GDN_GROUP}_{variant}"
            out.add((g, sh(g)))
        else:
            out.update({("U7", sh(VARIANT_U7[variant])), ("U3", sh("U3")), ("U13a", sh("U13a"))})
    if has_attn:
        if merged:
            out.update({("M_ATT_A", sh("M_ATT_A")), ("U11a", sh("U11a")), ("M_ATT_B", sh("M_ATT_B"))})
        else:
            out.update({(u, sh(u)) for u in ("U2", "U3", "U8", "U9", "U11a", "U12", "U13a")})
        if sparse:
            out.update({("U10", sh("U10")), ("R2", sh("R2"))})
    return out


def mtp_pairs(prompt_lengths, decode_positions, lev: dict, *, merged: bool = True, mtp_rows=None, cs_sel: dict | None = None) -> set:
    """(unit, shape) pairs of the MTP layer path (engine/mtp_v2_mtp.py, PREREG_slice2_DRAFT.md 1.4 F2-F6 / D1-D8 / H1), mtp != 'off'.
      prompt fill  per chunk of every prompt with nm = min(p0 + n, L - 1) - p0 > 0 rows: U17:T128 and U2 / U8 / U9 at 'P<bucket>' (rope_off 1 is an operand value, not a shape)
      draft        U17:decode, U15:decode, U16:decode; merged: M_ATT_A:decode, U11a:decode, M_ATT_B:decode (+ U10:decode, R2:decode for a sparse row); unmerged (Engine.layer_forward(40), E:1112-1144):
                   U2 U3 U13a U8 U9 U12 U11a :decode (+ U10:decode for a sparse row, no R2: E:1311-1314). Shape names follow the sealed Runtime.kern / group CS mapping (E:63-68, 957-961).
      hole fill    U17:decode + M_ATT_A:decode (merged) | U2 U8 U9 :decode (unmerged): a subset of the draft pairs.
    Draft rows: `mtp_rows` (list) when given, else the superset {L - 1 of every prompt} + {p0, p0 + 1 of every decode position} (the row is p0 after a reject / n=1 round and p0 + 1 after an accept;
    a row j is sparse iff j + 1 > DENSE_MAX_VISIBLE). Pass the real rows of a run for an exact KN-025 comparison."""
    sel = E.cs_select() if cs_sel is None else cs_sel
    cs_on = bool(lev.get("T106_CONFORM_SKIP"))

    def dec(unit: str) -> str:  # the shape name the sealed Runtime.kern / Runtime.group gives the 'decode' kernel of `unit` (the E:957-961 rule)
        hit = cs_on and (E.cs_hit(sel, unit, "decode") or E.cs_hit(sel, E.CS_GROUP_UNIT.get(unit, ""), "decode"))
        return "decode" + (E.CS_TAG if hit else "")

    out: set = set()
    for length in prompt_lengths:
        for ch in S.plan_chunks(int(length)):
            if min(ch.p0 + ch.n, int(length) - 1) - ch.p0 > 0:
                out.update({("U17", "T128")} | {(u, f"P{ch.P}") for u in ("U2", "U8", "U9")})
    if mtp_rows is None:
        rows = {int(length) - 1 for length in prompt_lengths}
        for p in _positions(decode_positions):
            rows.update({p, p + 1})
    else:
        rows = {int(r) for r in mtp_rows}
    if not rows:
        return out
    sparse = any(r + 1 > S.DENSE_MAX_VISIBLE for r in rows)
    out.update({("U17", "decode"), ("U15", dec("U15")), ("U16", dec("U16"))})
    if merged:
        out.update({("M_ATT_A", dec("M_ATT_A")), ("U11a", dec("U11a")), ("M_ATT_B", dec("M_ATT_B"))})
        if sparse:
            out.update({("U10", dec("U10")), ("R2", dec("R2"))})
    else:
        out.update({(u, dec(u)) for u in ("U2", "U3", "U13a", "U8", "U9", "U12", "U11a")})
        if sparse:
            out.add(("U10", dec("U10")))
    return out


def enumerate_shapes_v2(prompt_lengths, decode_positions, lev: dict, *, t1_positions=(), variant: str = "r", merged: bool = True, layers=None, cs_sel: dict | None = None,
                        gdn: str = "u5x2", mtp: str = "off", mtp_merged: bool = True, mtp_rows=None) -> list[dict]:
    """mtp 'off' | 'shadow' | 'live': != 'off' adds mtp_pairs (origin tag 'mtp'; origins are '+'-joined in the order sealed, v2, mtp; with mtp 'off' the list is the pre-slice-2 one)."""
    if mtp not in ("off", "shadow", "live"):
        raise ValueError(f"mtp {mtp!r}: off | shadow | live")
    layers = list(range(S.NUM_LAYERS)) if layers is None else list(layers)
    base = E.enumerate_shapes(layers, list(prompt_lengths), _positions(t1_positions), lev)  # sealed list (prefill + sealed decode), CS names applied
    pairs = {(d["unit"], d["shape"]) for d in base}
    v2 = v2_pairs(decode_positions, lev, variant=variant, merged=merged, layers=layers, cs_sel=cs_sel, gdn=gdn)
    mp = mtp_pairs(prompt_lengths, decode_positions, lev, merged=mtp_merged, mtp_rows=mtp_rows, cs_sel=cs_sel) if mtp != "off" else set()
    out = [{"unit": u, "shape": s, "origin": "+".join(t for t, grp in (("sealed", pairs), ("v2", v2), ("mtp", mp)) if (u, s) in grp)} for u, s in sorted(pairs | v2 | mp)]
    return sorted(out, key=lambda d: (d["unit"], d["shape"]))


def compiled_pairs(rt) -> list[dict]:
    """The pairs that completed a call: Runtime.kerns entries with Kern.ok > 0 (run_model.py:150)."""
    return [{"unit": u, "shape": s} for (u, s), k in sorted(rt.kerns.items()) if k.ok > 0]


def compare(enumerated: list[dict], compiled: list[dict]) -> dict:
    """KN-025 table check: enumerated set == compiled set. missing = enumerated but never called, extra = called but not enumerated."""
    en = {(d["unit"], d["shape"]) for d in enumerated}
    co = {(d["unit"], d["shape"]) for d in compiled}
    return {"enumerated": len(en), "compiled": len(co), "missing": sorted(f"{u}:{s}" for u, s in en - co), "extra": sorted(f"{u}:{s}" for u, s in co - en), "equal": en == co}


def lev_on14() -> dict:
    return {k: True for k in E.LEVERS}


def _layers(spec: str | None):
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompts", required=True, help="comma list of prompt lengths")
    ap.add_argument("--positions", required=True, help="V2 round p0 values: comma list of N or A:B (B excluded)")
    ap.add_argument("--t1-positions", default="", help="sealed T=1 decode positions (G3 reference arm)")
    ap.add_argument("--variant", default="r", choices=sorted(VARIANT_U7))
    ap.add_argument("--unmerged", action="store_true")
    ap.add_argument("--gdn", default="u5x2", choices=["u5x2", "u5v"])
    ap.add_argument("--layers", default=None, help="e.g. 0-39 or 0,3 (default all main layers)")
    ap.add_argument("--mtp", default="off", choices=["off", "shadow", "live"], help="add the MTP layer path (prompt fill U17:T128 + draft / hole fill pairs)")
    ap.add_argument("--mtp-unmerged", action="store_true")
    ap.add_argument("--mtp-rows", default="", help="exact draft rows of the run (comma list of N or A:B); default = the superset of the prompts and positions")
    a = ap.parse_args(argv)
    os.environ.setdefault("T106_CS_SITES", "U12:decode,ATT:decode")
    lev = lev_on14()
    cs = E.cs_select()
    plens = [int(x) for x in a.prompts.split(",") if x]
    split = lambda s: [x for x in s.split(",") if x]  # noqa: E731
    rows = enumerate_shapes_v2(plens, split(a.positions), lev, t1_positions=split(a.t1_positions), variant=a.variant, merged=not a.unmerged, layers=_layers(a.layers), cs_sel=cs, gdn=a.gdn,
                              mtp=a.mtp, mtp_merged=not a.mtp_unmerged, mtp_rows=_positions(split(a.mtp_rows)) or None)
    print(f"{'unit':<14}{'shape':<12}origin")
    for d in rows:
        print(f"{d['unit']:<14}{d['shape']:<12}{d['origin']}")
    print(f"total {len(rows)} (sealed {sum(d['origin'].startswith('sealed') for d in rows)}, v2 only {sum(d['origin'] == 'v2' for d in rows)}, mtp only {sum(d['origin'] == 'mtp' for d in rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
