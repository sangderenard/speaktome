"""Compile probe_insert's GROUND_LEAD law natively and compare with its 40-digit value."""
import sys, ctypes
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\dev\Powershell\srv\state\content\checkouts\17\workspace\claude__probe-insert\engine_toy")
import numpy as np, sympy as sp
from src.compiler.native_package import pieces_from_equations
import probe_insert as pi
from src.compiler.precision_policy import PrecisionPolicy, PRECISION_TIERS
name = "probe_ground_lead"
eqs = pi.GROUND_LEAD.law()
_base = dict(pi.GROUND_LEAD.parameters)
_rows = [{**_base, **p, "dt": d, "source_voltage": a, "lead_current": b, "lead_voltage": c}
         for p in (pi.GROUND_LEAD_PRESETS["clip_15cm"], pi.GROUND_LEAD_PRESETS["spring"],
                   {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 2000.0},
                   {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 600.0})
         for d in (1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-3)
         for a, b, c in ((1.0, 0.0, 0.0), (-3.0, 2e-3, 0.7), (0.25, -1e-4, -0.1))]
policy = PrecisionPolicy(samples={n: np.array([float(r[n]) for r in _rows]) for n in _rows[0]}, ulps=PRECISION_TIERS["faithful"])
piece = pieces_from_equations({name: tuple(eqs)}, 1, directory=r"C:\Users\alber\AppData\Local\Temp\claude\s\738921672674\scratchpad\rows\probe_ground_lead_wide", precision_policies={name: policy})[name]
print("args", piece.argument_names, "outs", piece.output_names, flush=True)
lib = ctypes.CDLL(str(piece.artifact.library_path)); f = getattr(lib, f"{name}__{name}"); f.restype = None
exprs = {e.lhs.name: e.rhs for e in eqs}
base = dict(pi.GROUND_LEAD.parameters)
cases = [pi.GROUND_LEAD_PRESETS["clip_15cm"], pi.GROUND_LEAD_PRESETS["spring"],
         {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 2000.0},
         {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 600.0}]
worst = (0, None)
for preset in cases:
    for dt in (1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-3):
        for vs, i0, v0 in ((1.0, 0.0, 0.0), (-3.0, 2e-3, 0.7), (0.25, -1e-4, -0.1)):
            vals = {**base, **preset, "dt": dt, "source_voltage": vs, "lead_current": i0, "lead_voltage": v0}
            bufs = [np.array([float(vals[k])]) for k in piece.argument_names] + [np.full(1, -12345.0) for _ in piece.output_names]
            f((ctypes.c_void_p*len(bufs))(*[b.ctypes.data for b in bufs]), None)
            for k, out in enumerate(piece.output_names):
                got = bufs[len(piece.argument_names) + k][0]
                ref = float(sp.N(exprs[out].subs({s: sp.Float(vals[s.name], 60) for s in exprs[out].free_symbols}), 60))
                e = abs(got - ref)/max(abs(ref), 1e-30)
                if not (e <= worst[0]): worst = (e, out, preset, dt, got, ref)
print(f"native ground lead vs 60 digits: worst relative {worst[0]:.2e}: {worst[1:]}")
