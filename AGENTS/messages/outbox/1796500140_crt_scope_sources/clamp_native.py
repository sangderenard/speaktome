"""Compile probe_insert's TIP_CLAMP law natively (pieces_from_equations, LLVM)
and compare clamp_voltage with mpmath findroot on the two-diode KCL."""
import sys, ctypes, math
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\dev\Powershell\srv\state\content\checkouts\17\workspace\claude__probe-insert\engine_toy")
import numpy as np, mpmath as mp
from src.compiler.native_package import pieces_from_equations
import probe_insert as pi
name = "probe_tip_clamp"
eqs = pi.TIP_CLAMP.law()
piece = pieces_from_equations({name: tuple(eqs)}, 1, directory=r"C:\Users\alber\AppData\Local\Temp\claude\s\738921672674\scratchpad\rows\probe_tip_clamp")[name]
art = piece.artifact
print("args", piece.argument_names, "outs", piece.output_names, flush=True)
lib = ctypes.CDLL(str(art.library_path)); f = getattr(lib, f"{name}__{name}"); f.restype = None
P = dict(pi.TIP_CLAMP.parameters)
mp.mp.dps = 40
def ref(x):
    Rs, Rin, Is, n, Vt, Vc = (mp.mpf(P[k]) for k in ("clamp_series_resistance", "clamp_load_resistance",
        "diode_saturation_current", "diode_ideality", "thermal_voltage", "clamp_rail"))
    a = n*Vt; x = mp.mpf(x)
    F = lambda v: (x - v)/Rs - v/Rin - Is*(mp.exp((v - Vc)/a) - 1) + Is*(mp.exp((-Vc - v)/a) - 1)
    lo, hi = -abs(x) - 1, abs(x) + 1
    return mp.findroot(F, (lo, hi), solver="bisect")
worst = (0, None); out_i = piece.output_names.index("clamp_voltage")
for x in list(np.linspace(-31, 31, 125)) + [0.0, 4.99, 5.0, 5.01, -5.0]:
    vals = {**P, "probe_voltage": float(x)}
    bufs = [np.array([float(vals[k])]) for k in piece.argument_names] + [np.full(1, -12345.0) for _ in piece.output_names]
    f((ctypes.c_void_p*len(bufs))(*[b.ctypes.data for b in bufs]), None)
    got = bufs[len(piece.argument_names) + out_i][0]; r = float(ref(x))
    e = abs(got - r)/max(abs(r), 1e-12)
    if not (e <= worst[0]): worst = (e, x, got, r)
print(f"native clamp vs findroot, -31..31 V: worst relative {worst[0]:.2e} at {worst[1]} (got {worst[2]!r}, ref {worst[3]!r})")
