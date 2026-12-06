"""Check the compiled yoke driver board against independent solves of the
circuit ODEs (scipy solve_ivp, tight tolerances, explicit switch / damper
events).  Rows are independent board instances with their own parameters;
every row runs STEPS sample intervals serially through the native stages."""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parent))
import yoke_driver_board as board  # noqa: E402
from src.compiler.native_law_kernels import LLVMPiece  # noqa: E402

native = Path(sys.argv[1])
B, STEPS, REF_ROWS = 256, int(sys.argv[2]) if len(sys.argv) > 2 else 2400, 12
DT = 1/48000
rng = np.random.default_rng(7)
P = {s: LLVMPiece.load(native / f"{s}.native.piece", retain_compilation=False) for s, _ in board.STAGES}

# parameters per row
par = dict(
    dt=np.full(B, DT),
    amp_gain=10**rng.uniform(3, 5, B), amp_rail=rng.uniform(6, 30, B), sense_resistance=rng.uniform(0.5, 2, B),
    v_yoke_inductance=rng.uniform(2e-3, 20e-3, B), v_yoke_resistance=rng.uniform(1, 10, B),
    h_frequency=rng.uniform(60, 150, B), h_yoke_inductance=rng.uniform(5e-3, 20e-3, B),
    h_yoke_resistance=rng.uniform(0.2, 3, B), s_cap_voltage=rng.uniform(1, 3, B),
)
retrace = rng.uniform(3e-4, 8e-4, B)                       # target half period
par["retrace_capacitance"] = (retrace/np.pi)**2/par["h_yoke_inductance"]
freqs = rng.uniform(50, 3000, (B, 3))
amps = rng.uniform(0, 1.5, (B, 3))


def v_input(k):                                             # sampled audio-like packet value per row
    t = k*DT
    return (amps*np.sin(2*np.pi*freqs*t)).sum(1)


state = dict(v_yoke_current=np.zeros(B), h_mode=np.zeros(B), h_yoke_current=np.zeros(B),
             h_retrace_elapsed=np.zeros(B), h_launch_current=np.zeros(B), h_retrace_time=np.zeros(B),
             osc_phase=rng.uniform(0, 1, B))
phase0 = state["osc_phase"].copy()
NEXT = {"v_yoke_current_next": "v_yoke_current", "h_mode_next": "h_mode", "h_yoke_current_next": "h_yoke_current",
        "h_retrace_elapsed_next": "h_retrace_elapsed", "h_launch_current_next": "h_launch_current",
        "h_retrace_time_next": "h_retrace_time", "osc_phase_next": "osc_phase"}

hist = {n: np.empty((STEPS, B)) for n in ("v_yoke_current", "h_yoke_current", "collector_voltage", "h_valid",
                                           "retrace_residual", "v_amp_output")}
t0 = time.perf_counter()
for k in range(STEPS):
    cols = {**par, **state, "v_input": v_input(k)}
    for stage, _ in board.STAGES:
        p = P[stage]
        for n, v in zip(p.output_names, p(*(cols[a] for a in p.argument_names))):
            cols[n] = np.asarray(v, dtype=np.float64).copy()
    for n, m in NEXT.items():
        state[m] = cols[n]
    hist["v_yoke_current"][k] = state["v_yoke_current"]
    hist["h_yoke_current"][k] = state["h_yoke_current"]
    for n in ("collector_voltage", "h_valid", "v_amp_output"):
        hist[n][k] = cols[n]
    hist["retrace_residual"][k] = np.where(cols["edge_in_step"] == 1, cols["retrace_residual"], 0.0)
run = time.perf_counter() - t0
print(f"native: {STEPS} steps x {B} rows in {run:.2f} s ({run/STEPS*1e6:.0f} us/step, all 7 stages)")
print(f"non-finite values: {sum(int((~np.isfinite(h)).sum()) for h in hist.values())}")
print(f"h_valid == 0 rows/steps: {int((hist['h_valid'] == 0).sum())}")
print(f"max |retrace residual| (V/Vs at the Newton root): {np.abs(hist['retrace_residual']).max():.3e}")
print(f"vertical rows that hit the rails: {int((np.abs(hist['v_amp_output']) >= par['amp_rail'][None]*(1-1e-12)).any(0).sum())}/{B}")


# ---------------------------------------------------------------- references
def ref_vertical(r):
    A, Vcc, Rs, L, R = (par[n][r] for n in ("amp_gain", "amp_rail", "sense_resistance", "v_yoke_inductance",
                                            "v_yoke_resistance"))
    i, out = 0.0, np.empty(STEPS)
    for k in range(STEPS):
        u = v_input(k)[r]
        f = lambda t, y: [(min(max(A*(u - Rs*y[0]), -Vcc), Vcc) - (R + Rs)*y[0])/L]
        i = solve_ivp(f, (0, DT), [i], method="Radau", rtol=1e-12, atol=1e-15).y[0, -1]
        out[k] = i
    return out


def ref_horizontal(r):
    L, R, C, Vs, fh = (par[n][r] for n in ("h_yoke_inductance", "h_yoke_resistance", "retrace_capacitance",
                                           "s_cap_voltage", "h_frequency"))
    T_end = STEPS*DT
    edges = [(1 - phase0[r])/fh + n/fh for n in range(int(T_end*fh) + 2)]
    samples = (np.arange(STEPS) + 1)*DT
    i_out, v_out = np.full(STEPS, np.nan), np.full(STEPS, np.nan)
    t, i, mode, e = 0.0, 0.0, 0, 0
    opts = dict(rtol=1e-12, atol=1e-14, dense_output=True)
    while t < T_end:
        if mode == 0:                                       # trace until the next switch opening
            while edges[e] <= t:
                e += 1
            t1 = min(edges[e], T_end)
            sol = solve_ivp(lambda tt, y: [(Vs - R*y[0])/L], (t, t1), [i], **opts)
            m = (samples > t) & (samples <= t1)
            i_out[m], v_out[m] = sol.sol(samples[m])[0], 0.0
            t, i, mode = t1, sol.y[0, -1], 1
        else:                                               # retrace until the collector returns to 0 V
            end = lambda tt, y: y[1]
            end.terminal, end.direction = True, -1
            sol = solve_ivp(lambda tt, y: [(Vs - R*y[0] - y[1])/L, y[0]/C], (t, T_end), [i, 0.0],
                            events=end, **opts)
            t1 = sol.t_events[0][0] if sol.t_events[0].size else T_end
            m = (samples > t) & (samples <= t1)
            i_out[m], v_out[m] = sol.sol(samples[m])[0], sol.sol(samples[m])[1]
            t, i, mode = t1, (sol.y_events[0][0][0] if sol.t_events[0].size else sol.y[0, -1]), 0
    return i_out, v_out


t0 = time.perf_counter()
worst = {"vertical current": 0.0, "horizontal current": 0.0, "collector voltage": 0.0}
for r in range(REF_ROWS):
    iv = ref_vertical(r)
    ih, vx = ref_horizontal(r)
    sv = np.abs(iv).max() or 1
    sh = np.abs(ih).max() or 1
    sx = np.abs(vx).max() or 1
    ev = np.abs(hist["v_yoke_current"][:, r] - iv).max()/sv
    eh = np.abs(hist["h_yoke_current"][:, r] - ih).max()/sh
    ex = np.abs(hist["collector_voltage"][:, r] - vx).max()/sx
    worst["vertical current"] = max(worst["vertical current"], ev)
    worst["horizontal current"] = max(worst["horizontal current"], eh)
    worst["collector voltage"] = max(worst["collector voltage"], ex)
    print(f"row {r:2d}: vertical {ev:.2e}  horizontal {eh:.2e}  collector {ex:.2e}  "
          f"(peaks {sv:.3f} A, {sh:.3f} A, {sx:.1f} V)", flush=True)
print(f"reference solves {time.perf_counter()-t0:.1f} s; worst error relative to the row's peak: "
      + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
