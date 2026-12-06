"""Feed signals through the native CRT stages and write the phosphor luminance tensor as images."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from crt_sequence import BATCH, QE, TUBE, crt, LLVMPiece  # noqa: E402

native, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
P = {stage: LLVMPiece.load(native / f"{stage}.native.piece", retain_compilation=False) for stage, _ in crt.STAGES}
SEQUENTIAL = ("crt_timebase", "crt_amplifiers", "crt_supply")
BEAM = [s for s, _ in crt.STAGES if s not in SEQUENTIAL + ("crt_texel", "crt_phosphor")]
GRID, SPAN = 128, 0.14                     # texels per side, metres across


def call(stage, cols):
    piece = P[stage]
    return dict(zip(piece.output_names, piece(*(cols[a] for a in piece.argument_names))))


def full(v):
    return np.full(BATCH, v, dtype=np.float64)


def tube(**changes):
    t = dict(TUBE)
    t.update(x_gain=200.0, y_gain=150.0, y_position_voltage=0.0, decay_rate=4e4, ringing_frequency=2e5,
             slew_limit=3e7, dt=1e-6, sample_interval=1e-6, sweep_time=1e-3, flyback_time=1e-4,
             h_current=0.002, v_current=0.0, astigmatism_voltage=0.0, center_count=1e12,
             fast_population=0.0, slow_population=0.0, dose=0.0, frame_interval=BATCH*1e-6,
             texel_area=(SPAN/GRID)**2)
    t.update(changes)
    return t


def best_focus(t):
    cols = {k: full(v) for k, v in t.items()}
    cols["focus_voltage"] = np.linspace(200.0, 2900.0, BATCH)
    cols["blank"] = full(0.0)
    cols.update(call("crt_supply", cols))
    f = call("crt_optics", cols)
    path = t["screen_z"] - t["lens_z"]
    return float(cols["focus_voltage"][np.nanargmin(np.abs(f["focus_x"] - path))])


def frame(signal, name, **changes):
    t0 = time.time()
    t = tube(**changes)
    t["focus_voltage"] = changes.get("focus_voltage", best_focus(t))
    cols = {k: full(v) for k, v in t.items()}
    seq = {k: np.empty(BATCH) for s in SEQUENTIAL for k in P[s].output_names}
    state = dict(mode=0.0, phase=0.0, x_plate=0.0, x_plate_rate=0.0, y_plate=0.0, y_plate_rate=0.0,
                 anode_voltage=t["anode_voltage"])
    prev = signal(-t["dt"])
    for k in range(BATCH):
        now = signal(k*t["dt"])
        step = {**cols, **{n: full(v) for n, v in state.items()}, "signal": full(now), "signal_previous": full(prev)}
        for s in SEQUENTIAL:
            o = call(s, step)
            for n, v in o.items():
                step[n] = v
                seq[n][k] = v[0]
        state = dict(mode=seq["mode_next"][k], phase=seq["phase_next"][k], x_plate=seq["x_plate_next"][k],
                     x_plate_rate=seq["x_plate_rate_next"][k], y_plate=seq["y_plate_next"][k],
                     y_plate_rate=seq["y_plate_rate_next"][k], anode_voltage=seq["anode_voltage_next"][k])
        prev = now
    beam = {**cols, **seq, "anode_voltage": np.concatenate([[t["anode_voltage"]], seq["anode_voltage_next"][:-1]])}
    for s in BEAM:
        beam.update(call(s, beam))
    print(f"  {name}: sequence {time.time()-t0:.1f}s, focus {t['focus_voltage']:.0f} V, "
          f"spot sigma {np.nanmedian(beam['sigma_x'])*1e3:.3f} mm", flush=True)
    edges = (np.arange(GRID) + 0.5 - GRID/2)*SPAN/GRID
    energy = np.zeros((GRID, GRID))
    hit = np.zeros((GRID, GRID))
    times = np.arange(BATCH)*t["dt"]
    for j, ty in enumerate(edges):
        for i, tx in enumerate(edges):
            e = call("crt_texel", {**beam, "texel_x": full(tx), "texel_y": full(ty)})["texel_energy"]
            e = np.nan_to_num(e)
            energy[j, i] = e.sum()
            hit[j, i] = (e*times).sum()/e.sum() if e.sum() > 0 else 0.0
    ph = {k: full(v) for k, v in t.items()}
    lum = np.empty(GRID*GRID)
    flat_e, flat_h = energy.ravel(), hit.ravel()
    for a in range(0, GRID*GRID, BATCH):
        n = min(BATCH, GRID*GRID - a)
        pad = lambda x: np.concatenate([x[a:a+n], np.full(BATCH-n, x[a+n-1])])
        o = call("crt_phosphor", {**ph, "texel_energy": pad(flat_e), "hit_time": pad(flat_h)})
        lum[a:a+n] = o["luminance"][:n]
    lum = lum.reshape(GRID, GRID)
    np.save(out / f"{name}.luminance.npy", lum)
    img = np.clip(lum/np.percentile(lum[lum > 0], 99.5), 0, 1)**0.6 if (lum > 0).any() else lum
    rgb = np.zeros((GRID, GRID, 3))
    rgb[..., 1] = img
    rgb[..., 0] = rgb[..., 2] = img**3*0.6
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.imsave(out / f"{name}.png", np.kron(rgb[::-1], np.ones((6, 6, 1))))
    print(f"  {name}: done {time.time()-t0:.1f}s -> {out / (name + '.png')}", flush=True)


f = 2.5e3
frame(lambda t: np.sin(2*np.pi*f*t), "sine_2k5")
frame(lambda t: 1.0 if np.sin(2*np.pi*f*t) >= 0 else -1.0, "square_2k5")
frame(lambda t: np.sin(2*np.pi*f*t), "sine_yoke_mangled", h_current=0.03, v_current=-0.02,
      yoke_roll=0.6, yoke_pitch=0.08, astigmatism_voltage=4.0)
