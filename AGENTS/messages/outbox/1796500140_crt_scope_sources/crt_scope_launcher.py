"""CRT monitor toy: the native CRT stage pieces, run live, with the system
audio output jacked into the deflection yoke.

Horizontal yoke: the timebase's flyback sweep (free running, or triggered on
the audio) times the sweep current, or the right channel in X-Y mode.
Vertical yoke: the left channel times the audio gain (amps at full scale).
The plates are idle (gains 0) unless you turn them up.

Up/Down select a control, Left/Right turn it (Shift = x10), T trigger
free-run/audio, X sweep/X-Y, P phosphor persistence on/off, F auto-focuses,
C clears the phosphor, R resets, Esc quits.

Per frame: the timebase / amplifiers / supply recurrences run sample by
sample (batch-1 pieces); the beam stages run in 256-row batches; every
sample's spot is deposited on the texels in a window around its landing
point (texel law, one row per texel-sample pair); the phosphor law steps
every texel, carrying its populations to the next frame.
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import crt_system as crt  # noqa: E402  (stage order and names)
from wasapi_loopback import Loopback  # noqa: E402
from src.compiler.native_law_kernels import LLVMPiece  # noqa: E402
import pygame  # noqa: E402

QE = 1.602176634e-19
SEQ = ("crt_timebase", "crt_amplifiers", "crt_supply")
BEAM = [s for s, _ in crt.STAGES if s not in SEQ + ("crt_texel", "crt_phosphor")]
B = 256
SAMPLES = 1024
GRID, SPAN = 128, 0.12
TEXEL = SPAN/GRID
MAX_WINDOW = 8

PARAMS = dict(
    mode=0.0, phase=0.0, signal=0.0, signal_previous=0.0, trigger_level=0.0, trigger_slope=1.0,
    sweep_time=1e-2, flyback_time=5e-4, sweep_amplitude=1.0, dt=1e-6,
    x_plate=0.0, x_plate_rate=0.0, y_plate=0.0, y_plate_rate=0.0, x_gain=0.0, y_gain=0.0,
    decay_rate=4e4, ringing_frequency=2e5, slew_limit=3e7, x_position_voltage=0.0, y_position_voltage=0.0,
    supply_voltage=3000.0, supply_resistance=1e6, anode_voltage=2990.0, grid_voltage=-20.0,
    blanking_voltage=200.0, gun_perveance=2e-8, amplification_factor=20.0, glass_permittivity=6.0,
    coating_area=0.03, glass_thickness=0.003, focus_voltage=1170.0, lens_radius=0.004,
    crossover_distance=0.03, astigmatism_voltage=0.0, quad_radius=0.003, quad_length=0.01,
    aperture_radius=3e-4, crossover_radius=3e-5, cathode_temperature=1100.0,
    y_plate_length=0.02, y_plate_gap=0.004, y_plate_z=0.10, x_plate_length=0.025, x_plate_gap=0.006,
    x_plate_z=0.13, neck_radius=0.012, h_current=0.0, v_current=0.0, h_turns=50.0, v_turns=50.0,
    yoke_radius=0.02, yoke_length=0.05, yoke_z=0.18, yoke_dx=0.0, yoke_dy=0.0, yoke_dz=0.0,
    yoke_pitch=0.0, yoke_yaw=0.0, yoke_roll=0.0, ferrite_mu=1000.0, ferrite_radius=0.03,
    earth_bx=2e-5, earth_by=-4e-5, earth_bz=3e-5, shield_factor=5.0, rotation_turns=200.0,
    rotation_current=0.0, rotation_length=0.3, screen_z=0.45, faceplate_radius=0.6,
    faceplate_thickness=0.006, glass_index=1.52, lens_z=0.05, aluminium_thickness=1e-7,
    aluminium_z=13.0, aluminium_a=26.98e-3, aluminium_density=2700.0, aluminium_excitation=166*QE,
    sample_interval=1e-6, texel_area=TEXEL**2, fast_population=0.0, slow_population=0.0, dose=0.0,
    hit_time=0.0, frame_interval=SAMPLES*1e-6, fast_lifetime=40e-6, bimolecular_rate=1e-9,
    trap_branching=0.3, center_count=1e12, excitation_energy=9*QE, initial_efficiency=0.2,
    aging_coefficient=0.0, texel_x=0.0, texel_y=0.0,
)
# (name, step, multiplicative, label)
CONTROLS = [
    ("audio_gain", 1.1, True, "AUDIO -> V yoke A"),
    ("h_sweep", 1.1, True, "flyback sweep A"),
    ("sweep_time", 1.06, True, "TIME/DIV sweep s"),
    ("trigger_level", 0.05, False, "trigger level"),
    ("trigger_slope", 2.0, False, "trigger slope +/-"),
    ("y_gain", 1.06, True, "VOLTS/DIV y gain"),
    ("y_position_voltage", 2.0, False, "y position V"),
    ("x_gain", 1.06, True, "x gain"),
    ("x_position_voltage", 2.0, False, "x position V"),
    ("grid_voltage", 1.0, False, "INTENSITY grid V"),
    ("focus_voltage", 5.0, False, "FOCUS V"),
    ("astigmatism_voltage", 0.25, False, "ASTIG V"),
    ("rotation_current", 0.002, False, "TRACE ROTATION A"),
    ("h_current", 0.002, False, "yoke H offset A"),
    ("v_current", 0.002, False, "yoke V offset A"),
    ("yoke_roll", 0.02, False, "yoke roll rad"),
    ("yoke_pitch", 0.01, False, "yoke pitch rad"),
    ("yoke_yaw", 0.01, False, "yoke yaw rad"),
    ("yoke_dz", 0.002, False, "yoke slide m"),
    ("shield_factor", 1.1, True, "mu-metal shield factor"),
    ("supply_resistance", 1.1, True, "HV supply R ohm"),
    ("slew_limit", 1.1, True, "amp slew V/s"),
    ("ringing_frequency", 1.06, True, "amp ringing rad/s"),
    ("decay_rate", 1.06, True, "amp damping 1/s"),
    ("fast_lifetime", 1.1, True, "phosphor lifetime s"),
    ("exposure", 1.1, True, "display exposure"),
]
WAVES = ("sine", "square", "triangle", "saw", "sine+harmonic")


def load(dirname, size):
    pieces = {s: LLVMPiece.load(HERE / dirname / f"{s}.native.piece", retain_compilation=False)
              for s, _ in crt.STAGES}
    names = set(PARAMS)
    for p in pieces.values():
        names |= set(p.argument_names) | set(p.output_names)
    arena = {n: np.zeros(size, dtype=np.float64) for n in names}
    for k, v in PARAMS.items():
        arena[k][:] = v
    for s, _ in crt.STAGES:                     # one plain pass so every column is sensible
        p = pieces[s]
        for n, v in zip(p.output_names, p(*(arena[a] for a in p.argument_names))):
            arena[n][:] = v
    for p in pieces.values():
        p.instantiate({a: arena[a] for a in p.argument_names}, {o: arena[o] for o in p.output_names})
    return pieces, arena


def run(pieces, arena, stage):
    p = pieces[stage]
    out = p(*(arena[a] for a in p.argument_names))
    for n, v in zip(p.output_names, out):
        if v is not arena[n]:
            arena[n][:] = v


class Scope:
    def __init__(self, audio):
        self.audio = audio
        dt = 1.0/audio.rate                      # one law step per audio sample
        PARAMS.update(dt=dt, sample_interval=dt, frame_interval=SAMPLES*dt)
        self.free_run, self.xy, self.persist = True, False, False
        self.seq, self.a1 = load("pieces_b1", 1)
        self.beam, self.ab = load("pieces_b256", B)
        self.knobs = {**{k: PARAMS[k] for k, *_ in CONTROLS if k in PARAMS},
                      "audio_gain": 0.6, "h_sweep": 0.7, "exposure": 1.0}
        self.wave = 0
        self.state = dict(mode=0.0, phase=0.0, x_plate=0.0, x_plate_rate=0.0, y_plate=0.0,
                          y_plate_rate=0.0, anode_voltage=PARAMS["anode_voltage"])
        self.t = 0.0
        self.clear()
        self.seq_out = [n for s in SEQ for n in self.seq[s].output_names]
        centres = (np.arange(GRID) + 0.5 - GRID/2)*TEXEL
        self.tx, self.ty = np.meshgrid(centres, centres)
        self.peak = 1e-30

    def clear(self):
        self.fast = np.zeros(GRID*GRID)
        self.slow = np.zeros(GRID*GRID)
        self.dose = np.zeros(GRID*GRID)

    def signal(self, t):
        f, a = self.knobs["signal_frequency"], self.knobs["signal_amplitude"]
        ph = (f*t) % 1.0
        w = WAVES[self.wave]
        if w == "sine":
            return a*math.sin(2*math.pi*ph)
        if w == "square":
            return a if ph < 0.5 else -a
        if w == "triangle":
            return a*(4*ph - 1 if ph < 0.5 else 3 - 4*ph)
        if w == "saw":
            return a*(2*ph - 1)
        return a*(0.7*math.sin(2*math.pi*ph) + 0.3*math.sin(6*math.pi*ph))

    def constants(self, arena):
        for k, v in self.knobs.items():
            if k in arena:
                arena[k][:] = v
        # The yoke law has no zero-field branch (it divides by |B|); a 1 nA
        # residual keeps it on its finite side, far below the earth's field.
        if "h_current" in arena and abs(self.knobs["h_current"]) < 1e-9 and abs(self.knobs["v_current"]) < 1e-9:
            arena["h_current"][:] = 1e-9

    def autofocus(self):
        best, err = self.knobs["focus_voltage"], float("inf")
        a = self.ab
        self.constants(a)
        path = PARAMS["screen_z"] - PARAMS["lens_z"]
        for v in np.linspace(300.0, 2800.0, 120):
            a["focus_voltage"][:] = v
            run(self.beam, a, "crt_optics")
            e = abs(a["focus_x"][0] - path) + abs(a["focus_y"][0] - path)
            if e < err:
                best, err = float(v), e
        self.knobs["focus_voltage"] = best

    def frame(self):
        a1, dt = self.a1, PARAMS["dt"]
        self.constants(a1)
        per = {n: np.empty(SAMPLES) for n in self.seq_out}
        state_cols = {n: np.empty(SAMPLES) for n in self.state}
        sound = self.audio.latest(SAMPLES + 1).astype(np.float64)
        if self.free_run:                        # trigger input always crossing: re-arms at once
            trig = np.where(np.arange(SAMPLES + 1) % 2 == 0, -1.0, 1.0)*self.knobs["trigger_slope"]
        else:
            trig = sound[:, 0]
        prev = trig[0]
        for k in range(SAMPLES):
            now = trig[k + 1]
            a1["signal"][0], a1["signal_previous"][0] = now, prev
            for n, v in self.state.items():
                a1[n][0] = v
                state_cols[n][k] = v
            for s in SEQ:
                run(self.seq, a1, s)
            for n in self.seq_out:
                per[n][k] = a1[n][0]
            self.state = dict(mode=a1["mode_next"][0], phase=a1["phase_next"][0], x_plate=a1["x_plate_next"][0],
                              x_plate_rate=a1["x_plate_rate_next"][0], y_plate=a1["y_plate_next"][0],
                              y_plate_rate=a1["y_plate_rate_next"][0], anode_voltage=a1["anode_voltage_next"][0])
            prev = now
        self.t += SAMPLES*dt

        ab = self.ab
        self.constants(ab)
        left, right = sound[1:, 0], sound[1:, 1]
        g = self.knobs["audio_gain"]
        h_drive = g*right if self.xy else self.knobs["h_sweep"]*per["sweep_drive"]
        h_cur = self.knobs["h_current"] + h_drive
        v_cur = self.knobs["v_current"] + g*left
        # The yoke law divides by |B|: no zero-field branch, so 1 nA floor.
        zero = (np.abs(h_cur) < 1e-9) & (np.abs(v_cur) < 1e-9)
        h_cur = np.where(zero, 1e-9, h_cur)
        want = ("screen_x", "screen_y", "sigma_x", "sigma_y", "stretch_x", "stretch_y",
                "cos_incidence", "deposited_energy")
        hit = {n: np.empty(SAMPLES) for n in want}
        for c in range(0, SAMPLES, B):
            for n, col in {**per, **state_cols}.items():
                if n in ab:
                    ab[n][:] = col[c:c+B]
            ab["h_current"][:] = h_cur[c:c+B]
            ab["v_current"][:] = v_cur[c:c+B]
            for s in BEAM:
                run(self.beam, ab, s)
            for n in want:
                hit[n][c:c+B] = ab[n]
        for n in want:
            hit[n] = np.nan_to_num(hit[n])

        # texel-sample pairs in a window around each landing point
        sig = max(float(np.max(hit["sigma_x"])), float(np.max(hit["sigma_y"])), TEXEL)
        r = int(min(MAX_WINDOW, math.ceil(4*sig/TEXEL)))
        off = np.arange(-r, r + 1)
        ox, oy = np.meshgrid(off, off)
        ox, oy = ox.ravel(), oy.ravel()
        ix = np.floor(hit["screen_x"]/TEXEL + GRID/2).astype(int)
        iy = np.floor(hit["screen_y"]/TEXEL + GRID/2).astype(int)
        live = hit["deposited_energy"] > 0
        si = np.repeat(np.nonzero(live)[0], ox.size)
        px = (ix[live][:, None] + ox[None, :]).ravel()
        py = (iy[live][:, None] + oy[None, :]).ravel()
        keep = (px >= 0) & (px < GRID) & (py >= 0) & (py < GRID)
        si, px, py = si[keep], px[keep], py[keep]
        energy = np.zeros(GRID*GRID)
        when = np.zeros(GRID*GRID)
        if si.size:
            rows = {"texel_x": (px + 0.5 - GRID/2)*TEXEL, "texel_y": (py + 0.5 - GRID/2)*TEXEL,
                    **{n: hit[n][si] for n in want}}
            tex = self.beam["crt_texel"]
            got = np.empty(si.size)
            for c in range(0, si.size, B):
                n = min(B, si.size - c)
                for a in tex.argument_names:
                    if a in rows:
                        col = rows[a][c:c+n]
                        ab[a][:n] = col
                        ab[a][n:] = col[-1]
                run(self.beam, ab, "crt_texel")
                got[c:c+n] = ab["texel_energy"][:n]
            got = np.nan_to_num(got)
            idx = py*GRID + px
            np.add.at(energy, idx, got)
            np.add.at(when, idx, got*si*dt)
        when = np.where(energy > 0, when/np.maximum(energy, 1e-300), 0.0)

        if not self.persist:                     # raw monitor: this frame's deposit only
            return energy.reshape(GRID, GRID), r, hit
        lum = np.empty(GRID*GRID)
        cols = {"fast_population": self.fast, "slow_population": self.slow, "dose": self.dose,
                "texel_energy": energy, "hit_time": when}
        for c in range(0, GRID*GRID, B):
            for n, col in cols.items():
                ab[n][:] = col[c:c+B]
            run(self.beam, ab, "crt_phosphor")
            self.fast[c:c+B] = ab["fast_population_next"]
            self.slow[c:c+B] = ab["slow_population_next"]
            self.dose[c:c+B] = ab["dose_next"]
            lum[c:c+B] = ab["luminance"]
        return lum.reshape(GRID, GRID), r, hit


def main():
    pygame.init()
    view = 720
    screen = pygame.display.set_mode((view + 360, view))
    pygame.display.set_caption("CRT scope: native law stages")
    font = pygame.font.SysFont("consolas", 15)
    audio = Loopback()
    scope = Scope(audio)
    scope.autofocus()
    sel, clock = 0, time.perf_counter()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                big = 10 if ev.mod & pygame.KMOD_SHIFT else 1
                if ev.key == pygame.K_UP:
                    sel = (sel - 1) % len(CONTROLS)
                elif ev.key == pygame.K_DOWN:
                    sel = (sel + 1) % len(CONTROLS)
                elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    name, step, mult, _ = CONTROLS[sel]
                    sign = 1 if ev.key == pygame.K_RIGHT else -1
                    if name == "trigger_slope":
                        scope.knobs[name] = -scope.knobs[name]
                    elif mult:
                        scope.knobs[name] *= step**(sign*big)
                    else:
                        scope.knobs[name] += sign*step*big
                elif ev.key == pygame.K_t:
                    scope.free_run = not scope.free_run
                elif ev.key == pygame.K_x:
                    scope.xy = not scope.xy
                elif ev.key == pygame.K_p:
                    scope.persist = not scope.persist
                    scope.clear()
                elif ev.key == pygame.K_f:
                    scope.autofocus()
                elif ev.key == pygame.K_c:
                    scope.clear()
                elif ev.key == pygame.K_r:
                    scope = Scope(audio)
                    scope.autofocus()
        lum, window, hit = scope.frame()
        scope.peak = max(scope.peak*0.97, float(np.percentile(lum, 99.9)), 1e-30)
        img = np.clip(lum/scope.peak*scope.knobs["exposure"], 0, 1)**0.55
        rgb = np.zeros((GRID, GRID, 3), dtype=np.uint8)
        rgb[..., 1] = (img*255).astype(np.uint8)
        rgb[..., 0] = rgb[..., 2] = (img**3*150).astype(np.uint8)
        surf = pygame.surfarray.make_surface(np.transpose(rgb[::-1], (1, 0, 2)))
        screen.fill((10, 10, 12))
        screen.blit(pygame.transform.smoothscale(surf, (view, view)), (0, 0))
        for g in range(1, 10):
            c = (25, 40, 25)
            pygame.draw.line(screen, c, (g*view//10, 0), (g*view//10, view))
            pygame.draw.line(screen, c, (0, g*view//10), (view, g*view//10))
        now = time.perf_counter()
        fps, clock = 1.0/max(now - clock, 1e-6), now
        lines = [f"audio {audio.rate} Hz loopback  peak {float(np.abs(audio.latest(2048)).max()):.2f}",
                 f"trigger {'free run' if scope.free_run else 'audio'} (T)   "
                 f"{'X-Y' if scope.xy else 'flyback sweep'} (X)   persistence {'on' if scope.persist else 'off'} (P)", f"{fps:5.1f} fps  window {2*window+1}^2 texels",
                 f"anode {scope.state['anode_voltage']:.1f} V", ""]
        for i, (name, _, _, label) in enumerate(CONTROLS):
            v = scope.knobs[name]
            lines.append(("> " if i == sel else "  ") + f"{label:22s} {v: .4g}")
        lines += ["", "Up/Down select  Left/Right turn", "Shift x10  T X P modes  F focus  C clear", "R reset  Esc quit"]
        for i, text in enumerate(lines):
            color = (120, 255, 140) if text.startswith(">") else (170, 190, 170)
            screen.blit(font.render(text, True, color), (view + 14, 10 + i*19))
        pygame.display.flip()


if __name__ == "__main__":
    main()
