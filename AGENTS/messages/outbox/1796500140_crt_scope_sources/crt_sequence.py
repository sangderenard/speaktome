"""Run the CRT stage pieces as a serial kernel sequence: each stage's output
columns feed the stages after it."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from src.compiler.native_law_kernels import LLVMPiece

spec = importlib.util.spec_from_file_location("crt_system", str(Path(__file__).with_name("crt_system.py")))
crt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crt)

import os
BATCH = int(os.environ.get("CRT_BATCH", "4096"))
QE = 1.602176634e-19

TUBE = dict(
    # timebase and signal
    mode=1.0, phase=0.3, signal=0.4, signal_previous=0.35, trigger_level=0.0, trigger_slope=1.0,
    sweep_time=5e-4, flyback_time=5e-5, sweep_amplitude=1.0, dt=1e-7,
    # amplifiers
    x_plate=10.0, x_plate_rate=0.0, y_plate=20.0, y_plate_rate=0.0, x_gain=60.0, y_gain=50.0,
    decay_rate=2e6, ringing_frequency=8e6, slew_limit=5e8, x_position_voltage=0.0, y_position_voltage=5.0,
    # supply and gun (intensity pot = grid_voltage)
    supply_voltage=3000.0, supply_resistance=1e6, anode_voltage=2990.0, grid_voltage=-20.0, blanking_voltage=100.0,
    gun_perveance=2e-8, amplification_factor=20.0, glass_permittivity=6.0, coating_area=0.03, glass_thickness=0.003,
    # focus / astigmatism pots and gun optics
    focus_voltage=900.0, lens_radius=0.004, crossover_distance=0.03, astigmatism_voltage=2.0, quad_radius=0.003,
    quad_length=0.01, aperture_radius=3e-4, crossover_radius=3e-5, cathode_temperature=1100.0,
    # plates
    y_plate_length=0.02, y_plate_gap=0.004, y_plate_z=0.10, x_plate_length=0.025, x_plate_gap=0.006,
    x_plate_z=0.13, neck_radius=0.012,
    # yoke (currents, turns, placement, tilt, roll, ferrite)
    h_current=0.05, v_current=-0.03, h_turns=50.0, v_turns=50.0, yoke_radius=0.02, yoke_length=0.05,
    yoke_z=0.18, yoke_dx=0.0, yoke_dy=0.0, yoke_dz=0.0, yoke_pitch=0.02, yoke_yaw=-0.01, yoke_roll=0.1,
    ferrite_mu=1000.0, ferrite_radius=0.03,
    # drift, faceplate, viewer
    earth_bx=2e-5, earth_by=-4e-5, earth_bz=3e-5, shield_factor=5.0, rotation_turns=200.0,
    rotation_current=0.01, rotation_length=0.3, screen_z=0.45, faceplate_radius=0.6,
    faceplate_thickness=0.006, glass_index=1.52, lens_z=0.05,
    # aluminium backing
    aluminium_thickness=1e-7, aluminium_z=13.0, aluminium_a=26.98e-3, aluminium_density=2700.0,
    aluminium_excitation=166*QE, sample_interval=1e-7,
    # phosphor texel
    texel_area=1e-8, fast_population=2e3, slow_population=1e3, dose=5.0, hit_time=3e-3,
    frame_interval=1/60, fast_lifetime=40e-6, bimolecular_rate=1e-6, trap_branching=0.2,
    center_count=1e9, excitation_energy=9*QE, initial_efficiency=0.2, aging_coefficient=1e-3,
)


def run(columns, pieces):
    columns = dict(columns)
    for stage, _ in crt.STAGES:
        piece = pieces[stage]
        missing = [a for a in piece.argument_names if a not in columns]
        if missing:
            raise KeyError(f"{stage}: no column for {missing}")
        for name, value in zip(piece.output_names, piece(*(columns[a] for a in piece.argument_names))):
            columns[name] = np.asarray(value, dtype=np.float64)
    return columns


if __name__ == "__main__":
    native = Path(sys.argv[1])
    pieces = {stage: LLVMPiece.load(native / f"{stage}.native.piece", retain_compilation=False)
              for stage, _ in crt.STAGES}
    columns = {k: np.full(BATCH, v, dtype=np.float64) for k, v in TUBE.items()}
    # A row per texel across the spot: the beam sample is the same, the texel moves.
    first = run({**columns, "texel_x": np.zeros(BATCH), "texel_y": np.zeros(BATCH)}, pieces)
    sx, sy = first["screen_x"][0], first["screen_y"][0]
    grid = (np.arange(BATCH) - BATCH//2)*2e-5
    out = run({**columns, "texel_x": sx + grid, "texel_y": np.full(BATCH, sy)}, pieces)
    for name in ("beam_current", "anode_voltage_next", "x_deflection_voltage", "y_deflection_voltage",
                 "x_after_x_plates", "y_after_x_plates", "yoke_turn_angle", "flight_time",
                 "screen_x", "screen_y", "cos_incidence", "sigma_x", "sigma_y", "deposited_energy"):
        print(f"{name:24s} {out[name][0]: .9e}")
    print(f"{'texel_energy row sum':24s} {out['texel_energy'].sum(): .9e}")
    print(f"{'luminance peak':24s} {out['luminance'].max(): .9e}")
