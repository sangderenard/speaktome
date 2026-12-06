"""Link the 18 CRT stage pieces into one native call (compose_native_package),
prepare it once, and time the prepared round."""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from crt_sequence import BATCH, TUBE, crt, LLVMPiece  # noqa: E402
from src.compiler.native_package import compose_native_package  # noqa: E402

native, out = Path(sys.argv[1]), Path(sys.argv[2])
from src.compiler.native_package import pieces_from_equations  # noqa: E402
# The pieces are compiled in this process: composition reads the identity
# books that made them.
P = {}
_t = time.time()
for stage, equations in crt.stage_laws().items():
    P[stage] = pieces_from_equations({stage: equations}, BATCH, directory=native / stage)[stage]
    print(f"[{time.time()-_t:7.1f}s] piece {stage}", flush=True)

produced, arguments, lines = set(), [], []
for s, _ in crt.STAGES:
    p = P[s]
    for a in p.argument_names:
        if a not in produced and a not in arguments:
            arguments.append(a)
    targets = ", ".join(p.output_names) + ("," if len(p.output_names) == 1 else "")
    lines.append(f"    {targets} = {s}({', '.join(p.argument_names)})")
    produced |= set(p.output_names)
RETURNS = ("mode_next", "phase_next", "x_plate_next", "x_plate_rate_next", "y_plate_next", "y_plate_rate_next",
           "anode_voltage_next", "screen_x", "screen_y", "sigma_x", "sigma_y", "texel_energy",
           "fast_population_next", "slow_population_next", "dose_next", "luminance")
source = (f"def crt_round({', '.join(arguments)}):\n" + "\n".join(lines)
          + f"\n    return ({', '.join(RETURNS)})\n")
(out / "crt_round.py").parent.mkdir(parents=True, exist_ok=True)
(out / "crt_round.py").write_text(source, encoding="utf-8")
print(f"round source: {len(arguments)} arguments, {len(lines)} stage calls, {len(RETURNS)} returns", flush=True)

t0 = time.time()
package = compose_native_package(source, "crt_round", P, arguments, BATCH, directory=out / "package")
print(f"[{time.time()-t0:7.1f}s] one module: {package.library_path}", flush=True)

columns = {a: np.full(BATCH, float(TUBE.get(a, 0.0))) for a in arguments}
columns["texel_x"] = np.linspace(-0.04, 0.04, BATCH)
execution = package.prepare_execution(package.feeds(columns))
for _ in range(20):
    execution.run()
n = 400
t1 = time.perf_counter()
for _ in range(n):
    execution.run()
dt = (time.perf_counter() - t1)/n
print(f"prepared single call: {dt*1e3:.3f} ms/round, {dt/BATCH*1e9:.1f} ns/row (18 stages)", flush=True)
with open(out / "crt_round.package.pkl", "wb") as f:
    pickle.dump(package, f)
