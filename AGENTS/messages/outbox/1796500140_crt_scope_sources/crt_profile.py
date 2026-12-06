"""Bind every CRT stage piece to one column arena (LLVMPiece.instantiate):
inputs alias arena spans, outputs land in place in the arena.  Then time
each stage's round."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from crt_sequence import BATCH, TUBE, crt, LLVMPiece  # noqa: E402

native = Path(sys.argv[1])
P = {s: LLVMPiece.load(native / f"{s}.native.piece", retain_compilation=False) for s, _ in crt.STAGES}

names = set(TUBE) | {"texel_x", "texel_y"}
for p in P.values():
    names |= set(p.argument_names) | set(p.output_names)
arena = {n: np.zeros(BATCH, dtype=np.float64) for n in sorted(names)}
for k, v in TUBE.items():
    arena[k][:] = v
arena["texel_x"][:] = np.linspace(-0.04, 0.04, BATCH)
arena["texel_y"][:] = 0.0

# Run once unbound, in order, so every column holds a sensible value.
for s, _ in crt.STAGES:
    p = P[s]
    for n, v in zip(p.output_names, p(*(arena[a] for a in p.argument_names))):
        arena[n][:] = v

in_place = {}
for s, _ in crt.STAGES:
    p = P[s]
    p.instantiate({a: arena[a] for a in p.argument_names}, {o: arena[o] for o in p.output_names})
    in_place[s] = p.__dict__.get("in_place") or getattr(p, "in_place", None)


def round_(s):
    p = P[s]
    result = p(*(arena[a] for a in p.argument_names))
    for n, v in zip(p.output_names, result):
        if v is not arena[n]:
            arena[n][:] = v


rows = []
for s, _ in crt.STAGES:
    for _ in range(20):
        round_(s)
    n = max(5, 400*4096//BATCH)
    t0 = time.perf_counter()
    for _ in range(n):
        round_(s)
    dt = (time.perf_counter() - t0)/n
    landed = sum(1 for o in P[s].output_names
                 if P[s]._execution is not None and any(b is arena[o] for b in P[s]._execution.buffers.values()))
    rows.append((s, dt))
    print(f"{s:16s} {dt*1e6:9.1f} us/round  {dt/BATCH*1e9:7.2f} ns/row  outputs in place {landed}/{len(P[s].output_names)}",
          flush=True)

total = sum(dt for _, dt in rows)
seq = sum(dt for s, dt in rows if s in ("crt_timebase", "crt_amplifiers", "crt_supply"))
beam = sum(dt for s, dt in rows if s not in ("crt_timebase", "crt_amplifiers", "crt_supply", "crt_texel", "crt_phosphor"))
texel = dict(rows)["crt_texel"]
phos = dict(rows)["crt_phosphor"]
print(f"all stages one round: {total*1e3:.3f} ms; serial recurrence round {seq*1e6:.1f} us; "
      f"beam batch round {beam*1e6:.1f} us; texel round {texel*1e6:.1f} us; phosphor round {phos*1e6:.1f} us")
