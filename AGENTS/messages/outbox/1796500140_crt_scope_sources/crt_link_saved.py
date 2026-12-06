"""After-the-fact link: the saved CRT stage pieces (built in another process)
joined at their ABI interfaces into one native module.  compose_native_package's
own steps, with lower_ast_source_to_ssa's retain_linked_piece_bodies=False."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from crt_sequence import BATCH, TUBE, crt, LLVMPiece  # noqa: E402
from src.common.tensors import AbstractTensor  # noqa: E402
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference  # noqa: E402
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa  # noqa: E402
from src.compiler.native_package import NativePackage, batch_contract  # noqa: E402
from src.compiler.ssa_c_backend import emit_ssa_module_to_c  # noqa: E402

native, out = Path(sys.argv[1]), Path(sys.argv[2])
P = {s: LLVMPiece.load(native / f"{s}.native.piece", retain_compilation=True) for s, _ in crt.STAGES}
source = (Path(sys.argv[3])).read_text(encoding="utf-8")
arguments = [a.strip() for a in source.split("(", 1)[1].split(")", 1)[0].split(",")]

t0 = time.time()
module, _outputs, exports = lower_ast_source_to_ssa(
    source, "crt_round",
    python_bindings={"AbstractTensor": AbstractTensor, **P},
    tensor_ssa_reference=c_backend_repository_ssa_reference(),
    name="crt_round_linked", runtime_closure_only=True,
    extraction_contract=batch_contract("crt_round", tuple(arguments), BATCH),
    retain_linked_piece_bodies=False,
)
artifact = emit_ssa_module_to_c(module, exports[0])
if not artifact.complete:
    raise RuntimeError("C emission shortfalls: " + "; ".join(f"{s.operation}: {s.reason}" for s in artifact.shortfalls[:6]))
artifact = artifact.compile(out / "package_linked", optimization="O2", link="static")
root = module.functions[exports[0]]
package = NativePackage(artifact=artifact, entry=exports[0], parameter_ids={
    str(k): int(v) for k, v in dict(root.metadata.get("parameter_names") or ()).items()})
print(f"[{time.time()-t0:7.1f}s] linked after the fact: {package.library_path}", flush=True)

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
print(f"prepared single call (linked saved pieces): {dt*1e3:.3f} ms/round, {dt/BATCH*1e9:.1f} ns/row", flush=True)
