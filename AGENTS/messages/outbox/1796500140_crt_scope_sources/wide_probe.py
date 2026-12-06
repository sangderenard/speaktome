"""Compile one small Precision section per construct; print its precision ops or its refusal."""
import sys, os, collections, traceback
sys.path.insert(0, ".")
from src.common.tensors import AbstractTensor
from src.common.tensors.extended_precision import Precision
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.native_law_kernels import batch_contract
HEAD = "from src.common.tensors.extended_precision import Precision\n\ndef tick(x, y):\n    x = Precision.of(x, 2)\n    y = Precision.of(y, 2)\n"
BODIES = {
    "where": "    p = x * y\n    m = p < x\n    t = AbstractTensor.where(m, p, x - y)\n    return t.collapse()\n",
    "compare": "    p = x * y\n    m = p >= x\n    n = p < y\n    k = m & n\n    t = p + x\n    return t.collapse(), k\n",
    "abs": "    t = abs(x - y)\n    return t.collapse()\n",
    "sinh": "    t = x.sinh()\n    return t.collapse()\n",
    "sin": "    t = x.sin()\n    return t.collapse()\n",
    "exp": "    t = x.exp()\n    return t.collapse()\n",
    "exp1": "    t = x.exp() + y\n    return t.collapse()\n",
}
for name in (sys.argv[1:] or BODIES):
    source = HEAD + BODIES[name]
    try:
        module, _o, _e = lower_ast_source_to_ssa(
            source, "tick", python_bindings={"AbstractTensor": AbstractTensor, "Precision": Precision},
            tensor_ssa_reference=c_backend_repository_ssa_reference(), name=f"wide_probe_{name}",
            runtime_closure_only=True, extraction_contract=batch_contract("tick", ("x", "y"), 4))
        ops = collections.Counter(str(i.op) for f in module.functions.values() for b in f.blocks.values() for i in b.instrs)
        receipt = module.metadata.get("precision_pipeline") or {k: v for k, v in module.metadata.items() if "precision" in k}
        print(name, "OK", dict(ops), flush=True)
        rec = module.metadata.get("precision_pipeline_receipt") or next((v for k, v in module.metadata.items() if "precision" in k and isinstance(v, dict) and "lowered_operations" in v), None)
        print(name, "RECEIPT", None if rec is None else (rec.get("status"), rec.get("lowered_operations")), flush=True)
    except Exception as error:
        print(name, "REFUSED", type(error).__name__, str(error)[:4000], flush=True)
        if os.environ.get("WIDE_TB"): traceback.print_exc()
        import re
        ids = {int(v) for v in re.findall(r"value (\d+)[: ]", str(error))}
        result = getattr(error, "rejected_source_result", None)
        module = result[0] if isinstance(result, tuple) else result
        if module is not None and ids and hasattr(module, "functions"):
            from src.compiler.ssa_record_return_state import posted_ssa_value_fact as _f
            book = module.metadata.get("identity_book")
            for fname, f in module.functions.items():
                for b in f.blocks.values():
                    for i in b.instrs:
                        if i.res is not None and int(i.res.id) in ids:
                            print("  INSTR", fname[-40:], i.op, dict(i.attributes or {}).get("lowered_from"), flush=True)
                            for a in [*i.args, i.res]:
                                print("     ", int(a.id), a.dtype, tuple(a.shape or ()), dict(a.accounting or {}), _f(f, int(a.id), book=book), flush=True)
