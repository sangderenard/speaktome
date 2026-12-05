# Handoff prompt: compiled Precision lane for the probe ground lead

Give everything below the line to the next agent as its prompt.

---

You are continuing work on the **turing** compiler: authored Python is reduced to SSA and emitted as native code. The goal is one sentence from the owner: **"fix the problem of the truncation"**.

The probe insert's `GROUND_LEAD` law (a SymPy law) compiles natively with a worst relative error of **1.85e-11 against a 60-digit reference**. That figure was measured 2026-12-05, before the work below. The cause is phase conditioning: `w*dt` reaches about 2100 rad, and one ulp of `w` is amplified. No respelling removes it.

The fix is a **precision domain**: the sensitive part runs on `Precision` (multi-limb expansion) values, eagerly and natively.

## Read first, and obey

- Turing's `AGENTS.md`, `src/compiler/AGENTS.md` and `src/common/tensors/AGENTS.md`. The concordance is authoritative; fix identities at their writer, never an intermediary.
- The owner's precision rules:
  - "you can create precision domains just by using a precision object";
  - Precision "has to be an ssa construct or metadata through the entire process of ssa";
  - "just use the right set and we'll demand it of ourselves". Eager and native share ONE wide-operation set; an operation the native pipeline cannot lower is a pipeline defect to fix, not a reason to narrow a section.
- **Read, don't infer.** Never claim the compiler "can't" do something without a real compile refusing it. Never write a cause into code or a report before you have watched it happen. Keep observed, inferred and unknown separate in everything you write.
- Fix both sides: the compiler pass AND the math. Never only route around.
- NEVER run the interpreter lane. No file-dumped logs: show output inline.
- Compiles are allowed for this work, at most 2 at a time. Give a complex law about 15 minutes. Run long compiles in the background.
- Kill only processes you started, by Windows pid.
- Commit only through the SpeakToMe checkout tools (`checkout_commit`, then `reviews_submit`), never raw git.
  - Repository `turing`, branch `claude/abstract-lambertw`.
  - Working folder: `C:\dev\Powershell\srv\state\content\checkouts\17\turing\claude__abstract-lambertw`.
  - Its `.git` is owned by the service account, so read-only git needs `git -c safe.directory=*`.
- Baseline on a clean worktree at a SHORT path (`git worktree add --detach C:/Users/alber/AppData/Local/Temp/wtl <sha>`), never with stash or `checkout -- <path>`. Remove it afterwards.
- Ask the owner one precise question only for a decision that is genuinely theirs.

## How the lane works (already built)

1. `src/compiler/precision_policy.py`: `PrecisionPolicy(samples=..., ulps=PRECISION_TIERS["faithful"])` plans which SSA values must be wide. `_WIDE_SET` is the one shared set, and `wide_operation_name` names a Call by its callee.
2. `src/compiler/native_package.py`: `pieces_from_equations(laws, batch, directory=..., precision_policies={law: policy})`. The law's source then carries `Precision.of(x, limbs)` ... `.collapse()` sections.
3. `src/common/tensors/topological_reducer.py`, `lower_python_precision`: arithmetic and methods on Precision operands are PLANTED as `precision_*` ops (`PRECISION_SINGULAR_NAMES`, `PRECISION_CLOSED_OPERATIONS`, `PRECISION_UNARY_FUNCTIONS`). `plant_call_vocabulary()` plants builtin `abs` and `AbstractTensor.where`.
4. `src/compiler/ir_identities.py`: `apply_precision_pipeline` / `lower_precision_operations` and `WideExpansionEmitter` expand each op over limbs. `wide_function` / `wide_circular` mirror the eager `Precision` identities exactly; the proof cores come from `signal_symbolic` (`proof_core`, `CORE_RADII`, `constant_limbs`).
5. `src/common/tensors/extended_precision.py`: the eager `Precision` class. Range-reduced sin/cos/tan, identity-extended expm1/log1p/sinh/cosh/tanh/atan, and ordering by the sign of the whole difference.

## Committed state

Branch `claude/abstract-lambertw`, commit `4e18beef7c2e78a4c4bdfa1c4200a84f6067ba87`, turing review `47ed930928cf498fb984ee340c24c9c5`.

The review deletes the branch when it lands. Once it has landed, open a fresh turing checkout from `main` (`checkout_open`) instead of using the old branch. This audit and handoff are on speaktome branch `claude/precision-lane-audit-handoff`.

The commit contains:
- the binder fix: the method binder no longer rebinds a planted `x.exp()` to the eager class. This was the baseline failure of `tests/test_precision_pipeline.py::...transcendental[Exp]`;
- the wide transcendentals, abs and select over limbs, plus physical-storage declarations on limb values;
- precision descriptor laws and path-closed precision fusion groups;
- the eager identities: A1 fixed (sin/cos/tan keep the argument's width); A2, the core-refusal test retargeted to `_core("sin")` on the owner's decision.

Receipts at commit:
- eager `tests/test_precision_surface.py` + `tests/test_rational_precision.py`: 42 passed;
- `test_precision_pipeline ...transcendental` (Exp, Log): 2 passed. On committed code before this work, Exp failed;
- eager vs 60 digits at 2 limbs, x from 0.3 to 1e9 rad: sin 3.51e-33, cos 7.06e-33, tan 8.0e-33, atan 9.82e-33;
- probe sections compile natively: abs (as `precision_abs`), where, compare, sin, sinh, exp. **None has been checked numerically natively.**

The full audit is `speaktome/AGENTS/experience_reports/1796476512_AUDIT_Precision_Lane_Truncation_Fix_State.md` (also on the service as report `1ec3d675`). Read it.

## What is broken now (start here)

The ground-lead compile WITH its precision policy is refused:

```
ConcordanceRefusal: physical structure lacks SSA identity:
('probe_ground_lead__probe_ground_lead@control:0', 2305843010213802810)
```

- **Inferred, not confirmed:** the new physical-storage declarations are the first suspect: `WideExpansionEmitter._physical_of`, the `revise_ssa_value` in `collapse()`, and the formal-limb mint.
- **Also inferred:** the compile log showed graph-build of source shaped like `Precision.sinh` / `Precision.cosh`'s return lines. If so, some `.sinh()` / `.cosh()` calls in the section were bound to the eager class instead of being planted.
- An earlier run refused with `function_output disagreement for ('exp_core', 0): recorded=(None, 115), proposed=(None, 67)`. Its cause is UNKNOWN. A guessed "two orders collide" fix was disproved and reverted. If it recurs, hook `book.post` for FUNCTION_OUTPUT `('exp_core', 0)` and print both posting stacks.

## Plan, in order

1. Trap the writer of value `2305843010213802810`. Hook the mint and the first post, print the stack and the instruction, and fix it at that pass. In the same run, print planted versus bound for every `.sinh()` / `.cosh()` call in the section.
2. Native numerics: build each probe section's library and compare against 60 digits.
   - sin/cos/tan at 1, 2100 and 1e6 rad;
   - sinh/cosh/tanh across their core radii and up to overflow: `exp` overflows past about 709, and tanh's `exp(2x)` past about 354; expansion arithmetic on inf gives NaN (finding A7);
   - atan, abs, where.
3. Ground lead: compile with the faithful-tier policy and report its worst error against 60 digits beside the 1.85e-11 narrow figure. Success is that number at the faithful tier.
4. Audit sweep, on the committed tree and on yours:
   - `tools/audit_identity_concordance.py`, before and after;
   - the targeted tests `test_precision_pipeline`, `test_complex_precision` (source-compiler case), `test_shader_precision_materialization` and `test_abstract_tensor_topological_reducer`;
   - grep callers of `Precision` for hashing, dict/set use and `==`-as-identity (finding A3: `__eq__` is overridden and `__hash__ = None`).
5. Raise with the owner, with receipts:
   - A4: `abs`, `AbstractTensor.where` and callee names are matched by SPELLING, and the wide set carries both `Sin` and `sin`;
   - A5: the Select concord passes arm a as receiver even when only arm b is wide;
   - A6: an absent limb count silently defaults to 2;
   - A10: `_physical_of` returns no declaration on a rank mismatch;
   - A11: path-closed fusion groups may enlarge precision regions.
6. Commit through the checkout tools with receipts, submit for review, and add a turing hazards entry (`python tools/hazards_log.py new`).
7. Then wire the policy into `probe_insert` / rows.

## Scripts

Write these to your own scratch folder and run them from the turing working folder.

`probe_insert` lives in the workspace repository (landed on `nogodsnomasters` at `f920401d`; the checkout path is below). The local `C:\dev\Powershell` tree may not have pulled it yet.

**`lead_native.py`**: compiles the ground lead with its policy and compares with 60 digits.

```python
import sys, ctypes
sys.path.insert(0, ".")
sys.path.insert(0, r"C:\dev\Powershell\srv\state\content\checkouts\17\workspace\claude__probe-insert\engine_toy")
import numpy as np, sympy as sp
from src.compiler.native_package import pieces_from_equations
from src.compiler.precision_policy import PrecisionPolicy, PRECISION_TIERS
import probe_insert as pi
name = "probe_ground_lead"; eqs = pi.GROUND_LEAD.law(); base = dict(pi.GROUND_LEAD.parameters)
presets = [pi.GROUND_LEAD_PRESETS["clip_15cm"], pi.GROUND_LEAD_PRESETS["spring"],
           {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 2000.0},
           {"ground_lead_inductance": 150e-9, "ground_lead_resistance": 600.0}]
rows = [{**base, **p, "dt": d, "source_voltage": a, "lead_current": b, "lead_voltage": c}
        for p in presets for d in (1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-3)
        for a, b, c in ((1.0, 0.0, 0.0), (-3.0, 2e-3, 0.7), (0.25, -1e-4, -0.1))]
policy = PrecisionPolicy(samples={n: np.array([float(r[n]) for r in rows]) for n in rows[0]},
                         ulps=PRECISION_TIERS["faithful"])
piece = pieces_from_equations({name: tuple(eqs)}, 1, directory=r"<scratch>\rows\probe_ground_lead_wide",
                              precision_policies={name: policy})[name]
lib = ctypes.CDLL(str(piece.artifact.library_path)); f = getattr(lib, f"{name}__{name}"); f.restype = None
exprs = {e.lhs.name: e.rhs for e in eqs}; worst = (0, None)
for vals in rows:
    bufs = [np.array([float(vals[k])]) for k in piece.argument_names] + [np.full(1, -12345.0) for _ in piece.output_names]
    f((ctypes.c_void_p*len(bufs))(*[b.ctypes.data for b in bufs]), None)
    for k, out in enumerate(piece.output_names):
        got = bufs[len(piece.argument_names) + k][0]
        ref = float(sp.N(exprs[out].subs({s: sp.Float(vals[s.name], 60) for s in exprs[out].free_symbols}), 60))
        e = abs(got - ref) / max(abs(ref), 1e-30)
        if not (e <= worst[0]): worst = (e, out, vals["dt"], got, ref)
print(f"native ground lead vs 60 digits: worst relative {worst[0]:.2e}: {worst[1:]}")
```

**`wide_probe.py`**: compiles one small Precision section per construct and prints its op profile and precision receipt, or the refusal.

```python
import sys, collections
sys.path.insert(0, ".")
from src.common.tensors import AbstractTensor
from src.common.tensors.extended_precision import Precision
from src.common.tensors.accelerator_backends.c_backend_llvm_ssa import c_backend_repository_ssa_reference
from src.compiler.fortran_c_shell import lower_ast_source_to_ssa
from src.compiler.native_law_kernels import batch_contract
HEAD = "from src.common.tensors.extended_precision import Precision\n\ndef tick(x, y):\n    x = Precision.of(x, 2)\n    y = Precision.of(y, 2)\n"
BODIES = {"where": "    p = x * y\n    m = p < x\n    t = AbstractTensor.where(m, p, x - y)\n    return t.collapse()\n",
          "abs": "    t = abs(x - y)\n    return t.collapse()\n",
          "sin": "    t = x.sin()\n    return t.collapse()\n",
          "sinh": "    t = x.sinh()\n    return t.collapse()\n"}
for name in (sys.argv[1:] or BODIES):
    try:
        module, _o, _e = lower_ast_source_to_ssa(HEAD + BODIES[name], "tick",
            python_bindings={"AbstractTensor": AbstractTensor, "Precision": Precision},
            tensor_ssa_reference=c_backend_repository_ssa_reference(), name=f"wide_probe_{name}",
            runtime_closure_only=True, extraction_contract=batch_contract("tick", ("x", "y"), 4))
        ops = collections.Counter(str(i.op) for f in module.functions.values() for b in f.blocks.values() for i in b.instrs)
        rec = module.metadata.get("precision_pipeline") or {}
        print(name, "OK", dict(ops), "lowered", {k: v for k, v in (rec.get("lowered_operations") or {}).items() if v})
    except Exception as error:
        print(name, "REFUSED", type(error).__name__, str(error)[:3000])
```

To see what reaches the precision pipeline, wrap `src.compiler.ir_identities.apply_precision_pipeline` and print each instruction's op, result id, argument ids and `callee`. That is how the `abs` → `Call unary_double` defect was found.

Report findings as: the two records that disagree, the value, the pass that wrote the wrong one, and the fix at that pass.
