# Compiled Precision lane for the probe ground lead: state, audit, continuation

**Date:** 2026-12-05 UTC
**Author:** operator-claude (Claude Code session a9d34fcb)
**Branch:** turing `claude/abstract-lambertw`. The managed checkout is `srv/state/content/checkouts/17/turing/claude__abstract-lambertw`.
**HEAD:** `9ed7ba7e4`. It is landed: review `8bed6e54` has standing `landed`, and HEAD is contained in `origin/main`. Review `277b252c` (LambertW) is also landed. Workspace review `532bba1b` (`claude/probe-insert`) landed together with it at `f920401d`.
**Committed (update 2026-12-05):** `4e18beef7` on `claude/abstract-lambertw`, turing review `47ed930928cf498fb984ee340c24c9c5`. It holds the 8 source files of §3 plus the A2 test retarget. Final receipts: eager suites 42 passed; `test_precision_pipeline ...transcendental` 2 passed. The handoff prompt is `speaktome/AGENTS/messages/outbox/1796476512_Precision_Lane_Handoff_Prompt.md`.

Evidence grades used below:
- **Observed:** measured in this session, with the command named.
- **Inferred:** reasoned, not watched happen.
- **Unknown:** not determined.

## 1. Goal

The owner set this thread's goal: "the only care anyone has is you fix the problem of the truncation".

The probe insert's GROUND_LEAD law compiles natively with a worst relative error of **1.85e-11 against 60 digits**. That figure was observed earlier on 2026-12-05 and has not been remeasured since. The limit is phase conditioning: `w*dt` reaches about 2100 rad, which amplifies one ulp of `w`. This is not a cancellation that a respelling could remove.

Owner instructions:
- "remember you can create precision domains just by using a precision object".
- Precision "has to be an ssa construct or metadata through the entire process of ssa".
- "just use the right set and we'll demand it of ourselves".

The route is therefore: `PrecisionPolicy` plans wide sections, and the law source carries `Precision.of(...)` / `.collapse()`. The compiler's precision pipeline (`lower_python_precision`, then `apply_precision_pipeline` and `WideExpansionEmitter`) lowers every operation in a section over limbs. Eager and native share one operation set (`precision_policy._WIDE_SET`).

The owner asked whether this opened an SSA-level can of worms that an eager-only approach would have avoided. My answer was a partial confirm. The owner chose "Keep going".

## 2. What is now true

### Observed

- **Baseline failure.** On committed code, `tests/test_precision_pipeline.py::test_symbolic_law_compiler_concords_precision_transcendental[Exp]` failed with a receiver class concordance refusal. The method binder rebound the planted `x.exp()` to the eager `Precision.exp`. With the binder skip, `[Exp]` and `[Log]` pass (2 passed).
  - This was measured before the last two edits (the abs `tensor` drop and the `signal_symbolic` rename). **It has not been rerun since.**
- **Probe sections compile natively** (`scratchpad/wide_probe.py`):
  - remeasured after the last edits: `where` (2 Selects) and `abs` (`precision_abs: 1`, sign test plus per-limb select, no `unary_double`);
  - measured earlier in the session: `sin`, `sinh`, `exp`, `exp1`, `compare`.
  - **No native numeric check has been made for any of these.** Only the compile and the op profile are observed.
- **Eager identities checked against 60 digits at 2 limbs:** `tan` 1.51e-41, `atan` 9.82e-33.
- **The eager suite now fails two tests that pass on committed code.** `tests/test_precision_surface.py` plus `tests/test_rational_precision.py`: 2 failed, 40 passed on my tree. The same two tests pass on the committed code; I measured that in a temporary clean worktree at `C:/Users/alber/AppData/Local/Temp/wtl` on `9ed7ba7e4`, now removed.
  - `test_transcendentals_are_evaluated_at_the_value_s_own_width`: `Precision.sin` returns 3 limbs for a 2-limb argument. **This is my bug, finding A1.**
  - `test_a_core_refuses_outside_the_interval_it_was_proven_on`: public `.sin()` no longer refuses at 2.0 because it now range-reduces. The core itself still refuses. See A2.
- **The full ground-lead compile with the policy is refused** (`scratchpad/lead_traced.py`, the last run):
  `ConcordanceRefusal: physical structure lacks SSA identity: ('probe_ground_lead__probe_ground_lead@control:0', 2305843010213802810)`.
- The previous run refused instead with `function_output disagreement for ('exp_core', 0): recorded=(None, 115), proposed=(None, 67)`.
  - The traced rerun hooked `compile_sympy_equations` and printed **no** `*_core` compile at all.
  - So my stated cause ("two orders of exp_core in one book") is **not confirmed**. The cause of that refusal is unknown.

### Inferred, not confirmed

- In the last compile log, graph-build entries at lines 747 and 754 show a `'sinh'` / `'cosh'` constant at col 35 and a Name `inside` at col 89. That is the shape of `Precision.sinh` / `Precision.cosh`'s return lines (`extended_precision.py:1267`, `:1274`).
- So the compiler probably ingested the eager class bodies, which means some `.sinh()` / `.cosh()` calls in the section were not planted as Precision operations.

## 3. The uncommitted changes, file by file, with audit

### 3.1 `src/common/tensors/extended_precision.py` (+140)

What changed:
- Precision ordering by the sign of the whole difference (`__lt__` … `__ne__`), with `__hash__ = None`.
- `_within(radius)` selects the core argument *before* the core.
- `_quarter_turns`: quadrant from the collapsed value, `k*pi/2` subtracted at width+1, one correction.
- `sin`, `cos` and `tan` range-reduce. `log` calls `_core("log1p")` directly, avoiding recursion.
- `expm1`, `log1p`, `sinh`, `cosh` and `tanh` use the core inside its radius and a cancellation-free identity outside it.
- `atan` uses a sign fold, `1/x` past 1 and `pi/4` past `tan(pi/8)`.

Audit:
- **A1 (bug, observed): FIXED 2026-12-05.** `_quarter_turns` subtracted a width+1 `half_pi`. Under COMBINE="widest" the result kept limbs+1, so `sin`, `cos` and `tan` returned wider values than their argument.
  - Fix: the reduced remainder is narrowed with the library's own `renormalise(terms, self.limbs)` (`extended_precision.py:274`), which folds the tail into the last limb (nearest value). The native `wide_circular` already renormalises the same way through `add_expansions(..., width)`.
  - Receipts after the fix:
    - eager suites: 1 failed (A2 only), 41 passed;
    - against 60 digits at 2 limbs, x in {0.3, 1, 2, -2.5, 100, 2100, 2100.123456789, -2099.9, 1e6, 1e9}: sin 3.51e-33, cos 7.06e-33, tan 8.0e-33, all at 2 limbs;
    - the earlier tan check moved from 1.51e-41 to 9.40e-33. The 1.51e-41 came from the stray third limb; 9.40e-33 is at the 2-limb unit (2^-106 ≈ 1.2e-32); atan is unchanged at 9.82e-33.
- **A2: RESOLVED 2026-12-05 (owner: "Retarget to the core").** The test's subject is "a core refuses outside its interval", and public `sin` is no longer the bare core.
  - `test_a_core_refuses_outside_the_interval_it_was_proven_on` now calls `_core("sin")` on 2.0.
  - Eager surface and rational suites: **42 passed**.
- **A3 (risk, not audited).** Overriding `==` and `!=` and making Precision unhashable changes behaviour for any code that hashes a Precision, uses it as a dict key or set member, or uses `==` for identity. 40 eager tests pass. I have not grepped callers.
- **A7 (risk, not tested).** The identities outside each radius call `exp` on large arguments:
  - `tanh` uses `exp(2x)`, which overflows past about 354;
  - `sinh` and `cosh` use `exp(±x)`, which overflows past about 709.
  - Expansion arithmetic on `inf` (two-sum of inf) gives NaN.
  - Not tested eager or native. Whether the ground lead's arguments reach this range is unknown.

### 3.2 `src/common/tensors/topological_reducer.py` (+127)

What changed:
- `PRECISION_CLOSED_OPERATIONS` gains Sin, Cos, Tan, Sinh, Cosh, Tanh, Atan, Expm1, Log1p, Abs and Select. A new `PRECISION_UNARY_FUNCTIONS` table is added.
- The method binder skips nodes carrying `python_precision_operator`. This is the baseline Exp fix.
- `precision_methods` is now built from the table.
- A new `plant_call_vocabulary()` plants builtin `abs(x)` and `AbstractTensor.where(c, a, b)` on Precision operands. It drops the catalog spelling `tensor` and runs inside the method/operator fixed point.
  - Without the drop, `abs` was emitted as `Call unary_double` and lost its tail limb (observed). The precedent is `_drop_spelled_tensor_operation`, `:740`.

Audit:
- **A4 (rule tension).** Planting matches the spellings `abs` and `AbstractTensor.where`.
  - Existing precedent: the method planting already matches method names.
  - The memory rule "Declare, don't string-match" argues against this. The owner should decide whether a declared vocabulary table is required.
- **A5 (identity question).** For Select, `concord_operator` passes arm `a` (`operand_ids[1]`) as the receiver even when only arm `b` is wide. The class comes from the wide arm; the receiver id may be the narrow one.
- The debug prints are removed (grep for `WIDE_DEBUG` / `_dbg_os` is clean).

### 3.3 `src/compiler/ir_identities.py` (+318)

What changed:
- `WideExpansionEmitter`: `wide_abs`, `_wide_within`, `_wide_fill`, `wide_circular` and `wide_function` mirror the eager identities over limbs.
- `_physical_of` declares span or scalar storage on limb mints, in `fresh`, `put`, `compare` and `_predicate`.
- Formal limbs carry the formal's posted physical facts.
- `collapse()` revises the original value's storage from its limbs when the storage was None.
- The lowering gains branches for the wide functions and for `precision_select`. The FMA set gains the new functions.

Audit:
- **A8 (gap).** No native numeric verification of any wide function. Compile success is all that is observed.
- **A9 (gap, central to the goal).** `wide_circular` reduces the head with the existing `circular_reduction`, adds the tail limbs and applies one quarter-turn correction. Accuracy at the ground lead's actual phase (about 2100 rad), and at large phases generally, is unmeasured. This is the operation the whole effort exists for.
- **A6 (inherited precedent).** The new branches default to `precision_limbs or 2`, as the existing exp/log branches do. An absent fact silently becomes width 2 rather than a refusal.
- **A10.** `_physical_of` returns None, which means no declaration, when the operand rank does not match the shape. `collapse()` revises only when the recorded storage is None.
  - Inferred: these declarations are the first place to look for today's "physical structure lacks SSA identity" refusal. Not confirmed.

### 3.4 `src/compiler/glsl_deployment_strategy.py` (+32)

What changed:
- The precision descriptor maps `select` to `where`, and every unary or binary elementwise op to its ordinary descriptor.
- `expm1` and `log1p` join `_ELEMENTWISE_UNARY_OPERATIONS`.
- The runtime-sized re-evaluation now covers unary ops.
- `_precision_indivisible_node_groups` closes each group over every executable node on a path between members. This fixed the where/compare fusion cycle (observed).

Audit:
- **A11 (unmeasured effect).** The path closure can enlarge precision regions in large laws. It was measured only on the probes and the Exp/Log tests.

### 3.5 `src/compiler/precision_policy.py` (+43)

What changed:
- `_WIDE_SET` is one set for both eager and native: arithmetic, the transcendentals, Abs, Select, comparisons and boolean ops.
- `wide_operation_name` names a Call by `tensor_operation` or `callee`.

Audit:
- **A4 again.** Callee strings are matched against the set, and the set carries both `Sin` and `sin` spellings. That is two vocabularies; compare the memory rule "Tape vs catalogue vocabularies".

### 3.6 Smaller files

- `native_package.py`: `pieces_from_equations(..., precision_policies=)`, plus a `Precision` binding.
- `external_functions.py`: passes `precision_policy` through to the source writer.
- `elementwise.py`: `where` with Precision or rational arms delegates to `extended_precision.where`.
- **CORRECTION, 2026-12-05 (later): A12 was wrong.** Codex (turing `f99da0e9`, hazards `20261205T154646Z_codex-precision-lane-truncation.md`) found two `materialise("exp", order)` calls, orders 38 and 22, posting different `FUNCTION_OUTPUT` values to `('exp_core', 0)` in one book. So naming each core by its order was the right fix, and it is now on main. My traced rerun showed no core compile and I read that as disproof; I did not establish why the hook saw nothing. The same commit fixed the ground lead's refusal and measured it at 3.12e-14 against 60 digits (faithful tier). The truncation goal is met for the ground lead.
- `signal_symbolic.py`: **reverted at the end of this audit (A12), wrongly (see the correction above).**
  - I had renamed the core program to `{name}_core_order{order}`, with a source comment claiming two orders collided.
  - The traced run did not support that claim, so the file is back to the committed code (empty diff).
- `process_graph_fusion.py`: shows as modified, but the diff is empty ignoring line endings. Debug was added and removed.

### 3.7 Audits not yet run

- `tools/audit_identity_concordance.py`, before and after (required by turing `AGENTS.md`).
- Targeted compile tests on both trees: `test_precision_pipeline`, `test_complex_precision` (source compiler case), `test_shader_precision_materialization`, `test_abstract_tensor_topological_reducer`.
- A grep of callers for A3.

## 4. Continuation plan, in order

1. ~~**A1:** keep `sin`, `cos` and `tan` at the argument's width.~~ Done (§3.1); the eager suites are now 1 failed (A2), 41 passed.
2. ~~**A2:** owner decision on the core-refusal test.~~ Retargeted to `_core("sin")`; 42 passed.
3. **The `exp_core` refusal (cause unknown; the rename is reverted):** if it recurs, hook `book.post` for FUNCTION_OUTPUT `('exp_core', 0)` and print both posting stacks.
4. **Today's refusal.** Trap the mint and first post of value `2305843010213802810` in `probe_ground_lead__probe_ground_lead@control:0`. Name the pass that built the physical structure without an SSA identity, and fix it at that writer.
   - In the same run, print planted versus bound for every `.sinh()` / `.cosh()` call in the section, to confirm or refute the eager-body ingestion in §2.
5. **Native numerics (A8, A9):** build each probe section's DLL and check it against 60 digits. Cover `sin`, `cos` and `tan` at phases 1, 2100 and 1e6 rad; `sinh`, `cosh` and `tanh` across their radii and up to the overflow range (A7); `atan`; `abs`; `where`.
6. **Ground lead** (`scratchpad/lead_native.py`, about 15 minutes allowed): compile with `PrecisionPolicy(ulps=PRECISION_TIERS["faithful"])` and report the worst error against 60 digits next to the 1.85e-11 narrow figure.
7. **Audit sweep:** concordance audit before and after, the targeted tests listed in §3.7 on the committed and the changed tree, and the A3 grep.
8. **Owner decisions** to raise with the receipts: A4 (spelling-matched vocabulary), A5, A6, A10 and A11.
9. **Commit** through the speaktome checkout tools with these receipts, submit for review, and write a turing hazards entry (`python tools/hazards_log.py new`).
10. **Then:** wire the policy into `probe_insert` / rows.
    - Still parked: attenuator, front-end and bandwidth native compiles; CRT yoke; LR8 dsolve speed; torch-route ABI audit; stale gate baselines; remove `C:/temp/wtla`.

## 5. Lessons

- I stated a cause ("exp_core at two orders") and wrote it into a source comment before observing it. The traced run did not support it, and the change is reverted.
- Earlier I claimed the compiler "can't do sin" without seeing a refusal. The owner corrected this: read, don't infer. Every construct after that was probed with a real compile.
- A changed eager result needs the eager suite run on both trees. A1 was caught only because this audit ran it.

## Prompt history (this segment)

> nobody cares where, the only care anyone has is you fix the problem of the truncation

> do you see how abstract tensor will detect precision and adapt to it in the eager? … confirm/deny?

> Keep going

> can you make a report and continuation plan, with extensive audits, for what you're up to
