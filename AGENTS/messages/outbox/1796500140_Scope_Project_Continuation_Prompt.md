# Continuation prompt: the "accurately bad" CRT oscilloscope project (scope probe insert, boards, canvas)

Give everything below the line to the next agent.

This prompt covers the WHOLE project. The earlier handoff (`1796476512_Precision_Lane_Handoff_Prompt.md`) covered only one sub-task: the Precision lane for the ground lead's truncation. That sub-task is now DONE (see "Status").

---

You are continuing a project in the SpeakToMe workspace (`C:\dev\Powershell`).

It spans three repositories:
- **workspace** (outer repo, branch `nogodsnomasters`): `engine_toy/` holds the boards;
- **turing**: the compiler (SymPy law to native);
- **nodus**: the canvas runtime where boards run.

Commit only through the SpeakToMe checkout tools (`checkout_open`, `checkout_commit`, `reviews_submit`), never raw git.

## What the owner wants, in their words

The project started on 2026-12-03 as "a tiny bit of fun":

> "there's an extreme crt simulation for an ascii oscilliscope ... we do the rays, the screen, the electric forces, we do field interaction and then the end result we hope for is an accurately bad crt display, and then we slight of hand the whole thing behind characters"

> "use the sympy math laws to code pipeline for the turing compiler, you should be able to make the crt sim largely out of constraining equations"

The ASCII half already exists: a performant ASCII video engine that runs on web shaders.

Then it grew a signal chain (2026-12-04):

> "start working on some tv control software and oscilloscope controls ... let's make our yolk have a few of these convenience boards made of other rules"

> "signal can be thought of as float tensor packets ... the llvm bakes of boards can be plugged into and composed from nodus canvas definitions, where you simply use the fifos as wires"

> "a jack into the yolk ... let's make that the archtype for uh signal ports, just like device front panel ports that hook to probes ... they have a switchable circuit for whatever protection or conditioning ... like a mixer it has a send port ... the probe sends there and comes back total wet mix ... we simulate as we go. check out the machine sim and how it defines machines, we're making something we want to use transparently with that system"

> "focus on a high quality scope probe baseline like you'd get on a dream scope, protect, allow adjustment, perhaps use our spectral analyzer filter band kernels ... design something that is going to be the s tier probe insert and then we'll place some probe outputs from our circuit to the scope yolk which will have it's own supporting circuits for our developing needs as the model supports greater complexity and accuracy"

So the end-to-end picture is:

```
signal source -> signal jack (insert: S-tier probe boards) -> scope yoke
  (its own supporting boards) -> CRT physics (beam, deflection fields,
  screen/phosphor) -> an accurately bad picture -> ASCII rendering
```

Every box is a SymPy law compiled to native and wired on a Nodus canvas.

## Architecture rules (owner decisions; do not deviate)

1. **Boards are pure mathematics** (2026-12-03).
   - Device and circuit behaviour is a SymPy law (relations, the defining equations), compiled by turing through `src.compiler.native_package.pieces_from_equations`.
   - Checks run on the compiled native product against exact references.
   - Existing electronics code (pcb_sim, electrical_tensor_network, GraphSolver, electrical_llvm) may be READ for ideas, never wrapped.
2. **A signal is a float tensor packet; boards compose on the Nodus canvas; FIFOs are the wires.**
   - Each board law has named input/output columns that map one-to-one onto FIFO streams.
   - State is explicit: next-state outputs are fed back on a FIFO, never hidden in a host loop.
   - No wiring format outside the canvas.
3. **Signal ports.** A device input is a normalled insert jack (`engine_toy/signal_ports.py`): send, then an insert board, then the return (fully wet). Pass-through only when switched to it. The default insert is the PROTECTOR. A declared part has a law; nothing audible exists until a DAC, amplifier or speaker is declared with its own law.
4. **Laws state relations and go to the compiler unchanged.**
   - Call the named compile function directly, one law at a time, small before large. Check only the native piece.
   - Allow a complex law about 15 minutes. At most 2 compiles at once. Never the interpreter lane.
5. **A SymPy LambertW** is respelled at ingestion as its definition (seeds plus Halley steps). It is never a `lambertw` call.
6. **Precision:** a wide domain is made with a `Precision` object (`Precision.of`), planned by `PrecisionPolicy`. One wide-operation set serves eager and native.

## Read before touching anything

- `turing/AGENT_OBSTINANCE.md`, the 2026-12-03 entries.
  - The FIRST CRT law attempt was removed at the owner's order (turing `da016f15`; the module was `src/compiler/crt_scope_law.py`).
  - The agent had substituted its own machinery: SSA straight to web emitters, invented coefficients, hand-unrolled Newton and Biot-Savart sums instead of relations, lambdify checks, all ten laws compiled at once.
  - It froze the machine at 14.9 GB, and nothing was compiled or checked. Do not repeat any of it.
- The AGENTS.md files of turing, `turing/src/compiler` and `turing/src/common/tensors`.
- `engine_toy/signal_ports.py`, `engine_toy/probe_insert.py` and `engine_toy/tests/test_probe_insert.py` in the workspace (`origin/nogodsnomasters`).
- `engine_toy/compile_probe.py`: the instrumented compile wrapper. Use it instead of one-off monkeypatches.
- `turing/docs/hazards/20261205T154646Z_codex-precision-lane-truncation.md`: the latest compiler receipts for this work.

## Status (2026-12-05)

### The S-tier probe insert

`engine_toy/probe_insert.py`, `STAGES = (TIP_CLAMP, ATTENUATOR, GROUND_LEAD, FRONT_END, BANDWIDTH_LIMIT)`, plus `AC_COUPLING`. Each stage is an `InsertBoard` whose law SymPy solves (`dsolve`/`solve`) over one held-input interval `dt`.

| Stage | Law | Native status |
|---|---|---|
| Tip clamp | series R, Shockley diodes (LambertW), Newton steps via `linear_solve` | **Compiled.** Native vs bisection 1.6e-16 (workspace `ac1f7b0`, turing `66fc44be`). |
| Ground lead | L ringing against the probe C; real Cayley-Hamilton form; settled state preserved | **Compiled with a Precision policy.** Worst 3.12e-14 relative vs 60 digits over 72 rows (turing `f99da0e9`, landed `f78428b0`; workspace `be6a545`, `085e5ec`). |
| Compensated attenuator (1x/10x/100x, trim) | `attenuator_equations()` | **Not yet compiled natively.** |
| Active front end (offset, gain, invert, rails) | `front_end_equations()` | **Not yet compiled natively.** |
| Bandwidth limit / AC coupling | causal Linkwitz-Riley `1/B(s)^2`; HP = input − LP; band outputs sum back exactly (spectral-analyzer `crossover.py` edges/order) | **Not yet compiled natively.** LR8 `dsolve` was slow (parked). |

### Precision-lane follow-ups

- The production probe rows do not yet pass a `PrecisionPolicy`.
- Native and eager `sinh`/`cosh`/`tanh` return NaN at |x| ≥ about 710 (overflowing exponentials); this is outside the ground lead's range.
- Open audit questions for the owner are in `speaktome/AGENTS/experience_reports/1796476512_AUDIT_Precision_Lane_Truncation_Fix_State.md`, findings A3–A6 and A10–A11. Examples: spelling-matched `abs`/`where`/callee planting, and Precision `__eq__` with `__hash__ = None`.
- Correction to that audit: its finding A12 was wrong. Two `exp` cores of different orders (38 and 22) DID collide in one book. Codex found it, and naming the core by its order is now on main.

### Canvas and runtime (nodus)

- The protector board runs end to end as a compiled law row on a headless canvas.
- Tensor allocation for packets: the canvas mint (tables of per-size mint rows), plus a learner row on a new HOOK canvas port that adds a mint for an unseen size while the canvas runs (nodus `claude/law-dispatch-generic`, `d5c267d`, review `5452c86a`).
- Measured: the same speed as a single mint table (about 372 vs 381 µs per packet), but about 2.5× the live tensors (73 vs 29). The cause is class stock depths, not the hand-offs. Memory efficiency is the owner's top priority, so the depths are a known open item.

### CRT, yoke and display

- **No CRT laws exist now.** The first attempt was removed.
- The yoke's supporting boards do not exist yet.

## The plan, in order

1. **Finish the probe insert natively, one stage at a time, small before large.** Attenuator, then front end, then bandwidth limit / AC coupling (start at low order; LR8 later).
   - For each: compile with `pieces_from_equations`, then check the native piece against a 60-digit evaluation of the same SymPy law over its presets and a `dt` sweep.
   - Use a `PrecisionPolicy` only where conditioning, not spelling, limits accuracy.
   - Fix compiler refusals at their writer, in turing, with receipts.
2. **Wire the probe boards as law rows on a Nodus canvas** (`build_law_nodus_row`). Insert them into a signal jack's insert in stage order. Pass `PrecisionPolicy` where a stage needs it. Verify packet-in, packet-out against the native pieces.
3. **The scope yoke's supporting boards:** vertical amplifier, timebase/sweep and trigger, horizontal and vertical deflection drivers. Each is a law over named columns, fed by probe outputs.
   - **Ask the owner** which boards and in what order before writing them. "Supporting circuits for our developing needs" is theirs to scope.
4. **CRT physics as constraining SymPy equations:** electron gun and acceleration, deflection fields (electric plates and/or magnetic yoke), beam flight to the screen, spot size/defocus, phosphor excitation and persistence. The goal is "accurately bad": real artefacts from real physics.
   - State relations; let SymPy and the compiler do the solving.
   - Compile one law at a time.
   - **Ask the owner** for the CRT's reference parameters and which artefacts matter, rather than inventing coefficients.
5. **Display:** the phosphor field rendered through the existing ASCII video engine on web shaders ("slight of hand the whole thing behind characters").
6. **Parked; raise them, don't start them:** LR8 `dsolve` speed; torch-route ABI audit; stale review-gate baselines (123 failures already on turing main `79a800ce`); canvas mint class depths (memory); the `sinh`/`cosh`/`tanh` overflow.

## How to work (owner rules learned the hard way)

- **Read, don't infer.** Never say the compiler "can't" do something without a real compile refusing it. Keep observed, inferred and unknown separate.
- When something seems wrong, the existing system is right until proven otherwise. Use the existing mechanism as spelled; add no machinery beside it.
- When you are unsure, ask the owner ONE precise question, and run nothing while it is open.
- No file-dumped logs; show output inline. Run long compiles in the background, unpiped past a filter that hides errors.
- Kill only your own processes, by Windows pid.
- Baseline on a clean worktree at a short path (for example `C:/Users/alber/AppData/Local/Temp/wtl`), never with stash or a path checkout. Remove it after.
- At each pause, file an experience report on the SpeakToMe service (`reports_make`), with commit and review ids and the exact state.
