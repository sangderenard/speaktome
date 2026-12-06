# Full briefing: the "accurately bad" CRT oscilloscope project (2026-12-03 to 12-05)

**For the owner:** give an agent this whole file. It replaces the two thinner handoffs (`1796476512_Precision_Lane_Handoff_Prompt.md`, `1796500140_Scope_Project_Continuation_Prompt.md`).

It condenses one long conversation, 136 owner messages over three days and about fourteen context windows, between the owner and operator-claude. Facts are dated where they come from a past window. Re-measure anything before relying on it.

Copies of the scratch and temp sources that were never committed are archived beside this file, in `1796500140_crt_scope_sources/`. Section 11 maps them.

---

## 0. Your stance (read twice)

You are joining a project the owner cares about and is invested in. They built the compiler that turns math into programs, and they have been burned repeatedly by agents who substitute their own machinery for the owner's mechanism.

The pattern that failed, repeatedly, in this very project:
1. The owner gives a closed instruction.
2. The agent agrees, then does something adjacent "better".
3. The owner spends their effort undoing it.

On day one this froze the machine (14.9 GB), wasted hours, and ended with the first CRT module deleted at the owner's order (turing `da016f15`). It is recorded in `turing/AGENT_OBSTINANCE.md`, 2026-12-03 entries. **Read those entries before anything else.**

Rules the owner stated in this conversation:
- **"IT A FUCKING FUNCTION YOU CALL."** A SymPy law goes to the compiler through its API (`src.compiler.native_package.pieces_from_equations`), unchanged. Do not route around it through:
  - lambdify;
  - the AbstractTensor-stage evaluator;
  - Math Lab;
  - web emitters directly;
  - hand-unrolled solutions;
  - invented coefficients.
- **Write laws as defining/constraining equations** (Kirchhoff, ODEs, first-principles physics). Use SymPy `solve` / `dsolve` when the solution is the function, and hand their output over unchanged.
- **Checks run on the compiled native product**, against an exact SymPy or NumPy reference ("if you want checks use an exact solution from sympy or numpy"). Use 60-digit SymPy evaluation where precision matters.
- **One law at a time, small before large.** Never submit many compiles in parallel. At most 2 compiles at once. Give a complex law about 15 minutes ("let it take more than 100 seconds, give it like 15 minutes to lower a complex law").
- **Watch compile time against batch size:** "keep an eye on escalating compile time with batch if it's nonlinear time or even linear time up to 16k 65.6 is a mistake to undertake".
- **When the compiler refuses:** "fix both sides of your issues when you come to them, make the compiler able to handle the issue and then make the math better". Fix at the writer (the pass that made the wrong record), never at an intermediary. If you will not fix the compiler, file a SpeakToMe issue ticket ("if you're not going to fix the compiler in this regard make an issue ticket in speak to me about it").
- **Read, don't infer.** Never say the compiler "can't" do X without a real compile refusing it. Never write a cause into code or reports before watching it happen. "Repro instead of capture": build a small reproduction rather than a long instrumented run.
- **Existing conventions exist even when undocumented:** "this itches like there's an existing convention ... it doesn't matter as long as it's documented". Look for the convention; document what you find.
- **"The compiler is made for abstract tensor code."** AbstractTensor helper code compiling is normal, not novel. "Things defined in AbstractTensor get run and recorded as their fundamental operators."
- **Don't dither, narrate or pretend things are hard** ("fix not then / stop pretending it's hard"). Act. Ask ONE precise question only for a decision that is genuinely the owner's.
- **Discipline rules:**
  - never run the interpreter lane;
  - never patch generated content;
  - no file-dumped logs (show output inline);
  - no broad test sweeps ("you had better not be running hours of tests instead of just putting everything through the concordance");
  - kill only your own processes, by Windows pid;
  - the owner does server restarts; never offer one.
- **Memory efficiency is the owner's top priority.**
- **Commit only through the SpeakToMe checkout tools:** `checkout_open`, then `checkout_commit`, then `reviews_submit`. Read-only git in the managed checkouts needs `git -c safe.directory=*`.
- **Baseline on a clean worktree at a short path** (`git worktree add --detach C:/Users/alber/AppData/Local/Temp/wtl <sha>`). Never use stash or `checkout -- <path>` to baseline. Remove the worktree afterwards.
- **At each pause, file an experience report** on the SpeakToMe service (`reports_make`), with commit and review ids and the exact state.

---

## 1. What the project is, in the owner's words

Day one, 2026-12-03, offered as "a tiny bit of fun ... to break up the difficulty of the repo":

> "there's an extreme crt simulation for an ascii oscilliscope ... we have now a performant ascii video engine that can run on web shaders, so maybe we take a look at compiling it in c with a shader using the turing compiler ... we do the rays, the screen, the electric forces, we do field interaction and then the end result we hope for is an accurately bad crt display, and then we slight of hand the whole thing behind characters"

> "use the sympy math laws to code pipeline for the turing compiler, you should be able to make the crt sim largely out of constraining equations"

> "if I can't turn the pots and fuck with the yolk you didn't do it well enough"

> "when you do the list of rules if you haven't accounted for the grounding on the tube surface exterior you aren't working hard enough for me" (that is the Aquadag coating)

> "full new write ... let's do it to the extreme spec but bang it out quickly the laws should just work (tm)"

> Side ask: "see if we can coax the c++ shell into hosting a vulkan or glsl standalone program"

Then the signal and electronics layer, 2026-12-04:

> "start working on some tv control software and oscilloscope controls ... let's make our yolk have a few of these convenience boards made of other rules ... electronics composer ... for sympy and abstract tensor to llvm"

> "so we should do a time domain adaptation over our sympy law compiler combined with frequency domain solve on the graph solver? is that how we could make essentially our version of fruityloops' patcher"

> "let's just not bend over backwards to support anything just because it exists let's focus on trying to use pure math and the turing compiler specifically because they grant us mathematical accountability"

> "signal can be thought of as float tensor packets ... the llvm bakes of boards can be plugged into and composed from nodus canvas definitions, where you simply use the fifos as wires"

> "a jack into the yolk ... let's make that the archetype for signal ports, just like device front panel ports that hook to probes ... a switchable circuit for whatever protection or conditioning ... like a mixer it has a send port ... the probe sends there and comes back total wet mix ... when we have any audio circuit it will be because we already put in a DAC to speaker ... we simulate as we go. check out the machine sim and how it defines machines, we're making something we want to use transparently with that system"

> "the only reason there is no precedent is I have been very very serious about making a system that self-defines and can bootstrap, and where every piece is part of the actual taxonomy chosen of representational proof in the backend ... the existing state library and compute work market ... is sufficient for running any registered stateful programs depending on tensor packets of data through fifo"

Then the probe:

> "focus on a high quality scope probe baseline like you'd get on a dream scope, protect, allow adjustment, perhaps use our spectral analyzer filter band kernels? they are not bad at all, and design something that is going to be the s tier probe insert and then we'll place some probe outputs from our circuit to the scope yolk which will have it's own supporting circuits for our developing needs as the model supports greater complexity and accuracy"

> "make the upgrades to abstract tensor. use constraining / defining equations ... it's your job to trust me ... I made the compiler that makes math into program like magic"

The finished picture:

```
signal source --> signal jack [insert: S-tier probe boards] --> scope yoke + its
supporting boards (TV/scope controls) --> CRT physics (gun, supply, optics,
plates/yoke fields, flight, landing, phosphor) --> an accurately bad picture
--> ASCII characters on the web-shader ASCII engine
```

Every box is a SymPy law compiled by turing to a native piece, run as a Nodus law row, wired with FIFOs on a Nodus canvas. The user turns pots and messes with the yoke live.

---

## 2. Timeline (what happened, with outcomes)

### 2026-12-03: CRT laws, part 1 (failed, removed)

- Ten first-principles CRT laws were written; physics in section 4.
- The agent then took them through every wrong path: SSA straight to the WebGPU/WebGL emitters (with table edits, reverted), lambdify checks, the AbstractTensor-stage evaluator, Math Lab. Finally it ran all ten in one parallel submit, which hit 14.9 GB and froze the machine (killed by pid).
- The owner ordered everything removed:
  - turing `claude/crt-scope-laws`: `a58a4cc3` (module) and `da016f15` (removal);
  - `c53a52bb` and `72755427` (obstinance ledger);
  - landed via review `516ff6ad`.

### 2026-12-03 evening: CRT laws, part 2 (worked)

Owner: "can you now make one sympy system of equations please. one ... with no modification ... given to the sympy to abstract tensor to native backend."

- That became `crt_system.py`, ONE system of `Eq` rows, archived.
- Owner, on compile cost: "someone's complex functions take tens of minutes. let's ... sequence it into smaller pieces and evaluate them as a serial kernel sequence".
  - So: 18 stages by lazy expansion. Each stage's law is the system's equations, expanded until they reach outputs of earlier stages; those become input columns.
  - All 18 compiled natively with `pieces_from_equations` at batches 1, 256, 4096 and 16384.
- "show me some raw tensor to image of feeding some signals through": images were rendered (sine, square, a mangled-yoke sine) to `E:\SpeakToMe\temp\crt-scope\images2\` and shown to the owner, who said "this looks good".
- "are we getting raw write to wires? ... start cranking the resolution ... profile what we can supply at 2x display rate". Profiled (section 5): the 120 Hz budget is 8.33 ms.
- "can you link them and compile the whole thing to one llvm call in a dll that stays prepared"; "can we compose products as links after the fact too".
  - Both composition modes were refused by the concordance.
  - Ticket **`34d37dde5ad742818412c4583dac8016`**: "composing compiled LLVM law pieces into one module is refused by the concordance in both link modes".
- "you can set batches in the sympy conversion laws ... bake a few powers of two to profile". Done; 65536 was stopped.

### 2026-12-04 early: the toy, the audio monitor, the electronics audit

- **Launcher:** "give me a launcher that i can use to play with the code we have". Built `crt_scope_launcher.py` plus `Start-CrtScope.ps1` (pygame, 26 knobs). Section 6.
- **Audio monitor:** "give it system audio output and turn off phosphor persistence to just make it a raw monitor like you just jacked the yolk into the audio with a flyback, and give it a display".
  - Done with a WASAPI loopback (`wasapi_loopback.py`), XY and sweep modes, persistence toggle.
  - Owner: "looks great by the way, really great". They asked whether amp slew would show; it has no effect in audio mode, as explained to them.
- **Electronics audit** (read-only agent):
  - Electrofluid `pcb/pcb_sim/pcb_sim.py`: time-domain MNA, backward Euler, Newton for diodes.
  - spectral-analyzer `electrical_tensor_network.py`: a torch complex-phasor `ComplexTensorCircuit` baked via turing `electrical_llvm.py`.
  - `graph_solver.py` `GraphSolver` (Jacobi nodal), with an AbstractTensor backend through `SPECTRAL_TENSOR_BACKEND=abstract`.
  - `electrical_dt_engine.py`.
  - Owner decision: none of these is wrapped; boards are pure SymPy laws.
- **Yoke driver board:** `yoke_driver_board.py`. Stages: a vertical amp, then horizontal output with flyback retrace by Newton steps, an exact piecewise LC retrace, and a damper.
  - Verified against `solve_ivp` (Radau plus events) over 256 random boards × 2400 steps: worst ≤ 4.5e-12.
  - Pieces are in `E:\SpeakToMe\temp\crt-scope\boards\native_b256`. **Never committed** (archived here).
- **Signal ports:** workspace `engine_toy/signal_ports.py` plus a `segment_types.py` row, landed `6be4c9f0` (review `fb192be0`).
  - `InsertBoard`; the PROTECTOR law (gain with rails, then a fuse in series with the load, exact thermal model, melt instant); `build_signal_jack`; `switch_insert`; `signal_jacks`.
  - The jack is a normalled insert jack: send, then the insert board, then the return (wet). Pass-through only when switched.

### 2026-12-04: Nodus law rows and the canvas mint

- **Law to Nodus row tool:** turing `tools/build_law_nodus_row.py` (landed with `claude/law-row-products`, review `0668dee9`). It turns a law into a native product plus a line-format manifest.
- **The law row:**
  - nodus `cpu_fabric_dispatch` became law-generic (`register_cpu_law_row`), with `law_feed_write` / `law_feed_read` rows and `tests/law_row_canvas_test.cpp`;
  - the protector runs end to end on a headless KPN canvas;
  - reference: 0.5 V, the fuse never blows, final 299.2503149209345 K; 5 V, the fuse blows at sample 244, final 298.31620415920389 K;
  - errors about 2e-16 against `tools/protector_law_reference.py`.
- **Tensor ownership** (owner design of 2026-11-19 and 11-21, mint/returns):
  - "make them Borrowers": law and feed rows declare `ToolTensorRole::Borrower`;
  - "use the mint and rely on the speed of memcopy for template stamping": a sized mint;
  - "mint those too": tokens, receipts and output packets.
- **Canvas mint** (owner: "a huge win for nodus development that was once seen as impossible"):
  - "tables would hold many tensor mints that would all respond greedily to matching size information ... parallel class bins ... individual bins would expand down or parallel, the bins of the classes would stay constant, we'd let inference shape behaviors ... dynamic canvas operator hooks tied into the ui action that we need to perform live optimization";
  - "by default every canvas will have a multisize canvas mint that tables can hook their table ports to the canvas ports and have fresh fifo supply and drainage of tensors".
  - Four stages, all landed on nodus `claude/law-dispatch-generic`:
    1. greedy mints;
    2. operator hooks;
    3. the default canvas mint: lazy, five byte-size classes {≤64 B, 4 KiB, 256 KiB, 16 MiB, larger}, a nested canvas with one table per class, gates chaining bins (`a9847e63`, review `e4cb3874`);
    4. the learner on a new HOOK canvas port kind: the canvas drains requests after each tick and adds a mint row for an unseen size (`d5c267d6`, review `5452c86a`; the tool registry became one per process).
  - **Speed:** about 372 vs 381 µs per packet (noise). Live tensors 29 vs 73, from class stock depths. The owner said "don't worry about that depth".
- **Ops:**
  - "fix the issue with needing to build any parts of nodus ... a staged build that steps in on restart": turing `claude/staged-nodus-builds` (`101a20c9`, review `62f2a621`);
  - `.\stm stage` was failing because the home `stm.ps1` was a stale copy; it now forwards to the repo copy;
  - merge/publish stage the Nodus build (turing `claude/merge-stages-nodus`, review `d69fa61a`).
  - The owner wants "the nodus on the site running this".

### 2026-12-04 to 12-05: the S-tier probe insert (workspace `engine_toy/probe_insert.py`)

- **Owner decisions** (asked and answered):
  - stages: tip protection (series R, Shockley clamp diodes, the fuse), compensated 1x/10x/100x attenuator with trim, ground-lead ringing, active front end (offset, gain, invert, rails);
  - band kernels: a causal Linkwitz-Riley law from spectral-analyzer `crossover.py` (`1/(1+(f/fc)^order)` made causal as `1/B(s)^2`), plus perfect-reconstruction band outputs (HP = input − LP);
  - "Yes, compile here" for these laws.
- **Lambert W, for the Shockley clamp:**
  - Owner: "if sympy supports lambert W but abstract tensor doesn't, write [it] in abstraction.py or one of its loaded extensions".
  - Then, decisively: "the sympy node needs to not be replaced by lambertw, and it can't be replaced by abstract tensor directly either ... in ssa it's a section, in process graph it's a subgraph ... swap the sympy lambert w for an identity subgraph ... this way we only get lambertw the fancy signal math one if we compile from abstract tensor lambertw".
  - Done: SymPy ingestion respells LambertW as its definition, seeds plus Halley steps (turing `66fc44be`). Native 3.2e-15.
- **Linear solves** ("is this overlooking abstracttensor.linalg.solve"; "can you not confuse it with like other linalg libraries its abstract tensor linear algebra solver"):
  - a long saga of compiler fixes, recorded in its hazards entries;
  - AbstractTensor `linalg.solve` (LU) and a new `solve_gauss_jordan` compile natively under a real ProgramABI contract (turing `bf7a1871`, `dbc624bd`);
  - a SymPy law's `linear_solve(A, b)` compiles to it: 2.7e-15 against NumPy, landed `b61f4815`.
  - Owner lesson in that saga: "DID YOU EVER TRY COMPILING YOUR CORRECTED WORK WITH AN ACTUAL CONTRACT". Always compile under a real contract.
- **Tip clamp:** two Newton steps with `linear_solve` on the two-diode KCL, seeded by Lambert W. Native against bisection: 1.6e-16 (workspace `ac1f7b0b`).
- **Ground lead:**
  - the real Cayley-Hamilton form for every damping; the NaN fixed (workspace `f920401d`);
  - the materializer writes a law's Not/And/Or/Xor elementwise (turing `9ed7ba7e`, `c90a0095`). Python `and`/`not` on a tensor had become phantom formals.
  - It was 1.85e-11 against 60 digits, from phase conditioning (w·dt ≈ 2100 rad).
  - Owner: "remember you can create precision domains just by using a precision object"; "it has to be an ssa construct or metadata through the entire process of ssa"; "just use the right set and we'll demand it of ourselves".
  - The precision lane was built (turing `4e18beef`). Codex finished it (turing `f99da0e9`, landed `f78428b0`; workspace `be6a545`, `085e5ec`).
  - **Now 3.12e-14 against 60 digits at the faithful tier.**

---

## 3. Where everything is (all landed unless marked)

| What | Where |
|---|---|
| CRT law system, 18-stage serial sequence | **Not in any repo.** `E:\SpeakToMe\temp\crt-scope\launcher\crt_system.py`; archived copy here. |
| Compiled CRT pieces | `E:\SpeakToMe\temp\crt-scope\native{,_b1,_b256,_b16384}`, `launcher\pieces_b1`, `launcher\pieces_b256` |
| Launcher / audio toy | **Not in any repo.** `E:\SpeakToMe\temp\crt-scope\launcher\` (`crt_scope_launcher.py`, `Start-CrtScope.ps1`, `wasapi_loopback.py`); archived here. |
| Yoke driver board and check | **Not in any repo.** `E:\SpeakToMe\temp\crt-scope\boards\`; archived here. |
| Render, profile and compose scripts | **Not in any repo.** Archived here (`crt_sequence.py`, `crt_render.py`, `crt_profile.py`, `crt_compose.py`, `crt_link_saved.py`). |
| Signal ports and protector | workspace `engine_toy/signal_ports.py`, `segment_types.py` |
| Probe insert stages | workspace `engine_toy/probe_insert.py`, `engine_toy/tests/test_probe_insert.py` |
| Compile instrumentation | workspace `engine_toy/compile_probe.py`: use it instead of one-off monkeypatches |
| Law to Nodus row | turing `tools/build_law_nodus_row.py`, `tools/protector_law_reference.py` |
| Law row, feeds, canvas mint, learner, hook port | nodus `cpu_fabric_dispatch*`, `module_library/source/tools/{law_feed_write,law_feed_read,tensor_mint,mint_learner}.cpp`, `include/canvas_mint.h`, `include/canvas_hook.h`, `tests/law_row_canvas_test.cpp` |
| Law compile API | turing `src/compiler/native_package.py` (`pieces_from_equations`, `LLVMPiece`, `compose_native_package`) |
| SymPy ingestion | turing `src/compiler/symbolic_process_graph.py` (importer table; LambertW respelling), `symbolic_equation_compiler.py`, `symbolic_linalg.py` |
| Precision | turing `src/common/tensors/extended_precision.py`, `src/compiler/precision_policy.py`, `ir_identities.py` (`WideExpansionEmitter`) |
| Hazards / receipts | turing `docs/hazards/` (newest first via `python tools/hazards_log.py`); `20261205T154646Z_codex-precision-lane-truncation.md` |
| Audit of the precision lane | speaktome `AGENTS/experience_reports/1796476512_AUDIT_Precision_Lane_Truncation_Fix_State.md` |

Run environment used for CRT compiles (2026-12-03):
- cwd `E:\SpeakToMe\temp\crt-scope`;
- `TEMP`, `TMP` and `CFFI_TMPDIR` set to `E:\SpeakToMe\temp\crt-scope\tmp`;
- `NODUS_TENSOR_CORE=C:\dev\Powershell\nodus\build\Release\nodus_tensor_core.dll`;
- `PYTHONPATH=C:\dev\Powershell\turing`;
- system Python 3.11.

The Nodus law-row build used `E:\SpeakToMe\temp\law-row\build`:

```
cmake -G "Visual Studio 17 2022" -A x64 -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake \
  -DVCPKG_INSTALLED_DIR=C:/dev/Powershell/nodus/build-service/vcpkg_installed -DVCPKG_MANIFEST_INSTALL=OFF \
  -DVCPKG_TARGET_TRIPLET=x64-windows -DNODUS_ENABLE_TORCH=OFF -DNODUS_PYTHON_EXECUTABLE=<py311>
cmake --build build --config Release --target test_law_row_canvas --parallel 8
```

Nodus builds need approval, and Nodus builds without Torch.

---

## 4. The CRT physics (what `crt_system.py` models)

All of it is written as relations from first principles. Empirical constants are labelled as such. Day one's invented factors (fringe ratio, defocus coefficient, a Whiddington reference voltage, a virtual deflection centre) were removed at the owner's demand.

- **Supply:**
  - the Aquadag outer-coating capacitor on the anode node (the grounded tube exterior);
  - a Child-Langmuir triode beam current;
  - blanking.
- **Timebase:** triggered sweep with flyback. The trigger is a nested Piecewise "armed_hit".
- **Amplifiers:** exact second-order response with a slew-limited regime.
- **Electron optics:**
  - Einzel weak-lens focus (Bertram tanh potential; `LENS_OMEGA = 1.318` is Bertram's empirical fit);
  - quadrupole astigmatism;
  - Lagrange thermal waist and the exact space-charge waist.
- **Deflection plates:**
  - exact relativistic uniform-field passage, regularised with shc = sinh(x)/x;
  - fringe extension from Maxwell's map (its LambertW root by Newton).
- **Magnetic yoke:**
  - cos-θ saddle field `B = μ0·N·I/(4a)·ferrite`;
  - yoke rotation, position, tilt and roll;
  - circle exit solved by `sp.solve`;
  - Biot-Savart segments with ferrite images and a dipole magnet in the day-one version.
- **Flight:** Rodrigues helix in the residual B field; Busch rotation; earth field with shield factor and a rotation coil.
- **Landing:** the faceplate sphere hit by `sp.solve`'s quadratic; Snell parallax.
- **Energy:** aluminium backing loss (Bethe stopping, two-pass midpoint log).
- **Spot:** oblique-stretch Gaussian.
- **Texel deposit:** energy per texel.
- **Phosphor:** kinetics with hit time, saturation, bimolecular traps, and Pfahnl aging (an empirical constant); halation kernel `4t²/(π(ρ²+4t²)²)` with Fresnel/TIR.

**Flagged approximations still in it:**
- fringe and yoke kicks are first order;
- weak-lens focus;
- spot widths add in quadrature;
- the Bethe log is taken at a midpoint energy;
- the slew switch resolves at step granularity.

**Known defect:** the yoke stages divide by the field magnitude, so zero yoke current gives NaN. The launcher floors the current at 1 nA. The real fix, a zero-field branch in the yoke law, is **not done**.

The 18 `STAGES`, in order:
`crt_timebase, crt_amplifiers, crt_supply, crt_optics, crt_y_plates, crt_x_plates, crt_yoke_field, crt_yoke_entry, crt_yoke_turn, crt_yoke_solve, crt_yoke_exit, crt_flight, crt_hit, crt_landing, crt_aluminium, crt_spot, crt_texel, crt_phosphor`.

`stage_laws()` expands each stage's outputs lazily, stopping at earlier stages' outputs. **The owner's directive was ONE system.** The stage split exists only because full inlining of a complex function takes tens of minutes, and the owner approved the split.

---

## 5. Measured facts (dated; re-measure before relying on them)

**CRT compile and run, single CPU thread, 2026-12-03:**

| Batch | Compile | One round, all 18 stages | Per row |
|---|---|---|---|
| 1 | 327 s | 0.101 ms | — |
| 256 | 371 s | 0.306 ms | 1.2 µs |
| 4096 | 248 s | 6.05 ms | 1.48 µs |
| 16384 | 493 s | 21.9 ms | 1.34 µs |

- 65536 was stopped. The owner calls it "a mistake to undertake".
- The serial recurrences (timebase, amplifiers, supply) cost about 25–48 ns per row. At batch 1 that is 16.6 µs per sample, so about 500 samples per 8.33 ms frame (120 Hz, 2× a 60 Hz display).
- Optics, plates and yoke_solve are the heavy stages, about 254–297 ns per row. A texel costs about 58 ns per texel-sample pair.
- Loading 36 pieces in the launcher took about 68 s.

**Other results:**
- Yoke driver board: ≤ 4.5e-12 against `solve_ivp` (256 boards × 2400 steps).
- Protector law row: about 2e-16; the fuse blows at sample 244 at 5 V.
- Probe tip clamp: 1.6e-16. LambertW: 3.2e-15. `linear_solve`: 2.7e-15. Ground lead with precision: 3.12e-14.
- Canvas mint: about 372 vs 381 µs per packet; 29 vs 73 live tensors.

---

## 6. The launcher / audio toy (`crt_scope_launcher.py`)

- Start it with: `& 'E:\SpeakToMe\temp\crt-scope\launcher\Start-CrtScope.ps1'`.
- It loads `pieces_b1` for the serial stages and `pieces_b256` for the beam, each instantiated on an arena.
- Per frame: 1024 samples. The serial stages loop per sample. The beam runs in 256 chunks. The texel window is (2r+1)², r ≤ 8. The phosphor grid is 128² over 0.12 m, carrying fast/slow/dose between frames.
- **26 knobs:** signal frequency and amplitude, sweep time, trigger, gains, positions, grid, focus, astigmatism, rotation, yoke h/v current, roll/pitch/yaw/dz, shield, supply R, slew, ringing, damping, phosphor lifetime, exposure.
- **Keys:**
  - Up/Down select, Left/Right turn, Shift ×10;
  - W waveform, F autofocus, C clear, R reset;
  - T, X and P for the audio modes; Esc quits.
- **Audio mode:**
  - WASAPI loopback of the system output at 48 kHz stereo;
  - left channel on the vertical yoke current, right on the horizontal in XY mode, otherwise the horizontal sweep with flyback;
  - persistence off shows the raw texel energy.

---

## 7. Compiler and API facts that cost time to learn

- `pieces_from_equations({law: eqs}, batch, directory=...)` returns `LLVMPiece`:
  - `.argument_names`, `.output_names`, `__call__(*columns)`;
  - `.save` / `.load(retain_compilation=...)`;
  - `.instantiate(columns, outputs)` aliases arena spans so outputs land in place;
  - DLL entry `void entry(void** buffers, int32_t* extents)`.
- One call is one simultaneous transition. An output name may not appear on a right-hand side, so the caller owns recurrence. `unroll_symbolic_transition` exists for bounded recurrences.
- **The SymPy importer table:** Add, Mul, Pow, Mod, Abs, sin, cos, tan, tanh, exp, log, floor, ceiling, Min, Max, relationals, And/Or/Not/Xor, ITE, Piecewise; LambertW via its definition.
  - No atan2 or asin as of 2026-12-03; re-check.
  - SymPy creates And/Or by itself (merging equal Piecewise branches). These used to lower to Python `and`/`or` and were refused when batched; that is fixed now (`9ed7ba7e`, `c90a0095`).
- The same law name compiled at two dtypes in one process collides in the concordance book. Compile at float64 and let the `fast` contract carry WGSL to float32.
- **Composition** of saved pieces into one module (`compose_native_package`, both link modes) is refused by the concordance: ticket `34d37dde`. This blocks "one LLVM call in a DLL that stays prepared". It is a compiler task to fix at its writer, not to route around.
- **C++ shell display findings** (2026-12-03, nothing built):
  - `fortran_c_shell.emit_native_c_shell_source` gives a Win32 GDI display;
  - `_display_configuration` carries `prefers_compute` / `prefers_accelerator` hints for a future GL/compute presenter;
  - `source_language="glsl"` lowers GLSL through the shell's AST ingestion;
  - the Android VulkanShell is `examples/mobile_reference_app/android/main.cpp`;
  - the SPIR-V descriptor ABI is `ssa_spirv_backend.emit_deployable_compute_shader`, run by `tools/vulkan_compute_probe.c`.
  - Owner memory: offer GLSL plus Vulkan, not direct SPIR-V.
- **Do not write CRT or board programs on the dt system** (2026-12-03: it can't be fully compiled yet).
- **engine_toy machine vocabulary:**
  - `Machine(identity, label, power, medium, parts, lines)`, `MachinePart(... ports=[PartPort])`, `MachineLine(...)`;
  - `segment_types.SEGMENT_TYPES`: adding a type is adding a row;
  - `electrical_hardware` has the patch-panel `signal-jack` / `signal-contact` parts.
  - The signal runs on the Nodus canvas, not in a machine tick.

---

## 8. Open ideas the owner raised (not built; raise before starting)

- **"Our version of FruityLoops' patcher":** device laws in the time domain (native stages); linear networks reduced by the graph solver and baked to exact recurrences (poles → exp(p·dt)) as SymPy laws; ports coupled Norton/Thevenin through the native nodal solve; a patch is a serial kernel sequence on the canvas.
- **"isn't dec an option for electrical work"**: Discrete Exterior Calculus (the repo has DEC cores) for circuit and field networks.
- **One prepared LLVM call for the whole chain,** plus composing products as links after the fact. Blocked by ticket `34d37dde`.
- **Raw write to wires and higher resolution at 2× display rate:** the profile above is the starting point.
- **A Vulkan/GLSL standalone presenter** hosted by the C++ shell.
- **The ASCII display:** the web-shader ASCII engine's `createAsciiPass`; "slight of hand the whole thing behind characters".
- **The Nodus site running this:** "I want the nodus on the site running this".

---

## 9. Plan, in order

1. **Re-home the uncommitted CRT work.** The CRT system, launcher, yoke driver board and scripts exist only in temp folders (copies archived here).
   - **Ask the owner** where they belong. The workspace `engine_toy/` is where boards live.
   - Commit them through the checkout tools. The yoke board's laws become `InsertBoard`-style laws beside `probe_insert.py`.
2. **Finish the probe insert natively,** one stage at a time, small before large:
   - attenuator;
   - front end;
   - bandwidth limit / AC coupling (start at low order; LR8 `dsolve` was too slow);
   - band outputs.
   - Check each native piece against a 60-digit SymPy evaluation over its presets and a `dt` sweep. Use a `PrecisionPolicy` where conditioning, not spelling, limits accuracy. The production rows don't pass a policy yet.
3. **Wire the probe boards as Nodus law rows** (`build_law_nodus_row`) in a signal jack's insert, in stage order. Verify packets against the native pieces. Use the canvas mint.
4. **Feed probe outputs into the yoke and its supporting boards.**
   - Start from the yoke driver board (vertical amp, horizontal output and flyback, damper).
   - **Ask the owner** which TV/scope control boards come next and in what order: "supporting circuits for our developing needs".
5. **CRT on the canvas:** the 18 stages as law rows fed by the yoke boards' outputs.
   - Fix the yoke's zero-field branch in the law, not with the launcher's floor.
   - Revisit the flagged approximations only on the owner's word.
6. **Display:** the phosphor field through the ASCII engine, and the presenter (C++ shell GL/Vulkan, or web).
7. **Compiler debts found on the way** (fix at the writer, or ticket them):
   - piece composition (`34d37dde`);
   - `sinh`/`cosh`/`tanh` overflow to NaN at |x| ≥ about 710;
   - the precision-audit questions A3–A6 and A10–A11;
   - the torch-route ABI audit (11 findings);
   - stale review-gate baselines (123 failures already on turing main `79a800ce`).
   - Remove the old baseline worktree `C:/temp/wtla` if it is still there.

---

## 10. How to report

- **A finding:** the two records that disagree, the value, the pass that wrote the wrong one, and the fix at that pass.
- **A status:** what is green, what is red, what is next.
- **Results** carry dates and hashes.
- **Keep apart:** observed, inferred, unknown.

---

## 11. Archived sources (`1796500140_crt_scope_sources/`)

These are copies, for durability. The live originals are in `E:\SpeakToMe\temp\crt-scope\` and the session scratchpad. They are reference material, not yet placed in a repository.

| File | What it is |
|---|---|
| `crt_system.py` | the CRT as ONE SymPy system; `STAGES` (18), `stage_laws()`, a compile main |
| `crt_sequence.py` | `TUBE` parameters and the serial stage runner |
| `crt_render.py` | frames to images |
| `crt_profile.py` | per-stage arena profile |
| `crt_compose.py`, `crt_link_saved.py` | the refused composition attempts (ticket `34d37dde`) |
| `crt_scope_launcher.py`, `Start-CrtScope.ps1`, `wasapi_loopback.py` | the pygame toy and its audio monitor |
| `yoke_driver_board.py`, `check_yoke_driver.py` | the yoke driver board laws and their `solve_ivp` check |
| `probe_boards.py` | the probe-stage prototypes before `probe_insert.py` |
| `clamp_native.py`, `lead_native.py`, `solve_native.py`, `wide_probe.py` | the native-check harnesses: tip clamp vs bisection, ground lead vs 60 digits, `linear_solve` vs NumPy, Precision probe sections |
