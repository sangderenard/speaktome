# VST3 and WebAssembly boundary audit

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `6d62f44e15044236a8f795802dc81a6c`

## Environment

Windows workspace Amp `main` and Spectral Analyzer source; Turing's reviewed browser Wasm path. External reference: https://github.com/spockverse/WUBROT/releases/tag/v0.2.183 .

## Steps to Reproduce

Read Amp `AGENTS.md`, `src/amp/graph.py`, `src/amp/native_runtime.py`, and the C runtime ABI. Read Spectral `graph_solver.py` and its sequencer/voice tests; search tracked Amp source and history for a direct Spectral GraphSolver adapter. Read the existing Turing Studio BVH Wasm test and its hazard receipt.

## Logs and Output

Amp `AudioGraph` owns the control history (`ControlDelay`), serializes the compiled plan and control window, and calls its native C graph runtime. Spectral's `GraphSolver.run_schedule` is a separate complex tensor/KPN schedule with real sequencer/voice use; no tracked Amp import or bridge was found by the scoped source/history search. Turing's `tests/test_meowdoku_studio_contact_index.py` exercises `lower_ast_source_to_ssa`, LLVM-to-Wasm, and Node/browser shell execution; its `[wasm]` variant passed on 2026-12-02, including checked overflow fault 86. That is a concrete Wasm execution example, not a VST3 host. WUBROT's public repository documents installers and JUCE/VST3 support, while no reusable source or license was established by this inspection.

## Attempted Fixes

Amp's local `AGENTS.md` specifically requires deleting ad hoc smoke harnesses. The tracked `tools/e2e_smoke_test.py` constructed a null-descriptor KPN session and fed a synthetic sine wave outside ControlDelay. No project test or documentation referenced it. Removed it in commit `6224a65` and opened https://github.com/sangderenard/amp/pull/169 . `git diff --check` passed; no runtime code changed.

## Current Status

Ticket version 4 records the component boundary. The owner has been asked whether VST3 and Wasm should run the same authored program or stay separate; no architecture choice or plugin implementation has been made. See `todo/vst3_wasm_boundary.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> get on it check out amp subrepo then try to use the graph solver from spectral analysis, someone else has tried to adapt it before you may find evidence of that
