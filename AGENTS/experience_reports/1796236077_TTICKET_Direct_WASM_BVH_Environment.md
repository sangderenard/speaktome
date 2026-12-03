# Direct WASM BVH ticket environment check

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `af4c23282acf4aaba0c3466eda086f35`

## Environment

Turing `origin/main` 398cf7d2, Windows. Exact existing `[wasm]` BVH traversal test, which exercises the supported LLVM-to-WASM route.

## Steps to Reproduce

Run `tests/test_meowdoku_studio_contact_index.py::test_source_traversal_matches_bvh_without_truncated_candidates[wasm]` with the Windows environment named in `docs/hazards/20261201T024600Z_studio-rigid-contact-web-traversal.md`.

## Logs and Output

An initial service-Python run without `TURING_WASM_CLANG` failed at Zig wasm-ld with undefined `__multi3` (26.50 s). The prescribed run used system Python 3.11, `NODUS_TOOLS=C:/dev/Powershell/nodus/tools`, `TURING_WASM_CLANG=C:/Program Files/LLVM/bin/clang.exe`, and `NODUS_TENSOR_CORE=C:/dev/Powershell/nodus/build/Release/nodus_tensor_core.dll`; it passed 1/1 in 49.17 s. The test checks four source-BVH queries and checked overflow fault 86 through LLVM-to-WASM.

## Attempted Fixes

No source change. Corrected the test environment and recorded the bounded result in ticket version 2.

## Current Status

The direct `ssa_wasm_backend.emit_ssa_module_to_wasm_core` path remains unverified on current main and open by this ticket. It is deferred behind the active Studio physics integration. See `todo/direct_wasm_bvh_core.stub.md`.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done

> Do not disable overflow checking to admit it.
