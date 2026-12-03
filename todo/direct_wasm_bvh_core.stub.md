# Finish direct WASM core for the Studio BVH source loop

SpeakToMe ticket `af4c23282acf4aaba0c3466eda086f35` is investigating. The exact current-main source traversal test passes through LLVM-to-WASM under the documented Windows toolchain and checks overflow fault 86. The separate `emit_ssa_module_to_wasm_core` path still needs its own current-main reproduction and emitter repair, preserving checked Python-int arithmetic and the exact source/ABI contract. Keep this deferred while the owner's live Studio rigid physics work is active.
