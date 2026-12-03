# VST3 and Wasm boundary follow-up

After the owner confirms whether one authored program must run in both VST3 and Wasm, write the exact interface and acceptance for ticket `6d62f44e15044236a8f795802dc81a6c`. Preserve Amp's `AudioGraph`/`ControlDelay` and primary native path, distinguish Spectral's separate `GraphSolver`, and require Wasm execution output rather than source lowering alone. Do not reuse WUBROT code without source and license permission.
