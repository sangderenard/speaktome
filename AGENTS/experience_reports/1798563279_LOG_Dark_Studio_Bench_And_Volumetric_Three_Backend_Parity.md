# Dark Studio Optical Bench & Adaptive Grid Volumetric Light Three-Backend Parity

**Date:** 1798563279 (2026-12-29)
**Title:** Dark Studio Lens/Lamps/Lasers Bench and Canonical Turing OpenGL / LLVM / CUDA Volumetric Light Parity

## Summary

Built two connected deliverables in `F:/nogodsnomasters/engine_toy` without modifying `publish-ready-1229/turing` (`57c57afc`), the live House, STM, or Apache:

1. **Dark Studio Laboratory Optical Bench, Tripod Camera & Integrated Rack**
   - `engine_toy/optical_bench_parts.py`: 12 Thorlabs/Newport-dimensioned lab optical bench machines (`optical_breadboard`, `optical_rail`, `rail_carrier`, `xyz_translation_stage`, `rotation_stage`, `kinematic_mirror_mount`, `beamsplitter_cube`, `iris_diaphragm`, `diffraction_grating_mount`, `achromat_lens_housing`, `beam_dump`, `collimated_lab_lamp`) plus `pose_bench_joint`, all standing at `Y = 0` with `ground-anchor` ports, bridged studio materials, and nested `part_motion.py` joint chains (URDF/glTF verified).
   - `engine_toy/dark_studio_bench.py`: `dark_studio_optics_bench()` (154 nodes, 97 edges, 22,244 triangles, 30 articulated joints; 532/633/488 nm lasers + collimated tungsten lamp + 50/50 beamsplitter + kinematic mirrors + achromat on XYZ stage + T4 iris + 600 l/mm grating + SF5 prism on rotation stage + gobo + sensor + beam dump + `compose_programmed_lasers` cabling), `dark_studio_camera_placements()` (`studio_camera_head` on `on_tripod`, entrance pupil aligned over pan axis), `dark_studio_optics_rack()` (16U open rack with `optics_power` multipin, `optics_sync`, and 3U `adaptive_volumetric_light_unit` carrying PCB chip `nodus.studio.volumetric.adaptive_grid`), `dark_studio_laboratory()`, and `dark_studio_photo_config()` supporting both Studio Phong + native T5 laser ribbons and ray tracing + T4 wave route.

2. **Adaptive Grid Volumetric Light Machine — Canonical Turing OpenGL / LLVM / CUDA Parity**
   - `engine_toy/volumetric_light_law.py`: SymPy -> `compile_sympy_equations` -> `symbolic_abstract_tensor_source` -> `AbstractTensor` radiative-transfer laws (Henyey-Greenstein phase, Jarosz Gaussian photon-beam inscatter, lamp inscatter, Hillaire SIGGRAPH 2015 energy-conserving analytic slab integration, variance-clamped temporal EMA).
   - `engine_toy/volumetric_light_runtime.py`: Sparse adaptive brick classifier (`4^3` / `8^3` / `16^3`), Morton Z-order sorting, Grand-Press-style `greedy_pack_bins` (`upper_bound` down-step across `(1, 4, 16, 64)`), vectorized Hillaire slab ray-marcher, `ExtinctionGrid` payload export, and `CompiledVolumetricKernel` dispatching through the canonical Turing `lower_ast_source_to_ssa(..., source_language="glsl")` path (Pipeline B `SSATensorProgram` removed).
   - `engine_toy/shaders/volumetric_brick_eval.comp.glsl`: Single unchanged `#version 430` GLSL compute kernel (SHA-256 `28189bd9323e7ac4872ce75d96ce54ebc5a07bf7a9a617a84025a6207104235d`) implementing the exact SymPy photon-beam + Henyey-Greenstein volumetric brick evaluation.
   - `engine_toy/volumetric_parity_bakeoff.py`: Validates GLSL via Vulkan SDK (`glslangValidator` + `spirv-val` + `spirv-cross --reflect`), lowers ONCE via canonical `lower_ast_source_to_ssa(..., source_language="glsl")` against clean Turing `57c57afc` (`C:/Users/alber/.codex/worktrees/publish-ready-1229/turing`), compiles and executes OpenGL 4.3, Turing LLVM CPU, and Turing CUDA (`sm_86`) from that ONE `IRModule`, records `parity_receipt.json`, and renders the 512x288 three-panel triptych.
   - `engine_toy/volumetric_light_router.cpp`: Native Nodus `ITool` plugin (`nodus.studio.volumetric.adaptive_grid`) modeled on `grand_press_tensor_router.cpp` (verified C++20 syntax-clean against `nodus/include`).

## Commands

```powershell
# 1. Three-backend parity bake-off (Vulkan SPIR-V -> canonical Turing SSA -> OpenGL 4.3 + LLVM + CUDA sm_86)
C:\Users\alber\AppData\Local\Programs\Python\Python311\python.exe -B F:/nogodsnomasters/engine_toy/volumetric_parity_bakeoff.py

# 2. Full unit + OpenGL parity + receipt verification suite
C:\Users\alber\AppData\Local\Programs\Python\Python311\python.exe -B -m pytest -q F:/nogodsnomasters/engine_toy/tests/test_dark_studio_volumetric.py

# 3. C++20 syntax verification against Nodus headers
& 'C:/Program Files/LLVM/bin/clang++.exe' -std=c++20 -fsyntax-only -IF:/nogodsnomasters/nodus/include F:/nogodsnomasters/engine_toy/volumetric_light_router.cpp
```

## Observed Parity & Timing Receipts

Scene: Dark Studio 3-laser (532/633/488 nm) + beamsplitter + tungsten lamp + SF5 prism rainbow fan + 3 T4 focus zones (`640` coarse cells -> `140` active bricks, `500` empty skipped, `462,336` active voxels across `14` greedy waves).

- GLSL source SHA-256: `28189bd9323e7ac4872ce75d96ce54ebc5a07bf7a9a617a84025a6207104235d`
- SPIR-V 1.2 SHA-256: `ad7804c9b595f34e45ef27365030cdf1d3625320bb0e5beef32a3ffd3a3db342`
- Canonical SSA `IRModule` SHA-256: `a201f6392575c7d528b44ca4fcb259489c14d11359bc71933910a03c34e279ca` (lowered once in `17.492 s`, 0 concordance detector issues)
- Turing LLVM DLL SHA-256: `645d3f5d7fee8a7cb67af32d17db3d45268a5d2f12b482bb7b00eae5c9f4865c`
- Turing CUDA `sm_86` cubin SHA-256: `12aa0a45239b246076bbab6ba58ec421781361e96a9a0ef5aaef9fd355427e07`

| Backend | Device / Target | Compile (s) | First Launch (s) | Steady Compute (ms) | Speedup vs Oracle |
| --- | --- | ---: | ---: | ---: | ---: |
| SymPy -> AbstractTensor Oracle | CPU float64 | - | - | 1477.41 | 1.0x |
| Turing LLVM | CPU native DLL | 0.449 | 0.0213 | 19.78 | 74.7x |
| Hardware OpenGL 4.3 | NVIDIA GeForce RTX 3060 | 0.102 | 0.0208 | 0.575 | 2,568x |
| Turing CUDA (`sm_86`) | NVIDIA GeForce RTX 3060 | 1.041 | 0.0096 | 0.210 | 7,041x |

| Comparison (1,387,008 float32 channels) | Voxel `rel_l2` | Voxel `max_abs_err` | Voxel `max_ulp_f32` | 512x288 HDR Film `rel_l2` |
| --- | ---: | ---: | ---: | ---: |
| CUDA vs LLVM | `1.035e-07` | `3.05e-04` | `102` | `3.974e-08` |
| CUDA vs OpenGL 4.3 | `1.649e-07` | `4.88e-04` | `93314211`* | `8.997e-08` |
| LLVM vs OpenGL 4.3 | `1.827e-07` | `5.49e-04` | `93314213`* | `1.019e-07` |
| OpenGL / LLVM / CUDA vs SymPy f64 Oracle | `1.890e-05` | `3.42e-02` | `11890` (LLVM/CUDA) | - |

*\*OpenGL flushes tiny subnormal `expf(-x)` values (`~1e-39`) to `0.0`, while IEEE-754 LLVM/CUDA retain subnormals, causing large ULP counts at `<1e-38` amplitude despite `rel_l2 <= 1.83e-7`.*

Artifacts written under `F:/scratch/dark-studio-volumetric/three-backend-parity/`:
- `parity_receipt.json`
- `dark_studio_opengl_llvm_cuda_triptych.png` (visually verified: all three panels indistinguishable; 532/633/488 nm beams, beamsplitter dump leg, and tungsten->SF5 prism rainbow fan all clean)
- `dark_studio_{opengl,llvm,cuda}.png` and `dark_studio_{opengl,llvm,cuda}_hdr.npy`

## Compiler Frontend Finding (for Turing Team)

During initial lowering on clean Turing `57c57afc`:
1. `glsl_ast_ingestion.py` required `k++` rather than `k = k + 1u` in `for` loop updates (`For update requires simple counter increment`).
2. `glsl_ast_ingestion.py` maps GLSL `/` unconditionally to `ast.Div` (`_BINARY_AST["/"] = ast.Div`), which lowers GLSL `uint / uint` to float64 division `(double)a / (double)b` instead of integer truncating division (`ast.FloorDiv`). On `gid / voxels_per_brick`, that produced fractional indices into `b_data` in both LLVM and CUDA. Replacing division by power-of-2 `voxels_per_brick` (`64`, `512`, `4096`) with `gid >> vpb_shift` restored exact `uint32` indexing across all three backends without modifying `publish-ready-1229/turing`.

## Log

```text
[1/5] Validating GLSL -> SPIR-V 1.2 via Vulkan SDK...
      SPIR-V valid: ad7804c9b595f34e...
[2/5] Lowering ONCE via canonical Turing lower_ast_source_to_ssa(glsl)...
      SSA lowered in 17.49s | entry=F__scratch_dark_studio_volumetric_three_backend_parity_volumetric_brick_eval_ssa__main | sha=a201f6392575c7d5...
[3/5] Compiling OpenGL 4.3, Turing LLVM (CPU), and Turing CUDA (sm_86) from ONE IRModule...
      OpenGL: NVIDIA GeForce RTX 3060/PCIe/SSE2 (0.102s)
      LLVM:   645d3f5d7fee8a7c... (0.449s)
      CUDA:   NVIDIA GeForce RTX 3060 | cubin=12aa0a45239b2460... (1.041s)
[4/5] Running Dark Studio adaptive volumetric brick waves on Oracle + OpenGL + LLVM + CUDA...
[5/5] Rendering side-by-side 512x288 Dark Studio HDR previews from OpenGL, LLVM, and CUDA...
Saved receipt: F:\scratch\dark-studio-volumetric\three-backend-parity\parity_receipt.json

pytest -q F:/nogodsnomasters/engine_toy/tests/test_dark_studio_volumetric.py
.................                                                        [100%]
17 passed in 66.32s (0:01:06)

clang++ -std=c++20 -fsyntax-only -IF:/nogodsnomasters/nodus/include F:/nogodsnomasters/engine_toy/volumetric_light_router.cpp
Exit code: 0 (0 errors, 3 deprecation warnings from Windows headers / std::filesystem::u8path)
```

## Prompt History

1. `can you check out the recent continuation report for you? superrepo os nogodsnomasters and the subrepos are inside it`
2. `stm restart was run and i haven't used you before so i want us to make something fun together from the active work without trying to dive onto compiler repair right away`
3. `actually i kinda want to play with the new abstract tensor transformers, seeing if there's any way to use them to some great effect not yet explored. i think part of that would be tokenizing our ssa syntax and vocabulary`
4. `what if we trained one to make code that will compile and we train another one to detect compile errors before they happen, , maybe we make memory layers in abstract tensor, and another anticipates a backend code... but the last agent to work on the team before you and i did suggest we make a lens bench and it's a great point because we have the dark studio in house, we just need to get it wired and working with its own machines and proper cabeling, and we need to greatly expand the machine sim light table machines, we use best laboratory light table wisdom and parts to make the dark studio a professional lenses lamps and lasers study with its own camera on a tripod framed perfectly and integrated rack producing images, then make sure the photo system can use studio phong or ray tracing but it's going to have to use T4 and the laser shader. it's a little research into the original marble studio shaders and configurables, a little copy the good one to bring up the bad one on bright studio vs dark studio, and the output is really impressive imagery. we can use transformers maybe as an attempt to get more perfect T4 boundaries embedded in other systems`
5. `perfect, be sure to look at machine sim's rigid body mechanics parts that allow drivetrain and structural linkages, they will not have to be simulated persay but their motion path for posing would be very well designed. secondly we're going to need to look at white papers and best practices as we make a machine that handles adaptive grid volumetric light. i strongly suggest we use sympy to abstract tensor to compile with batch sizes for executing it, using either the technique set to the grand press in nodus that's on god knows what temp folder from what agent, sorting to bins and gready work`
6. `your target is something like the shining example of T1-T5 opengl, llvm, and cuda parity` / `you might uh want to also take some time to deeply read local agent documentation and research the history and use of the turing compiler suite`
7. `yes your planning seems very good, please work continuously`
