# Marble Studio ray tracing in the Machine Sim house

**Date** 2026-12-26  
**Source heads** Nodus `d8987415`, Spectral Analyzer `24ffa314`, Turing `8eda5aa29`.

## Original Studio route

- Turing `a48590dec` bridged a saved marble photo to the Spectral worker. The current browser still posts `MRP1` from `turing/examples/meowdoku/web/marble_photo.js` to `/api/marble_photo`. The format carries mesh, material identifiers, PBR16 data and photo configuration, with a saved-object reference also supported. The browser polls by job digest and retrieves named PNG, HDR and field products. `marble_live.js` uses the same submission path and posts camera revisions and stop messages to `/api/marble_photo/live`.
- `server.py` hands the request to `marble_photo.py` (`PhotoJobs`). It launches the Python `camera_designer.marble_preview_worker` in Spectral Analyzer. That worker uses `SensorAccumulator` from `demo_pluck_gl.py` for the OpenGL forward field and backward camera exposure. `marble_live_worker.py` drives the progressive live loop. Python owns scene packing, dispatch, lifecycle and publication here. The underlying transport is GLSL or C++. The optional browser intersection contribution covers triangle batches.
- `camera_estimator: native-t5` in an admitted still request reaches `studio_t5_scene.render_native_t5_sensor`, which launches the light and sensor populations with the `_spectral_kernels` binding and gets a linear sensor image after `join_t5`. The current photo branch forces CPU T5 and requires an untiled fixed:3 manual camera. Separately, the native C++ tracer supports CPU and OpenGL T1–T3 workers, including mixed queues. The fixed:3 Studio camera, mixed native stage trial, and OpenGL field estimator have distinct execution contracts.
- Spectral commit `e4d9b5f` already exports `spectral_ray_stage_tick(void* pipeline, int stage)` as a C entry, with a Python binding `step_pipeline_stage`. The host creates one pipeline with `external_stage_steps` and serializes ticks against that owner. The entry handles T1 through T5 and returns work, idle or error. The pipeline explicitly admits this mode on CPU with its nonblocking native queues. That is the native row attachment point. A search of current Nodus source found the Vulkan and wave tools, with no caller of this C entry.
- The historical `studio.product` Nodus contract carried `/api/show/pictures` requests to the Studio job service and yielded a real GPU photo in November. The market handled request identity, receipt and commit. Spectral's photo worker owned the exposure. See guestbook `1794404400_LOG_Show_Pictures_And_Map_Pages.md`.

## Reuse and verification

| Piece | Evidence on this pass | Coverage |
|---|---|---|
| Saved Studio request through a CPU worker | `spectral-analyzer/tests/studio_mrp1_native_cpu_market_check.py` passed with the existing and rebuilt Spectral extensions and `studio-game/build-next/Release/nodus_headless.dll`. Host 33 accepted generation 1. The rebuilt module returned 27 record columns, up from 25, with identical hit positions and record kinds. The fixture hit triangle 45089 at Z ≈ 0.155 m and emitted STRIKE and MISS. | Disposable contract canvas with a Python service peer and the native tracer. |
| Externally ticked native CPU stages | The mapped sensor, native emitter and wave suites passed all 61 tests with the rebuilt Spectral module. The external T1–T3 and T5 fixture asserts a positive finite 4×4 RGB image. A separate external T4 fixture asserts the expected idle → T1 crossing → T4 work sequence. | Standalone Spectral tests drive the native pipeline. They establish the stage entry below the proposed Nodus row. |
| Vulkan sensor launch → T1 BVH → T2 exact conic → T3 material | Rebuilt `test_spectral_exact_lens_vulkan`; four-stage coupled call passed. Its separate terminal check passed on device indices 0, 1 and 2. | Controlled lens and terminal fixture. |
| Vulkan T3 → BDPT sort, pack and scatter → T5 | Rebuilt `test_spectral_t5_vulkan`, used `--worker`. Six jobs ran across device indices 0, 1 and 2. Each completed 27 stages and returned 1,024 valid pairs and linear RGB `(1024, 1024, 1024)`. | Controlled refined hits at the input to T3. The T3 vertex, spectral and PDF records actually feed T5. |
| T4 wave-state continuation | `wave_t4_state_tool_test` passed using `spectral-analyzer/csrc_bin/wave_t4.dll`. | Existing tensor-library state and native arena row. Optical admission from T3 and field return to the ray pipeline are separate work. |
| Fabricator | `fabricator_job_test` passed. The sync distributor history documents a routed, fabricated, programmed board with panel contacts and measured Nodus behavior. See `1797164711_DOC_Machine_Sim_Sync_Distributor_Board.md` and `engine_toy/examples/recreate_sync_distributor.py`. | Fabrication path and a precedent for taking a board into Machine Sim. |

The Nodus tests used the existing `studio-game/build-next` build and retained shader products. The older lens executable in `review-ray-cmake` exited 10 with the retained artifacts. The older T5 executable exited 2 with `--worker`. The rebuilt tests passed. The original installed Spectral module lacks the new stage and sensor interfaces, which caused four failures in the initial 23-test run. The fresh module in `spectral-analyzer/csrc_build/Release` passed the expanded run. Current receipts are in `studio-game/logs/marble-ray-*-current.log`, `marble-ray-native-sensor-rebuilt.log` and `marble-ray-cpu-market-rebuilt.log`.

## House wiring and remaining boundary

- The authored compute rack already supplies the tensor library and CPU/GPU worker boards (`engine_toy/house_compute.py`). `light.ray_work` is cabled to `tensor_library.order_2`. `light_in` forwards a prepacked job tensor. When the property has `map_compute_ray_bvh`, the builder installs Spectral's coupled T1 as a GPU program with a one-invocation limit. The CPU program placed in this same worker-building section is the spring law. The photo desk source routes the flash-synced shutter to Phong and returns `PhotoTaken` to the desk/album. See `nodus/tools/house_build/build_compute.cpp`, `build_objects.cpp` and the `studio-game/lit-full-house/game/studio-property.sdl.txt` package. This is a source and package inspection, with no verification of the currently running house.
- The reuse boundary is the real scene/camera/light data. The house needs a publisher that takes a shutter ticket and a scene revision, retains the actual geometry, materials, optics, shutter/light state and roots, and submits the Spectral stage work on graph ticks. Preserve the ray intent, refined hit and BDPT side-record layouts. The existing shader tools and the archive/session registration code can place work on eligible workers. `RAY_KERNEL_JOB_STREAM_BOUNDARY_2026-11-13.md` describes the provenance needed on optional stage taps and why a whole-pipeline summary receipt cannot stand in for those edges.
- First acceptance target: a fixed:3 still of an authored Studio scene, keyed by the shutter ticket and scene revision. Start with the native CPU stage entry and one owner so there is a house result using the original optics. For the Vulkan worker lane, join T3 from the actual T1/T2 path to T5's side-record packer, schedule continuation until the two populations close, then publish a linear sensor image with sample weights. Compare against the native fixed:3 result before admitting wave regions or mixed-device execution to that exposure. The original OpenGL field estimator is an independent comparison, with its own root population and weights.
- The existing photo desk and flash sync supply Capture. A rack control board can expose **Engine**, **Quality** and **Cancel**, with **Queued**, **Tracing**, **Ready** and **Fault** readouts driven by matched receipts. Qualify each selector detent against the program it actually selects. Resolve and snapshot settings at capture, match completions by ticket and scene revision, and retain the last valid image during processing. Progress follows finished work and completion follows an accepted image. Preserve the house Phong display as the view of the rack and its register readouts.
- Fabricate the control board with the existing `pcb.Machine` → workbench panel order → server `PUT /jobs/submit` route, then use the fitted chip and board connectors to lay the table. The house-specific admission/completion ports and the first joined exposure are still open. No control board or ray-tracing machine was installed in the house during this pass.

## Prompt History

> can you research what exists of the original marble studio web site's calling out to get ray trace results, the spectral analyzer native and gpu ray trace pipelines with some python flavor or something? maybe there's already some nodus rows made of these parts? i want us to make, using the fabricator and with nice control schemes, wire the system in nodus. we have these tensor library things with gpu and cpu workers and our ray tracing stages match perfectly i think, we might already have a nodus table of it, but we need to know and we need to make them into the machine sim rank machines through the fabricator in the house

## Continuation: camera-mounted exposure

The owner narrowed placement to the camera object taking the picture. The house has analytical thin optics and Marble Studio has both analytical thin and exact four-group thick rendering. The general control board described above is superseded by a card fitted at the camera. The camera head already has a routed-by-design pose connection (`engine_toy/studio_room_parts.py` and `nodus/tools/house_build/build_compute.cpp`). Its graph row publishes pose; the photo desk's shutter still goes through the flash sync to Phong. The target for fabrication is the camera's extension card with its contracted inputs and result, through the existing `Server.fabricate_simulation_card` route used for the curtain's fitted simulation card.

Spectral now exposes `begin_native_t5_sensor` for one authored shutter slice. It shares scene preparation, root population, film conversion and teardown with the existing threaded photo path. After initialization a host can advance one eligible native stage per tick and get the same result after T5. The latest fixture interleaved two camera exposures with different poses and matched each camera's own positive linear RGB image from the threaded path within the test tolerance. Thirty-three focused Spectral tests passed with the rebuilt module before the two-camera expansion, which then passed separately. The missing house input is an actual shutter-correlated Studio spectral scene from the house's posed geometry, optical material and resolved lamp channels. No exposure card was installed.

The original Marble Studio controls already select the exact compound sensor in the GPU renderer. The old native T5 admission allowed that selection even though its native camera path did not install the compound sensor. The changed UI keeps the compound selection on the GPU photo path, and the packet builder, API and worker refuse a conflicting explicit native T5 request. The focused Python admission regression and JavaScript lens control suite passed. These are local source and test results.

> okay, proceed

> i think we want to make these machines for the camera objects, not generically, so thick or thin lens, they're to be where the camera being fired is, their camera

> where the house is thin we go to marble studio and it's thick and thin lens options for rendering

## Working as-built exposure and manufactured card

`turing/examples/meowdoku/house_camera_exposure.py` now packs the actual Bright Studio room from the `lit-full-house/game` package, using original PBR16 emission colors with the studio lamp gains. It reads the fired head's pose and the authored thin-lens table. `turing/tests/house_camera_nodus_receipt.py` deploys the camera exposure via the existing bytes ABI in a disposable native Nodus canvas. The harness owns the top-level pulse. The row advances one Spectral stage per stage request and returns ticket-scoped status and PNG. Under `NODUS_STEP_GUARD=2`, each camera completed a 32×32 exposure with 161,346 triangles and 3,072 sensor roots. The front camera returned 604 lit pixels, the oblique camera 620. The two images are distinct. Each row rejects a subsequent capture addressed to another camera.

`engine_toy/camera_exposure_card.py` starts from the existing Studio camera head's PCB, adds a matching carrier socket and routes its command and receipt lanes to the daughterboard for `nodus.studio.camera.exposure`. The receipt is a state pin, so the carrier sees the previous published receipt during a tick. The real Fabricator spool built the 55×40 mm card as revision `6b81d180b9b74a54070d9192ba687d49a5cdea6594d8bf54db210998e24ffa98` with five soldered parts, 34 holes and 12 vias. The product in `studio-game/artifacts/camera-exposure-card` includes the routed carrier files and the completed card's OBJ, MTL, Gerbers, drill, centroid and BOM. Camera renders and test logs are in `studio-game/logs`.

The proof used the as-built package, and the Fabricator ran in a separate local simulation. The card still needs to be fitted in the active house. The production photo desk does not yet capture a synchronized live scene/lamp snapshot for this row or deliver its result to the album.

> okay so this is mostly plans not acted on, let's get this working

## Bright Studio still

The as-built studio shot stages the actual Fabricator assembler and uses the oblique head's packaged position and analytical thin lens. The head is aimed at the assembler and the photo lamps use their authored full levels. The room exporter now includes assigned geometry below the stand-placement bounds, restoring the paper sweep. The Marble Studio GPU lane saves the original PNG and HDR. See `studio-game/artifacts/house-camera-bake` for the full-set render and the cropped display finish.

The Nodus test lane still has a separate image-quality issue. Its 112 × 112 assembler attempt returned empty. The native PNG writer had also encoded an already converted byte display as if it were linear float. With the writer corrected, the guarded 32 × 32 room test reached T5 and returned a PNG and linear sensor data. This bake used the packaged scene outside the live house.

> this is not convincingly working can you try to make a decent test image

> what resolution and for how long are you running it? can you try to bake something more impressive

The Marble Studio GPU worker took 6.766 seconds to prepare and 150.765 seconds to render the 1024 × 1024 exposure outside the live house. The 1024 × 610 image is a display crop of that exposure. The 32 × 32 Nodus check ran separately.

See the Turing bake record at `4d7c68d0`, `docs/hazards/20261226T081747Z_house-camera-bake.md`.
