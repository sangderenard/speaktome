# Bytes descriptor bootstrap recheck

**Date:** 2026-12-02 UTC  
**Ticket:** SpeakToMe `ebf86a389aa442c6931390973a245ae4`

## Environment

Registered Turing worktree `C:/temp/tb`, containing source commits `e895b264a` and `1f7770850`; both are ancestors of current `origin/main` `6a142effc`. Windows service Python and connected Nodus tensor core.

## Steps to Reproduce

Read the current Turing `AGENTS.md`, newest valid hazard entry, and opening baseline. The hazards-log script itself refused a preexisting malformed filename (`2026-11-30_codex-creature-joystick-drive-contract.md`), so the newest entries were read by filename. Run `python -m pytest -q tests/test_bytes_copy_descriptor.py` with `SPEAKTOME_REPO` and `NODUS_TENSOR_CORE` set to the local repositories.

## Logs and Output

The reduced `head_of` bytes rebind and concatenation descriptor tests passed 2/2 in 11.09 seconds. The first test uses the public `lower_ast_source_to_ssa` entry and checks the resulting item receiver is `int64`. This verifies the old reduced Indexed value 3 refusal is absent on this source. It does not run the historical full encoder or emit a native region product.

## Attempted Fixes

No source change. Ticket version 3 records the bounded current-state evidence.

## Current Status

The sanctioned `tools/compile_regions.py --jobs 1 octet-lz-encode` full-source run later completed 16 units in 480.20 seconds. Its exact receipt is under `C:/temp/tb/build/compiled-regions/octet-lz-encode/64746149ebb4604a1c92c5a2370c823804ed2fa2fcb9e7b3e692ea50fa96b9b2/region.json` and says `refused`. Topology and call planning completed. `lz_encode` refuses Indexed value 67 in `_longest_matches` for lacking a settled dtype. The saved resolved graph identifies that node as authored `octet_lz.py:214`, `hashes[positions + safe]`; its base is loop input value 2 named `hashes`, with no tensor descriptor. `_longest_matches` and `_compact` each show conflicting physical ProgramABI alternatives (`int64` versus `unknown`). `_header` verified natively, while `_compression_effort` emitted native but its automatic scalar verifier refused. `_arange` and `_zeros` have native-emission failures. This is bootstrap ticket version 4 and positional-row ticket `0c7438b6` version 3's current full-source frontier, not a full native product. See `todo/bytes_descriptor_bootstrap_replay.stub.md`.

The Turing hazard receipt is `docs/hazards/20261202T190056Z_codex-bytes-result-class-regression-1202.md` in the isolated worktree. Further source inspection found the authored `tables` ListComp as graph value 116 and its destructured `hashes` as loop input value 2; the compiler already has exact positional-row layout and return-member class readers. Their missing proof in this full call has not yet been isolated, so no type was guessed or source changed.

The related live reserve-call ticket `5b7d6e2119504d0e85305be4d0870348` was reconciled at version 3. Both its repairs, `e68c77d48` and `837d6c66e`, are ancestors of replay head `879b64578` (both `git merge-base --is-ancestor` checks returned 0). The saved `product/units/lz_encode/failure.json` shows the same Indexed value 67 refusal before the reserve call can be exercised. An unchanged replay would not verify that ticket; it needs the exact hash-table row descriptor proof first.

Positional-row ticket `0c7438b607914785b38a017cb1bde8dc` reached version 4 after a source-ordering audit. The full refusal occurs in `fortran_c_shell.py` at the `planned_shell.refresh_hierarchy_plan()` loop (line 29845 on worktree head `4380245`), which calls `glsl_deployment_strategy.py::_decide_value_shape`. The positional return-member class rule appears later in `fortran_c_shell.py` (about line 33486) and therefore cannot on its own settle this earlier hierarchy plan. `planner_concordance_posts.py::post_bound_display_rows` immediately precedes the refresh but concerns fresh scalar list displays, not this unrolled two-tensor row. The missing proof must be traced at or before plan refresh; no dtype was inferred from the consuming indexer.

Current-main direct replay on Turing `53c0e1f7f` used the original `src/common/tensors/compression/octet_lz.py`, service Python and connected Nodus core. `python -m tools.compile_project_catalogue --source ... --entry lz_encode --output C:/temp/lz_dtype_direct_1202` completed all 16 worker attempts; root `units/lz_encode/failure.json` now refuses during SSA lowering at `precompile_to_ssa.py:23075`: `positional tensor projection lacks exact closed read phase`. Its compiled-source SHA256 `39cd3a1640db406f097460ba952d550390a78aba867d7b7844b783e82b6ee9c4` matches the earlier run. `owned_child_read_phase_sources` received the exact two-column projection but returned no closed phase. This is the current first direct-route gate; it does not prove the later Indexed67 dtype gate cleared. Positional ticket is now version 5, bootstrap version 5, reserve-call version 4, all investigating.

An initial attempt to reuse the old saved ProcessGraph plan was correctly rejected because the compiler toolchain hash changed. A fresh current-main `--plan-only` run then compiled planned unit 19 through the **resolved-plan** route and refused at root `topk` value126 in sectional SSA (`C:/temp/lz_dtype_unit_1202`). That route is distinct from the direct product call and is not evidence that the positional read phase or original Indexed67 gate has passed.

The current direct replay's compressed identity log is `C:/dev/Powershell/turing/artifacts/identity_logs/lz_encode.20261202T140036.failed.log.xz`. The `_longest_matches` fork5 `value_type_abi` page records exact rank-one int64 span ABIs for the two projected loop inputs, `hashes` value 2 and `powers` value 9. The `process_graph_operands` page records `hashes[positions + safe]` as Indexed67 with base2 and index66. No `value_type_abi` row for index66 or output67 appears in the saved `_longest_matches` scopes. `source_owned_child_read_phase.py::_read_phase` requires both scalar ABI facts to allow a positional view's indexed read. These are missing required proofs, but this audit cannot identify the first failing check inside the read-phase reader; it may reject earlier too. Positional ticket version 6 records this bounded finding, with no guessed type or compiler change.

A matching direct replay with a temporary external `sitecustomize` trace recorded the first read-phase exception without changing `_read_phase` behavior. Root `C:/temp/lz_read_phase_run_1202/units/lz_encode/failure.json` again reports the closed-read-phase refusal after 441.23 seconds. Trace `C:/temp/lz_read_phase_trace_1202.jsonl` records resident table116, target `hashes`2, positional targets (2,9), and `ValueError: missing or superseded read-phase evidence` on `_read_phase` line 305. The line trace reaches the recognized Indexed child read, successfully retrieves its **index** ABI at line 303, then fails to retrieve the Indexed **result** ABI at line 305. This is the first measured refusal; the trace did not retain the specific Indexed node ID. The authored code uses vector gathers (`hashes[positions + safe]`), while the current read-phase branch later permits only scalar rank-zero Indexed results, so posting a result ABI alone may still be insufficient. Positional ticket version 7 records the exact limit. No compiler source edit or native product.

## Prompt History

> can you investigate speaktome tickets that have not made it to review and help them along as a goal

> be sure to mark tickets closed when they're done
